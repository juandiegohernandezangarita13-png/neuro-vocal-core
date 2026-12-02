"""End-to-end verification tests for the Pure Neuroanatomical Drosophila + Speech SNN."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
from cryptography.fernet import InvalidToken

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain
from data.download_connectome import generate_drosophila_connectome, parse_flywire_csv
from main import (
    load_encrypted_checkpoint,
    read_checkpoint_metadata,
    save_encrypted_checkpoint,
)
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer, render_flashcard
from sensory_motor.vocal_tract import VocalTractSynthesizer


def test_connectome_generation_and_csv_parser(tmp_path: pathlib.Path) -> None:
    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=12, seed=7)
    assert bundle["positions"].shape == (256, 3)
    assert bundle["edge_index"].shape[0] == 2
    # Dale's law: inhibitory presynaptic neurons only emit negative weights
    pre = bundle["edge_index"][0]
    w = bundle["edge_weight"]
    inhib = bundle["is_inhibitory"]
    assert torch.all(w[inhib[pre]] < 0)
    assert torch.all(w[~inhib[pre]] > 0)

    csv_file = tmp_path / "flywire_sample.csv"
    csv_file.write_text(
        "pre_root_id,post_root_id,syn_count,nt_type\n"
        "1001,1002,10,ACH\n"
        "1003,1002,8,GABA\n"
        "1002,1003,5,ACH\n",
        encoding="utf-8",
    )
    parsed = parse_flywire_csv(csv_file, min_synapses=2)
    assert parsed["metadata"]["num_neurons"] == 3
    assert parsed["metadata"]["num_synapses"] == 3


def test_unified_graph_physics_gaba_rstdp_and_pruning() -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=10, seed=11)
    graph = build_unified_brain(
        bundle,
        num_cochlea=64,
        num_a1=256,
        num_wernicke=256,
        num_arcuate=64,
        num_broca=192,
        num_motor=48,
        num_gaba_safety=32,
        device=device,
        seed=11,
    )
    assert graph.num_neurons == 256 + 64 + 256 + 256 + 64 + 192 + 48 + 32

    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))

    # Inject seizure-like excitatory drive into A1/Wernicke to verify GABA safety response
    i_ext = torch.zeros(graph.num_neurons, device=device)
    for _ in range(40):
        i_ext.zero_()
        i_ext[graph.regions.auditory_cortex_a1] = 1.5
        i_ext[graph.regions.wernicke_area] = 1.5
        i_syn = graph.propagate_spikes(lif.spikes)
        shunt = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        spikes = lif.step(i_syn, i_ext=i_ext, gaba_shunt=shunt, ach_gain=rstdp.acetylcholine)
        rstdp.step(graph, spikes)

    assert gaba.gaba_shunt > 0.0
    assert float(lif.rate_hz[graph.regions.gaba_safety].mean().item()) > 0.0

    # Reward injection should keep Dale's law intact
    rstdp.inject_reward(1.0)
    for _ in range(5):
        i_syn = graph.propagate_spikes(lif.spikes)
        spikes = lif.step(i_syn, gaba_shunt=0.1)
        rstdp.step(graph, spikes)

    pre_inhib = graph.is_inhibitory[graph.pre_idx]
    assert torch.all(graph.weights[pre_inhib] <= 0.0)
    assert torch.all(graph.weights[~pre_inhib] >= 0.0)

    # Synaptic pruning
    n_before = graph.num_synapses
    pruned, new_elig = graph.prune_weak_synapses(min_weight=0.5, eligibility=rstdp.eligibility)
    assert pruned > 0
    assert graph.num_synapses == n_before - pruned
    assert new_elig is not None and new_elig.numel() == graph.num_synapses


def test_cochlea_tonotopy_and_vocal_tract_synthesis() -> None:
    device = torch.device("cpu")
    cochlea = CochleaTransducer(slice(0, 64), device=device, num_bands=64, use_mic=False)

    sr = 16000
    t = np.arange(160, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    i_ext = torch.zeros(64, device=device)
    band_energies, salience = cochlea.step(10.0, 0.0, i_ext, external_audio=tone)
    peak_band = int(np.argmax(band_energies))
    peak_freq = cochlea.filterbank.center_freqs[peak_band]
    assert 700.0 <= peak_freq <= 1400.0
    assert salience > 0.0
    assert float(i_ext.sum().item()) > 0.0

    # Pure threshold-gated M1 vocal tract: strict silence when unstimulated
    vocal = VocalTractSynthesizer(slice(0, 96), dt_ms=1.0, use_speaker=False)
    zero_spikes = torch.zeros(96, dtype=torch.bool)
    silent_audio, silent_state = vocal.step(zero_spikes, dt_ms=1.0, enqueue_speaker=False)
    assert silent_state.voicing == 0.0
    assert float(np.max(np.abs(silent_audio))) == 0.0

    # Active M1 spikes produce continuous voiced formant synthesis
    active_spikes = torch.ones(96, dtype=torch.bool)
    max_voicing = 0.0
    for _ in range(80):
        audio, state = vocal.step(active_spikes, dt_ms=1.0, enqueue_speaker=False)
        assert audio.shape == (16,)
        assert np.isfinite(audio).all()
        max_voicing = max(max_voicing, state.voicing)
    assert max_voicing > 0.0
    assert 80.0 <= state.f0_hz <= 230.0


def test_retina_contrast_selectivity_blank_vs_pattern() -> None:
    device = torch.device("cpu")
    retina = RetinaTransducer(slice(0, 1024), device=device, fovea_size=64, use_camera=False)
    lif = UnifiedLIFPopulation(1024, device=device, config=LIFConfig(dt_ms=1.0, noise_std=0.0))
    lif.rate_hz.zero_()

    blank = np.ones((64, 64), dtype=np.float32)
    i_ext = torch.zeros(1024, device=device)
    blank_spikes = 0
    for _ in range(150):
        i_ext.zero_()
        retina.step(i_ext, external_frame=blank)
        sp = lif.step(torch.zeros(1024, device=device), i_ext=i_ext)
        blank_spikes += int(sp.sum().item())
    blank_hz = blank_spikes / (1024 * 0.150)

    pattern = render_flashcard("A", size=64)
    lif_p = UnifiedLIFPopulation(1024, device=device, config=LIFConfig(dt_ms=1.0, noise_std=0.0))
    lif_p.rate_hz.zero_()
    pattern_spikes = 0
    for _ in range(150):
        i_ext.zero_()
        retina.step(i_ext, external_frame=pattern)
        sp = lif_p.step(torch.zeros(1024, device=device), i_ext=i_ext)
        pattern_spikes += int(sp.sum().item())
    pattern_hz = pattern_spikes / (1024 * 0.150)

    assert blank_hz < 3.0
    assert pattern_hz > blank_hz + 5.0


def test_encrypted_safetensors_checkpoint_roundtrip(tmp_path: pathlib.Path) -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=8, seed=3)
    graph = build_unified_brain(
        bundle,
        num_cochlea=32,
        num_a1=128,
        num_wernicke=128,
        num_arcuate=32,
        num_broca=96,
        num_motor=48,
        num_gaba_safety=16,
        device=device,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device)
    rstdp = ThreeFactorRSTDP(graph)
    base_w = graph.snapshot_weights()
    rstdp.inject_reward(0.55)
    trace = {"active_tracts": ["cochlea_to_a1"], "weight_deltas": {"cochlea_to_a1": {"potentiated": 12}}}

    ckpt_path = tmp_path / "brain_anatomical.safetensors"
    save_encrypted_checkpoint(
        ckpt_path,
        graph,
        lif,
        rstdp,
        123.0,
        passphrase="secret-fly-key",
        baseline_weights=base_w,
        connectome_trace=trace,
    )
    assert ckpt_path.exists()

    with pytest.raises(InvalidToken):
        load_encrypted_checkpoint(ckpt_path, device=device, passphrase="wrong-key")

    meta = read_checkpoint_metadata(ckpt_path, passphrase="secret-fly-key")
    assert meta["connectome_trace"]["active_tracts"] == ["cochlea_to_a1"]
    assert set(meta["regions"].keys()) == set(graph.regions.as_dict().keys())

    g2, l2, r2, t2 = load_encrypted_checkpoint(ckpt_path, device=device, passphrase="secret-fly-key")
    assert t2 == pytest.approx(123.0)
    assert g2.num_neurons == graph.num_neurons
    assert g2.num_synapses == graph.num_synapses
    assert g2.regions == graph.regions
    assert torch.allclose(g2.weights, graph.weights)
    assert g2.baseline_weights is not None and torch.allclose(g2.baseline_weights, base_w)
    assert g2.connectome_trace["active_tracts"] == ["cochlea_to_a1"]
    assert r2.dopamine == pytest.approx(rstdp.dopamine)
