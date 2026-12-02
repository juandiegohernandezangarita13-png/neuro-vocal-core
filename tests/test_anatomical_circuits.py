"""Tests for pure neuroanatomical auditory & speech circuits (`core/topology.py`, `neuro_lab.py`)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import ANATOMICAL_TRACTS, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, read_checkpoint_metadata, save_encrypted_checkpoint
from neuro_lab import (
    run_stage1_auditory_pathway,
    run_stage2_arcuate_pathway,
    run_stage3_motor_vocalization,
)
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import VocalTractSynthesizer


@pytest.fixture(scope="module")
def lab_session(tmp_path_factory: pytest.TempPathFactory):
    """Build a proportionate 3,008-neuron anatomical brain and consolidate Stages 1 -> 2 -> 3."""
    tmp_dir = tmp_path_factory.mktemp("anatomical_lab")
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    bundle = load_or_build_connectome(
        tmp_dir / "fly_anatomical.pt", num_neurons=1024, force_synthetic=True
    )
    graph = build_unified_brain(
        bundle,
        num_cochlea=128,
        num_a1=512,
        num_wernicke=768,
        num_arcuate=256,
        num_broca=512,
        num_motor=192,
        num_gaba_safety=64,
        device=device,
        seed=42,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0, learning_rate=0.0009))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.motor_cortex_m1, dt_ms=1.0, use_speaker=False
    )

    w0 = graph.snapshot_weights()
    st1 = run_stage1_auditory_pathway(graph, lif, rstdp, gaba, cochlea, live_mic=False)
    st2 = run_stage2_arcuate_pathway(graph, lif, rstdp, gaba, cochlea)
    st3 = run_stage3_motor_vocalization(graph, lif, rstdp, gaba, vocal_tract)

    yield {
        "tmp_dir": tmp_dir,
        "graph": graph,
        "lif": lif,
        "rstdp": rstdp,
        "w0": w0,
        "st1": st1,
        "st2": st2,
        "st3": st3,
    }
    cochlea.close()
    vocal_tract.close()


def test_anatomical_graph_regions_tracts_and_dales_law(lab_session) -> None:
    graph = lab_session["graph"]
    expected_regions = {
        "drosophila_core",
        "cochlea_input",
        "auditory_cortex_a1",
        "wernicke_area",
        "arcuate_fasciculus",
        "broca_area",
        "motor_cortex_m1",
        "gaba_safety",
    }
    assert set(graph.regions.as_dict().keys()) == expected_regions
    assert graph.num_neurons == 1024 + 128 + 512 + 768 + 256 + 512 + 192 + 64

    for tract_name, pre_r, post_r in ANATOMICAL_TRACTS:
        if pre_r in ("optic_lobe", "multimodal_association") or post_r in ("optic_lobe", "multimodal_association"):
            continue
        cnt = int(graph.tract_edge_mask(pre_r, post_r).sum().item())
        assert cnt > 0, f"Anatomical tract {tract_name} ({pre_r} -> {post_r}) has 0 synapses"

    pre_inhib = graph.is_inhibitory[graph.pre_idx]
    assert torch.all(graph.weights[pre_inhib] <= 0.0)
    assert torch.all(graph.weights[~pre_inhib] >= 0.0)


def test_stage1_ear_a1_wernicke_latency_tonotopy_and_attractors(lab_session) -> None:
    st1 = lab_session["st1"]
    assert st1.passed, f"Stage 1 failed: {st1}"
    assert 0 <= st1.cochlea_latency_ms < st1.a1_latency_ms <= st1.wernicke_latency_ms < 50
    assert st1.peak_col_low < st1.peak_col_high
    assert st1.tone_cosine_sim < 0.40
    assert st1.wernicke_within_sim > st1.wernicke_between_sim + 0.08


def test_stage2_wernicke_arcuate_broca_synaptic_potentiation(lab_session) -> None:
    st2 = lab_session["st2"]
    assert st2.passed, f"Stage 2 failed: {st2}"
    assert float(st2.tract_stats["wernicke_to_arcuate"]["sum_positive_dw"]) > 0.0
    assert float(st2.tract_stats["arcuate_to_broca"]["sum_positive_dw"]) > 0.0
    assert len(st2.tract_stats["wernicke_to_arcuate"]["top_synapses"]) > 0


def test_stage3_broca_m1_vocal_tract_silence_and_spiking_vocalization(lab_session) -> None:
    st3 = lab_session["st3"]
    assert st3.passed, f"Stage 3 failed: {st3}"
    assert st3.silent_rms == 0.0
    assert st3.silent_max_voicing == 0.0
    assert st3.active_m1_hz > 15.0
    assert st3.vocal_rms > 0.03
    assert st3.vocal_max_voicing > 0.20
    assert st3.f1_std_hz > 5.0 or st3.f2_std_hz > 15.0


def test_connectome_trace_persistence_in_anatomical_checkpoint(lab_session) -> None:
    graph = lab_session["graph"]
    lif = lab_session["lif"]
    rstdp = lab_session["rstdp"]
    w0 = lab_session["w0"]
    tmp_dir: pathlib.Path = lab_session["tmp_dir"]

    trace = graph.measure_tract_plasticity(w0, top_k=5)
    active_tracts = [k for k, v in trace.items() if int(v["potentiated_count"]) > 0]
    payload = {
        "active_tracts": active_tracts,
        "weight_deltas": {k: {"sum_positive_dw": v["sum_positive_dw"]} for k, v in trace.items()},
        "top_potentiated_neuron_ids": {k: v["top_pre_neurons"] for k, v in trace.items()},
    }
    ckpt = tmp_dir / "anatomical_v1.safetensors"
    save_encrypted_checkpoint(
        ckpt, graph, lif, rstdp, 500.0, "lab-pass", baseline_weights=w0, connectome_trace=payload
    )

    meta = read_checkpoint_metadata(ckpt, "lab-pass")
    assert "cochlea_to_a1" in meta["connectome_trace"]["active_tracts"]
    assert "arcuate_to_broca" in meta["connectome_trace"]["active_tracts"]
    assert "broca_to_m1" in meta["connectome_trace"]["active_tracts"]

    g2, _, _, t2 = load_encrypted_checkpoint(ckpt, torch.device("cpu"), "lab-pass", dt_ms=1.0)
    assert t2 == 500.0
    assert torch.allclose(g2.weights, graph.weights)
    assert g2.connectome_trace["active_tracts"] == active_tracts
