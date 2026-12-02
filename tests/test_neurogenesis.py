"""Tests for dynamic structural neurogenesis, freezing, Dale's law, and checkpoint persistence."""

from __future__ import annotations

import pathlib

import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain
from data.download_connectome import generate_drosophila_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint


def test_trigger_neurogenesis_freeze_dale_and_checkpoint_roundtrip(tmp_path: pathlib.Path) -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=42)
    graph = build_unified_brain(
        bundle,
        num_cochlea=64,
        num_a1=96,
        num_wernicke=96,
        num_arcuate=32,
        num_broca=96,
        num_motor=48,
        num_gaba_safety=32,
        device=device,
        seed=42,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=2.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=2.0))
    graph.baseline_weights = graph.snapshot_weights()

    # Simulate consolidated associative synapses in Wernicke/Broca exceeding |w - base| > 0.10
    assoc_plastic = graph.region_incoming_mask("wernicke_area") | graph.region_incoming_mask("broca_area")
    assoc_indices = torch.nonzero(assoc_plastic, as_tuple=False).squeeze(1)
    assert assoc_indices.numel() > 20

    # Artificially potentiate 90% of associative plastic edges to simulate high memory saturation
    n_pot = int(0.90 * assoc_indices.numel())
    pot_idx = assoc_indices[:n_pot]
    pot_signs = torch.where(graph.is_inhibitory[graph.pre_idx[pot_idx]], -1.0, 1.0)
    with torch.no_grad():
        graph.weights[pot_idx] = (graph.baseline_weights[pot_idx] + pot_signs * 0.25).clamp(-1.4, 1.4)
        graph.sync_csr()

    sat_before, sat_count, total_assoc = graph.measure_associative_saturation(w_max=rstdp.cfg.w_max)
    assert total_assoc > 0
    assert sat_before > 0.80

    old_n = graph.num_neurons
    old_e = graph.num_synapses
    info = graph.trigger_neurogenesis(
        lif,
        rstdp,
        new_wernicke=128,
        new_arcuate=32,
        new_broca=96,
        density=0.05,
    )

    assert info["neurons_added"] == 128 + 32 + 96
    assert info["synapses_added"] > 0
    assert info["frozen_synapses"] >= n_pot
    assert graph.num_neurons == old_n + 256
    assert graph.num_synapses == old_e + int(info["synapses_added"])
    assert sat_before > 0.80

    # Check saturation drops significantly after freezing consolidated synapses and growing fresh plastic ones
    sat_after, _, _ = graph.measure_associative_saturation(w_max=rstdp.cfg.w_max)
    assert sat_after < 0.20

    # Verify Dale's law (80% exc / 20% inh) on new neuron slices
    w_s, w_e = info["wernicke_slice"]  # type: ignore[misc]
    a_s, a_e = info["arcuate_slice"]  # type: ignore[misc]
    b_s, b_e = info["broca_slice"]  # type: ignore[misc]
    for sl, cnt in ((slice(w_s, w_e), 128), (slice(a_s, a_e), 32), (slice(b_s, b_e), 96)):
        inh_count = int(graph.is_inhibitory[sl].sum().item())
        exc_count = cnt - inh_count
        assert exc_count == int(round(cnt * 0.80))

    # Verify edge Dale's law and tensor sizes across graph, lif, and rstdp
    pre_inhib = graph.is_inhibitory[graph.pre_idx]
    assert torch.all(graph.weights[pre_inhib] <= 0.0)
    assert torch.all(graph.weights[~pre_inhib] >= 0.0)
    assert graph.positions.shape == (graph.num_neurons, 3)
    for t in (lif.v, lif.i_syn, lif.refrac_ms, lif.theta_adapt, lif.rate_hz, lif.spikes):
        assert t.numel() == graph.num_neurons
    assert rstdp.x_pre.numel() == graph.num_neurons
    assert rstdp.x_post.numel() == graph.num_neurons
    assert rstdp._pending_spikes.numel() == graph.num_neurons
    assert rstdp.eligibility.numel() == graph.num_synapses
    assert graph.W_csr.shape == (graph.num_neurons, graph.num_neurons)

    # Verify targeted projections exist and are marked plastic
    a1_to_new_w = (
        (graph.pre_idx >= graph.regions.auditory_cortex_a1.start)
        & (graph.pre_idx < graph.regions.auditory_cortex_a1.stop)
        & (graph.post_idx >= w_s)
        & (graph.post_idx < w_e)
    )
    new_b_to_m1 = (
        (graph.pre_idx >= b_s)
        & (graph.pre_idx < b_e)
        & (graph.post_idx >= graph.regions.motor_cortex_m1.start)
        & (graph.post_idx < graph.regions.motor_cortex_m1.stop)
    )
    assert int(a1_to_new_w.sum().item()) > 0
    assert int(new_b_to_m1.sum().item()) > 0
    assert torch.all(graph.is_plastic[a1_to_new_w])
    assert torch.all(graph.is_plastic[new_b_to_m1])

    # Run physics + R-STDP + GABA steps after expansion without errors
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    rstdp.inject_reward(0.8)
    for _ in range(10):
        i_ext.zero_()
        i_ext[graph.regions.auditory_cortex_a1] = 0.6
        i_syn = graph.propagate_spikes(lif.spikes)
        shunt = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        spikes = lif.step(i_syn, i_ext=i_ext, gaba_shunt=shunt, ach_gain=rstdp.acetylcholine)
        rstdp.step(graph, spikes)

    # Encrypted checkpoint roundtrip
    ckpt = tmp_path / "neurogenesis_roundtrip.safetensors"
    save_encrypted_checkpoint(
        path=ckpt,
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        sim_time_ms=1234.5,
        passphrase="test-neurogenesis-key",
        baseline_weights=graph.baseline_weights,
        connectome_trace=graph.connectome_trace,
    )
    g2, lif2, rstdp2, t2 = load_encrypted_checkpoint(
        path=ckpt, device=device, passphrase="test-neurogenesis-key", dt_ms=2.0
    )
    assert t2 == 1234.5
    assert g2.num_neurons == graph.num_neurons
    assert g2.num_synapses == graph.num_synapses
    assert torch.equal(g2.is_plastic, graph.is_plastic)
    assert torch.allclose(g2.weights, graph.weights, atol=1e-6)
    assert torch.allclose(g2.baseline_weights, graph.baseline_weights, atol=1e-6)
    assert torch.allclose(rstdp2.eligibility, rstdp.eligibility, atol=1e-6)
    assert len(g2.connectome_trace.get("neurogenesis_events", [])) == 1

    # Verify pruning still works cleanly after reload
    _, new_elig = g2.prune_weak_synapses(min_weight=0.05, eligibility=rstdp2.eligibility)
    assert new_elig is not None and new_elig.numel() == g2.num_synapses
