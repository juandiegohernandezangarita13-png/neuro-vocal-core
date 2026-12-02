"""Parity & roundtrip verification tests for neuro_rust_core vs pure PyTorch."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import boost_broca_working_memory, build_unified_brain
from data.download_connectome import generate_drosophila_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from train_qa_vocal import precompute_question_cochlea


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core extension not built")
def test_rust_backend_matches_pytorch_physics_gaba_rstdp_and_neurogenesis(
    tmp_path: pathlib.Path,
) -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=19)

    def _make_pair():
        g = build_unified_brain(
            bundle,
            num_cochlea=64,
            num_a1=96,
            num_wernicke=96,
            num_arcuate=32,
            num_broca=96,
            num_motor=48,
            num_gaba_safety=32,
            device=device,
            seed=19,
        )
        g.baseline_weights = g.snapshot_weights()
        lif = UnifiedLIFPopulation(g.num_neurons, device=device, config=LIFConfig(dt_ms=2.0, noise_std=0.0))
        gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rstdp = ThreeFactorRSTDP(g, config=RSTDPConfig(dt_ms=2.0, amortize_steps=2))
        return g, lif, gaba, rstdp

    g_py, lif_py, gaba_py, rstdp_py = _make_pair()
    g_rs, lif_rs, gaba_rs, rstdp_rs = _make_pair()
    backend = RustSNNBackend(g_rs, lif_rs, rstdp_rs, gaba_rs, seed=1)

    torch.manual_seed(7)
    for step_idx in range(12):
        i_ext = torch.zeros(g_py.num_neurons, dtype=torch.float32, device=device)
        if step_idx < 8:
            i_ext[g_py.regions.cochlea_input] = 0.85
            i_ext[g_py.regions.broca_area] = 0.35

        sal = 0.45 if step_idx % 2 == 0 else 0.10
        rstdp_py.boost_acetylcholine(sal)
        backend.boost_acetylcholine(sal)

        if step_idx in (3, 7, 10):
            rstdp_py.inject_reward(+0.40)
            backend.inject_reward(+0.40)

        # PyTorch reference: 2 substeps
        py_counts = torch.zeros(g_py.num_neurons, dtype=torch.float32, device=device)
        py_ext = i_ext.clone()
        for _ in range(2):
            i_syn_in = g_py.propagate_spikes(lif_py.spikes)
            shunt = gaba_py.compute_feedback(lif_py.spikes, lif_py.rate_hz, py_ext)
            sp = lif_py.step(i_syn_in, i_ext=py_ext, gaba_shunt=shunt, ach_gain=rstdp_py.acetylcholine)
            rstdp_py.step(g_py, sp)
            py_counts.add_(sp.to(dtype=torch.float32))

        # Rust step_substeps(2)
        rs_counts, rs_shunt, rs_risk, sim_delta = backend.step_substeps(2, i_ext, apply_plasticity=True)
        assert sim_delta == pytest.approx(4.0)
        assert torch.equal(rs_counts, py_counts)
        assert abs(rs_shunt - gaba_py.gaba_shunt) < 1e-5
        assert abs(rs_risk - gaba_py.seizure_risk) < 1e-5

    backend.sync_to_python()

    # Verify full mathematical parity across states, weights, traces & modulators
    assert torch.allclose(lif_rs.v, lif_py.v, atol=1e-4)
    assert torch.allclose(lif_rs.i_syn, lif_py.i_syn, atol=1e-4)
    assert torch.allclose(lif_rs.rate_hz, lif_py.rate_hz, atol=1e-3)
    assert torch.allclose(lif_rs.theta_adapt, lif_py.theta_adapt, atol=1e-5)
    assert torch.equal(lif_rs.spikes, lif_py.spikes)
    assert torch.allclose(rstdp_rs.x_pre, rstdp_py.x_pre, atol=1e-5)
    assert torch.allclose(rstdp_rs.x_post, rstdp_py.x_post, atol=1e-5)
    assert torch.allclose(rstdp_rs.eligibility, rstdp_py.eligibility, atol=1e-4)
    assert torch.allclose(g_rs.weights, g_py.weights, atol=1e-4)
    assert abs(rstdp_rs.dopamine - rstdp_py.dopamine) < 1e-5
    assert abs(rstdp_rs.acetylcholine - rstdp_py.acetylcholine) < 1e-5

    # Verify Dale's Law
    pre_inhib = g_rs.is_inhibitory[g_rs.pre_idx]
    assert torch.all(g_rs.weights[pre_inhib] <= 0.0)
    assert torch.all(g_rs.weights[~pre_inhib] >= 0.0)

    # Verify pruning + neurogenesis + encrypted checkpoint persistence with Rust sync
    pruned, new_elig = g_rs.prune_weak_synapses(min_weight=0.05, eligibility=rstdp_rs.eligibility)
    if new_elig is not None:
        rstdp_rs.eligibility = new_elig
    rstdp_rs.rebuild_edge_masks(g_rs)
    backend.sync_from_python()

    ng = g_rs.trigger_neurogenesis(lif_rs, rstdp_rs, new_wernicke=64, new_arcuate=16, new_broca=32)
    assert ng["neurons_added"] == 112
    backend.sync_from_python()

    i_ext_big = torch.zeros(g_rs.num_neurons, dtype=torch.float32, device=device)
    i_ext_big[g_rs.regions.auditory_cortex_a1] = 0.5
    counts_big, _, _, _ = backend.step_substeps(2, i_ext_big, apply_plasticity=True)
    assert counts_big.numel() == g_rs.num_neurons
    backend.sync_to_python()

    ckpt = tmp_path / "rust_ng_roundtrip.safetensors"
    save_encrypted_checkpoint(
        ckpt,
        g_rs,
        lif_rs,
        rstdp_rs,
        sim_time_ms=64.0,
        passphrase="rust-key",
        baseline_weights=g_rs.baseline_weights,
        connectome_trace=g_rs.connectome_trace,
    )
    g2, lif2, rstdp2, t2 = load_encrypted_checkpoint(ckpt, device=device, passphrase="rust-key", dt_ms=2.0)
    assert t2 == 64.0
    assert g2.num_neurons == g_rs.num_neurons
    assert g2.num_synapses == g_rs.num_synapses
    assert torch.allclose(g2.weights, g_rs.weights, atol=1e-6)
    assert torch.allclose(rstdp2.eligibility, rstdp_rs.eligibility, atol=1e-6)


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core extension not built")
def test_motor_pruning_protection_ltd_halving_and_cochlea_cache() -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=23)

    def _make():
        g = build_unified_brain(
            bundle,
            num_cochlea=64,
            num_a1=96,
            num_wernicke=96,
            num_arcuate=32,
            num_broca=96,
            num_motor=48,
            num_gaba_safety=32,
            device=device,
            seed=23,
        )
        g.baseline_weights = g.snapshot_weights()
        lif = UnifiedLIFPopulation(g.num_neurons, device=device, config=LIFConfig(dt_ms=2.0, noise_std=0.0))
        gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rstdp = ThreeFactorRSTDP(g, config=RSTDPConfig(dt_ms=2.0, amortize_steps=1))
        return g, lif, gaba, rstdp

    g_py, lif_py, _, rstdp_py = _make()
    g_rs, lif_rs, gaba_rs, rstdp_rs = _make()

    # 1. broca_to_m1 must survive prune_weak_synapses even with near-zero weights, while ltd_scale stays aligned
    m1_mask = g_py.broca_to_m1_mask()
    m1_edges = torch.nonzero(m1_mask & g_py.is_plastic, as_tuple=False).squeeze(1)
    assert m1_edges.numel() > 0
    weak_other = torch.nonzero((~m1_mask) & g_py.is_plastic, as_tuple=False).squeeze(1)
    assert weak_other.numel() > 0

    with torch.no_grad():
        g_py.weights[m1_edges[:5]] = 1e-5
        g_py.weights[weak_other[:5]] = 1e-5
        g_py.sync_csr()
        rstdp_py.ltd_scale[m1_edges[0]] = 0.5

    pruned, new_elig = g_py.prune_weak_synapses(
        min_weight=1e-3,
        eligibility=rstdp_py.eligibility,
        protected_mask=g_py.broca_to_m1_mask(),
    )
    if new_elig is not None:
        rstdp_py.eligibility = new_elig
    rstdp_py.rebuild_edge_masks(g_py)
    assert pruned == 5
    assert int((g_py.broca_to_m1_mask() & g_py.is_plastic).sum().item()) == m1_edges.numel()
    assert rstdp_py.ltd_scale.numel() == g_py.num_synapses
    assert int((rstdp_py.ltd_scale == 0.5).sum().item()) == 1

    # 2. High-sim LTD protection halves negative dw equally in PyTorch and Rust
    g_py, lif_py, _, rstdp_py = _make()
    backend = RustSNNBackend(g_rs, lif_rs, rstdp_rs, gaba_rs, seed=3)

    plastic_idx = torch.nonzero(g_py.is_plastic, as_tuple=False).squeeze(1)[:20]
    with torch.no_grad():
        rstdp_py.eligibility[plastic_idx] = 0.5
        rstdp_rs.eligibility[plastic_idx] = 0.5
    backend.sync_from_python()

    n_py = rstdp_py.protect_active_synapses_ltd(g_py, elig_thresh=1e-4, scale=0.5)
    n_rs = backend.protect_active_synapses_ltd(elig_thresh=1e-4, scale=0.5)
    assert n_py == 20 and n_rs == 20

    rstdp_py.inject_reward(-0.25)
    backend.inject_reward(-0.25)
    rstdp_py.step(g_py, lif_py.spikes)
    backend.rstdp_step_only()
    backend.sync_to_python()

    assert torch.allclose(g_rs.weights, g_py.weights, atol=1e-5)
    assert torch.allclose(rstdp_rs.ltd_scale, rstdp_py.ltd_scale, atol=1e-6)

    # 3. Cochlear current RAM cache matches live CochleaTransducer.step() exactly
    sr = 16000
    t = np.arange(int(0.25 * sr), dtype=np.float32) / sr
    wave = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    n_coch = g_py.regions.cochlea_input.stop - g_py.regions.cochlea_input.start
    cached = precompute_question_cochlea(wave, num_cochlea=n_coch, block_dt_ms=4.0, device=device)

    live_coch = CochleaTransducer(g_py.regions.cochlea_input, device=device, use_mic=False)
    live_i = torch.zeros(g_py.num_neurons, dtype=torch.float32, device=device)
    spb = int(round(sr * 4.0 / 1000.0))
    for b in range(cached.currents.shape[0]):
        live_i.zero_()
        _, sal = live_coch.step(4.0, float(b) * 4.0, live_i, external_audio=wave[b * spb : (b + 1) * spb])
        assert torch.allclose(live_i[g_py.regions.cochlea_input], cached.currents[b], atol=1e-6)
        assert abs(sal - cached.saliences[b]) < 1e-6
    assert np.allclose(live_coch.filterbank.states, cached.end_fb_states, atol=1e-6)
    assert np.allclose(live_coch.prev_compressed, cached.end_prev_compressed, atol=1e-6)
    assert np.allclose(live_coch.last_band_energy, cached.end_last_band_energy, atol=1e-6)


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core extension not built")
def test_neurogenesis_selective_freeze_young_lr_scale_and_rust_parity() -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=29)

    def _make_and_grow():
        g = build_unified_brain(
            bundle,
            num_cochlea=64,
            num_a1=96,
            num_wernicke=96,
            num_arcuate=32,
            num_broca=96,
            num_motor=48,
            num_gaba_safety=32,
            device=device,
            seed=29,
        )
        g.baseline_weights = g.snapshot_weights()
        lif = UnifiedLIFPopulation(g.num_neurons, device=device, config=LIFConfig(dt_ms=2.0, noise_std=0.0))
        gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rstdp = ThreeFactorRSTDP(g, config=RSTDPConfig(dt_ms=2.0, amortize_steps=1))

        assoc_plastic = g.region_incoming_mask("wernicke_area") | g.region_incoming_mask("broca_area")
        cand = torch.nonzero(assoc_plastic, as_tuple=False).squeeze(1)[:120]
        assert cand.numel() == 120
        signs = torch.where(g.is_inhibitory[g.pre_idx[cand]], -1.0, 1.0)
        with torch.no_grad():
            deltas = torch.linspace(0.15, 0.45, steps=120, device=device)
            g.weights[cand] = (g.baseline_weights[cand] + signs * deltas).clamp(-1.4, 1.4)
            g.sync_csr()

        torch.manual_seed(101)
        info = g.trigger_neurogenesis(
            lif,
            rstdp,
            new_wernicke=64,
            new_arcuate=16,
            new_broca=32,
            density=0.05,
            freeze_top_k=25,
            young_lr_scale=2.0,
        )
        return g, lif, gaba, rstdp, info

    g_py, lif_py, _, rstdp_py, info_py = _make_and_grow()
    g_rs, lif_rs, gaba_rs, rstdp_rs, info_rs = _make_and_grow()

    assert info_py["frozen_synapses"] == 25
    assert info_py["synapses_added"] > 0
    assert info_rs == info_py
    assert rstdp_py.lr_scale.numel() == g_py.num_synapses
    assert rstdp_py.ltd_scale.numel() == g_py.num_synapses
    assert int((rstdp_py.lr_scale == 2.0).sum().item()) == info_py["synapses_added"]
    assert int((rstdp_py.lr_scale == 1.0).sum().item()) == g_py.num_synapses - info_py["synapses_added"]

    backend = RustSNNBackend(g_rs, lif_rs, rstdp_rs, gaba_rs, seed=5)
    young_plastic = torch.nonzero((rstdp_py.lr_scale == 2.0) & g_py.is_plastic, as_tuple=False).squeeze(1)
    assert young_plastic.numel() > 0
    with torch.no_grad():
        rstdp_py.eligibility[g_py.is_plastic] = 0.25
        rstdp_rs.eligibility[g_rs.is_plastic] = 0.25
    backend.sync_from_python()

    rstdp_py.inject_reward(0.4)
    backend.inject_reward(0.4)
    rstdp_py.step(g_py, lif_py.spikes)
    backend.rstdp_step_only()
    backend.sync_to_python()

    assert torch.allclose(g_rs.weights, g_py.weights, atol=1e-5)
    assert torch.allclose(rstdp_rs.lr_scale, rstdp_py.lr_scale, atol=1e-6)

    decay_step = (2.0 - 1.0) / 6.0
    for _ in range(6):
        max_py = rstdp_py.decay_young_lr_scale(decay_step)
        max_rs = backend.decay_young_lr_scale(decay_step)
        assert abs(max_py - max_rs) < 1e-6
    assert abs(float(rstdp_py.lr_scale.max().item()) - 1.0) < 1e-6
    backend.sync_to_python()
    assert torch.allclose(rstdp_rs.lr_scale, torch.ones_like(rstdp_rs.lr_scale), atol=1e-6)


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core extension not built")
def test_motor_weight_floor_and_tract_only_motor_reward_parity() -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=31)

    def _make():
        g = build_unified_brain(
            bundle,
            num_cochlea=64,
            num_a1=96,
            num_wernicke=96,
            num_arcuate=32,
            num_broca=96,
            num_motor=48,
            num_gaba_safety=32,
            device=device,
            seed=31,
        )
        lif = UnifiedLIFPopulation(g.num_neurons, device=device, config=LIFConfig(dt_ms=2.0, noise_std=0.0))
        gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rstdp = ThreeFactorRSTDP(g, config=RSTDPConfig(dt_ms=2.0, amortize_steps=1))
        return g, lif, gaba, rstdp

    g_py, lif_py, _, rstdp_py = _make()
    g_rs, lif_rs, gaba_rs, rstdp_rs = _make()

    bm_exc = g_py.broca_to_m1_exc_mask()
    assert int(bm_exc.sum().item()) > 10
    with torch.no_grad():
        weak_bm = torch.nonzero(bm_exc & g_py.is_plastic, as_tuple=False).squeeze(1)[:8]
        assert weak_bm.numel() == 8
        g_py.weights[weak_bm] = 0.005
        g_rs.weights[weak_bm] = 0.005
        g_py.sync_csr()
        g_rs.sync_csr()

    backend = RustSNNBackend(g_rs, lif_rs, rstdp_rs, gaba_rs, seed=7)
    n_py = rstdp_py.set_motor_weight_floor(g_py, 0.04)
    n_rs = backend.set_motor_weight_floor(0.04)
    assert n_py == int(bm_exc.sum().item()) and n_rs == n_py
    assert float(g_py.weights[bm_exc].min().item()) >= 0.04 - 1e-6

    # Strong negative dopamine (LTD) must not push excitatory Broca->M1 weights below 0.04
    with torch.no_grad():
        rstdp_py.eligibility[weak_bm] = 1.0
        rstdp_rs.eligibility[weak_bm] = 1.0
    backend.sync_from_python()

    rstdp_py.inject_reward(-0.8)
    backend.inject_reward(-0.8)
    for _ in range(5):
        rstdp_py.step(g_py, lif_py.spikes)
        backend.rstdp_step_only()
    backend.sync_to_python()

    assert torch.allclose(g_rs.weights, g_py.weights, atol=1e-5)
    assert float(g_py.weights[bm_exc].min().item()) >= 0.04 - 1e-6
    assert float(g_rs.weights[bm_exc].min().item()) >= 0.04 - 1e-6

    # Tract-only motor reward updates ONLY active excitatory broca_to_m1 synapses
    w_before_py = g_py.weights.clone()
    pre_act = torch.zeros(g_py.num_neurons, dtype=torch.float32, device=device)
    active_broca_pre = torch.unique(g_py.pre_idx[weak_bm])
    pre_act[active_broca_pre] = 0.8
    # Also activate an outside region (Wernicke) to verify it receives zero change
    wern_s = g_py.regions.wernicke_area.start
    pre_act[wern_s : wern_s + 10] = 0.9

    upd_py = rstdp_py.apply_tract_motor_reward(g_py, bm_exc, pre_act, da_motor=0.15, effective_steps=12.0)
    upd_rs = backend.apply_tract_motor_reward(bm_exc, pre_act, da_motor=0.15, effective_steps=12.0)
    backend.sync_to_python()

    assert upd_py > 0 and upd_rs == upd_py
    assert torch.allclose(g_rs.weights, g_py.weights, atol=1e-5)
    # Every changed edge must belong to bm_exc (apart from post-m1 homeostatic scaling on m1 targets if capped)
    w_diff = (g_py.weights - w_before_py).abs()
    assert float(w_diff[bm_exc].max().item()) > 1e-3
    assert float(w_diff[~bm_exc].max().item()) < 1e-6


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core extension not built")
def test_broca_working_memory_and_m1_turn_taking_gate_parity() -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=37)

    def _make():
        g = build_unified_brain(
            bundle,
            num_cochlea=64,
            num_a1=96,
            num_wernicke=96,
            num_arcuate=32,
            num_broca=96,
            num_motor=48,
            num_gaba_safety=32,
            device=device,
            seed=37,
        )
        g.baseline_weights = g.snapshot_weights()
        lif = UnifiedLIFPopulation(g.num_neurons, device=device, config=LIFConfig(dt_ms=2.0, noise_std=0.0))
        gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rstdp = ThreeFactorRSTDP(g, config=RSTDPConfig(dt_ms=2.0, amortize_steps=1))
        return g, lif, gaba, rstdp

    g_py, lif_py, _, rstdp_py = _make()
    g_rs, lif_rs, gaba_rs, rstdp_rs = _make()

    info_py = boost_broca_working_memory(g_py, rstdp=rstdp_py, gain=1.9, add_recurrent_density=0.06, w_init=0.23)
    info_rs = boost_broca_working_memory(g_rs, rstdp=rstdp_rs, gain=1.9, add_recurrent_density=0.06, w_init=0.23)
    assert info_py["boosted_exc"] > 0 and info_py["added_synapses"] > 0
    assert info_rs == info_py
    for t in (rstdp_py.eligibility, rstdp_py.ltd_scale, rstdp_py.lr_scale, rstdp_py.min_weight_floor, g_py.baseline_weights):
        assert t.numel() == g_py.num_synapses
    pre_inhib = g_py.is_inhibitory[g_py.pre_idx]
    assert torch.all(g_py.weights[pre_inhib] <= 0.0)
    assert torch.all(g_py.weights[~pre_inhib] >= 0.0)

    # M1 Turn-Taking adaptation relaxation parity between PyTorch and Rust
    with torch.no_grad():
        lif_py.theta_adapt.fill_(0.80)
        lif_rs.theta_adapt.fill_(0.80)
    backend = RustSNNBackend(g_rs, lif_rs, rstdp_rs, gaba_rs, seed=11)

    lif_py.relax_region_adaptation(g_py.regions.motor_cortex_m1, scale=0.5, max_theta=0.15)
    backend.relax_region_adaptation(g_rs.regions.motor_cortex_m1, scale=0.5, max_theta=0.15)
    backend.sync_to_python()

    assert torch.allclose(lif_rs.theta_adapt, lif_py.theta_adapt, atol=1e-6)
    m_s, m_e = g_py.regions.motor_cortex_m1.start, g_py.regions.motor_cortex_m1.stop
    assert torch.allclose(lif_py.theta_adapt[m_s:m_e], torch.full((m_e - m_s,), 0.15), atol=1e-6)
    assert float(lif_py.theta_adapt[g_py.regions.broca_area].mean().item()) == pytest.approx(0.80)


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core extension not built")
def test_vector_motor_pool_dopamine_parity_and_dale_law() -> None:
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=41)

    def _make():
        g = build_unified_brain(
            bundle,
            num_cochlea=64,
            num_a1=96,
            num_wernicke=96,
            num_arcuate=32,
            num_broca=96,
            num_motor=48,
            num_gaba_safety=32,
            device=device,
            seed=41,
        )
        lif = UnifiedLIFPopulation(g.num_neurons, device=device, config=LIFConfig(dt_ms=2.0, noise_std=0.0))
        gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rstdp = ThreeFactorRSTDP(g, config=RSTDPConfig(dt_ms=2.0, amortize_steps=1))
        rstdp.set_motor_weight_floor(g, 0.002)
        return g, lif, gaba, rstdp

    g_py, lif_py, _, rstdp_py = _make()
    g_rs, lif_rs, gaba_rs, rstdp_rs = _make()
    backend = RustSNNBackend(g_rs, lif_rs, rstdp_rs, gaba_rs, seed=13)

    bm_mask = g_py.broca_to_m1_mask()
    m_s, m_e = g_py.regions.motor_cortex_m1.start, g_py.regions.motor_cortex_m1.stop
    pre_act = torch.zeros(g_py.num_neurons, dtype=torch.float32)
    pre_act[g_py.regions.broca_area] = 0.75
    pool_rewards = torch.tensor([+0.40, +0.35, -0.30, +0.45, -0.25, +0.20], dtype=torch.float32)

    cnt_py = rstdp_py.apply_motor_pool_vector_reward(
        g_py, bm_mask, pool_rewards, pre_act, m_s, m_e, effective_steps=4.0, fric_locus_reward=0.15
    )
    cnt_rs = backend.apply_motor_pool_vector_reward(
        bm_mask, pool_rewards, pre_act, m_s, m_e, effective_steps=4.0, fric_locus_reward=0.15
    )
    backend.sync_to_python()

    assert cnt_py > 0
    assert cnt_rs == cnt_py
    assert torch.allclose(g_rs.weights, g_py.weights, atol=1e-5)
    # Untargeted tracts unchanged; Dale's law preserved
    assert torch.allclose(g_py.weights[~bm_mask], g_rs.weights[~bm_mask], atol=1e-6)
    pre_inhib = g_py.is_inhibitory[g_py.pre_idx]
    assert torch.all(g_py.weights[pre_inhib] <= 0.0)
    assert torch.all(g_py.weights[~pre_inhib] >= 0.0)
    assert torch.all(g_rs.weights[pre_inhib] <= 0.0)
    assert torch.all(g_rs.weights[~pre_inhib] >= 0.0)
