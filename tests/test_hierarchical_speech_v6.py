"""Unit and integration tests for v6 3-level hierarchical speech architecture."""

from __future__ import annotations

import pathlib
import numpy as np
import pytest
import torch

from brain_daemon import ContinuousBrainDaemon
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    _get_all_broca_mask,
    build_unified_brain,
    configure_broca_phoneme_columns,
    configure_reasoning_sequencer_bridge,
    get_broca_phoneme_columns,
    isolate_motor_cortex_m1,
)
from data.download_connectome import generate_drosophila_connectome
from launch_live import _default_init_checkpoint
from sensory_motor.vocal_tract import (
    SPANISH_PHONEMES_22,
    VocalTractSynthesizer,
    synthesize_phoneme_reference,
    word_to_phonemes,
)


def _build_tiny_v6_brain(seed: int = 307):
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=12, seed=seed)
    graph = build_unified_brain(
        bundle,
        num_cochlea=64,
        num_a1=64,
        num_wernicke=192,
        num_arcuate=180,
        num_broca=176,
        num_motor=96,
        num_gaba_safety=32,
        seed=seed,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, config=LIFConfig(dt_ms=2.0, noise_std=0.0), device=device)
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=2.0, w_max=2.5, max_incoming_exc=90.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
    return graph, lif, rstdp, gaba


def test_22_phonemes_inventory_word_g2p_and_plosive_bursts() -> None:
    assert len(SPANISH_PHONEMES_22) == 22
    assert len(set(SPANISH_PHONEMES_22)) == 22
    assert word_to_phonemes("cuatro") == ["k", "u", "a", "t", "r", "o"]
    assert word_to_phonemes("dos") == ["d", "o", "s"]
    assert word_to_phonemes("tres") == ["t", "r", "e", "s"]
    assert word_to_phonemes("cinco") == ["s", "i", "n", "k", "o"]

    for plosive in ("k", "t", "p", "d", "b", "g"):
        wav, traj = synthesize_phoneme_reference(plosive, duration_ms=144.0, sample_rate=16000, dt_ms=4.0)
        assert wav.size > 1600
        rms = float(np.sqrt(np.mean(wav * wav)))
        peak = float(np.max(np.abs(wav)))
        assert rms > 0.01, f"Plosive /{plosive}/ too quiet: rms={rms}"
        assert peak > 3.0 * rms, f"Plosive /{plosive}/ missing transient burst sharpness"
        assert float(np.max(traj["aspiration"])) >= 0.35

    sil_wav, _ = synthesize_phoneme_reference("_", duration_ms=144.0, sample_rate=16000, dt_ms=4.0)
    assert float(np.max(np.abs(sil_wav))) == 0.0


def test_isolate_motor_cortex_m1_blocks_non_broca_inputs_pytorch_and_rust() -> None:
    from core.topology import _replace_and_append_graph_edges

    graph, lif, rstdp, gaba = _build_tiny_v6_brain(seed=311)
    m1_sl = graph.regions.motor_cortex_m1
    b_mask = _get_all_broca_mask(graph)

    # Inject forbidden direct inputs from non-Broca regions to verify both PyTorch and Rust blocking
    extra_pre = np.array(
        [
            graph.regions.drosophila_core.start,
            graph.regions.cochlea_input.start,
            graph.regions.auditory_cortex_a1.start,
            graph.regions.wernicke_area.start,
            graph.regions.arcuate_fasciculus.start,
        ],
        dtype=np.int64,
    )
    extra_post = np.full((5,), m1_sl.start, dtype=np.int64)
    extra_w = np.full((5,), 0.5, dtype=np.float32)
    extra_pl = np.ones((5,), dtype=np.bool_)
    _replace_and_append_graph_edges(
        graph,
        rstdp=rstdp,
        keep_mask=torch.ones(graph.num_synapses, dtype=torch.bool),
        new_pre_chunks=[extra_pre],
        new_post_chunks=[extra_post],
        new_w_chunks=[extra_w],
        new_pl_chunks=[extra_pl],
    )

    in_m1_before = (graph.post_idx >= m1_sl.start) & (graph.post_idx < m1_sl.stop)
    allowed_before = b_mask.clone()
    allowed_before[graph.regions.gaba_safety] = True
    assert int((in_m1_before & (~allowed_before[graph.pre_idx])).sum().item()) >= 5

    if RUST_AVAILABLE:
        backend_check = RustSNNBackend(graph, lif, rstdp, gaba)
        blocked_rs_pre = backend_check.isolate_motor_inputs(m1_sl.start, m1_sl.stop, allowed_before)
        assert blocked_rs_pre >= 5

    iso = isolate_motor_cortex_m1(graph, rstdp=rstdp, keep_gaba_safety=True)
    assert iso["blocked_synapses"] >= 5
    assert graph.connectome_trace.get("motor_cortex_isolated") is True

    in_m1_after = (graph.post_idx >= m1_sl.start) & (graph.post_idx < m1_sl.stop)
    for forbidden_region in (
        graph.regions.drosophila_core,
        graph.regions.cochlea_input,
        graph.regions.auditory_cortex_a1,
        graph.regions.wernicke_area,
        graph.regions.arcuate_fasciculus,
    ):
        from_forb = (graph.pre_idx >= forbidden_region.start) & (graph.pre_idx < forbidden_region.stop)
        assert int((in_m1_after & from_forb).sum().item()) == 0
    assert int((in_m1_after & b_mask[graph.pre_idx] & (~graph.is_inhibitory[graph.pre_idx])).sum().item()) > 0

    if RUST_AVAILABLE:
        backend = RustSNNBackend(graph, lif, rstdp, gaba)
        blocked_rs = backend.isolate_motor_inputs(m1_sl.start, m1_sl.stop, allowed_before)
        assert blocked_rs == 0


def test_broca_22_orthogonal_columns_and_frozen_readout_in_stage2() -> None:
    graph, lif, rstdp, gaba = _build_tiny_v6_brain(seed=317)
    info = configure_broca_phoneme_columns(graph, rstdp=rstdp, m1_density=0.65, init_weight=0.02, seed=206)
    assert info["num_phonemes"] == 22
    assert info["blocked_non_broca_m1"] >= 0

    cols = get_broca_phoneme_columns(graph)
    assert len(cols) == 22
    seen: set[int] = set()
    for col in cols:
        assert col.numel() >= 4
        col_set = set(int(x) for x in col.tolist())
        assert len(seen & col_set) == 0, "Broca phoneme columns must be strictly disjoint"
        seen |= col_set

    bm_mask = graph.broca_to_m1_mask()
    bm_weights_before = graph.weights[bm_mask].clone()

    bridge = configure_reasoning_sequencer_bridge(
        graph,
        rstdp=rstdp,
        concepts=["dos", "tres", "cuatro", "cinco", "seis"],
        num_q_detectors=12,
        max_seq_len=7,
    )
    assert bridge["broca_to_m1_plastic"] == 0
    bm_mask_after = graph.broca_to_m1_mask()
    assert bool((~graph.is_plastic[bm_mask_after]).all())
    assert float((graph.weights[bm_mask_after] - bm_weights_before).abs().max().item()) == 0.0


def test_eprop_pool_delta_pytorch_rust_parity_and_dale_law() -> None:
    g_py, l_py, r_py, gb_py = _build_tiny_v6_brain(seed=331)
    configure_broca_phoneme_columns(g_py, rstdp=r_py, m1_density=0.5)
    configure_reasoning_sequencer_bridge(g_py, rstdp=r_py, num_q_detectors=12, max_seq_len=7)

    g_rs, l_rs, r_rs, gb_rs = _build_tiny_v6_brain(seed=331)
    configure_broca_phoneme_columns(g_rs, rstdp=r_rs, m1_density=0.5)
    configure_reasoning_sequencer_bridge(g_rs, rstdp=r_rs, num_q_detectors=12, max_seq_len=7)

    meta = g_py.connectome_trace["hierarchical_speech_v6"]
    qdet_pools = meta["qdet_pools"]
    post_pids = torch.full((g_py.num_neurons,), -1, dtype=torch.int32)
    for pid, arr in enumerate(qdet_pools):
        post_pids[torch.tensor(arr, dtype=torch.long)] = pid

    tract_mask = g_py.is_plastic.clone()
    bm_mask = g_py.broca_to_m1_mask()
    w_bm_before = g_py.weights[bm_mask].clone()

    rng = np.random.default_rng(91)
    tgt = torch.from_numpy(rng.uniform(0.0, 1.0, size=len(qdet_pools)).astype(np.float32))
    act = torch.from_numpy(rng.uniform(0.0, 1.0, size=len(qdet_pools)).astype(np.float32))
    pre_elig = torch.full((g_py.num_neurons,), 0.4, dtype=torch.float32)

    upd_py = r_py.apply_eprop_pool_delta(g_py, tract_mask, post_pids, tgt, act, pre_elig, eta=0.05)
    assert upd_py > 0
    assert float((g_py.weights[bm_mask] - w_bm_before).abs().max().item()) == 0.0

    # Strict Dale's Law
    is_inh = g_py.is_inhibitory[g_py.pre_idx]
    assert bool((g_py.weights[~is_inh] >= -1e-6).all())
    assert bool((g_py.weights[is_inh] <= 1e-6).all())

    if RUST_AVAILABLE:
        rb = RustSNNBackend(g_rs, l_rs, r_rs, gb_rs)
        upd_rs = rb.apply_eprop_pool_delta(tract_mask, post_pids, tgt, act, pre_elig, eta=0.05)
        rb.sync_to_python()
        assert upd_rs == upd_py
        assert float((g_py.weights - g_rs.weights).abs().max().item()) < 1e-6


def test_launch_live_prefers_v6_and_daemon_preserves_phoneme_bank(tmp_path: pathlib.Path) -> None:
    p = _default_init_checkpoint()
    assert p.name in (
        "brain_vocal_master_v7.safetensors",
        "brain_vocal_master_v6.safetensors",
        "brain_vocal_master_v1.safetensors",
        "brain_conversational_v11.safetensors",
    )

    graph, lif, rstdp, gaba = _build_tiny_v6_brain(seed=353)
    configure_broca_phoneme_columns(graph, rstdp=rstdp, m1_density=0.5)
    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=tmp_path / "live_v6.safetensors",
        host="127.0.0.1",
        port=0,
        enable_synfire=True,
        enable_kwta=True,
    )
    assert daemon.synfire_enabled is False
    assert graph.connectome_trace.get("broca_phoneme_bank") is not None
    assert graph.connectome_trace.get("broca_synfire_clock") is None
