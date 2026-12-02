"""Tests for Broca k-WTA parity, 8-stage Synfire Phase-Clock, brain_daemon lifecycle, and --attach-live."""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pytest
import torch

from brain_daemon import BrainDaemonClient, ContinuousBrainDaemon
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    build_unified_brain,
    configure_broca_synfire_clock,
    get_all_broca_exc_indices,
    get_broca_synfire_forward_mask,
    rescale_broca_synfire_gain,
)
from data.download_connectome import generate_drosophila_connectome
from main import load_encrypted_checkpoint, parse_args as parse_main_args, save_encrypted_checkpoint
from train_qa_vocal import parse_args as parse_train_args, run_attach_live_training
from visualizer_3d.server import _parse_demo_args


def _build_small_brain(noise_std: float = 0.0, seed: int = 41):
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=seed)
    graph = build_unified_brain(
        bundle,
        num_cochlea=32,
        num_a1=64,
        num_wernicke=64,
        num_arcuate=32,
        num_broca=96,
        num_motor=48,
        num_gaba_safety=16,
        device=device,
        seed=seed,
    )
    cfg = LIFConfig(dt_ms=1.0, noise_std=noise_std)
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=cfg)
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))
    return graph, lif, rstdp, gaba


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core not built")
def test_broca_kwta_pytorch_rust_parity() -> None:
    g_py, lif_py, r_py, gb_py = _build_small_brain(noise_std=0.0, seed=55)
    g_rs, lif_rs, r_rs, gb_rs = _build_small_brain(noise_std=0.0, seed=55)

    b_exc = get_all_broca_exc_indices(g_py)
    lif_py.configure_region_kwta(b_exc, k_frac=0.20, window_ms=20.0, inhib_gain=0.34)
    rb = RustSNNBackend(g_rs, lif_rs, r_rs, gb_rs, seed=55)
    rb.configure_region_kwta(b_exc, k_frac=0.20, window_ms=20.0, inhib_gain=0.34)

    gen = torch.Generator().manual_seed(99)
    b_pat = 0.08 + 0.32 * torch.rand(b_exc.numel(), generator=gen)

    py_counts = torch.zeros(g_py.num_neurons, dtype=torch.float32)
    rs_counts = torch.zeros(g_rs.num_neurons, dtype=torch.float32)
    i_ext = torch.zeros(g_py.num_neurons, dtype=torch.float32)

    for step_idx in range(40):
        i_ext.zero_()
        i_ext[b_exc] = b_pat
        i_ext_py = i_ext.clone()

        i_syn = g_py.propagate_spikes(lif_py.spikes)
        sh = gb_py.compute_feedback(lif_py.spikes, lif_py.rate_hz, i_ext_py)
        sp = lif_py.step(i_syn, i_ext=i_ext_py, gaba_shunt=sh, ach_gain=1.0)
        py_counts.add_(sp.to(dtype=torch.float32))

        cnt_rs, _, _, _ = rb.step_substeps(1, i_ext, apply_plasticity=False)
        rs_counts.add_(cnt_rs)

    rb.sync_to_python()
    assert torch.allclose(py_counts, rs_counts, atol=1e-4)
    assert float((lif_py.v - lif_rs.v).abs().max().item()) < 1e-4

    # Winner-take-all concentration check vs baseline without k-WTA
    top_k = max(1, int(round(0.20 * b_exc.numel())))
    top_mask = b_pat >= torch.topk(b_pat, top_k).values[-1]
    kwta_counts_b = py_counts[b_exc]
    top_share_kwta = float(kwta_counts_b[top_mask].sum() / kwta_counts_b.sum().clamp(min=1.0))

    g_no, lif_no, _, gb_no = _build_small_brain(noise_std=0.0, seed=55)
    no_counts = torch.zeros(g_no.num_neurons, dtype=torch.float32)
    for _ in range(40):
        i_ext.zero_()
        i_ext[b_exc] = b_pat
        sh_no = gb_no.compute_feedback(lif_no.spikes, lif_no.rate_hz, i_ext)
        sp_no = lif_no.step(g_no.propagate_spikes(lif_no.spikes), i_ext=i_ext, gaba_shunt=sh_no, ach_gain=1.0)
        no_counts.add_(sp_no.to(dtype=torch.float32))
    no_counts_b = no_counts[b_exc]
    top_share_no = float(no_counts_b[top_mask].sum() / no_counts_b.sum().clamp(min=1.0))

    assert float(kwta_counts_b.sum()) < float(no_counts_b.sum())
    assert top_share_kwta > top_share_no * 1.25


def test_broca_synfire_clock_stages_and_cosine_orthogonalization(tmp_path: pathlib.Path) -> None:
    graph, lif, rstdp, gaba = _build_small_brain(noise_std=0.0, seed=71)
    info = configure_broca_synfire_clock(graph, rstdp=rstdp, num_stages=8)
    assert info["num_stages"] == 8
    assert info["broca_exc"] > 30
    assert "broca_synfire_clock" in graph.connectome_trace

    # Verify Dale's law strictly preserved across entire graph
    exc_pre = ~graph.is_inhibitory[graph.pre_idx]
    inh_pre = graph.is_inhibitory[graph.pre_idx]
    assert bool((graph.weights[exc_pre] >= 0.0).all())
    assert bool((graph.weights[inh_pre] <= 0.0).all())

    # Checkpoint persistence check
    ckpt = tmp_path / "synfire_roundtrip.safetensors"
    save_encrypted_checkpoint(ckpt, graph, lif, rstdp, sim_time_ms=10.0, passphrase="test-pass")
    g2, _, _, _ = load_encrypted_checkpoint(ckpt, torch.device("cpu"), passphrase="test-pass", dt_ms=1.0)
    assert "broca_synfire_clock" in g2.connectome_trace

    # Verify 8-stage sequential propagation and orthogonalized word assemblies via k-WTA
    b_exc = get_all_broca_exc_indices(graph)
    lif.configure_region_kwta(b_exc, k_frac=0.20, window_ms=20.0, inhib_gain=0.45)
    edges = np.linspace(0, len(b_exc), 9, dtype=int)
    stages = [b_exc[edges[k] : edges[k + 1]] for k in range(8)]

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32)
    early_late = []
    # Trigger stage 0 strongly and observe progression toward later stages
    lif.v.zero_(); lif.i_syn.zero_(); lif.refrac_ms.zero_(); lif.spikes.zero_(); lif.reset_kwta_trace()
    for t in range(50):
        i_ext.zero_()
        if t < 8:
            i_ext[stages[0]] += 1.2
        i_syn = graph.propagate_spikes(lif.spikes)
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        sp = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=1.0)
        early_late.append((float(sp[stages[0]].sum()), float(sp[stages[2]].sum() + sp[stages[3]].sum())))
    assert sum(x[0] for x in early_late[:10]) > 0.0
    assert sum(x[1] for x in early_late[5:]) > 0.0

    # Measure pairwise cosine overlap across 4 distinct word assemblies with Synfire + k-WTA
    def _measure_overlap(with_kwta: bool) -> float:
        if with_kwta:
            lif.configure_region_kwta(b_exc, k_frac=0.20, window_ms=20.0, inhib_gain=0.85)
        else:
            lif.configure_region_kwta([], k_frac=0.20, window_ms=20.0, inhib_gain=0.0)
        rng = np.random.default_rng(123)
        pats = []
        n_b = len(b_exc)
        perm_all = rng.permutation(n_b)
        n_per = max(6, n_b // 4)
        for w_idx in range(4):
            base_d = torch.zeros((n_b,), dtype=torch.float32)
            word_sel = perm_all[w_idx * n_per : min(n_b, (w_idx + 1) * n_per)]
            base_d[word_sel] = 0.70
            pats.append(base_d)
        vecs = []
        for w_idx in range(4):
            lif.v.zero_(); lif.i_syn.zero_(); lif.refrac_ms.zero_(); lif.spikes.zero_(); lif.reset_kwta_trace()
            acc = torch.zeros(len(b_exc), dtype=torch.float32)
            for t in range(40):
                i_ext.zero_()
                if t < 15:
                    i_ext[b_exc] = pats[w_idx]
                i_syn = graph.propagate_spikes(lif.spikes)
                sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                sp = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=1.0)
                acc.add_(sp[b_exc].to(dtype=torch.float32))
            vecs.append(acc.numpy())
        mat = np.stack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        cos = (mat / norms) @ (mat / norms).T
        off = cos[~np.eye(4, dtype=bool)]
        return float(off.mean())

    cos_no_kwta = _measure_overlap(False)
    cos_with_kwta = _measure_overlap(True)
    assert cos_with_kwta < 0.30, f"Expected off-diag cosine < 0.30 with k-WTA, got {cos_with_kwta:.4f}"
    assert cos_with_kwta < cos_no_kwta, f"k-WTA should lower overlap: {cos_with_kwta:.4f} vs {cos_no_kwta:.4f}"


def test_brain_daemon_lifecycle_sleep_autosave_and_attach_live(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, lif, rstdp, gaba = _build_small_brain(noise_std=0.02, seed=88)
    live_ckpt = tmp_path / "brain_live.safetensors"
    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=live_ckpt,
        passphrase="daemon-test-key",
        dt_ms=1.0,
        sleep_idle_sec=0.8,
        save_interval=0.5,
        host="127.0.0.1",
        port=0,
        use_rust=RUST_AVAILABLE,
    )
    daemon.start()
    try:
        client = BrainDaemonClient(host="127.0.0.1", port=daemon.port, timeout=5.0)
        st1 = client.status()
        assert st1["state"] == "WAKE"
        assert st1["num_neurons"] == graph.num_neurons
        t1 = float(st1["sim_time_ms"])

        # Wait past sleep_idle_sec (0.8s) and save_interval (0.5s)
        deadline = time.perf_counter() + 4.0
        slept = False
        while time.perf_counter() < deadline:
            st2 = client.status()
            if st2["state"] == "SLEEP" and st2["save_count"] >= 1 and live_ckpt.exists():
                slept = True
                break
            time.sleep(0.15)
        assert slept, f"Daemon did not transition to SLEEP + autosave in time: {client.status()}"
        assert float(client.status()["sim_time_ms"]) > t1

        # Verify async saved checkpoint is valid encrypted safetensors
        g_saved, _, _, _ = load_encrypted_checkpoint(live_ckpt, torch.device("cpu"), "daemon-test-key", dt_ms=1.0)
        assert g_saved.num_neurons == graph.num_neurons

        # Send live step_block & reward -> immediate wake back to WAKE
        n_coch = graph.regions.cochlea_input.stop - graph.regions.cochlea_input.start
        step_res = client.cmd(
            {
                "cmd": "step_block",
                "substeps": 2,
                "cochlea_currents": [0.4] * n_coch,
                "salience": 0.5,
                "apply_plasticity": True,
            }
        )
        assert step_res["ok"] is True
        assert step_res["state"] == "WAKE"
        assert len(step_res["motor_spikes"]) == (
            graph.regions.motor_cortex_m1.stop - graph.regions.motor_cortex_m1.start
        )

        rew_res = client.cmd({"cmd": "inject_reward", "delta": 0.25})
        assert rew_res["ok"] is True
    finally:
        daemon.stop()

    # Verify --attach-live CLI flag support on all 3 tools
    monkeypatch.setattr(sys, "argv", ["main.py", "--attach-live", "--live-port", "8766"])
    m_args = parse_main_args()
    assert m_args.attach_live is True and m_args.live_port == 8766

    monkeypatch.setattr(sys, "argv", ["train_qa_vocal.py", "--attach-live", "--live-port", "8766", "--curriculum", "repeat"])
    t_args = parse_train_args()
    assert t_args.attach_live is True and t_args.live_port == 8766

    monkeypatch.setattr(sys, "argv", ["server.py", "--attach-live", "--live-port", "8766"])
    v_args = _parse_demo_args()
    assert v_args.attach_live is True and v_args.live_port == 8766


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core not built")
def test_grouped_stage_kwta_rust_parity() -> None:
    g_py, lif_py, r_py, gb_py = _build_small_brain(noise_std=0.0, seed=105)
    g_rs, lif_rs, r_rs, gb_rs = _build_small_brain(noise_std=0.0, seed=105)

    configure_broca_synfire_clock(g_py, rstdp=r_py, num_stages=8, synfire_gain_scale=1.45)
    configure_broca_synfire_clock(g_rs, rstdp=r_rs, num_stages=8, synfire_gain_scale=1.45)

    b_exc = get_all_broca_exc_indices(g_py)
    lif_py.configure_region_kwta(b_exc, k_frac=0.20, window_ms=20.0, inhib_gain=0.14, num_groups=8)
    rb = RustSNNBackend(g_rs, lif_rs, r_rs, gb_rs, seed=105)
    rb.configure_region_kwta(b_exc, k_frac=0.20, window_ms=20.0, inhib_gain=0.14, num_groups=8)

    gen = torch.Generator().manual_seed(202)
    b_pat = 0.08 + 0.36 * torch.rand(b_exc.numel(), generator=gen)
    py_counts = torch.zeros(g_py.num_neurons, dtype=torch.float32)
    rs_counts = torch.zeros(g_rs.num_neurons, dtype=torch.float32)
    i_ext = torch.zeros(g_py.num_neurons, dtype=torch.float32)

    for _ in range(40):
        i_ext.zero_()
        i_ext[b_exc] = b_pat
        i_ext_py = i_ext.clone()

        i_syn = g_py.propagate_spikes(lif_py.spikes)
        sh = gb_py.compute_feedback(lif_py.spikes, lif_py.rate_hz, i_ext_py)
        sp = lif_py.step(i_syn, i_ext=i_ext_py, gaba_shunt=sh, ach_gain=1.0)
        py_counts.add_(sp.to(dtype=torch.float32))

        cnt_rs, _, _, _ = rb.step_substeps(1, i_ext, apply_plasticity=False)
        rs_counts.add_(cnt_rs)

    rb.sync_to_python()
    assert torch.allclose(py_counts, rs_counts, atol=1e-4)
    assert float((lif_py.v - lif_rs.v).abs().max().item()) < 2e-3

    # Idempotence check on rescale_broca_synfire_gain
    w_before = g_py.weights.clone()
    rescale_broca_synfire_gain(g_py, rstdp=r_py, gain_scale=1.45, num_stages=8)
    assert torch.allclose(w_before, g_py.weights, atol=1e-6)


def test_daemon_set_broca_calibration_and_attach_live_repeat_training(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, lif, rstdp, gaba = _build_small_brain(noise_std=0.01, seed=111)
    live_ckpt = tmp_path / "live_cal.safetensors"
    best_ckpt = tmp_path / "best_cal.safetensors"
    last_ckpt = tmp_path / "last_cal.safetensors"

    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=live_ckpt,
        passphrase="cal-test-key",
        dt_ms=2.0,
        sleep_idle_sec=5.0,
        save_interval=5.0,
        host="127.0.0.1",
        port=0,
        use_rust=RUST_AVAILABLE,
    )
    daemon.start()
    try:
        client = BrainDaemonClient(host="127.0.0.1", port=daemon.port, timeout=10.0)
        st = client.status()
        assert st["kwta_gain"] == pytest.approx(0.14)
        assert st["kwta_groups"] == 8
        assert st["synfire_gain_scale"] == pytest.approx(1.45)

        cal_res = client.cmd(
            {
                "cmd": "set_broca_calibration",
                "enable_kwta": True,
                "k_frac": 0.20,
                "window_ms": 20.0,
                "inhib_gain": 0.14,
                "num_groups": 8,
                "enable_synfire": True,
                "synfire_gain_scale": 1.45,
            }
        )
        assert cal_res["ok"] is True
        assert cal_res["num_groups"] == 8
        assert cal_res["synfire_gain_scale"] == pytest.approx(1.45)

        monkeypatch.setattr("train_qa_vocal.REPEAT_QA_CURRICULUM", [("uno más uno", "dos")])
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_qa_vocal.py",
                "--attach-live",
                "--live-host",
                "127.0.0.1",
                "--live-port",
                str(daemon.port),
                "--curriculum",
                "repeat",
                "--epochs",
                "1",
                "--autonomous-tail-epochs",
                "1",
                "--dt",
                "2.0",
                "--speed-steps",
                "2",
                "--checkpoint",
                str(last_ckpt),
                "--best-checkpoint",
                str(best_ckpt),
            ],
        )
        t_args = parse_train_args()
        run_attach_live_training(t_args)

        assert best_ckpt.exists()
        assert last_ckpt.exists()
        g_best, _, _, _ = load_encrypted_checkpoint(best_ckpt, torch.device("cpu"), "cal-test-key", dt_ms=2.0)
        assert g_best.num_neurons == graph.num_neurons
    finally:
        daemon.stop()


@pytest.mark.skipif(not RUST_AVAILABLE, reason="neuro_rust_core not built")
def test_region_noise_std_and_clean_transient_reset_determinism() -> None:
    g_py, lif_py, r_py, gb_py = _build_small_brain(noise_std=0.05, seed=131)
    g_rs, lif_rs, r_rs, gb_rs = _build_small_brain(noise_std=0.05, seed=131)
    configure_broca_synfire_clock(
        g_py, rstdp=r_py, num_stages=8, synfire_gain_scale=1.45, motor_fan_out=0, wire_topographic_arcuate=True
    )
    configure_broca_synfire_clock(
        g_rs, rstdp=r_rs, num_stages=8, synfire_gain_scale=1.45, motor_fan_out=0, wire_topographic_arcuate=True
    )
    assert int(get_broca_synfire_forward_mask(g_py, num_stages=8).sum().item()) > 0

    b_exc = get_all_broca_exc_indices(g_py)
    lif_py.set_region_noise_std(b_exc, 0.0)
    lif_py.configure_region_kwta(b_exc, k_frac=0.15, window_ms=20.0, inhib_gain=0.18, num_groups=8)
    rb = RustSNNBackend(g_rs, lif_rs, r_rs, gb_rs, seed=131)
    rb.set_region_noise_std(b_exc, 0.0)
    rb.configure_region_kwta(b_exc, k_frac=0.15, window_ms=20.0, inhib_gain=0.18, num_groups=8)

    # Zero ALL noise via set_region_noise_std across all neurons -> clean reset must give exact bit-identical replay
    all_idx = torch.arange(g_rs.num_neurons, dtype=torch.long)
    rb.set_region_noise_std(all_idx, 0.0)
    lif_py.set_region_noise_std(all_idx, 0.0)

    i_ext = torch.zeros(g_rs.num_neurons, dtype=torch.float32)
    i_ext[g_rs.regions.cochlea_input] = 0.65
    runs = []
    for _ in range(2):
        lif_rs.v.zero_()
        lif_rs.i_syn.zero_()
        lif_rs.refrac_ms.zero_()
        lif_rs.spikes.zero_()
        lif_rs.reset_kwta_trace()
        lif_rs.rate_hz.fill_(lif_rs.cfg.target_rate_hz)
        lif_rs.theta_adapt.zero_()
        gb_rs.gaba_shunt = 0.0
        gb_rs.seizure_risk = 0.0
        rb.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)
        acc = torch.zeros(b_exc.numel(), dtype=torch.float32)
        for _st in range(15):
            sp, _, _, _ = rb.step_substeps(2, i_ext, apply_plasticity=False)
            acc += sp[b_exc]
        runs.append(acc)
    assert torch.allclose(runs[0], runs[1], atol=1e-6)

    # Verify PyTorch/Rust parity for k_frac=0.15, inhib_gain=0.18, num_groups=8
    lif_py.v.zero_()
    lif_py.i_syn.zero_()
    lif_py.refrac_ms.zero_()
    lif_py.spikes.zero_()
    lif_py.reset_kwta_trace()
    lif_py.rate_hz.fill_(lif_py.cfg.target_rate_hz)
    lif_py.theta_adapt.zero_()
    gb_py.gaba_shunt = 0.0
    gb_py.seizure_risk = 0.0
    py_acc = torch.zeros(b_exc.numel(), dtype=torch.float32)
    for _st in range(15):
        for _ in range(2):
            i_syn = g_py.propagate_spikes(lif_py.spikes)
            sh = gb_py.compute_feedback(lif_py.spikes, lif_py.rate_hz, i_ext)
            sp_py = lif_py.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=1.0)
            py_acc += sp_py[b_exc].float()
    assert torch.allclose(py_acc, runs[0], atol=1e-4)


def test_checkpoint_roundtrip_preserves_high_incoming_exc_weights(tmp_path: pathlib.Path) -> None:
    from main import load_encrypted_checkpoint, save_encrypted_checkpoint

    graph, lif, rstdp, _ = _build_small_brain(noise_std=0.0, seed=139)
    rstdp.cfg.max_incoming_exc = 18.0
    configure_broca_synfire_clock(
        graph,
        rstdp=rstdp,
        num_stages=8,
        motor_fan_out=0,
        max_incoming_exc=18.0,
        synfire_gain_scale=1.45,
        wire_topographic_arcuate=True,
        arcuate_topo_fan=6,
        arcuate_topo_weight=1.65,
    )
    graph.connectome_trace["qa_vocal_training"] = {"max_incoming_exc": 18.0}
    ckpt = tmp_path / "roundtrip_high_exc.safetensors"
    save_encrypted_checkpoint(ckpt, graph, lif, rstdp, 12.0, "test-roundtrip-key")
    g_re, _, r_re, _ = load_encrypted_checkpoint(
        ckpt, torch.device("cpu"), "test-roundtrip-key", dt_ms=2.0
    )
    assert float((graph.weights - g_re.weights).abs().max().item()) == 0.0
    assert float(r_re.cfg.max_incoming_exc) == pytest.approx(18.0, rel=1e-4)


def test_eprop_motor_delta_pytorch_rust_parity_and_dale_law() -> None:
    from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
    from core.topology import ensure_dense_broca_to_m1_readout

    g_py, l_py, r_py, gb_py = _build_small_brain(noise_std=0.0, seed=173)
    w_before = g_py.weights.clone()
    pre_before = g_py.pre_idx.clone()
    post_before = g_py.post_idx.clone()

    dense_info = ensure_dense_broca_to_m1_readout(g_py, rstdp=r_py, init_weight=0.015)
    assert dense_info["added_synapses"] > 0

    # Verify all original edges kept their exact weights
    n_neurons = int(g_py.num_neurons)
    old_keys = post_before * n_neurons + pre_before
    new_keys = g_py.post_idx * n_neurons + g_py.pre_idx
    pos_in_new = torch.searchsorted(new_keys, old_keys)
    assert torch.equal(new_keys[pos_in_new], old_keys)
    assert float((g_py.weights[pos_in_new] - w_before).abs().max().item()) == 0.0

    # Freeze everything except broca_to_m1
    bm_mask = g_py.broca_to_m1_mask()
    g_py.is_plastic.zero_()
    g_py.is_plastic[bm_mask] = True
    r_py.cfg.w_max = 1.4
    r_py.set_motor_weight_floor(g_py, 0.0)
    r_py.rebuild_edge_masks(g_py)

    g_rs, l_rs, r_rs, gb_rs = _build_small_brain(noise_std=0.0, seed=173)
    ensure_dense_broca_to_m1_readout(g_rs, rstdp=r_rs, init_weight=0.015)
    g_rs.is_plastic.zero_()
    g_rs.is_plastic[g_rs.broca_to_m1_mask()] = True
    r_rs.cfg.w_max = 1.4
    r_rs.set_motor_weight_floor(g_rs, 0.0)
    r_rs.rebuild_edge_masks(g_rs)

    rng = np.random.default_rng(17)
    tgt_12 = torch.from_numpy(rng.uniform(0.1, 1.3, size=12).astype(np.float32))
    act_12 = torch.from_numpy(rng.uniform(0.0, 1.1, size=12).astype(np.float32))
    pre_elig = torch.zeros(g_py.num_neurons, dtype=torch.float32)
    b_ids = torch.nonzero(torch.arange(g_py.num_neurons) >= g_py.regions.broca_area.start, as_tuple=False).squeeze(1)
    pre_elig[g_py.regions.broca_area] = 0.45

    m1_slice = g_py.regions.motor_cortex_m1
    w_non_bm_before = g_py.weights[~bm_mask].clone()
    upd_py = r_py.apply_eprop_motor_delta(
        g_py,
        bm_mask,
        tgt_12,
        act_12,
        pre_elig,
        m1_slice.start,
        m1_slice.stop,
        eta=0.05,
    )
    assert upd_py > 0
    # Zero off-tract mutation + strict Dale's Law
    assert float((g_py.weights[~bm_mask] - w_non_bm_before).abs().max().item()) == 0.0
    is_inh_bm = g_py.is_inhibitory[g_py.pre_idx[bm_mask]]
    assert bool((g_py.weights[bm_mask][~is_inh_bm] >= 0.0).all())
    assert bool((g_py.weights[bm_mask][~is_inh_bm] <= 1.4 + 1e-6).all())
    assert bool((g_py.weights[bm_mask][is_inh_bm] <= 0.0).all())
    assert bool((g_py.weights[bm_mask][is_inh_bm] >= -1.4 - 1e-6).all())

    if RUST_AVAILABLE:
        backend = RustSNNBackend(g_rs, l_rs, r_rs, gb_rs)
        upd_rs = backend.apply_eprop_motor_delta(
            bm_mask,
            tgt_12,
            act_12,
            pre_elig,
            m1_slice.start,
            m1_slice.stop,
            eta=0.05,
        )
        backend.sync_to_python()
        assert upd_rs == upd_py
        assert float((g_py.weights - g_rs.weights).abs().max().item()) < 1e-6
