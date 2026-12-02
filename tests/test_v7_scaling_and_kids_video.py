"""Tests for v7 capacity scaling (~22.5k neurons), live Q&A bias fix, and kids video blackboard."""

from __future__ import annotations

import base64
import json
import pathlib
import socket
import urllib.request

import numpy as np
import pytest
import torch

from brain_daemon import BrainDaemonClient, ContinuousBrainDaemon
from core.neurogenesis import (
    MAX_DYNAMIC_NEUROGENESIS_NEURONS,
    expand_brain_capacity_v7,
    get_dynamic_neurogenesis_count,
    trigger_dynamic_neurogenesis,
)
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import _get_all_broca_mask, build_unified_brain, isolate_motor_cortex_m1
from data.download_connectome import generate_drosophila_connectome
from main import load_encrypted_checkpoint
from sensory_motor.retina import decode_retina_frame_b64, render_flashcard
from visualizer_3d.server import BrainVisualizerServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_v7_brain_capacity_scaling_m1_isolation_and_2048_neurogenesis_cap() -> None:
    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=10, seed=71)
    g0 = build_unified_brain(bundle, num_optic=512, device=torch.device("cpu"), seed=71)
    l0 = UnifiedLIFPopulation(g0.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=2.0))
    r0 = ThreeFactorRSTDP(g0, config=RSTDPConfig(dt_ms=2.0))
    isolate_motor_cortex_m1(g0, rstdp=r0, keep_gaba_safety=True)

    g7, l7, r7, summary = expand_brain_capacity_v7(g0, l0, r0, seed=707)
    assert 22_000 <= g7.num_neurons <= 25_000
    assert summary["non_broca_m1_inputs"] == 0
    assert summary["max_dynamic_neurogenesis"] == 2048
    assert MAX_DYNAMIC_NEUROGENESIS_NEURONS == 2048
    assert int(g7.connectome_trace["brain_capacity_v7"]["total_neurons"]) == g7.num_neurons

    # Verify M1 has zero non-Broca inputs & Dale's Law holds across all synapses
    m1_sl = g7.regions.motor_cortex_m1
    in_m1 = (g7.post_idx >= m1_sl.start) & (g7.post_idx < m1_sl.stop)
    allowed = _get_all_broca_mask(g7)
    allowed[g7.regions.gaba_safety] = True
    assert int((in_m1 & (~allowed[g7.pre_idx])).sum().item()) == 0

    is_inh = g7.is_inhibitory[g7.pre_idx]
    assert bool((g7.weights[~is_inh] >= -1e-6).all())
    assert bool((g7.weights[is_inh] <= 1e-6).all())

    # Verify Rust / PyTorch parity on apply_audiovisual_hebbian
    if RUST_AVAILABLE:
        gaba = GABASafetyCircuit(g7.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
        rb = RustSNNBackend(graph=g7, lif=l7, rstdp=r7, gaba=gaba, seed=77)
        cap_n, cap_e = rb.get_capacity_info()
        assert cap_n == g7.num_neurons and cap_e == g7.num_synapses

        av_mask = g7.tract_edge_mask("optic_lobe", "multimodal_association") & g7.is_plastic
        rng = np.random.default_rng(19)
        act = torch.from_numpy(rng.uniform(0.1, 1.0, size=g7.num_neurons).astype(np.float32))
        w_before = g7.weights.clone()
        cnt_py, dw_py = r7.apply_audiovisual_hebbian(g7, av_mask, act, act, da_mod=0.8, eta=0.02)
        w_py = g7.weights.clone()
        g7.weights.copy_(w_before)
        g7.sync_csr()
        cnt_rs, dw_rs = rb.apply_audiovisual_hebbian(av_mask, act, act, da_mod=0.8, eta=0.02)
        rb.sync_to_python()
        assert cnt_rs == cnt_py and cnt_py > 0
        assert abs(dw_rs - dw_py) < 1e-5
        assert float((g7.weights - w_py).abs().max().item()) < 1e-5

    # Verify dynamic neurogenesis +2048 ceiling enforcement
    ev1 = trigger_dynamic_neurogenesis(
        g7, l7, r7, new_wernicke=1024, new_arcuate=256, new_broca=768, density=0.01
    )
    assert ev1["neurons_added"] == 2048
    assert get_dynamic_neurogenesis_count(g7) == 2048
    assert ev1["budget_exhausted"] is True

    ev2 = trigger_dynamic_neurogenesis(g7, l7, r7, new_wernicke=64, new_arcuate=16, new_broca=32)
    assert ev2["neurons_added"] == 0
    assert ev2["budget_exhausted"] is True


def test_live_classroom_no_dos_bias_on_v7_checkpoint(tmp_path: pathlib.Path) -> None:
    v7_ckpt = pathlib.Path(__file__).resolve().parent.parent / "checkpoints" / "brain_vocal_master_v7.safetensors"
    if not v7_ckpt.exists():
        pytest.skip("brain_vocal_master_v7.safetensors not built yet")

    g, lif, rstdp, sim_t = load_encrypted_checkpoint(
        v7_ckpt, device=torch.device("cpu"), passphrase="neuro-vocal-core-key", dt_ms=1.0
    )
    assert 22_000 <= g.num_neurons <= 25_000
    gaba = GABASafetyCircuit(g.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))

    daemon = ContinuousBrainDaemon(
        graph=g,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=tmp_path / "live_v7_cls.safetensors",
        sim_time_ms=sim_t,
        sleep_idle_sec=60.0,
        save_interval=60.0,
        port=0,
        use_rust=True,
    )
    daemon.start()
    try:
        client = BrainDaemonClient("127.0.0.1", daemon.port, timeout=20.0)
        for q_txt, expected in (
            ("uno más uno", "dos"),
            ("dos más dos", "cuatro"),
            ("cinco menos dos", "tres"),
            ("tres más dos", "cinco"),
        ):
            res = client.cmd({"cmd": "classroom_lesson", "text": q_txt, "mode": "qa"})
            assert res["ok"] is True
            assert res["answer"] == expected, f"{q_txt} -> got {res['answer']}, expected {expected}"
            assert float(res["resting_peak"]) == 0.0
    finally:
        daemon.stop()


def test_audiovisual_kids_video_learning_repetition_and_endpoints(tmp_path: pathlib.Path) -> None:
    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=10, seed=99)
    g0 = build_unified_brain(bundle, num_optic=256, num_multimodal=256, device=torch.device("cpu"), seed=99)
    l0 = UnifiedLIFPopulation(g0.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=1.0))
    r0 = ThreeFactorRSTDP(g0, config=RSTDPConfig(dt_ms=1.0))
    gb0 = GABASafetyCircuit(g0.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))

    daemon = ContinuousBrainDaemon(
        graph=g0,
        lif=l0,
        rstdp=r0,
        gaba=gb0,
        live_checkpoint=tmp_path / "live_av.safetensors",
        sleep_idle_sec=60.0,
        save_interval=60.0,
        port=0,
        use_rust=RUST_AVAILABLE,
    )
    daemon.start()
    try:
        client = BrainDaemonClient("127.0.0.1", daemon.port, timeout=20.0)
        card = (render_flashcard("CUATRO", size=64, augment=False) * 255.0).clip(0, 255).astype(np.uint8)
        frame_b64 = base64.b64encode(card.tobytes()).decode("ascii")
        decoded = decode_retina_frame_b64(frame_b64, size=64)
        assert decoded.shape == (64, 64) and float(decoded.max()) > 0.5

        res = client.cmd(
            {
                "cmd": "audiovisual_step",
                "frame_64_b64": frame_b64,
                "label": "cuatro",
                "category": "numeros",
                "repeat_aloud": True,
                "speak_teacher": True,
            }
        )
        assert res["ok"] is True
        assert res["answer"] == "cuatro"
        assert float(res["optic_hz"]) > 0.0
        assert float(res["wernicke_hz"]) >= 0.0
        assert float(res["audiovisual_dw"]) >= 0.0
        assert float(res["student_rms"]) > 0.01
        assert float(res["resting_peak"]) == 0.0

        # Verify kids video listing & Range byte streaming endpoints + THREE.VideoTexture assets
        root = pathlib.Path(__file__).resolve().parent.parent
        kv_dir = root / "media" / "kids_videos"
        kv_dir.mkdir(parents=True, exist_ok=True)
        dummy_mp4 = kv_dir / "_test_range_probe.mp4"
        dummy_mp4.write_bytes(b"0123456789ABCDEF")
        try:
            viz = BrainVisualizerServer(graph=g0, lif=l0, port=_free_port())
            viz.start(open_browser=False)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/api/kids_videos", timeout=5.0) as r1:
                    data = json.loads(r1.read().decode("utf-8"))
                assert any(v["name"] == "_test_range_probe.mp4" for v in data["videos"])
                assert len(data["builtin_lessons"]) >= 4

                req = urllib.request.Request(
                    f"http://127.0.0.1:{viz.port}/media/kids_videos/_test_range_probe.mp4",
                    headers={"Range": "bytes=0-7"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r2:
                    assert r2.status == 206
                    assert r2.read() == b"01234567"

                with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/app.js", timeout=5.0) as r3:
                    js = r3.read().decode("utf-8")
                with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/index.html", timeout=5.0) as r4:
                    html = r4.read().decode("utf-8")
                assert "THREE.VideoTexture" in js
                assert "audiovisual_step" in js
                assert "video-lesson-select" in html
                assert "blackboard-video" in html
            finally:
                viz.stop()
        finally:
            dummy_mp4.unlink(missing_ok=True)
    finally:
        daemon.stop()
