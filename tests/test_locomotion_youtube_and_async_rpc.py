"""Tests for autonomous spatial locomotion + spatial DA, YouTube 3D blackboard, and async non-blocking RPC."""

from __future__ import annotations

import concurrent.futures
import json
import math
import pathlib
import socket
import time
import urllib.error
import urllib.request

import numpy as np
import torch

from brain_daemon import BrainDaemonClient, ClassroomLocomotionController, ContinuousBrainDaemon
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    _get_all_broca_mask,
    build_unified_brain,
    configure_spatial_locomotion_circuit,
    get_locomotion_motor_pools,
)
from data.download_connectome import generate_drosophila_connectome
from visualizer_3d.server import (
    BrainVisualizerServer,
    extract_youtube_id,
    resolve_or_download_youtube_video,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_autonomous_locomotion_collisions_and_spatial_dopamine_gradient() -> None:
    bundle = generate_drosophila_connectome(num_neurons=512, avg_degree=10, seed=41)
    graph = build_unified_brain(bundle, device=torch.device("cpu"), seed=41)
    cfg = configure_spatial_locomotion_circuit(graph)
    pools = get_locomotion_motor_pools(graph)
    assert set(pools.keys()) == {"move_forward", "move_backward", "turn_left", "turn_right"}
    seen = set()
    for t in pools.values():
        assert int(t.numel()) > 0
        ids = set(int(i) for i in t.detach().cpu().tolist())
        assert len(seen & ids) == 0
        seen.update(ids)

    # Strict M1 isolation remains intact
    m1_sl = graph.regions.motor_cortex_m1
    m1_post = (graph.post_idx >= m1_sl.start) & (graph.post_idx < m1_sl.stop)
    allowed_pre = _get_all_broca_mask(graph)
    if graph.regions.gaba_safety.stop > graph.regions.gaba_safety.start:
        allowed_pre[graph.regions.gaba_safety] = True
    assert int((m1_post & (~allowed_pre[graph.pre_idx])).sum().item()) == 0

    loco = ClassroomLocomotionController(w_loco=cfg["w_loco"])
    # 1. Spatial Dopamine Gradient: seated > near facing board > far facing away
    _, _, s_seat, _, da_seat = loco.compute_spatial_metrics(loco.SEAT_X, loco.SEAT_Z, loco.SEAT_YAW)
    _, _, s_near, _, da_near = loco.compute_spatial_metrics(-1.0, 2.0, loco.SEAT_YAW)
    _, _, s_far, _, da_far = loco.compute_spatial_metrics(3.8, 3.8, 0.0)  # +Z faces away from board (-4.14)
    assert s_seat is True and s_near is False and s_far is False
    assert da_seat > da_near > da_far
    assert da_far < 0.0 < da_seat

    # 2. Physical collisions against walls, desk, and teacher
    wx, wz, whit = loco.resolve_collisions(99.0, -99.0)
    assert whit is True and loco.X_MIN <= wx <= loco.X_MAX and loco.Z_MIN <= wz <= loco.Z_MAX
    dx, dz, dhit = loco.resolve_collisions(-1.3, 0.35)
    assert dhit is True and not (loco.DESK_X_MIN < dx < loco.DESK_X_MAX and loco.DESK_Z_MIN < dz < loco.DESK_Z_MAX)
    tx, tz, thit = loco.resolve_collisions(loco.TEACHER_X, loco.TEACHER_Z)
    assert thit is True and math.hypot(tx - loco.TEACHER_X, tz - loco.TEACHER_Z) >= loco.TEACHER_RADIUS - 1e-4

    # 3. Manual actions & sit trigger positive DA when approaching/sitting
    loco.apply_manual_action("turn_left")
    loco.apply_manual_action("turn_right")
    loco.apply_manual_action("move_backward")
    loco.apply_manual_action("move_forward")
    da_sit, upd_sit = loco.apply_manual_action("sit")
    assert upd_sit is True and loco.is_seated is True and da_sit >= 0.50

    # 4. Reset away from desk & verify autonomous approach + spatial DA policy update
    loco.apply_manual_action("reset", req={"x": -0.35, "z": 2.45, "yaw": 2.85})
    start_dist = loco.dist_seat
    rng = np.random.default_rng(77)
    for _ in range(100):
        drives = loco.compute_pool_drives(rng=rng, jitter=0.015)
        loco.step_from_neural_rates(np.clip(drives * 140.0, 0.0, 50.0), dt_s=0.06)
    assert loco.dist_seat < start_dist


def test_youtube_endpoint_cors_range_streaming_and_ui_assets(tmp_path: pathlib.Path, monkeypatch) -> None:
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/abc123XYZ00") == "abc123XYZ00"
    assert extract_youtube_id("https://evil.example.com/watch?v=123") is None

    cache_dir = pathlib.Path(__file__).resolve().parent.parent / "media" / "youtube_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    probe_vid = "ytProbe7788"
    probe_mp4 = cache_dir / f"{probe_vid}.mp4"
    probe_meta = cache_dir / f"{probe_vid}.json"
    probe_mp4.write_bytes(b"0123456789ABCDEF")
    probe_meta.write_text(
        json.dumps(
            {
                "video_id": probe_vid,
                "title": "Colores y Numeros para Ninos",
                "duration": 12.0,
                "keywords": ["colores", "numeros", "rojo"],
            }
        ),
        encoding="utf-8",
    )

    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=10, seed=19)
    graph = build_unified_brain(bundle, device=torch.device("cpu"), seed=19)
    lif = UnifiedLIFPopulation(graph.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=1.0))

    try:
        cached_res = resolve_or_download_youtube_video(f"https://youtu.be/{probe_vid}", cache_dir=cache_dir)
        assert cached_res["ok"] is True and cached_res["cached"] is True
        assert cached_res["url"] == f"/media/youtube_cache/{probe_vid}.mp4"

        viz = BrainVisualizerServer(graph=graph, lif=lif, port=_free_port())
        viz.start(open_browser=False)
        try:
            # 1. Range 206 streaming + CORS headers for THREE.VideoTexture
            req = urllib.request.Request(
                f"http://127.0.0.1:{viz.port}/media/youtube_cache/{probe_vid}.mp4",
                headers={"Range": "bytes=0-7"},
            )
            with urllib.request.urlopen(req, timeout=5.0) as r:
                assert r.status == 206
                assert r.read() == b"01234567"
                assert r.headers.get("Access-Control-Allow-Origin") == "*"
                assert r.headers.get("Cross-Origin-Resource-Policy") == "cross-origin"

            # 2. POST /api/youtube_load valid cached URL & invalid URL 400
            post_req = urllib.request.Request(
                f"http://127.0.0.1:{viz.port}/api/youtube_load",
                data=json.dumps({"url": f"https://www.youtube.com/watch?v={probe_vid}"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(post_req, timeout=5.0) as r_ok:
                data_ok = json.loads(r_ok.read().decode("utf-8"))
                assert data_ok["ok"] is True and data_ok["url"].endswith(f"{probe_vid}.mp4")
                assert "colores" in data_ok["keywords"]

            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{viz.port}/api/youtube_load",
                data=json.dumps({"url": "https://not-youtube.invalid/video"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(bad_req, timeout=5.0)
                raise AssertionError("Expected HTTP 400 for non-YouTube URL")
            except urllib.error.HTTPError as exc:
                assert exc.code == 400

            # 3. Verify /api/kids_videos lists cached YouTube & HTML/JS contain UI controls + CORS videoEl
            with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/api/kids_videos", timeout=5.0) as r_list:
                vlist = json.loads(r_list.read().decode("utf-8"))
                assert any(v["name"] == f"{probe_vid}.mp4" for v in vlist["youtube_videos"])
            with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/", timeout=5.0) as rh:
                html = rh.read().decode("utf-8")
            with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/app.js", timeout=5.0) as rj:
                js = rj.read().decode("utf-8")
            assert "youtube-url-input" in html and "btn-youtube-load" in html
            assert "btn-loco-auto" in html and "data-loco=\"sit\"" in html
            assert "crossOrigin = 'anonymous'" in js and "/api/youtube_load" in js
        finally:
            viz.stop()
    finally:
        probe_mp4.unlink(missing_ok=True)
        probe_meta.unlink(missing_ok=True)


def test_async_lesson_queue_prevents_http_blocking_and_failed_to_fetch(tmp_path: pathlib.Path) -> None:
    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=10, seed=53)
    graph = build_unified_brain(bundle, num_optic=128, num_multimodal=128, device=torch.device("cpu"), seed=53)
    lif = UnifiedLIFPopulation(graph.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))

    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=tmp_path / "live_async.safetensors",
        sleep_idle_sec=60.0,
        save_interval=60.0,
        port=0,
        use_rust=RUST_AVAILABLE,
    )
    daemon.start()
    try:
        client = BrainDaemonClient("127.0.0.1", daemon.port, timeout=20.0)

        # Dispatch 3 rapid nonblocking classroom lessons + concurrent GET /status + locomotion_cmd
        q1 = client.cmd({"cmd": "classroom_lesson", "text": "dos más dos", "mode": "qa", "nonblocking": True})
        q2 = client.cmd({"cmd": "classroom_lesson", "text": "tres más dos", "mode": "qa", "nonblocking": True})
        q3 = client.cmd({"cmd": "audiovisual_step", "label": "cuatro", "nonblocking": True})
        assert q1["ok"] is True and q1["queued"] is True
        assert q2["ok"] is True and q2["queued"] is True
        assert q3["ok"] is True and q3["queued"] is True

        # Non-blocking GET /status must respond quickly even while lesson worker drains the queue
        t0 = time.perf_counter()
        st = client.status()
        dt_status = time.perf_counter() - t0
        assert dt_status < 0.50, f"GET /status blocked too long: {dt_status:.3f}s"
        assert "locomotion" in st

        # Concurrent HTTP requests from multiple threads must all succeed without Failed to fetch / drop
        def _run_call(idx: int):
            c = BrainDaemonClient("127.0.0.1", daemon.port, timeout=25.0)
            if idx % 2 == 0:
                return c.cmd({"cmd": "locomotion_cmd", "action": "move_forward"})
            return c.cmd({"cmd": "classroom_lesson", "text": "uno más uno", "mode": "qa"})

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run_call, range(4)))
        assert all(r.get("ok") is True for r in results)

        daemon._lesson_queue.join()
    finally:
        daemon.stop()
