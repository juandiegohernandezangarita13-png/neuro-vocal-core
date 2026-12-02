"""Integration tests for the unified 3D telemetry HUD, browser RPCs, and launch_live.py."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import socket
import struct
import subprocess
import sys
import time
import urllib.request

import torch

from brain_daemon import BrainDaemonClient, ContinuousBrainDaemon
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain
from data.download_connectome import generate_drosophila_connectome
from main import load_encrypted_checkpoint, parse_args as parse_main_args, save_encrypted_checkpoint
from visualizer_3d.server import BrainVisualizerServer, _encode_ws_frame


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ws_connect(host: str, port: int) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=5.0)
    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET /ws HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode("ascii")
    sock.sendall(req)
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(1)
        if not chunk:
            break
        buf += chunk
    hdr = buf.split(b"\r\n\r\n", 1)[0].decode("latin-1")
    expected_accept = base64.b64encode(
        hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
    ).decode("ascii")
    assert "101 Switching Protocols" in hdr
    assert expected_accept in hdr
    return sock


def _ws_read_frame(sock: socket.socket) -> tuple[int, bytes]:
    def _recv_exact(n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            part = sock.recv(rem)
            if not part:
                raise EOFError("WebSocket closed")
            chunks.append(part)
            rem -= len(part)
        return b"".join(chunks)

    b1, b2 = _recv_exact(2)
    opcode = b1 & 0x0F
    plen = b2 & 0x7F
    if plen == 126:
        plen = struct.unpack("!H", _recv_exact(2))[0]
    elif plen == 127:
        plen = struct.unpack("!Q", _recv_exact(8))[0]
    payload = _recv_exact(plen) if plen > 0 else b""
    return opcode, payload


def _ws_send_masked_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    mask = os.urandom(4)
    length = len(payload)
    header = bytearray([0x81])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + mask + masked)


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _build_small_brain(seed: int = 123):
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=seed)
    graph = build_unified_brain(
        bundle,
        num_cochlea=32,
        num_a1=64,
        num_wernicke=64,
        num_arcuate=32,
        num_broca=64,
        num_motor=48,
        num_gaba_safety=16,
        device=device,
        seed=seed,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))
    return graph, lif, rstdp, gaba


def test_unified_hud_telemetry_and_browser_commands_reach_daemon(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    graph, lif, rstdp, gaba = _build_small_brain()
    live_ckpt = tmp_path / "brain_live.safetensors"
    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=live_ckpt,
        passphrase="unified-test-key",
        dt_ms=1.0,
        sleep_idle_sec=30.0,
        save_interval=30.0,
        host="127.0.0.1",
        port=0,
        ws_fps=40.0,
        use_rust=RUST_AVAILABLE,
    )
    daemon.start()
    client = BrainDaemonClient(host="127.0.0.1", port=daemon.port, timeout=5.0)

    viz = BrainVisualizerServer(
        graph=graph,
        lif=lif,
        host="127.0.0.1",
        port=0,
        command_handler=client.cmd,
    )
    viz.start(open_browser=False)

    try:
        # 1. Verify unified HTML serves all 8 regions, acoustic monitor, and interactive control buttons
        with urllib.request.urlopen(f"{viz.url}", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
        for label in (
            "NEURO-VOCAL CORE 3D",
            "Drosophila",
            "Cochlea",
            "Wernicke",
            "Arcuate",
            "Broca",
            "GABA",
            "Mic RMS",
            "Cochlea (80Hz..8kHz)",
            "Voicing",
            "btn-da-pos",
            "btn-da-neg",
            "btn-motor-probe",
            "btn-prune",
            "btn-save",
            "btn-sleep-toggle",
        ):
            assert label in html, f"Missing unified UI element: {label}"

        with urllib.request.urlopen(f"{viz.url}app.js", timeout=3.0) as resp:
            js = resp.read().decode("utf-8")
        assert "sendBrainCommand" in js and "cochlea-spectrum" in js

        # 2. Push acoustic telemetry via step_block & check NVC1 binary telemetry on daemon WS
        n_coch = graph.regions.cochlea_input.stop - graph.regions.cochlea_input.start
        sock_d = _ws_connect("127.0.0.1", daemon.port)
        try:
            op0, pay0 = _ws_read_frame(sock_d)
            assert op0 == 0x1
            assert json.loads(pay0.decode("utf-8"))["type"] == "topology"

            client.cmd(
                {
                    "cmd": "step_block",
                    "substeps": 2,
                    "cochlea_currents": [0.3] * n_coch,
                    "mic_rms": 0.042,
                    "mic_device": "Mock Mic Unit",
                    "cochlea_bands": [0.5] * 64,
                    "vocal_state": {"voicing": 0.4, "f0_hz": 162.0, "f1_hz": 610.0, "f2_hz": 1320.0, "f3_hz": 2610.0, "aspiration": 0.1},
                }
            )
            meta = None
            n_f = 0
            bin_payload = None
            for _ in range(16):
                op, pay = _ws_read_frame(sock_d)
                if op != 0x2:
                    continue
                bin_payload = pay
                assert bin_payload[:4] == b"NVC1"
                meta_len, n_f, _, _ = struct.unpack("<IIfI", bin_payload[4:20])
                cand = json.loads(bin_payload[20 : 20 + meta_len].decode("utf-8"))
                meta = cand
                if abs(float(cand.get("mic_rms", 0.0)) - 0.042) < 1e-3:
                    break
            assert bin_payload is not None and meta is not None
            assert n_f == graph.num_neurons
            for key in (
                "drosophila_hz",
                "cochlea_hz",
                "a1_hz",
                "wernicke_hz",
                "arcuate_hz",
                "broca_hz",
                "m1_hz",
                "gaba_hz",
                "region_dw",
                "rtf",
                "state",
                "gaba_shunt",
                "mic_rms",
                "cochlea_bands",
                "f3_hz",
            ):
                assert key in meta, f"Missing NVC1 metadata field: {key}"
            assert abs(meta["mic_rms"] - 0.042) < 1e-3
            assert len(meta["cochlea_bands"]) == 32
        finally:
            sock_d.close()

        # 3. Verify EVERY browser control button command via HTTP POST /cmd on viz proxy reaches daemon
        da0 = float(client.status()["dopamine"])
        r_pos = _post_json(f"{viz.url}cmd", {"cmd": "inject_reward", "delta": 0.85})
        assert r_pos["ok"] is True and float(r_pos["dopamine"]) > da0

        r_neg = _post_json(f"{viz.url}cmd", {"cmd": "inject_reward", "delta": -0.85})
        assert r_neg["ok"] is True and float(r_neg["dopamine"]) < float(r_pos["dopamine"])

        r_probe = _post_json(f"{viz.url}cmd", {"cmd": "motor_probe", "duration_ms": 250.0})
        assert r_probe["ok"] is True and r_probe["motor_probe_ms"] == 250.0

        r_prune = _post_json(f"{viz.url}cmd", {"cmd": "prune", "min_weight": 0.01})
        assert r_prune["ok"] is True and int(r_prune["num_synapses"]) <= graph.num_synapses

        r_sleep = _post_json(f"{viz.url}cmd", {"cmd": "toggle_sleep"})
        assert r_sleep["ok"] is True and r_sleep["state"] == "SLEEP"
        r_wake = _post_json(f"{viz.url}cmd", {"cmd": "toggle_sleep"})
        assert r_wake["ok"] is True and r_wake["state"] == "WAKE"

        r_save = _post_json(f"{viz.url}cmd", {"cmd": "save_now"})
        assert r_save["ok"] is True and live_ckpt.exists()
        g_saved, _, _, _ = load_encrypted_checkpoint(live_ckpt, torch.device("cpu"), "unified-test-key", dt_ms=1.0)
        assert g_saved.num_neurons == graph.num_neurons

        # 4. Also verify bidirectional JSON command over WebSocket /ws on visualizer proxy
        sock_v = _ws_connect("127.0.0.1", viz.port)
        try:
            op_init, _ = _ws_read_frame(sock_v)
            assert op_init == 0x1
            _ws_send_masked_text(sock_v, json.dumps({"cmd": "inject_reward", "delta": 0.25, "req_id": 77}))
            got_reply = None
            for _ in range(10):
                op, pay = _ws_read_frame(sock_v)
                if op == 0x1:
                    msg = json.loads(pay.decode("utf-8"))
                    if msg.get("type") == "cmd_result" and msg.get("req_id") == 77:
                        got_reply = msg
                        break
            assert got_reply is not None and got_reply["ok"] is True
        finally:
            sock_v.close()
    finally:
        viz.stop()
        daemon.stop()

    monkeypatch.setattr(sys, "argv", ["main.py", "--attach-live", "--no-tui"])
    m_args = parse_main_args()
    assert m_args.attach_live is True and m_args.no_tui is True


def test_launch_live_single_command_and_clean_shutdown(tmp_path: pathlib.Path) -> None:
    graph, lif, rstdp, _ = _build_small_brain(seed=202)
    init_ckpt = tmp_path / "init_small.safetensors"
    live_ckpt = tmp_path / "live_small.safetensors"
    save_encrypted_checkpoint(init_ckpt, graph, lif, rstdp, sim_time_ms=0.0, passphrase="neuro-vocal-core-key")

    d_port = _free_port()
    v_port = _free_port()
    root_dir = pathlib.Path(__file__).resolve().parent.parent

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(root_dir / "launch_live.py"),
            "--init-checkpoint",
            str(init_ckpt),
            "--live-checkpoint",
            str(live_ckpt),
            "--daemon-port",
            str(d_port),
            "--viz-port",
            str(v_port),
            "--no-audio",
            "--no-browser",
            "--duration",
            "0.5",
        ],
        cwd=str(root_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=14.0)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc.kill()
        proc.communicate()
        raise AssertionError("launch_live.py did not exit cleanly within timeout")

    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"launch_live.py failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    assert "Cockpit 3D unificado listo" in stdout
    assert "detenidos limpiamente" in stdout
    assert live_ckpt.exists()
    assert elapsed < 15.0, f"Clean shutdown took too long: {elapsed:.2f}s"
