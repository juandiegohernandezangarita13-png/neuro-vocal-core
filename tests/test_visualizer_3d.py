"""Tests for the GPU-accelerated 3D WebGL visualizer server and anatomical layout."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.topology import build_unified_brain
from data.download_connectome import generate_drosophila_connectome
from visualizer_3d.server import BrainVisualizerServer, compute_anatomical_3d_layout


def _ws_read_frame(sock: socket.socket) -> tuple[int, bytes]:
    def _recv_exact(n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            part = sock.recv(rem)
            if not part:
                raise EOFError("WebSocket closed unexpectedly")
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


def _build_test_brain():
    device = torch.device("cpu")
    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=10, seed=19)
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
        seed=19,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))
    return graph, lif, rstdp


def test_anatomical_3d_layout_regions_neurogenesis_and_top_synapses() -> None:
    graph, lif, rstdp = _build_test_brain()
    ng = graph.trigger_neurogenesis(lif, rstdp, new_wernicke=32, new_arcuate=16, new_broca=24)
    assert ng["neurons_added"] == 72

    layout = compute_anatomical_3d_layout(graph, max_synapses=500)
    n = layout["num_neurons"]
    assert n == graph.num_neurons
    assert layout["neuro_count"] == 72
    assert layout["cochlea_a1_synapses"] > 0
    assert 0 < layout["displayed_synapses"] <= 500 + layout["cochlea_a1_synapses"]

    pos = np.frombuffer(base64.b64decode(layout["positions_b64"]), dtype=np.float32).reshape(n, 3)
    reg = np.frombuffer(base64.b64decode(layout["region_ids_b64"]), dtype=np.uint8)
    edges = np.frombuffer(base64.b64decode(layout["synapse_edges_b64"]), dtype=np.uint32).reshape(-1, 2)
    syn_w = np.frombuffer(base64.b64decode(layout["synapse_weights_b64"]), dtype=np.float32)

    # Every excitatory Cochlea -> A1 synapse must be present in displayed edges
    s_coch = graph.regions.cochlea_input
    s_a1 = graph.regions.auditory_cortex_a1
    expected_ca1 = set(
        zip(
            graph.pre_idx[
                (graph.weights > 0)
                & (graph.pre_idx >= s_coch.start)
                & (graph.pre_idx < s_coch.stop)
                & (graph.post_idx >= s_a1.start)
                & (graph.post_idx < s_a1.stop)
            ].tolist(),
            graph.post_idx[
                (graph.weights > 0)
                & (graph.pre_idx >= s_coch.start)
                & (graph.pre_idx < s_coch.stop)
                & (graph.post_idx >= s_a1.start)
                & (graph.post_idx < s_a1.stop)
            ].tolist(),
        )
    )
    rendered_pairs = {(int(u), int(v)) for u, v in edges}
    assert expected_ca1.issubset(rendered_pairs)

    assert np.isfinite(pos).all()
    assert int(np.sum(reg == 10)) == 72

    # Distinct 3D cortical lobes for A1 (2), Wernicke (3), Arcuate (4), Broca (5), M1 (6)
    centroids = {rid: pos[reg == rid].mean(axis=0) for rid in (2, 3, 4, 5, 6)}
    for r1 in (2, 3, 4, 5, 6):
        for r2 in (2, 3, 4, 5, 6):
            if r1 < r2:
                dist = float(np.linalg.norm(centroids[r1] - centroids[r2]))
                assert dist > 5.0, f"Lobes {r1} and {r2} collapsed: dist={dist:.2f}"

    # Sorted descending normalized weights & valid edge indices
    assert np.all(syn_w[:-1] >= syn_w[1:] - 1e-6)
    assert int(edges.max()) < n


def test_visualizer_server_http_and_websocket_binary_stream() -> None:
    graph, lif, _ = _build_test_brain()
    viz = BrainVisualizerServer(
        graph=graph,
        lif=lif,
        host="127.0.0.1",
        port=0,
        target_fps=120.0,
        max_synapses=300,
    )
    viz.start(open_browser=False)
    try:
        # 1. Verify static HTTP serving
        with urllib.request.urlopen(f"{viz.url}", timeout=3.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "NEURO-VOCAL CORE 3D" in html
        with urllib.request.urlopen(f"{viz.url}app.js", timeout=3.0) as resp:
            assert resp.status == 200
            js = resp.read().decode("utf-8")
            assert "THREE.Points" in js and "aFlash" in js
        with urllib.request.urlopen(f"{viz.url}style.css", timeout=3.0) as resp:
            assert resp.status == 200

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{viz.url}missing_file.xyz", timeout=3.0)
        assert exc_info.value.code == 404

        # 2. Verify RFC 6455 WebSocket handshake + topology + NVC1 binary frame
        sock = socket.create_connection(("127.0.0.1", viz.port), timeout=4.0)
        try:
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET /ws HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{viz.port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            sock.sendall(req)
            resp_buf = b""
            while b"\r\n\r\n" not in resp_buf:
                chunk = sock.recv(1)
                if not chunk:
                    break
                resp_buf += chunk
            hdr_text = resp_buf.split(b"\r\n\r\n", 1)[0].decode("latin-1")
            expected_accept = base64.b64encode(
                hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
            ).decode("ascii")
            assert "101 Switching Protocols" in hdr_text
            assert expected_accept in hdr_text

            # Initial topology text frame
            op, topo_bytes = _ws_read_frame(sock)
            assert op == 0x1
            topo = json.loads(topo_bytes.decode("utf-8"))
            assert topo["type"] == "topology"
            assert topo["num_neurons"] == graph.num_neurons

            # Publish active spikes & read compact NVC1 binary frame
            sp = torch.zeros(graph.num_neurons, dtype=torch.bool)
            sp[graph.regions.auditory_cortex_a1.start + 1] = True
            sp[graph.regions.motor_cortex_m1.start + 3] = True
            lif.rate_hz[graph.regions.auditory_cortex_a1] = 24.0

            viz.publish_step(
                sp,
                sim_time_ms=123.5,
                dopamine=0.35,
                acetylcholine=1.45,
                seizure_risk=0.01,
                question="dos más dos",
                answer="cuatro",
                similarity=0.72,
                epoch=4,
                event="dopamine_burst",
            )

            op_bin, payload = _ws_read_frame(sock)
            assert op_bin == 0x2
            magic, meta_len, n_msg, sim_t, act_cnt = struct.unpack("<4sIIfI", payload[:20])
            assert magic == b"NVC1"
            assert meta_len % 4 == 0
            assert n_msg == graph.num_neurons
            assert sim_t == pytest.approx(123.5, abs=0.1)
            assert act_cnt == 2

            meta = json.loads(payload[20 : 20 + meta_len].decode("utf-8"))
            assert meta["question"] == "dos más dos"
            assert meta["answer"] == "cuatro"
            assert meta["event"] == "dopamine_burst"
            assert meta["a1_hz"] == pytest.approx(24.0, abs=0.2)

            act_off = 20 + meta_len
            act_ids = np.frombuffer(payload[act_off : act_off + act_cnt * 4], dtype=np.uint32)
            assert set(act_ids.tolist()) == {
                graph.regions.auditory_cortex_a1.start + 1,
                graph.regions.motor_cortex_m1.start + 3,
            }
            v_off = act_off + act_cnt * 4
            assert len(payload[v_off:]) == 2 * n_msg

            # Live topology update notification
            viz.notify_topology_changed(graph, lif=lif, event="neurogenesis")
            op_up, up_bytes = _ws_read_frame(sock)
            assert op_up == 0x1
            up_msg = json.loads(up_bytes.decode("utf-8"))
            assert up_msg["type"] == "topology"
            assert up_msg["event"] == "neurogenesis"
        finally:
            sock.close()
    finally:
        viz.stop()


def test_cli_viz_3d_flags_main_and_train(monkeypatch: pytest.MonkeyPatch) -> None:
    import main
    import train_qa_vocal

    monkeypatch.setattr(sys, "argv", ["main.py", "--viz-3d", "--viz-port", "8991", "--viz-open"])
    m_args = main.parse_args()
    assert m_args.viz_3d is True
    assert m_args.viz_port == 8991
    assert m_args.viz_open is True

    monkeypatch.setattr(sys, "argv", ["train_qa_vocal.py", "--viz-3d", "--viz-port", "8992"])
    t_args = train_qa_vocal.parse_args()
    assert t_args.viz_3d is True
    assert t_args.viz_port == 8992
    assert t_args.viz_open is False
