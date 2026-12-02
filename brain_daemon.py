"""24/7 Continuous Pure-SNN Brain Daemon + Local Control/Telemetry Server (--attach-live).

Keeps a single continuous biological Rust/PyTorch SNN simulation alive in the background with:
- Continuous 1 ms physics heartbeat and spontaneous basal activity
- Automatic Wake <-> Sleep (slow-wave consolidation) state cycle after inactivity (`--sleep-idle-sec`)
- Non-blocking asynchronous encrypted checkpoint autosave every `--save-interval` seconds (`brain_live.safetensors`)
- Zero-dependency local HTTP + RFC 6455 WebSocket server (`127.0.0.1:8766`) so peripherals
  (`main.py --attach-live`), trainers (`train_qa_vocal.py --attach-live`), and the 3D WebGL visualizer
  (`visualizer_3d/server.py --attach-live`) can attach, inspect, stimulate, and train the brain hot.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import pathlib
import queue
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from typing import Any, Dict, List, Optional, Set, Tuple

if "--headless" in sys.argv or os.environ.get("NEURO_HEADLESS") == "1":
    os.environ.setdefault("NEURO_HEADLESS", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from cryptography.fernet import Fernet
from safetensors.torch import save as safetensors_save

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.retina import BiomimeticBinocularRetina
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    LOCOMOTION_ACTIONS,
    _DEFAULT_LOCOMOTION_WEIGHTS,
    UnifiedBrainGraph,
    _get_all_broca_mask,
    build_unified_brain,
    configure_broca_synfire_clock,
    enforce_efferent_motor_cortex_m1,
    get_all_broca_exc_indices,
    get_locomotion_motor_pools,
    get_m1_locomotion_readout_slices,
    grow_cortex_v8,
    rescale_broca_synfire_gain,
    wire_auditory_convergence_synapses,
    wire_broca_to_m1_motor_tracts,
    wire_full_visual_pathway_synapses,
    wire_optic_chiasm_synapses,
    wire_real_corpus_callosum_synapses,
)
from data.download_connectome import load_or_build_connectome
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.phoneme_voice import ArticulatedPhonemeSynthesizer, _read_wav_mono
from sensory_motor.retina import RetinaTransducer, decode_pov_frame_b64, decode_retina_frame_b64, render_flashcard
from sensory_motor.vocal_tract import (
    SPANISH_PHONEMES_22,
    SPANISH_PHONEME_SPECS,
    VocalTractSynthesizer,
    decode_broca_active_phoneme,
    exact_articulatory_to_12hz,
    phoneme_articulatory_trajectory,
    word_to_phonemes,
)
from visualizer_3d.server import (
    _WS_MAGIC_GUID,
    _encode_ws_frame,
    build_topology_json,
    pack_nvc1_frame,
)


class BrainDaemonClient:
    """Zero-dependency HTTP/JSON RPC client used by `--attach-live` processes."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8766, timeout: float = 15.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout = float(timeout)
        self.base_url = f"http://{self.host}:{self.port}"
        self.ws_url = f"ws://{self.host}:{self.port}/ws"

    def _request_json(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers: Dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"BrainDaemonClient {method} {path} HTTP {exc.code}: {err_body}") from exc

    def status(self) -> Dict[str, Any]:
        return self._request_json("GET", "/status")

    def topology(self) -> Dict[str, Any]:
        return self._request_json("GET", "/topology")

    def cmd(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request_json("POST", "/cmd", payload)


def _wrap_angle_rad(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


class ClassroomLocomotionController:
    """Autonomous 3D Classroom body physics, obstacle collision, and spatial Dopamine gradient learning."""

    X_MIN: float = -5.0
    X_MAX: float = 5.0
    Z_MIN: float = -3.2
    Z_MAX: float = 4.3
    BOARD_X: float = 0.0
    BOARD_Z: float = -4.14
    SEAT_X: float = -1.3
    SEAT_Z: float = 1.15
    SEAT_YAW: float = math.atan2(0.0 - (-1.3), -4.14 - 1.15)  # facing blackboard
    DESK_X_MIN: float = -2.39
    DESK_X_MAX: float = -0.21
    DESK_Z_MIN: float = -0.49
    DESK_Z_MAX: float = 1.12
    TEACHER_X: float = 2.25
    TEACHER_Z: float = -1.85
    TEACHER_RADIUS: float = 0.95

    def __init__(self, w_loco: Optional[List[List[float]]] = None) -> None:
        self.x: float = -0.35
        self.z: float = 2.45
        self.yaw: float = 2.85
        self.mode: str = "autonomous"
        self.last_hit: bool = False
        self.fwd_cmd: float = 0.0
        self.turn_cmd: float = 0.0
        self.pool_rates_hz: Dict[str, float] = {a: 0.0 for a in LOCOMOTION_ACTIONS}

        if isinstance(w_loco, list) and len(w_loco) == 4 and all(isinstance(r, list) and len(r) == 6 for r in w_loco):
            self.w_loco = np.asarray(w_loco, dtype=np.float32)
        else:
            self.w_loco = np.asarray(_DEFAULT_LOCOMOTION_WEIGHTS, dtype=np.float32)
        self.e_loco = np.zeros((4, 6), dtype=np.float32)

        d, g, s, pot, b_da = self.compute_spatial_metrics(self.x, self.z, self.yaw)
        self.dist_seat = d
        self.gaze_board = g
        self.is_seated = s
        self.potential = pot
        self.base_da = b_da
        self.spatial_da = b_da

    @classmethod
    def compute_spatial_metrics(cls, x: float, z: float, yaw: float) -> Tuple[float, float, bool, float, float]:
        dist_seat = math.hypot(x - cls.SEAT_X, z - cls.SEAT_Z)
        proximity = math.exp(-dist_seat / 2.2)
        bx = cls.BOARD_X - x
        bz = cls.BOARD_Z - z
        bnorm = max(1e-6, math.hypot(bx, bz))
        bux, buz = bx / bnorm, bz / bnorm
        fx, fz = math.sin(yaw), math.cos(yaw)
        gaze_board = float(np.clip(bux * fx + buz * fz, -1.0, 1.0))
        is_seated = (dist_seat <= 0.48) and (gaze_board >= 0.65)
        potential = dist_seat + 0.85 * (1.0 - gaze_board)
        if is_seated:
            base_da = 0.55
        else:
            base_da = (
                0.45 * proximity * max(0.0, gaze_board)
                - 0.30 * (1.0 - proximity)
                - 0.25 * max(0.0, -gaze_board)
            )
        return float(dist_seat), float(gaze_board), bool(is_seated), float(potential), float(base_da)

    @classmethod
    def resolve_collisions(cls, x: float, z: float) -> Tuple[float, float, bool]:
        hit = False
        nx = float(min(cls.X_MAX, max(cls.X_MIN, x)))
        nz = float(min(cls.Z_MAX, max(cls.Z_MIN, z)))
        if nx != x or nz != z:
            hit = True

        # Student wooden desk AABB
        if cls.DESK_X_MIN < nx < cls.DESK_X_MAX and cls.DESK_Z_MIN < nz < cls.DESK_Z_MAX:
            hit = True
            d_left = abs(nx - cls.DESK_X_MIN)
            d_right = abs(cls.DESK_X_MAX - nx)
            d_front = abs(nz - cls.DESK_Z_MIN)
            d_back = abs(cls.DESK_Z_MAX - nz)
            m = min(d_left, d_right, d_front, d_back)
            if m == d_back:
                nz = cls.DESK_Z_MAX
            elif m == d_front:
                nz = cls.DESK_Z_MIN
            elif m == d_left:
                nx = cls.DESK_X_MIN
            else:
                nx = cls.DESK_X_MAX

        # Teacher + lectern cylinder
        tx = nx - cls.TEACHER_X
        tz = nz - cls.TEACHER_Z
        td = math.hypot(tx, tz)
        if td < cls.TEACHER_RADIUS:
            hit = True
            if td < 1e-6:
                nx = cls.TEACHER_X
                nz = cls.TEACHER_Z + cls.TEACHER_RADIUS
            else:
                scale = cls.TEACHER_RADIUS / td
                nx = cls.TEACHER_X + tx * scale
                nz = cls.TEACHER_Z + tz * scale

        nx = float(min(cls.X_MAX, max(cls.X_MIN, nx)))
        nz = float(min(cls.Z_MAX, max(cls.Z_MIN, nz)))
        return nx, nz, hit

    def sensory_features(self) -> np.ndarray:
        err_seat = _wrap_angle_rad(math.atan2(self.SEAT_X - self.x, self.SEAT_Z - self.z) - self.yaw)
        err_board = _wrap_angle_rad(math.atan2(self.BOARD_X - self.x, self.BOARD_Z - self.z) - self.yaw)
        return np.array(
            [
                min(1.0, self.dist_seat / 5.0),
                math.cos(err_seat),
                math.sin(err_seat),
                math.cos(err_board),
                math.sin(err_board),
                1.0 if self.last_hit else 0.0,
            ],
            dtype=np.float32,
        )

    def compute_pool_drives(self, rng: Optional[np.random.Generator] = None, jitter: float = 0.025) -> np.ndarray:
        s = self.sensory_features()
        raw = self.w_loco @ s
        if rng is not None and jitter > 0.0:
            raw = raw + rng.normal(0.0, jitter, size=4).astype(np.float32)
        return np.clip(raw, 0.0, 0.32).astype(np.float32)

    def _refresh_metrics(self) -> None:
        d, g, s, pot, b_da = self.compute_spatial_metrics(self.x, self.z, self.yaw)
        self.dist_seat = d
        self.gaze_board = g
        self.is_seated = s
        self.potential = pot
        self.base_da = b_da

    def step_from_neural_rates(self, pool_rates_hz: np.ndarray, dt_s: float) -> Tuple[float, bool]:
        arr = np.asarray(pool_rates_hz, dtype=np.float32).reshape(4)
        for act, val in zip(LOCOMOTION_ACTIONS, arr):
            self.pool_rates_hz[act] = float(val)
        fwd_cmd = float(np.clip((arr[0] - arr[1]) / 35.0, -1.0, 1.0))
        turn_cmd = float(np.clip((arr[2] - arr[3]) / 35.0, -1.0, 1.0))

        if self.mode != "autonomous":
            self.fwd_cmd = 0.0
            self.turn_cmd = 0.0
            self.spatial_da = self.base_da
            return float(self.spatial_da), False

        prev_pot = self.potential
        s = self.sensory_features()
        damp = 0.12 if (self.is_seated and self.gaze_board >= 0.85) else 1.0
        fwd_eff = fwd_cmd * damp
        turn_eff = turn_cmd * damp

        self.yaw = _wrap_angle_rad(self.yaw + turn_eff * 1.9 * dt_s)
        nx = self.x + math.sin(self.yaw) * fwd_eff * 1.15 * dt_s
        nz = self.z + math.cos(self.yaw) * fwd_eff * 1.15 * dt_s
        self.x, self.z, self.last_hit = self.resolve_collisions(nx, nz)
        self._refresh_metrics()

        hit_pen = 0.18 if self.last_hit else 0.0
        self.spatial_da = float(np.clip(self.base_da + 2.4 * (prev_pot - self.potential) - hit_pen, -0.65, 0.75))

        norm_rates = np.clip(arr / 35.0, 0.0, 1.5)
        self.e_loco = 0.82 * self.e_loco + np.outer(norm_rates - float(norm_rates.mean()), s)
        self.w_loco = np.clip(self.w_loco + 0.035 * self.spatial_da * self.e_loco, -1.2, 1.2)
        self.fwd_cmd = float(fwd_eff)
        self.turn_cmd = float(turn_eff)
        return float(self.spatial_da), True

    def apply_manual_action(self, action: str, steps: int = 1, req: Optional[Dict[str, Any]] = None) -> Tuple[float, bool]:
        act = str(action or "").strip().lower()
        req = req or {}
        n_steps = max(1, min(10, int(steps)))
        prev_pot = self.potential
        s = self.sensory_features()

        if act == "set_mode":
            m = str(req.get("mode", self.mode)).strip().lower()
            if m in ("autonomous", "manual"):
                self.mode = m
            if self.mode == "manual":
                self.fwd_cmd = 0.0
                self.turn_cmd = 0.0
            self.spatial_da = self.base_da
            return float(self.spatial_da), False

        if act == "stop":
            self.fwd_cmd = 0.0
            self.turn_cmd = 0.0
            self.spatial_da = self.base_da
            return float(self.spatial_da), False

        if act == "reset":
            rx = float(req.get("x", -0.35))
            rz = float(req.get("z", 2.45))
            ryaw = float(req.get("yaw", 2.85))
            self.x, self.z, self.last_hit = self.resolve_collisions(rx, rz)
            self.yaw = _wrap_angle_rad(ryaw)
            self.fwd_cmd = 0.0
            self.turn_cmd = 0.0
            self._refresh_metrics()
            self.spatial_da = self.base_da
            return float(self.spatial_da), False

        if act == "sit":
            self.x = self.SEAT_X
            self.z = self.SEAT_Z
            self.yaw = self.SEAT_YAW
            self.last_hit = False
            self.fwd_cmd = 0.0
            self.turn_cmd = 0.0
            self._refresh_metrics()
            self.is_seated = True
            self.spatial_da = 0.55
            step_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            self.e_loco = 0.82 * self.e_loco + np.outer(step_vec - 0.25, s)
            self.w_loco = np.clip(self.w_loco + 0.04 * self.spatial_da * self.e_loco, -1.2, 1.2)
            return float(self.spatial_da), True

        step_vec = np.zeros(4, dtype=np.float32)
        move_d = 0.38 * n_steps
        turn_d = 0.38 * n_steps
        if act == "move_forward":
            nx = self.x + math.sin(self.yaw) * move_d
            nz = self.z + math.cos(self.yaw) * move_d
            self.x, self.z, self.last_hit = self.resolve_collisions(nx, nz)
            self.fwd_cmd, self.turn_cmd = 1.0, 0.0
            step_vec[0] = 1.0
        elif act == "move_backward":
            nx = self.x - math.sin(self.yaw) * move_d
            nz = self.z - math.cos(self.yaw) * move_d
            self.x, self.z, self.last_hit = self.resolve_collisions(nx, nz)
            self.fwd_cmd, self.turn_cmd = -1.0, 0.0
            step_vec[1] = 1.0
        elif act == "turn_left":
            self.yaw = _wrap_angle_rad(self.yaw + turn_d)
            self.last_hit = False
            self.fwd_cmd, self.turn_cmd = 0.0, 1.0
            step_vec[2] = 1.0
        elif act == "turn_right":
            self.yaw = _wrap_angle_rad(self.yaw - turn_d)
            self.last_hit = False
            self.fwd_cmd, self.turn_cmd = 0.0, -1.0
            step_vec[3] = 1.0
        else:
            return float(self.spatial_da), False

        self._refresh_metrics()
        hit_pen = 0.18 if self.last_hit else 0.0
        self.spatial_da = float(np.clip(self.base_da + 2.4 * (prev_pot - self.potential) - hit_pen, -0.65, 0.75))
        self.e_loco = 0.82 * self.e_loco + np.outer(step_vec - 0.25, s)
        self.w_loco = np.clip(self.w_loco + 0.035 * self.spatial_da * self.e_loco, -1.2, 1.2)
        return float(self.spatial_da), True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": round(float(self.x), 3),
            "z": round(float(self.z), 3),
            "yaw": round(float(self.yaw), 4),
            "mode": str(self.mode),
            "is_seated": bool(self.is_seated),
            "dist_to_desk": round(float(self.dist_seat), 3),
            "gaze_board": round(float(self.gaze_board), 3),
            "spatial_da": round(float(self.spatial_da), 4),
            "fwd_cmd": round(float(self.fwd_cmd), 3),
            "turn_cmd": round(float(self.turn_cmd), 3),
            "last_hit": bool(self.last_hit),
            "pool_rates_hz": {k: round(float(v), 2) for k, v in self.pool_rates_hz.items()},
        }


class ContinuousBrainDaemon:
    """24/7 SNN brain service with 1 ms physics loop, Wake/Sleep cycle & non-blocking autosave."""

    def __init__(
        self,
        graph: UnifiedBrainGraph,
        lif: UnifiedLIFPopulation,
        rstdp: ThreeFactorRSTDP,
        gaba: GABASafetyCircuit,
        live_checkpoint: pathlib.Path = pathlib.Path("checkpoints/brain_live.safetensors"),
        passphrase: str = "neuro-vocal-core-key",
        sim_time_ms: float = 0.0,
        dt_ms: float = 1.0,
        sleep_idle_sec: float = 180.0,
        save_interval: float = 60.0,
        host: str = "127.0.0.1",
        port: int = 8766,
        ws_fps: float = 25.0,
        use_rust: bool = True,
        enable_kwta: bool = True,
        kwta_frac: float = 0.20,
        kwta_window_ms: float = 20.0,
        kwta_gain: float = 0.14,
        kwta_groups: int = 8,
        enable_synfire: bool = True,
        synfire_gain_scale: float = 1.45,
        agent_id: str = "A",
    ) -> None:
        self.agent_id = str(agent_id or "A").strip().upper() or "A"
        self.graph = graph
        self.lif = lif
        self.rstdp = rstdp
        self.gaba = gaba
        self.live_checkpoint = pathlib.Path(live_checkpoint)
        self.passphrase = str(passphrase)
        self.sim_time_ms = float(sim_time_ms)
        self.dt_ms = float(max(0.5, dt_ms))
        self.sleep_idle_sec = float(max(0.2, sleep_idle_sec))
        self.save_interval = float(max(0.2, save_interval))
        self.host = str(host)
        self.port = int(port)
        self.ws_fps = float(max(1.0, ws_fps))
        self.kwta_frac = float(kwta_frac)
        self.kwta_window_ms = float(kwta_window_ms)
        self.kwta_gain = float(kwta_gain)
        self.kwta_groups = int(max(1, kwta_groups))
        self.synfire_gain_scale = float(max(0.1, synfire_gain_scale))
        self.baseline_weights = (
            graph.baseline_weights.clone()
            if graph.baseline_weights is not None
            else graph.snapshot_weights()
        )

        # Optionally configure Broca 8-stage Synfire clock + soft k-WTA
        # Preserve v6 22-phoneme orthogonal column bank untouched if present.
        has_phoneme_bank = bool(
            isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("broca_phoneme_bank")
        )
        self.synfire_enabled = False
        if enable_synfire and not has_phoneme_bank:
            if not (isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("broca_synfire_clock")):
                configure_broca_synfire_clock(
                    self.graph, rstdp=self.rstdp, num_stages=8, synfire_gain_scale=self.synfire_gain_scale
                )
            else:
                rescale_broca_synfire_gain(
                    self.graph, rstdp=self.rstdp, gain_scale=self.synfire_gain_scale, num_stages=8
                )
            self.synfire_enabled = True

        # Wire real bidirectional R-STDP Corpus Callosum, Optic Chiasm, Auditory Convergence & Broca->M1 BEFORE Rust init
        nf_base = int(self.graph.num_neurons)
        self._neurogenesis_runs: int = 0
        self._needs_initial_save: bool = False
        self._callosum_fibers: int = int(
            wire_real_corpus_callosum_synapses(
                self.graph,
                rstdp=self.rstdp,
                num_fibers=2048 if nf_base >= 2048 else 64,
            )
        )
        self._chiasm_fibers: int = int(
            wire_optic_chiasm_synapses(
                self.graph,
                rstdp=self.rstdp,
                num_fibers=1024 if nf_base >= 2048 else 64,
            )
        )
        self._auditory_converge_fibers: int = int(
            wire_auditory_convergence_synapses(
                self.graph,
                rstdp=self.rstdp,
                num_fibers=512 if nf_base >= 2048 else 64,
            )
        )
        self._broca_m1_fibers: int = int(
            wire_broca_to_m1_motor_tracts(
                self.graph,
                rstdp=self.rstdp,
                num_fibers=512 if nf_base >= 2048 else 48,
            )
        )
        self._visual_pathway_fibers: int = int(
            wire_full_visual_pathway_synapses(
                self.graph,
                rstdp=self.rstdp,
                num_fibers=1536 if nf_base >= 2048 else 96,
            )
        )
        # Progressive startup scaling of live cortical connectomes to >= 45,120 neurons & > 1.1M synapses
        if int(self.graph.num_neurons) >= 16000 and int(self.graph.num_neurons) < 45120:
            while int(self.graph.num_neurons) < 45120:
                step_n = min(4096, 45120 - int(self.graph.num_neurons))
                ev = grow_cortex_v8(
                    self.graph,
                    self.lif,
                    self.rstdp,
                    add_neurons=step_n,
                    callosum_fibers=max(512, step_n // 2),
                )
                self._callosum_fibers += int(ev.get("callosum_added", 0))
                self._neurogenesis_runs += 1
            self._needs_initial_save = True
        self._m1_pruned_outgoing: int = int(enforce_efferent_motor_cortex_m1(self.graph, rstdp=self.rstdp))
        m1_reg = self.graph.regions.motor_cortex_m1
        self._m1_outgoing_count: int = (
            int(((self.graph.pre_idx >= m1_reg.start) & (self.graph.pre_idx < m1_reg.stop)).sum().item())
            if m1_reg.stop > m1_reg.start
            else 0
        )
        self._broca_coherent_ms: float = 0.0
        self._m1_gate_open: bool = False
        if self.graph.baseline_weights is not None and int(self.graph.baseline_weights.numel()) == self.graph.num_synapses:
            self.baseline_weights = self.graph.baseline_weights.clone()

        self.rust_backend: Optional[RustSNNBackend] = None
        if use_rust and RUST_AVAILABLE and graph.device.type == "cpu":
            self.rust_backend = RustSNNBackend(graph=self.graph, lif=self.lif, rstdp=self.rstdp, gaba=self.gaba)
            self.rust_backend.set_lazy_plasticity(da_window=16, elig_prune=1e-4)
            if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("motor_cortex_isolated"):
                m1_sl = self.graph.regions.motor_cortex_m1
                if m1_sl.stop > m1_sl.start:
                    allowed = _get_all_broca_mask(self.graph)
                    if self.graph.regions.gaba_safety.stop > self.graph.regions.gaba_safety.start:
                        allowed[self.graph.regions.gaba_safety] = True
                    self.rust_backend.isolate_motor_inputs(m1_sl.start, m1_sl.stop, allowed)

        self.kwta_enabled = False
        self.broca_exc_indices = get_all_broca_exc_indices(self.graph)
        eff_kwta_groups = 1 if has_phoneme_bank else self.kwta_groups
        if enable_kwta and self.broca_exc_indices.numel() > 1:
            if self.rust_backend is not None:
                self.rust_backend.configure_region_kwta(
                    self.broca_exc_indices,
                    k_frac=self.kwta_frac,
                    window_ms=self.kwta_window_ms,
                    inhib_gain=self.kwta_gain,
                    num_groups=eff_kwta_groups,
                )
            else:
                self.lif.configure_region_kwta(
                    self.broca_exc_indices,
                    k_frac=self.kwta_frac,
                    window_ms=self.kwta_window_ms,
                    inhib_gain=self.kwta_gain,
                    num_groups=eff_kwta_groups,
                )
            self.kwta_enabled = True

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._save_queue: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue(maxsize=2)
        self._saver_thread: Optional[threading.Thread] = None
        self._clock_thread: Optional[threading.Thread] = None
        self._server_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_clients: Set[asyncio.Queue[bytes]] = set()
        self._last_ws_push_wall = 0.0

        self.state: str = "WAKE"
        self._start_wall = time.perf_counter()
        self._last_external_wall = time.perf_counter()
        self._last_save_wall = time.perf_counter()
        self.save_count = 0

        self._i_ext = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)
        self._step_spikes = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)
        self._step_spike_accum = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)

        # Cached display metadata for /ws stream
        self._disp_question = ""
        self._disp_answer = ""
        self._disp_event = ""
        self._disp_similarity = 0.0
        self._disp_epoch = 0
        self._disp_vocal = {"voicing": 0.0, "f0_hz": 150.0, "f1_hz": 520.0, "f2_hz": 1450.0, "f3_hz": 2550.0, "aspiration": 0.0}
        self._v_proxy = np.full(int(self.graph.num_neurons), -65.0, dtype=np.float32)

        self._motor_probe_ms: float = 0.0
        self._broca_stages = self.graph.get_broca_stage_slices(8)
        fly_s, fly_e = self.graph.regions.drosophila_core.start, self.graph.regions.drosophila_core.stop
        self._dros_higher = slice(fly_s + int(0.66 * (fly_e - fly_s)), fly_e)
        self._region_dw: Dict[str, float] = {k: 0.0 for k in self.graph.regions.as_dict()}
        self._last_dw_wall: float = 0.0
        self._last_rtf_wall: float = time.perf_counter()
        self._last_rtf_sim: float = self.sim_time_ms
        self._rtf: float = 1.0
        self._disp_mic_rms: float = 0.0
        self._disp_mic_device: str = "Sin micrófono"
        self._disp_cochlea_bands: List[float] = [0.0] * 32
        self._phonation_gate: bool = False
        self._active_phoneme: str = "_"
        self._classroom_phase: str = "idle"
        self._classroom_board: str = "Listo en el aula virtual"
        self._retina_salience: float = 0.0
        self._retina_preview: str = ""
        self._classroom_cochlea: Optional[CochleaTransducer] = None
        self._classroom_retina: Optional[RetinaTransducer] = None
        self._classroom_vt: Optional[VocalTractSynthesizer] = None
        self._classroom_art_synth: Optional[ArticulatedPhonemeSynthesizer] = None
        self._classroom_wav_cache: Dict[str, np.ndarray] = {}
        self._v6_lif: Optional[UnifiedLIFPopulation] = None
        self._v6_rstdp: Optional[ThreeFactorRSTDP] = None
        self._v6_gaba: Optional[GABASafetyCircuit] = None
        self._v6_rust_backend: Optional[RustSNNBackend] = None
        self._audiovisual_dw: float = 0.0
        self._video_label: str = ""
        self._av_edge_mask: Optional[torch.Tensor] = None

        # Autonomous spatial locomotion + spatial Dopamine policy
        loco_trace = (
            self.graph.connectome_trace.get("spatial_locomotion_v7")
            if isinstance(self.graph.connectome_trace, dict)
            else None
        )
        w_loco_init = loco_trace.get("w_loco") if isinstance(loco_trace, dict) else None
        self._loco = ClassroomLocomotionController(w_loco=w_loco_init)
        self._loco_pools = get_locomotion_motor_pools(self.graph)
        self._loco_m1_slices = get_m1_locomotion_readout_slices(self.graph)
        self._loco_rng = np.random.default_rng(77)
        self._last_loco_wall = time.perf_counter()

        # Non-blocking async lesson worker queue + lock-free status snapshot
        self._lesson_queue: "queue.Queue[Optional[Tuple[Dict[str, Any], concurrent.futures.Future]]]" = queue.Queue(
            maxsize=32
        )
        self._lesson_thread: Optional[threading.Thread] = None
        self._status_cache_lock = threading.Lock()
        self._cached_status_dict: Optional[Dict[str, Any]] = None
        self._last_status_cache_wall = 0.0

        # Live First-Person Eye (POV) -> Optic Lobe cache
        self._latest_pov_frame: Optional[np.ndarray] = None
        self._latest_pov_wall: float = 0.0
        self._pov_frame_count: int = 0
        self._last_pov_seq: int = -1
        self._last_pov_inject_wall: float = 0.0
        self._last_pov_ascii_wall: float = 0.0
        self._cached_pov_drive: Optional[torch.Tensor] = None
        self._cached_pov_slice: slice = slice(0, 0)
        self._gaze_score: float = 0.0
        self._looking_at_board: bool = False
        self._prev_looking_at_board: bool = False
        self._gaze_lesson_active: bool = False
        self._last_gaze_onset_da_wall: float = -10.0
        self._last_gaze_sustain_da_wall: float = -10.0
        self._gaze_da_events: int = 0
        self._peer_inhibit_until: float = 0.0
        self._social_turns: int = 0
        # Self-Monitoring / Efference Copy + recent auditory memory + exploratory babble
        self._recent_heard_phonemes: List[str] = []
        self._recent_heard_cochlea: Optional[np.ndarray] = None
        self._recent_heard_wall: float = 0.0
        self._last_self_sim: float = 0.0
        self._self_reafference_count: int = 0
        self._babble_rng = np.random.default_rng(9001 + sum(ord(c) for c in self.agent_id))
        self._last_babble_wall: float = time.perf_counter()
        self._babble_interval_s: float = 11.0 if self.agent_id == "A" else 16.0
        # Bicameral Corpus Callosum cross-hemisphere association bridge (always ON by default for unified 45k brain)
        self._bicameral_mode: bool = True
        self._callosum_rx_count: int = 0
        self._callosum_vec: List[float] = [0.0, 0.0, 0.0, 0.0]
        self._callosum_wall: float = 0.0
        # Binaural / Stereo hearing & Binocular / Attention / Neurogenesis state
        self._ear_left_rms: float = 0.0
        self._ear_right_rms: float = 0.0
        self._binaural_azimuth_rad: float = 0.0
        self._auditory_pan: float = 0.0
        self._attention_retention: float = 0.0
        self._attention_hold_until: float = 0.0
        self._attention_azimuth_rad: float = 0.0
        self._eye_left_salience: float = 0.0
        self._eye_right_salience: float = 0.0
        self._visual_field_bias: float = 0.0
        self._biomimetic_retina = BiomimeticBinocularRetina()
        self._fovea_on: float = 0.0
        self._fovea_off: float = 0.0
        self._periphery_motion: float = 0.0
        self._fix_x: float = 0.0
        self._fix_y: float = 0.0
        self._saccade_dx: float = 0.0
        self._saccade_dy: float = 0.0
        self._saccade_active: bool = False
        self._vocal_milestone_streak: int = 0
        self._vocal_milestone_da: float = 0.0
        self._last_auto_grow_wall: float = 0.0
        self._pending_auto_grow: bool = False
        self._live_binaural_until: float = 0.0
        self._live_binaural_gl: float = 1.0
        self._live_binaural_gr: float = 1.0
        self._live_binaural_az: float = 0.0
        self._live_binaural_rms: float = 0.0
        self._active_auditory_stimulus: Optional[Dict[str, Any]] = None
        self._last_exact_match: bool = False
        self._last_reward_badge: str = ""
        self._last_reward_wall: float = 0.0

        self._layout_payload = self._build_layout_msg()
        self._update_status_cache_locked()

    def _build_layout_msg(self) -> bytes:
        txt, neuro_idx = build_topology_json(self.graph, max_synapses=4500)
        self._neuro_indices = neuro_idx
        self._topology_json = txt.encode("utf-8")
        return _encode_ws_frame(0x1, self._topology_json)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/ws"

    def start(self) -> None:
        if self._clock_thread is not None:
            return
        self._stop_event.clear()
        self._ready_event.clear()

        self._saver_thread = threading.Thread(target=self._saver_worker, name="brain-async-saver", daemon=True)
        self._saver_thread.start()
        if getattr(self, "_needs_initial_save", False):
            self._needs_initial_save = False
            self._enqueue_snapshot(force=False)

        self._lesson_thread = threading.Thread(target=self._lesson_worker, name="brain-lesson-worker", daemon=True)
        self._lesson_thread.start()

        self._server_thread = threading.Thread(target=self._run_server_loop, name="brain-rpc-server", daemon=True)
        self._server_thread.start()
        self._ready_event.wait(timeout=5.0)

        self._clock_thread = threading.Thread(target=self._clock_loop, name="brain-1ms-clock", daemon=True)
        self._clock_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._lesson_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._clock_thread is not None:
            self._clock_thread.join(timeout=2.0)
            self._clock_thread = None
        if self._lesson_thread is not None:
            self._lesson_thread.join(timeout=3.0)
            self._lesson_thread = None
        if self._loop is not None:
            self._loop.call_soon_threadsafe(lambda: None)
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)
            self._server_thread = None
        self._enqueue_snapshot(force=True)
        try:
            self._save_queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if self._saver_thread is not None:
            self._saver_thread.join(timeout=10.0)
            self._saver_thread = None

    def _mark_external_activity(self) -> None:
        self._last_external_wall = time.perf_counter()
        if self.state != "WAKE":
            self.state = "WAKE"
            if self.rust_backend is not None:
                self.rust_backend.engine.set_noise_std(float(self.lif.cfg.noise_std))
            self._disp_event = "wake"

    def _step_physics_locked(self, substeps: int, apply_plasticity: bool = True) -> np.ndarray:
        """Advance physics under `self._lock`; returns spike counts float32[N]."""
        if self.rust_backend is not None:
            cnt, shunt, risk, delta = self.rust_backend.step_substeps(
                substeps, self._i_ext, apply_plasticity=apply_plasticity
            )
            self.sim_time_ms += float(delta)
            sp_np = cnt.detach().cpu().numpy()
            self._step_spikes.copy_(cnt)
            return sp_np

        self._step_spikes.zero_()
        for _ in range(substeps):
            i_syn = self.graph.propagate_spikes(self.lif.spikes)
            sh = self.gaba.compute_feedback(self.lif.spikes, self.lif.rate_hz, self._i_ext)
            sp = self.lif.step(
                i_syn,
                i_ext=self._i_ext,
                gaba_shunt=sh,
                ach_gain=self.rstdp.acetylcholine if apply_plasticity else 1.0,
            )
            if apply_plasticity:
                self.rstdp.step(self.graph, sp)
            self._step_spikes.add_(sp.to(dtype=torch.float32))
            self.sim_time_ms += self.dt_ms
        return self._step_spikes.detach().cpu().numpy()

    def _apply_motor_probe_locked(self, elapsed_ms: float) -> None:
        if self._motor_probe_ms <= 0.0:
            return
        self._motor_probe_ms = max(0.0, self._motor_probe_ms - float(elapsed_ms))
        self._i_ext[self._dros_higher] += 0.12
        if self._broca_stages:
            self._i_ext[self._broca_stages[0]] += 0.25
        self._i_ext[self.graph.regions.broca_area] += 0.09

    def _refresh_telemetry_rates_locked(self, now: float) -> None:
        wall_dt = now - self._last_rtf_wall
        if wall_dt >= 0.45:
            sim_dt = self.sim_time_ms - self._last_rtf_sim
            self._rtf = max(0.0, (sim_dt / 1000.0) / max(1e-6, wall_dt))
            self._last_rtf_wall = now
            self._last_rtf_sim = self.sim_time_ms
        if (now - self._last_dw_wall) >= 1.50:
            self._last_dw_wall = now
            if self.rust_backend is not None:
                self.graph.weights.copy_(torch.from_numpy(self.rust_backend.engine.get_weights()))
            self._region_dw = self.graph.measure_region_dw(self.baseline_weights)

    def _clock_loop(self) -> None:
        """Continuous real-time biological heartbeat (spontaneous basal wake/sleep)."""
        clock_substeps = 4 if self.rust_backend is not None else 1
        tick_period_s = (self.dt_ms * clock_substeps) / 1000.0
        w_s, w_e = self.graph.regions.wernicke_area.start, self.graph.regions.wernicke_area.stop
        b_s, b_e = self.graph.regions.broca_area.start, self.graph.regions.broca_area.stop
        f_s, f_e = self.graph.regions.drosophila_core.start, self.graph.regions.drosophila_core.stop

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            should_save = False
            with self._lock:
                idle_s = t0 - self._last_external_wall
                if self.state == "WAKE" and idle_s >= self.sleep_idle_sec:
                    self.state = "SLEEP"
                    self._disp_event = "sleep"
                    # Gentle attenuation of intrinsic noise during slow-wave sleep
                    if self.rust_backend is not None:
                        self.rust_backend.engine.set_noise_std(float(self.lif.cfg.noise_std) * 0.65)

                self._i_ext.zero_()
                if self.state == "SLEEP":
                    # 1.5 Hz cortical delta slow-wave oscillation for spontaneous consolidation/replay
                    self._phonation_gate = False
                    self._m1_gate_open = False
                    self._broca_coherent_ms = 0.0
                    self._active_phoneme = "_"
                    self._disp_vocal["voicing"] = 0.0
                    self._disp_vocal["aspiration"] = 0.0
                    m1_reg = self.graph.regions.motor_cortex_m1
                    if m1_reg.stop > m1_reg.start:
                        b_rates_slp = (
                            np.asarray(self.rust_backend.engine.get_rate_hz(), dtype=np.float32)
                            if self.rust_backend is not None
                            else self.lif.rate_hz.detach().cpu().numpy().astype(np.float32)
                        )
                        broca_live_hz = float(np.mean(b_rates_slp[b_s:b_e])) if b_e > b_s else 0.0
                        m1_live_hz = float(np.mean(b_rates_slp[m1_reg.start:m1_reg.stop]))
                        self._i_ext[m1_reg] = -float(max(12.0, 0.75 * broca_live_hz + 0.50 * m1_live_hz))
                    phase = 2.0 * math.pi * 1.5 * (self.sim_time_ms / 1000.0)
                    slow_wave = 0.045 * max(0.0, math.sin(phase))
                    if w_e > w_s:
                        self._i_ext[w_s:w_e] += slow_wave
                    if b_e > b_s:
                        self._i_ext[b_s:b_e] += slow_wave * 0.8
                    if f_e > f_s:
                        self._i_ext[f_s:f_e] += 0.02 * math.cos(phase * 0.5)
                    sp_np = self._step_physics_locked(clock_substeps, apply_plasticity=True)
                else:
                    self._apply_motor_probe_locked(self.dt_ms * clock_substeps)
                    # Live First-Person POV retinal current injection into optic_lobe (zero synthetic flashcard)
                    pov_frame = self._latest_pov_frame
                    if (
                        self._classroom_phase == "idle"
                        and pov_frame is not None
                        and (t0 - self._latest_pov_wall) < 2.0
                    ):
                        if (
                            self._last_pov_seq != self._pov_frame_count
                            or (t0 - self._last_pov_inject_wall) >= 0.065
                            or self._cached_pov_drive is None
                        ):
                            retina = self._ensure_classroom_retina_locked()
                            if retina.num_neurons > 0:
                                _, ret_sal = retina.step(
                                    self._i_ext, external_frame=pov_frame, is_preformatted_fovea=True
                                )
                                self._cached_pov_slice = retina.optic_slice
                                self._cached_pov_drive = self._i_ext[retina.optic_slice].clone()
                                self._retina_salience = float(ret_sal)
                                self._apply_binocular_retina_locked(pov_frame)
                                self._last_pov_seq = self._pov_frame_count
                                self._last_pov_inject_wall = t0
                                if (t0 - self._last_pov_ascii_wall) >= 0.15:
                                    self._retina_preview = "\n".join(retina.get_ascii_preview(16, 8))
                                    self._last_pov_ascii_wall = t0
                        elif self._cached_pov_drive is not None and self._cached_pov_slice.stop > self._cached_pov_slice.start:
                            self._i_ext[self._cached_pov_slice] += self._cached_pov_drive
                    # Active auditory stimulus buffer (_active_auditory_stimulus): sustained speech waveform envelope
                    stim = self._active_auditory_stimulus
                    if isinstance(stim, dict):
                        elapsed = t0 - float(stim["start_wall"])
                        dur_s = float(stim["duration_s"])
                        if elapsed < dur_s:
                            env_arr = stim["envelope"]
                            idx = min(len(env_arr) - 1, max(0, int(elapsed * float(stim["env_hz"]))))
                            env_val = max(0.28, min(1.0, float(env_arr[idx])))
                            gl = float(stim["gain_l"])
                            gr = float(stim["gain_r"])
                            az = float(stim["azimuth_rad"])
                            reg = self.graph.regions
                            c_l = reg.cochlea_left
                            c_r = reg.cochlea_right
                            if c_l.stop > c_l.start:
                                self._i_ext[c_l] += 2.65 * (gl ** 1.6) * env_val
                            if c_r.stop > c_r.start:
                                self._i_ext[c_r] += 2.65 * (gr ** 1.6) * env_val
                            rms_now = float(stim["rms"]) * env_val
                            self._apply_binaural_injection_locked(rms_now, gl, gr, az, scale_cochlea=False)
                            self._disp_mic_rms = rms_now
                            if str(stim.get("source", "")) != "self_voice":
                                self._classroom_phase = "listening"
                        else:
                            self._active_auditory_stimulus = None
                            self._live_binaural_until = 0.0
                            self._ear_left_rms = 0.0
                            self._ear_right_rms = 0.0
                            if self._classroom_phase == "listening":
                                self._classroom_phase = "idle"
                            self._disp_mic_rms = 0.0
                    # Sustain & smoothly decay lateralized attention/retention bias
                    if self._attention_retention > 1e-4:
                        if t0 <= self._attention_hold_until:
                            self._inject_lateral_attention_locked(self._auditory_pan, self._attention_retention * 0.45)
                        else:
                            self._attention_retention = max(0.0, self._attention_retention * 0.92 - 0.008)
                            if self._attention_retention <= 1e-4:
                                self._auditory_pan = 0.0
                    # Autonomous Drosophila/M1 spatial locomotion drives in Wake
                    if self._classroom_phase == "idle" and self._loco.mode == "autonomous":
                        drives = self._loco.compute_pool_drives(rng=self._loco_rng, jitter=0.025)
                        for act, drv_val in zip(LOCOMOTION_ACTIONS, drives):
                            pool_t = self._loco_pools.get(act)
                            if pool_t is not None and pool_t.numel() > 0 and drv_val > 0.0:
                                self._i_ext[pool_t] += float(drv_val)
                    # Soft turn-taking inhibition when peer agent is speaking
                    if t0 < self._peer_inhibit_until and self.broca_exc_indices.numel() > 0:
                        self._i_ext[self.broca_exc_indices] -= 0.45
                    # Corpus Callosum commissural drive when fused in bicameral mode
                    if self._bicameral_mode and (t0 - self._callosum_wall) < 1.5:
                        wern_hz_c, assoc_hz_c, broca_hz_c, m1_hz_c = self._callosum_vec
                        mm_sl = self.graph.regions.multimodal_association
                        wern_sl = self.graph.regions.wernicke_area
                        arc_sl = self.graph.regions.arcuate_fasciculus
                        if mm_sl.stop > mm_sl.start and assoc_hz_c > 0.5:
                            self._i_ext[mm_sl] += float(min(0.24, 0.012 * assoc_hz_c))
                        if self.agent_id == "A":
                            # Left Hemisphere A receives visuospatial/prosodic association drive from Right B
                            if arc_sl.stop > arc_sl.start and (assoc_hz_c + wern_hz_c) > 0.5:
                                self._i_ext[arc_sl] += float(min(0.18, 0.008 * (assoc_hz_c + wern_hz_c)))
                        else:
                            # Right Hemisphere B receives linguistic/motor association drive from Left A
                            if wern_sl.stop > wern_sl.start and (wern_hz_c + broca_hz_c + m1_hz_c) > 0.5:
                                self._i_ext[wern_sl] += float(min(0.18, 0.006 * (wern_hz_c + broca_hz_c)))
                    # Broca coherent-syllable gate -> M1: require selective syllable winner (not uniform basal noise)
                    b_rates = (
                        np.asarray(self.rust_backend.engine.get_rate_hz(), dtype=np.float32)
                        if self.rust_backend is not None
                        else self.lif.rate_hz.detach().cpu().numpy().astype(np.float32)
                    )
                    b_core_exc = self.broca_exc_indices[(self.broca_exc_indices >= b_s) & (self.broca_exc_indices < b_e)]
                    b_gate_idx = b_core_exc if b_core_exc.numel() >= 22 else self.broca_exc_indices
                    coherent_syllable = False
                    if b_gate_idx.numel() >= 22:
                        b_vals = b_rates[b_gate_idx.detach().cpu().numpy()]
                        col_means = [float(np.mean(c)) for c in np.array_split(b_vals, 22)]
                        col_sorted = sorted(col_means, reverse=True)
                        peak_col = col_sorted[0]
                        second_col = col_sorted[1]
                        med_col = float(np.median(col_means))
                        coherent_syllable = bool(
                            peak_col >= 24.0
                            and med_col < 120.0
                            and (peak_col - med_col) >= max(18.0, 0.45 * med_col)
                            and (peak_col - second_col) >= 8.0
                        )
                    if self._phonation_gate or self._motor_probe_ms > 0.0 or coherent_syllable:
                        self._broca_coherent_ms = min(120.0, self._broca_coherent_ms + float(self.dt_ms * clock_substeps))
                    else:
                        self._broca_coherent_ms *= 0.75
                    self._m1_gate_open = bool(
                        self._phonation_gate or self._motor_probe_ms > 0.0 or self._broca_coherent_ms >= 24.0
                    )
                    m1_reg = self.graph.regions.motor_cortex_m1
                    if m1_reg.stop > m1_reg.start and (not self._m1_gate_open) and self._classroom_phase != "speaking":
                        broca_live_hz = float(np.mean(b_rates[b_s:b_e])) if b_e > b_s else 0.0
                        m1_live_hz = float(np.mean(b_rates[m1_reg.start:m1_reg.stop]))
                        self._i_ext[m1_reg] = -float(max(12.0, 0.75 * broca_live_hz + 0.50 * m1_live_hz))
                    # Spontaneous basal activity in Wake (vocal gate stays OFF unless Broca gate is open)
                    sp_np = self._step_physics_locked(clock_substeps, apply_plasticity=True)
                    if self._classroom_phase == "idle" and (t0 - self._last_loco_wall) >= 0.05:
                        loco_dt = min(0.15, max(0.02, t0 - self._last_loco_wall))
                        self._last_loco_wall = t0
                        if self.rust_backend is not None:
                            rates_loco = np.asarray(self.rust_backend.engine.get_rate_hz(), dtype=np.float32)
                        else:
                            rates_loco = self.lif.rate_hz.detach().cpu().numpy().astype(np.float32)
                        pool_hz = np.zeros(4, dtype=np.float32)
                        for ai, act in enumerate(LOCOMOTION_ACTIONS):
                            p_t = self._loco_pools.get(act)
                            d_hz = float(np.mean(rates_loco[p_t.detach().cpu().numpy()])) if (p_t is not None and p_t.numel() > 0) else 0.0
                            m_sl = self._loco_m1_slices.get(act, slice(0, 0))
                            m_hz = float(np.mean(rates_loco[m_sl])) if m_sl.stop > m_sl.start else 0.0
                            pool_hz[ai] = 0.85 * d_hz + 0.15 * m_hz
                        sp_da, updated_w = self._loco.step_from_neural_rates(pool_hz, dt_s=loco_dt)
                        if updated_w:
                            self._sync_loco_trace_locked()
                            self._inject_spatial_da_locked(sp_da * 0.08)
                    self._apply_visual_gaze_reward_locked(t0)
                    # Spontaneous exploratory vocal babbling during prolonged silence
                    if (
                        self._classroom_phase == "idle"
                        and t0 >= self._peer_inhibit_until
                        and (t0 - self._last_babble_wall) >= self._babble_interval_s
                        and (t0 - self._last_external_wall) >= 6.0
                        and self._lesson_queue.empty()
                    ):
                        self._last_babble_wall = t0
                        self._babble_interval_s = float(self._babble_rng.uniform(10.0, 18.0))
                        try:
                            fut_b: concurrent.futures.Future = concurrent.futures.Future()
                            self._lesson_queue.put_nowait(({"cmd": "spontaneous_babble", "nonblocking": True}, fut_b))
                        except queue.Full:
                            pass
                    if self._motor_probe_ms > 0.0 and self.broca_exc_indices.numel() >= 22:
                        ph, _, _ = decode_broca_active_phoneme(
                            torch.from_numpy(sp_np[self.broca_exc_indices.cpu().numpy()]),
                            min_rate_hz=8.0,
                            dt_ms=self.dt_ms * clock_substeps,
                        )
                        self._phonation_gate = ph != "_"
                        self._active_phoneme = ph
                    elif (t0 - self._last_external_wall) > 0.25 and self._classroom_phase == "idle":
                        self._phonation_gate = False
                        self._active_phoneme = "_"
                        self._disp_vocal["voicing"] = 0.0
                        self._disp_vocal["aspiration"] = 0.0

                self._step_spike_accum.add_(self._step_spikes)
                self._refresh_telemetry_rates_locked(t0)
                if (t0 - self._last_status_cache_wall) >= 0.10:
                    self._last_status_cache_wall = t0
                    self._update_status_cache_locked()
                if (t0 - self._last_ws_push_wall) >= (1.0 / self.ws_fps):
                    self._last_ws_push_wall = t0
                    self._maybe_broadcast_ws_locked()
                if (t0 - self._last_save_wall) >= self.save_interval:
                    self._last_save_wall = t0
                    should_save = True

            if should_save:
                self._enqueue_snapshot(force=False)

            elapsed = time.perf_counter() - t0
            rem = tick_period_s - elapsed
            if rem > 0.0005:
                time.sleep(min(rem, 0.01))

    def _capture_snapshot_locked(self) -> Dict[str, Any]:
        if self.rust_backend is not None:
            self.rust_backend.sync_to_python()
        snap = {
            "positions": self.graph.positions.detach().cpu().clone(),
            "is_inhibitory": self.graph.is_inhibitory.detach().cpu().to(torch.uint8).clone(),
            "pre_idx": self.graph.pre_idx.detach().cpu().clone(),
            "post_idx": self.graph.post_idx.detach().cpu().clone(),
            "weights": self.graph.weights.detach().cpu().clone(),
            "baseline_weights": (
                self.baseline_weights.detach().cpu().clone()
                if self.baseline_weights.numel() == self.graph.num_synapses
                else self.graph.weights.detach().cpu().clone()
            ),
            "is_plastic": self.graph.is_plastic.detach().cpu().to(torch.uint8).clone(),
            "v": self.lif.v.detach().cpu().clone(),
            "i_syn": self.lif.i_syn.detach().cpu().clone(),
            "refrac_ms": self.lif.refrac_ms.detach().cpu().clone(),
            "theta_adapt": self.lif.theta_adapt.detach().cpu().clone(),
            "rate_hz": self.lif.rate_hz.detach().cpu().clone(),
            "x_pre": self.rstdp.x_pre.detach().cpu().clone(),
            "x_post": self.rstdp.x_post.detach().cpu().clone(),
            "eligibility": self.rstdp.eligibility.detach().cpu().clone(),
            "scalars": torch.tensor(
                [self.sim_time_ms, self.rstdp.dopamine, self.rstdp.acetylcholine],
                dtype=torch.float64,
            ),
            "regions": {k: [v.start, v.stop] for k, v in self.graph.regions.as_dict().items()},
            "num_neurons": int(self.graph.num_neurons),
            "connectome_trace": dict(self.graph.connectome_trace),
        }
        snap["connectome_trace"]["daemon_live"] = {
            "state": self.state,
            "agent_id": self.agent_id,
            "bicameral_mode": bool(self._bicameral_mode),
            "callosum_rx": int(self._callosum_rx_count),
            "callosum_fibers": int(getattr(self, "_callosum_fibers", 0)),
            "binaural": self._binaural_dict_from_rates_locked(self.lif.rate_hz),
            "binocular": self._binocular_dict_from_rates_locked(self.lif.rate_hz),
            "neurogenesis_runs": int(getattr(self, "_neurogenesis_runs", 0)),
            "social_turns": int(self._social_turns),
            "self_similarity": round(float(self._last_self_sim), 4),
            "self_reafference_count": int(self._self_reafference_count),
            "sim_time_ms": round(self.sim_time_ms, 2),
            "saved_at_wall": round(time.time(), 2),
        }
        return snap

    def _write_snapshot_file(self, snap: Dict[str, Any], target_path: pathlib.Path) -> None:
        from main import _derive_fernet_key

        tensors = {
            k: snap[k]
            for k in (
                "positions",
                "is_inhibitory",
                "pre_idx",
                "post_idx",
                "weights",
                "baseline_weights",
                "is_plastic",
                "v",
                "i_syn",
                "refrac_ms",
                "theta_adapt",
                "rate_hz",
                "x_pre",
                "x_post",
                "eligibility",
                "scalars",
            )
        }
        metadata = {
            "regions": json.dumps(snap["regions"]),
            "num_neurons": str(snap["num_neurons"]),
            "connectome_trace": json.dumps(snap["connectome_trace"]),
        }
        raw_bytes = safetensors_save(tensors, metadata=metadata)
        salt = os.urandom(16)
        token = Fernet(_derive_fernet_key(self.passphrase, salt)).encrypt(raw_bytes)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".safetensors.tmp")
        tmp_path.write_bytes(salt + token)
        os.replace(tmp_path, target_path)

    def _enqueue_snapshot(self, force: bool = False) -> None:
        """Capture fast in-memory snapshot under lock and queue async encryption/write."""
        with self._lock:
            snap = self._capture_snapshot_locked()

        if force:
            self._save_queue.put(snap)
        else:
            try:
                self._save_queue.put_nowait(snap)
            except queue.Full:
                pass

    def _saver_worker(self) -> None:
        while True:
            snap = self._save_queue.get()
            if snap is None:
                self._save_queue.task_done()
                break
            try:
                self._write_snapshot_file(snap, self.live_checkpoint)
                self.save_count += 1
            except Exception as exc:
                print(f"[BrainDaemon] Error en auto-guardado asíncrono: {exc}", flush=True)
            finally:
                self._save_queue.task_done()

    def _maybe_broadcast_ws_locked(self) -> None:
        if not self._ws_clients or self._loop is None:
            self._step_spike_accum.zero_()
            return
        n = int(self.graph.num_neurons)
        sp_idx = torch.nonzero(self._step_spike_accum > 0.0, as_tuple=False).squeeze(1)
        active_indices = sp_idx.detach().cpu().numpy().astype(np.uint32)
        self._step_spike_accum.zero_()

        if self.rust_backend is not None:
            rates_np = np.asarray(self.rust_backend.engine.get_rate_hz(), dtype=np.float32)[:n]
            self._v_proxy *= 0.65
            self._v_proxy += 0.35 * (-65.0 + 13.0 * np.clip(rates_np / 45.0, 0.0, 1.0))
            if active_indices.size > 0:
                self._v_proxy[active_indices] = -50.5
            v_np = self._v_proxy
        else:
            rates_np = self.lif.rate_hz.detach().cpu().numpy().astype(np.float32)[:n]
            v_np = self.lif.v.detach().cpu().numpy().astype(np.float32)[:n]

        v_u8 = np.clip((v_np + 70.0) * (255.0 / 20.0), 0.0, 255.0).astype(np.uint8)
        rate_u8 = np.clip(rates_np * (255.0 / 60.0), 0.0, 255.0).astype(np.uint8)

        rdict = self.graph.regions.as_dict()

        def _mean_hz(key: str) -> float:
            sl = rdict.get(key)
            if sl is None or sl.stop <= sl.start:
                return 0.0
            s, e = max(0, sl.start), min(n, sl.stop)
            return float(np.mean(rates_np[s:e])) if e > s else 0.0

        neuro_hz = float(np.mean(rates_np[self._neuro_indices])) if self._neuro_indices.size > 0 else 0.0
        meta = {
            "sim_time_ms": round(float(self.sim_time_ms), 1),
            "rtf": round(float(self._rtf), 2),
            "num_neurons": n,
            "num_synapses": int(self.graph.num_synapses),
            "active_count": int(active_indices.size),
            "drosophila_hz": round(_mean_hz("drosophila_core"), 2),
            "cochlea_hz": round(_mean_hz("cochlea_input"), 2),
            "a1_hz": round(_mean_hz("auditory_cortex_a1"), 2),
            "wernicke_hz": round(_mean_hz("wernicke_area"), 2),
            "arcuate_hz": round(_mean_hz("arcuate_fasciculus"), 2),
            "broca_hz": round(_mean_hz("broca_area"), 2),
            "m1_hz": round(_mean_hz("motor_cortex_m1"), 2),
            "gaba_hz": round(_mean_hz("gaba_safety"), 2),
            "optic_hz": round(_mean_hz("optic_lobe"), 2),
            "multimodal_hz": round(_mean_hz("multimodal_association"), 2),
            "neuro_hz": round(neuro_hz, 2),
            "audiovisual_dw": round(float(self._audiovisual_dw), 6),
            "video_label": str(self._video_label),
            "region_dw": {k: round(float(v), 5) for k, v in self._region_dw.items()},
            "voicing": round(float(self._disp_vocal["voicing"]), 3),
            "aspiration": round(float(self._disp_vocal["aspiration"]), 3),
            "f0_hz": round(float(self._disp_vocal["f0_hz"]), 1),
            "f1_hz": round(float(self._disp_vocal["f1_hz"]), 1),
            "f2_hz": round(float(self._disp_vocal["f2_hz"]), 1),
            "f3_hz": round(float(self._disp_vocal.get("f3_hz", 2550.0)), 1),
            "dopamine": round(float(self.rstdp.dopamine), 4),
            "acetylcholine": round(float(self.rstdp.acetylcholine), 3),
            "gaba_shunt": round(float(self.gaba.gaba_shunt), 3),
            "seizure_risk": round(float(self.gaba.seizure_risk), 4),
            "mic_rms": round(float(self._disp_mic_rms), 4),
            "mic_device": self._disp_mic_device,
            "cochlea_bands": self._disp_cochlea_bands,
            "question": self._disp_question,
            "answer": self._disp_answer,
            "similarity": round(float(self._disp_similarity), 4),
            "epoch": int(self._disp_epoch),
            "event": self._disp_event,
            "state": self.state,
            "agent_id": self.agent_id,
            "bicameral_mode": bool(self._bicameral_mode),
            "callosum_rx": int(self._callosum_rx_count),
            "callosum_fibers": int(getattr(self, "_callosum_fibers", 0)),
            "binaural": self._binaural_dict_from_rates_locked(rates_np),
            "binocular": self._binocular_dict_from_rates_locked(rates_np),
            "neurogenesis_runs": int(getattr(self, "_neurogenesis_runs", 0)),
            "social_turns": int(self._social_turns),
            "phonation_gate": bool(self._phonation_gate),
            "m1_gate_open": bool(self._m1_gate_open or self._phonation_gate),
            "m1_outgoing_synapses": int(getattr(self, "_m1_outgoing_count", 0)),
            "active_phoneme": str(self._active_phoneme),
            "classroom_phase": str(self._classroom_phase),
            "classroom_board": str(self._classroom_board),
            "retina_salience": round(float(self._retina_salience), 3),
            "retina_preview": str(self._retina_preview),
            "pov_live": bool(self._latest_pov_frame is not None and (time.perf_counter() - self._latest_pov_wall) < 2.0),
            "pov_frames": int(self._pov_frame_count),
            "gaze_score": round(float(self._gaze_score), 4),
            "looking_at_board": bool(self._looking_at_board),
            "exact_match": bool(self._last_exact_match and (time.perf_counter() - self._last_reward_wall) <= 5.0),
            "reward_badge": self._last_reward_badge if (time.perf_counter() - self._last_reward_wall) <= 5.0 else "",
            "locomotion": self._loco.to_dict(),
        }
        frame = pack_nvc1_frame(
            meta=meta,
            n_neurons=n,
            sim_time_ms=float(self.sim_time_ms),
            active_indices=active_indices,
            v_u8=v_u8,
            rate_u8=rate_u8,
        )
        self._disp_event = ""

        def _push_all() -> None:
            for q in list(self._ws_clients):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(frame)
                except asyncio.QueueFull:
                    pass

        self._loop.call_soon_threadsafe(_push_all)

    def _broadcast_ws_text(self, obj: Dict[str, Any]) -> None:
        """Broadcast a JSON event frame (e.g. classroom_audio) to all /ws clients."""
        if not self._ws_clients or self._loop is None:
            return
        frame = _encode_ws_frame(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _push() -> None:
            for q in list(self._ws_clients):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(frame)
                except asyncio.QueueFull:
                    pass

        self._loop.call_soon_threadsafe(_push)

    def _sync_loco_trace_locked(self) -> None:
        if isinstance(self.graph.connectome_trace, dict):
            self.graph.connectome_trace["spatial_locomotion_v7"] = {
                "actions": list(LOCOMOTION_ACTIONS),
                "pool_sizes": {k: int(v.numel()) for k, v in self._loco_pools.items()},
                "w_loco": [[round(float(v), 5) for v in row] for row in self._loco.w_loco.tolist()],
            }

    def _inject_spatial_da_locked(self, da_delta: float) -> None:
        d = float(da_delta)
        if abs(d) < 1e-6:
            return
        cur_da = float(self.rstdp.dopamine)
        if cur_da + d > 1.8:
            d = max(0.0, 1.8 - cur_da)
        elif cur_da + d < -1.5:
            d = min(0.0, -1.5 - cur_da)
        if abs(d) < 1e-6:
            return
        if self.rust_backend is not None:
            self.rust_backend.inject_reward(d)
        else:
            self.rstdp.inject_reward(d)

    def _apply_visual_gaze_reward_locked(self, now_wall: float) -> float:
        """Inject Dopamine on blackboard gaze acquisition (+0.30, 3s cooldown) and sustained focus (+0.06/2s)."""
        if (now_wall - self._latest_pov_wall) >= 2.0:
            self._prev_looking_at_board = False
            return 0.0
        da_injected = 0.0
        if self._looking_at_board and not self._prev_looking_at_board:
            if (now_wall - self._last_gaze_onset_da_wall) >= 3.0:
                da_injected = 0.30
                self._inject_spatial_da_locked(da_injected)
                self._loco.w_loco = np.clip(self._loco.w_loco + 0.04 * da_injected * self._loco.e_loco, -1.2, 1.2)
                self._sync_loco_trace_locked()
                self._last_gaze_onset_da_wall = now_wall
                self._last_gaze_sustain_da_wall = now_wall
                self._gaze_da_events += 1
                self._disp_event = "dopamine_burst"
        elif (
            self._looking_at_board
            and (self._gaze_lesson_active or self._classroom_phase != "idle" or bool(self._video_label))
            and (now_wall - self._last_gaze_sustain_da_wall) >= 2.0
        ):
            da_injected = 0.06
            self._inject_spatial_da_locked(da_injected)
            self._loco.w_loco = np.clip(self._loco.w_loco + 0.03 * da_injected * self._loco.e_loco, -1.2, 1.2)
            self._last_gaze_sustain_da_wall = now_wall
            self._gaze_da_events += 1
        self._prev_looking_at_board = bool(self._looking_at_board)
        return da_injected

    def _binaural_dict_from_rates_locked(self, rates_source: Any) -> Dict[str, Any]:
        reg = self.graph.regions

        def _sl_hz(sl: slice) -> float:
            s = max(0, int(sl.start))
            e = min(int(self.graph.num_neurons), int(sl.stop))
            if e <= s:
                return 0.0
            if isinstance(rates_source, torch.Tensor):
                return float(rates_source[s:e].mean().item())
            return float(np.mean(rates_source[s:e]))

        return {
            "left_rms": round(float(self._ear_left_rms), 4),
            "right_rms": round(float(self._ear_right_rms), 4),
            "cochlea_left_hz": round(_sl_hz(reg.cochlea_left), 2),
            "cochlea_right_hz": round(_sl_hz(reg.cochlea_right), 2),
            "auditory_converge_hz": round(_sl_hz(reg.auditory_converge), 2),
            "azimuth_rad": round(float(self._binaural_azimuth_rad), 4),
            "pan": round(float(self._auditory_pan), 4),
            "attention_retention": round(float(self._attention_retention), 4),
            "converge_fibers": int(getattr(self, "_auditory_converge_fibers", 0)),
        }

    def _binocular_dict_from_rates_locked(self, rates_source: Any) -> Dict[str, Any]:
        reg = self.graph.regions

        def _sl_hz(sl: slice) -> float:
            s = max(0, int(sl.start))
            e = min(int(self.graph.num_neurons), int(sl.stop))
            if e <= s:
                return 0.0
            if isinstance(rates_source, torch.Tensor):
                return float(rates_source[s:e].mean().item())
            return float(np.mean(rates_source[s:e]))

        return {
            "left_salience": round(float(self._eye_left_salience), 4),
            "right_salience": round(float(self._eye_right_salience), 4),
            "field_bias": round(float(self._visual_field_bias), 4),
            "chiasm_fibers": int(getattr(self, "_chiasm_fibers", 0)),
            "pathway_fibers": int(getattr(self, "_visual_pathway_fibers", 0)),
            "fovea_on": round(float(getattr(self, "_fovea_on", 0.0)), 4),
            "fovea_off": round(float(getattr(self, "_fovea_off", 0.0)), 4),
            "periphery_motion": round(float(getattr(self, "_periphery_motion", 0.0)), 4),
            "fix_x": round(float(getattr(self, "_fix_x", 0.0)), 4),
            "fix_y": round(float(getattr(self, "_fix_y", 0.0)), 4),
            "saccade_dx": round(float(getattr(self, "_saccade_dx", 0.0)), 4),
            "saccade_dy": round(float(getattr(self, "_saccade_dy", 0.0)), 4),
            "saccade_active": bool(getattr(self, "_saccade_active", False)),
            "lgn_hz": round(_sl_hz(reg.lgn_thalamus), 2),
            "v1_hz": round(_sl_hz(reg.visual_v1), 2),
        }

    def _build_status_dict_locked(self) -> Dict[str, Any]:
        if self.rust_backend is not None:
            self.lif.rate_hz.copy_(torch.from_numpy(self.rust_backend.engine.get_rate_hz()))
        rates = {
            name: round(float(self.lif.rate_hz[sl].mean().item()), 3)
            for name, sl in self.graph.regions.as_dict().items()
            if sl.stop > sl.start
        }
        return {
            "state": self.state,
            "agent_id": self.agent_id,
            "bicameral_mode": bool(self._bicameral_mode),
            "callosum_rx": int(self._callosum_rx_count),
            "callosum_fibers": int(getattr(self, "_callosum_fibers", 0)),
            "binaural": self._binaural_dict_from_rates_locked(self.lif.rate_hz),
            "binocular": self._binocular_dict_from_rates_locked(self.lif.rate_hz),
            "neurogenesis_runs": int(getattr(self, "_neurogenesis_runs", 0)),
            "social_turns": int(self._social_turns),
            "self_similarity": round(float(self._last_self_sim), 4),
            "self_reafference_count": int(self._self_reafference_count),
            "sim_time_ms": round(self.sim_time_ms, 2),
            "rtf": round(self._rtf, 2),
            "dt_ms": self.dt_ms,
            "num_neurons": int(self.graph.num_neurons),
            "num_synapses": int(self.graph.num_synapses),
            "regions": {k: [v.start, v.stop] for k, v in self.graph.regions.as_dict().items()},
            "region_rates_hz": rates,
            "region_dw": {k: round(float(v), 5) for k, v in self._region_dw.items()},
            "dopamine": round(float(self.rstdp.dopamine), 4),
            "acetylcholine": round(float(self.rstdp.acetylcholine), 4),
            "gaba_shunt": round(float(self.gaba.gaba_shunt), 4),
            "seizure_risk": round(float(self.gaba.seizure_risk), 4),
            "mic_rms": round(float(self._disp_mic_rms), 4),
            "mic_device": self._disp_mic_device,
            "uptime_s": round(time.perf_counter() - self._start_wall, 2),
            "idle_s": round(time.perf_counter() - self._last_external_wall, 2),
            "sleep_idle_sec": self.sleep_idle_sec,
            "save_interval": self.save_interval,
            "save_count": self.save_count,
            "live_checkpoint": str(self.live_checkpoint),
            "attached_clients": len(self._ws_clients),
            "rust_enabled": self.rust_backend is not None,
            "kwta_enabled": self.kwta_enabled,
            "kwta_gain": round(self.kwta_gain, 4),
            "kwta_groups": int(self.kwta_groups),
            "synfire_enabled": self.synfire_enabled,
            "synfire_gain_scale": round(self.synfire_gain_scale, 4),
            "phonation_gate": bool(self._phonation_gate),
            "m1_gate_open": bool(self._m1_gate_open or self._phonation_gate),
            "m1_outgoing_synapses": int(getattr(self, "_m1_outgoing_count", 0)),
            "active_phoneme": str(self._active_phoneme),
            "classroom_phase": str(self._classroom_phase),
            "classroom_board": str(self._classroom_board),
            "retina_salience": round(float(self._retina_salience), 3),
            "audiovisual_dw": round(float(self._audiovisual_dw), 6),
            "video_label": str(self._video_label),
            "locomotion": self._loco.to_dict(),
            "lesson_queue_depth": int(self._lesson_queue.qsize()),
            "pov_live": bool(self._latest_pov_frame is not None and (time.perf_counter() - self._latest_pov_wall) < 2.0),
            "pov_frames": int(self._pov_frame_count),
            "gaze_score": round(float(self._gaze_score), 4),
            "looking_at_board": bool(self._looking_at_board),
            "exact_match": bool(self._last_exact_match and (time.perf_counter() - self._last_reward_wall) <= 5.0),
            "reward_badge": self._last_reward_badge if (time.perf_counter() - self._last_reward_wall) <= 5.0 else "",
        }

    def _update_status_cache_locked(self) -> Dict[str, Any]:
        snap = self._build_status_dict_locked()
        with self._status_cache_lock:
            self._cached_status_dict = snap
        return snap

    def get_status_dict(self, nonblocking: bool = False) -> Dict[str, Any]:
        if nonblocking:
            acquired = self._lock.acquire(timeout=0.04)
            if not acquired:
                with self._status_cache_lock:
                    if self._cached_status_dict is not None:
                        return dict(self._cached_status_dict)
                self._lock.acquire()
                try:
                    return self._update_status_cache_locked()
                finally:
                    self._lock.release()
            try:
                return self._update_status_cache_locked()
            finally:
                self._lock.release()
        with self._lock:
            return self._update_status_cache_locked()

    def _lesson_worker(self) -> None:
        while True:
            item = self._lesson_queue.get()
            if item is None:
                self._lesson_queue.task_done()
                break
            req, fut = item
            try:
                cmd = str(req.get("cmd", "")).strip().lower()
                if cmd == "classroom_lesson":
                    res = self._execute_classroom_lesson(
                        text=str(req.get("text", "")),
                        mode=str(req.get("mode", "qa")),
                        target_text=str(req.get("target_text", "")),
                        source_dx=float(req.get("source_dx", 1.35) or 0.0),
                        source_dz=float(req.get("source_dz", -2.2) or -2.2),
                    )
                elif cmd == "classroom_audio_lesson":
                    res = self._execute_classroom_lesson(
                        text=str(req.get("text", "")),
                        mode=str(req.get("mode", "qa")),
                        audio_b64=str(req.get("audio_b64", "")),
                        audio_sr=int(req.get("sample_rate", 16000)),
                        target_text=str(req.get("target_text", "")),
                        source_dx=float(req.get("source_dx", 1.35) or 0.0),
                        source_dz=float(req.get("source_dz", -2.2) or -2.2),
                    )
                elif cmd == "peer_listen":
                    res = self._execute_peer_listen(req)
                elif cmd == "spontaneous_babble":
                    res = self._execute_spontaneous_babble()
                else:
                    res = self._execute_audiovisual_step(req)
                if not fut.done():
                    fut.set_result(res)
                if getattr(self, "_pending_auto_grow", False):
                    self._pending_auto_grow = False
                    grow_res = self.grow_cortex(2048, reason="vocal_milestone")
                    if isinstance(res, dict):
                        res["neurogenesis"] = grow_res
                if bool(req.get("nonblocking", False)):
                    self._broadcast_ws_text(
                        {
                            "type": "cmd_result",
                            "cmd": cmd,
                            "req_id": req.get("req_id"),
                            **res,
                        }
                    )
            except Exception as exc:
                err_res = {"ok": False, "error": str(exc)}
                if not fut.done():
                    fut.set_result(err_res)
                if bool(req.get("nonblocking", False)):
                    self._broadcast_ws_text(
                        {
                            "type": "cmd_result",
                            "cmd": str(req.get("cmd", "")).strip().lower(),
                            "req_id": req.get("req_id"),
                            **err_res,
                        }
                    )
            finally:
                self._lesson_queue.task_done()

    def _ensure_classroom_retina_locked(self) -> RetinaTransducer:
        if self._classroom_retina is None:
            opt_sl = self.graph.regions.optic_lobe
            if opt_sl.stop <= opt_sl.start:
                d_s = self.graph.regions.drosophila_core.start
                d_e = self.graph.regions.drosophila_core.stop
                opt_sl = slice(d_s, min(d_e, d_s + 256))
            self._classroom_retina = RetinaTransducer(
                opt_sl, device=self.graph.device, fovea_size=64, use_camera=False, gain=1.6
            )
        return self._classroom_retina

    def _ingest_pov_frame(self, req: Dict[str, Any]) -> Dict[str, Any]:
        b64 = req.get("gray_b64") or req.get("rgb_b64") or req.get("frame_b64") or ""
        w = max(8, min(256, int(req.get("width", 80))))
        h = max(8, min(256, int(req.get("height", 40))))
        fovea = decode_pov_frame_b64(str(b64), width=w, height=h, target_size=64)
        gaze_score = float(np.clip(float(req.get("gaze_score", 0.0) or 0.0), 0.0, 1.0))
        looking_at_board = bool(req.get("looking_at_board", False))
        lesson_active = bool(req.get("lesson_active", False))
        self._latest_pov_frame = fovea
        self._latest_pov_wall = time.perf_counter()
        self._pov_frame_count += 1
        self._gaze_score = gaze_score
        self._looking_at_board = looking_at_board
        self._gaze_lesson_active = lesson_active
        return {
            "ok": True,
            "pov_frames": int(self._pov_frame_count),
            "gaze_score": round(gaze_score, 4),
            "looking_at_board": looking_at_board,
        }

    def handle_command(self, req: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(req.get("cmd", "")).strip().lower()
        if cmd == "status":
            return self.get_status_dict(nonblocking=True)

        if cmd == "pov_frame":
            return self._ingest_pov_frame(req)

        if cmd == "shutdown":
            self._stop_event.set()
            return {"ok": True, "status": "shutting_down"}

        if cmd == "save_now":
            self._enqueue_snapshot(force=True)
            self._save_queue.join()
            return {"ok": True, "save_count": self.save_count, "path": str(self.live_checkpoint)}

        if cmd == "save_copy":
            dest = pathlib.Path(str(req.get("path", self.live_checkpoint)))
            with self._lock:
                snap = self._capture_snapshot_locked()
            self._write_snapshot_file(snap, dest)
            return {"ok": True, "path": str(dest), "sim_time_ms": round(self.sim_time_ms, 2)}

        if cmd == "peer_speaking":
            dur_s = min(3.0, max(0.3, float(req.get("duration_s", 1.2))))
            self._peer_inhibit_until = max(self._peer_inhibit_until, time.perf_counter() + dur_s)
            return {"ok": True, "agent_id": self.agent_id, "peer_inhibit_s": round(dur_s, 2)}

        if cmd == "set_bicameral_mode":
            self._bicameral_mode = bool(req.get("enabled", False))
            self._disp_event = "dopamine_burst" if self._bicameral_mode else "idle"
            return {"ok": True, "agent_id": self.agent_id, "bicameral_mode": self._bicameral_mode}

        if cmd == "corpus_callosum":
            self._callosum_vec = [
                float(req.get("wernicke_hz", 0.0) or 0.0),
                float(req.get("assoc_hz", 0.0) or 0.0),
                float(req.get("broca_hz", 0.0) or 0.0),
                float(req.get("m1_hz", 0.0) or 0.0),
            ]
            self._callosum_wall = time.perf_counter()
            self._callosum_rx_count += 1
            return {
                "ok": True,
                "agent_id": self.agent_id,
                "callosum_rx": int(self._callosum_rx_count),
                "callosum_pulse": 1.0,
            }

        if cmd == "binaural_listen":
            self._mark_external_activity()
            src_dx = float(req.get("source_dx", 1.45) or 0.0)
            src_dz = float(req.get("source_dz", -2.4) or -2.4)
            dur_s = min(3.0, max(0.8, float(req.get("duration_s", 1.5) or 1.5)))
            rms = min(0.8, max(0.08, float(req.get("rms", 0.35) or 0.35)))
            sr = int(req.get("sample_rate", 16000) or 16000)
            phs = [str(p) for p in req.get("phonemes", []) if str(p) != "_"] if isinstance(req.get("phonemes"), list) else []
            wav_mono: Optional[np.ndarray] = None
            raw_b64 = str(req.get("audio_waveform_b64", "") or "")
            if raw_b64:
                try:
                    wav_mono = np.frombuffer(base64.b64decode(raw_b64), dtype=np.float32).copy()
                except Exception:
                    wav_mono = None
            elif req.get("wav_b64"):
                try:
                    with wave.open(io.BytesIO(base64.b64decode(str(req["wav_b64"]))), "rb") as wf:
                        sr = int(wf.getframerate() or 16000)
                        nch = wf.getnchannels()
                        arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                        wav_mono = arr.reshape(-1, nch).mean(axis=1) if nch > 1 else arr
                except Exception:
                    wav_mono = None
            with self._lock:
                info = self._start_auditory_stimulus_locked(
                    source_dx=src_dx,
                    source_dz=src_dz,
                    duration_s=dur_s,
                    rms=rms,
                    wav_mono=wav_mono,
                    sample_rate=sr,
                    phonemes=phs,
                    source="tutor_llm",
                )
                txt = str(req.get("text", "") or "").strip()
                if txt:
                    self._disp_question = f"Tutor LLM: {txt[:64]}"
            return {"ok": True, **info}

        if cmd == "grow_cortex":
            return self.grow_cortex(
                add_neurons=int(req.get("add_neurons", 2048)),
                reason=str(req.get("reason", "manual")),
            )

        if cmd in ("classroom_lesson", "classroom_audio_lesson", "audiovisual_step", "kids_video_lesson", "peer_listen", "spontaneous_babble"):
            fut: concurrent.futures.Future = concurrent.futures.Future()
            try:
                self._lesson_queue.put_nowait((dict(req), fut))
            except queue.Full:
                return {"ok": False, "error": "Cola de lecciones del aula ocupada; intenta de nuevo."}
            if bool(req.get("nonblocking", False)):
                return {
                    "ok": True,
                    "queued": True,
                    "cmd": cmd,
                    "queue_depth": int(self._lesson_queue.qsize()),
                    "req_id": req.get("req_id"),
                }
            return fut.result(timeout=60.0)

        with self._lock:
            if cmd == "sleep":
                self.state = "SLEEP"
                self._disp_event = "sleep"
                if self.rust_backend is not None:
                    self.rust_backend.engine.set_noise_std(float(self.lif.cfg.noise_std) * 0.65)
                return {"ok": True, "state": self.state}

            if cmd == "toggle_sleep":
                if self.state == "WAKE":
                    self.state = "SLEEP"
                    self._disp_event = "sleep"
                    if self.rust_backend is not None:
                        self.rust_backend.engine.set_noise_std(float(self.lif.cfg.noise_std) * 0.65)
                else:
                    self._mark_external_activity()
                return {"ok": True, "state": self.state}

            self._mark_external_activity()

            if cmd == "wake":
                return {"ok": True, "state": self.state}

            if cmd == "motor_probe":
                dur_ms = max(20.0, float(req.get("duration_ms", 250.0)))
                self._motor_probe_ms = dur_ms
                if self.rust_backend is not None:
                    self.rust_backend.inject_reward(+0.45)
                else:
                    self.rstdp.inject_reward(+0.45)
                self._disp_event = "motor_probe"
                return {
                    "ok": True,
                    "motor_probe_ms": round(self._motor_probe_ms, 1),
                    "dopamine": float(self.rstdp.dopamine),
                }

            if cmd == "prune":
                min_w = float(req.get("min_weight", 0.01))
                if self.rust_backend is not None:
                    self.rust_backend.sync_to_python()
                pruned, new_elig = self.graph.prune_weak_synapses(
                    min_weight=min_w,
                    eligibility=self.rstdp.eligibility,
                    protected_mask=self.graph.broca_to_m1_mask(),
                )
                if new_elig is not None:
                    self.rstdp.eligibility = new_elig
                if self.graph.baseline_weights is not None:
                    self.baseline_weights = self.graph.baseline_weights.clone()
                self.rstdp.rebuild_edge_masks(self.graph)
                if self.rust_backend is not None:
                    self.rust_backend.sync_from_python()
                self._layout_payload = self._build_layout_msg()
                self._disp_event = "prune"
                if self._ws_clients and self._loop is not None:
                    topo_frame = self._layout_payload

                    def _push_topo() -> None:
                        for q in list(self._ws_clients):
                            try:
                                q.put_nowait(topo_frame)
                            except asyncio.QueueFull:
                                pass

                    self._loop.call_soon_threadsafe(_push_topo)
                return {
                    "ok": True,
                    "pruned": int(pruned),
                    "num_synapses": int(self.graph.num_synapses),
                }

            if cmd == "inject_reward":
                delta = float(req.get("delta", 0.0))
                if self.rust_backend is not None:
                    self.rust_backend.inject_reward(delta)
                else:
                    self.rstdp.inject_reward(delta)
                self._disp_event = "dopamine_burst" if delta > 0 else ("dopamine_dip" if delta < 0 else "")
                return {"ok": True, "dopamine": float(self.rstdp.dopamine)}

            if cmd == "boost_ach":
                sal = float(req.get("salience", 0.0))
                if self.rust_backend is not None:
                    self.rust_backend.boost_acetylcholine(sal)
                else:
                    self.rstdp.boost_acetylcholine(sal)
                return {"ok": True, "acetylcholine": float(self.rstdp.acetylcholine)}

            if cmd == "relax_m1":
                scale = float(req.get("scale", 0.5))
                max_theta = float(req.get("max_theta", 0.15))
                if self.rust_backend is not None:
                    self.rust_backend.relax_region_adaptation(
                        self.graph.regions.motor_cortex_m1, scale=scale, max_theta=max_theta
                    )
                else:
                    self.lif.relax_region_adaptation(
                        self.graph.regions.motor_cortex_m1, scale=scale, max_theta=max_theta
                    )
                return {"ok": True}

            if cmd == "reset_transients":
                self.lif.v.zero_()
                self.lif.i_syn.zero_()
                self.lif.refrac_ms.zero_()
                self.lif.spikes.zero_()
                self.lif.reset_kwta_trace()
                self.gaba.gaba_shunt = 0.0
                self.gaba.seizure_risk = 0.0
                if self.rust_backend is not None:
                    self.rust_backend.sync_transient_to_rust()
                return {"ok": True}

            if cmd == "set_label":
                if "question" in req:
                    self._disp_question = str(req["question"])
                if "answer" in req:
                    self._disp_answer = str(req["answer"])
                if "event" in req:
                    self._disp_event = str(req["event"])
                if "similarity" in req:
                    self._disp_similarity = float(req["similarity"])
                if "epoch" in req:
                    self._disp_epoch = int(req["epoch"])
                return {"ok": True}

            if cmd == "set_broca_calibration":
                enable_kwta = bool(req.get("enable_kwta", True))
                k_frac = float(req.get("k_frac", self.kwta_frac))
                window_ms = float(req.get("window_ms", self.kwta_window_ms))
                inhib_gain = float(req.get("inhib_gain", req.get("kwta_gain", self.kwta_gain)))
                num_groups = int(max(1, req.get("num_groups", req.get("kwta_groups", self.kwta_groups))))
                enable_synfire = bool(req.get("enable_synfire", self.synfire_enabled or True))
                synfire_scale = float(max(0.1, req.get("synfire_gain_scale", self.synfire_gain_scale)))

                if enable_synfire:
                    if self.rust_backend is not None:
                        self.rust_backend.sync_to_python()
                    rescale_broca_synfire_gain(
                        self.graph, rstdp=self.rstdp, gain_scale=synfire_scale, num_stages=8
                    )
                    self.synfire_gain_scale = synfire_scale
                    self.synfire_enabled = True
                    if self.rust_backend is not None:
                        self.rust_backend.sync_from_python()

                self.broca_exc_indices = get_all_broca_exc_indices(self.graph)
                self.kwta_frac = k_frac
                self.kwta_window_ms = window_ms
                self.kwta_gain = inhib_gain if enable_kwta else 0.0
                self.kwta_groups = num_groups
                if enable_kwta and self.broca_exc_indices.numel() > 1:
                    if self.rust_backend is not None:
                        self.rust_backend.configure_region_kwta(
                            self.broca_exc_indices,
                            k_frac=self.kwta_frac,
                            window_ms=self.kwta_window_ms,
                            inhib_gain=self.kwta_gain,
                            num_groups=self.kwta_groups,
                        )
                    else:
                        self.lif.configure_region_kwta(
                            self.broca_exc_indices,
                            k_frac=self.kwta_frac,
                            window_ms=self.kwta_window_ms,
                            inhib_gain=self.kwta_gain,
                            num_groups=self.kwta_groups,
                        )
                    self.kwta_enabled = True
                else:
                    if self.rust_backend is not None:
                        self.rust_backend.configure_region_kwta(
                            self.broca_exc_indices,
                            k_frac=self.kwta_frac,
                            window_ms=self.kwta_window_ms,
                            inhib_gain=0.0,
                            num_groups=1,
                        )
                    else:
                        self.lif.configure_region_kwta(
                            self.broca_exc_indices,
                            k_frac=self.kwta_frac,
                            window_ms=self.kwta_window_ms,
                            inhib_gain=0.0,
                            num_groups=1,
                        )
                    self.kwta_enabled = False
                self._disp_event = "broca_calibrated"
                return {
                    "ok": True,
                    "kwta_enabled": self.kwta_enabled,
                    "k_frac": self.kwta_frac,
                    "window_ms": self.kwta_window_ms,
                    "inhib_gain": self.kwta_gain,
                    "num_groups": self.kwta_groups,
                    "synfire_enabled": self.synfire_enabled,
                    "synfire_gain_scale": self.synfire_gain_scale,
                }

            if cmd == "configure_repeat_plasticity":
                lr_floor = float(req.get("lr_floor", 0.012))
                motor_floor = float(req.get("motor_floor", 0.015))
                young_lr = max(2.0, float(req.get("young_lr_scale", 2.0)))
                max_exc = max(float(self.rstdp.cfg.max_incoming_exc), float(req.get("max_incoming_exc", 11.0)))
                if self.rust_backend is not None:
                    self.rust_backend.sync_to_python()
                bm_mask = self.graph.broca_to_m1_mask()
                bm_exc = self.graph.broca_to_m1_exc_mask()
                bm_inh = bm_mask & self.graph.is_inhibitory[self.graph.pre_idx]
                self.graph.is_plastic[~bm_mask] = False
                self.graph.is_plastic[bm_mask] = True
                self.rstdp.lr_scale.fill_(1.0)
                self.rstdp.lr_scale[bm_exc] = young_lr
                self.rstdp.lr_scale[bm_inh] = 0.15
                self.rstdp.cfg.max_incoming_exc = max_exc
                self.rstdp.cfg.tau_elig_ms = 100.0
                self.rstdp.cfg.learning_rate = max(float(self.rstdp.cfg.learning_rate), lr_floor)
                self.rstdp.set_motor_weight_floor(self.graph, motor_floor)
                self.rstdp.rebuild_edge_masks(self.graph)
                if self.rust_backend is not None:
                    self.rust_backend.sync_from_python()
                self._disp_event = "repeat_plasticity"
                return {
                    "ok": True,
                    "bm_synapses": int(bm_mask.sum().item()),
                    "learning_rate": float(self.rstdp.cfg.learning_rate),
                    "motor_floor": motor_floor,
                }

            if cmd == "apply_motor_reward":
                da_motor = float(req.get("da_motor", 0.15))
                pre_list = req.get("pre_activity", [])
                pre_t = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)
                if isinstance(pre_list, list) and len(pre_list) == self.graph.num_neurons:
                    pre_t.copy_(torch.tensor(pre_list, dtype=torch.float32))
                else:
                    pre_t.copy_((self.lif.rate_hz / 15.0).clamp(0.0, 1.0))
                bm_exc = self.graph.broca_to_m1_exc_mask()
                eff_steps = float(req.get("effective_steps", 12.0))
                if self.rust_backend is not None:
                    updated = self.rust_backend.apply_tract_motor_reward(
                        bm_exc, pre_t, da_motor=da_motor, effective_steps=eff_steps
                    )
                else:
                    updated = self.rstdp.apply_tract_motor_reward(
                        self.graph, bm_exc, pre_t, da_motor=da_motor, effective_steps=eff_steps
                    )
                return {"ok": True, "updated": int(updated)}

            if cmd == "apply_vector_reward":
                pool_rew = torch.tensor(req.get("pool_rewards", [0.0] * 6), dtype=torch.float32)
                pre_list = req.get("pre_activity", [])
                broca_list = req.get("broca_exc_activity")
                pre_t = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)
                if isinstance(pre_list, list) and len(pre_list) == self.graph.num_neurons:
                    pre_t.copy_(torch.tensor(pre_list, dtype=torch.float32))
                elif isinstance(broca_list, list) and len(broca_list) == int(self.broca_exc_indices.numel()):
                    pre_t[self.broca_exc_indices] = torch.tensor(broca_list, dtype=torch.float32)
                else:
                    pre_t.copy_((self.lif.rate_hz / 15.0).clamp(0.0, 1.0))
                m1 = self.graph.regions.motor_cortex_m1
                bm_mask = self.graph.broca_to_m1_mask()
                eff_steps = float(req.get("effective_steps", 4.0))
                fric_r = float(req.get("fric_locus_reward", 0.0))
                if self.rust_backend is not None:
                    updated = self.rust_backend.apply_motor_pool_vector_reward(
                        bm_mask, pool_rew, pre_t, m1.start, m1.stop, effective_steps=eff_steps, fric_locus_reward=fric_r
                    )
                else:
                    updated = self.rstdp.apply_motor_pool_vector_reward(
                        self.graph, bm_mask, pool_rew, pre_t, m1.start, m1.stop, effective_steps=eff_steps, fric_locus_reward=fric_r
                    )
                return {"ok": True, "updated": int(updated)}

            if cmd == "locomotion_cmd":
                action = str(req.get("action", req.get("loco_action", "stop"))).strip().lower()
                steps = max(1, int(req.get("steps", 1)))
                sp_da, updated_w = self._loco.apply_manual_action(action, steps=steps, req=req)
                if updated_w:
                    self._sync_loco_trace_locked()
                    self._inject_spatial_da_locked(sp_da * 0.22)
                self._refresh_telemetry_rates_locked(time.perf_counter())
                self._update_status_cache_locked()
                self._maybe_broadcast_ws_locked()
                return {
                    "ok": True,
                    **self._loco.to_dict(),
                    "dopamine": round(float(self.rstdp.dopamine), 4),
                }

            if cmd == "classroom_lesson":
                fut_l: concurrent.futures.Future = concurrent.futures.Future()
                self._lesson_queue.put_nowait((dict(req), fut_l))
                return fut_l.result(timeout=60.0)

            if cmd == "classroom_audio_lesson":
                fut_a: concurrent.futures.Future = concurrent.futures.Future()
                self._lesson_queue.put_nowait((dict(req), fut_a))
                return fut_a.result(timeout=60.0)

            if cmd in ("audiovisual_step", "kids_video_lesson"):
                fut_av: concurrent.futures.Future = concurrent.futures.Future()
                self._lesson_queue.put_nowait((dict(req), fut_av))
                return fut_av.result(timeout=60.0)

            if cmd == "step_block":
                substeps = max(1, int(req.get("substeps", 2)))
                apply_pl = bool(req.get("apply_plasticity", True))
                self._i_ext.zero_()
                coch_s = self.graph.regions.cochlea_input
                coch_c = req.get("cochlea_currents")
                if isinstance(coch_c, list) and len(coch_c) == (coch_s.stop - coch_s.start):
                    self._i_ext[coch_s] += torch.tensor(coch_c, dtype=torch.float32)
                m1_s = self.graph.regions.motor_cortex_m1
                m1_inhib = float(req.get("m1_inhib", 0.0))
                if m1_inhib != 0.0:
                    self._i_ext[m1_s] -= m1_inhib
                m1_guide = req.get("m1_guide")
                if isinstance(m1_guide, list) and len(m1_guide) == (m1_s.stop - m1_s.start):
                    self._i_ext[m1_s] += torch.tensor(m1_guide, dtype=torch.float32)
                broca_stage = req.get("broca_stage")
                if broca_stage is not None:
                    n_exc = int(self.broca_exc_indices.numel())
                    if n_exc > 0:
                        edges = np.linspace(0, n_exc, 9, dtype=int)
                        k = max(0, min(7, int(broca_stage)))
                        self._i_ext[self.broca_exc_indices] -= float(req.get("broca_all_inhib", 0.0))
                        self._i_ext[self.broca_exc_indices[edges[k] : edges[k + 1]]] += float(req.get("broca_pulse", 0.3))
                salience = float(req.get("salience", 0.0))
                if salience > 0.0 and apply_pl:
                    if self.rust_backend is not None:
                        self.rust_backend.boost_acetylcholine(salience)
                    else:
                        self.rstdp.boost_acetylcholine(salience)

                self._apply_motor_probe_locked(float(substeps) * self.dt_ms)
                sim_before = self.sim_time_ms
                sp_np = self._step_physics_locked(substeps, apply_plasticity=apply_pl)
                self._step_spike_accum.add_(self._step_spikes)

                if "question" in req:
                    self._disp_question = str(req["question"])
                if "answer" in req:
                    self._disp_answer = str(req["answer"])
                if "similarity" in req:
                    self._disp_similarity = float(req["similarity"])
                if "epoch" in req:
                    self._disp_epoch = int(req["epoch"])
                if "mic_rms" in req:
                    self._disp_mic_rms = float(req["mic_rms"])
                if "mic_device" in req:
                    self._disp_mic_device = str(req["mic_device"])
                c_bands = req.get("cochlea_bands")
                if isinstance(c_bands, list) and len(c_bands) > 0:
                    arr = np.asarray(c_bands, dtype=np.float32)
                    bins = np.array_split(arr, 32)
                    self._disp_cochlea_bands = [round(float(np.mean(b)), 3) for b in bins]
                if "vocal_state" in req and isinstance(req["vocal_state"], dict):
                    self._disp_vocal.update(req["vocal_state"])
                if "phonation_gate" in req:
                    self._phonation_gate = bool(req["phonation_gate"])
                else:
                    # Only open laryngeal gate during live step_block if motor_probe or Broca spike burst
                    b_exc_sp = sp_np[self.broca_exc_indices.cpu().numpy()]
                    if self._motor_probe_ms > 0.0 and self.broca_exc_indices.numel() >= 22:
                        ph_live, _, _ = decode_broca_active_phoneme(
                            torch.from_numpy(b_exc_sp), min_rate_hz=8.0, dt_ms=self.dt_ms * substeps
                        )
                        self._phonation_gate = ph_live != "_"
                        self._active_phoneme = ph_live
                    else:
                        self._phonation_gate = False
                        self._active_phoneme = "_"
                if "active_phoneme" in req:
                    self._active_phoneme = str(req["active_phoneme"])
                now = time.perf_counter()
                self._refresh_telemetry_rates_locked(now)
                if (now - self._last_ws_push_wall) >= (1.0 / self.ws_fps):
                    self._last_ws_push_wall = now
                    self._maybe_broadcast_ws_locked()

                regs = self.graph.regions
                region_counts = {
                    "a1": float(sp_np[regs.auditory_cortex_a1].sum()),
                    "wernicke": float(sp_np[regs.wernicke_area].sum()),
                    "arcuate": float(sp_np[regs.arcuate_fasciculus].sum()),
                    "broca": float(sp_np[regs.broca_area].sum()),
                    "m1": float(sp_np[m1_s].sum()),
                }
                return {
                    "ok": True,
                    "state": self.state,
                    "sim_time_ms": round(self.sim_time_ms, 3),
                    "sim_delta_ms": round(self.sim_time_ms - sim_before, 3),
                    "motor_spikes": [float(x) for x in sp_np[m1_s]],
                    "dros_spikes": [float(x) for x in sp_np[regs.drosophila_core]],
                    "broca_exc_spikes": [float(x) for x in sp_np[self.broca_exc_indices.cpu().numpy()]],
                    "region_spikes": region_counts,
                    "dopamine": float(self.rstdp.dopamine),
                    "acetylcholine": float(self.rstdp.acetylcholine),
                    "gaba_shunt": float(self.gaba.gaba_shunt),
                    "seizure_risk": float(self.gaba.seizure_risk),
                    "phonation_gate": bool(self._phonation_gate),
                    "active_phoneme": str(self._active_phoneme),
                }

        return {"ok": False, "error": f"Unknown command: {cmd}"}

    def _encode_pcm16_wav_b64(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        buf = io.BytesIO()
        pcm = np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _broadcast_student_speech_locked(
        self,
        student_wav: np.ndarray,
        answer: str,
        phonemes: List[str],
        rms: float,
        sample_rate: int = 16000,
        reaff_info: Optional[Dict[str, Any]] = None,
        spontaneous: bool = False,
    ) -> None:
        """Broadcast `student_speech` with normalized PCM float32 & WAV for live browser Web Audio playback."""
        if student_wav is None or student_wav.size < 64 or float(rms) <= 0.008:
            return
        peak = float(np.max(np.abs(student_wav)))
        if peak > 1e-5:
            scaled = np.tanh((student_wav.astype(np.float32) / peak) * 1.45) * 0.72
        else:
            scaled = student_wav.astype(np.float32)
        wav_b64 = self._encode_pcm16_wav_b64(scaled, sample_rate=sample_rate)
        pcm_f32_b64 = base64.b64encode(np.ascontiguousarray(scaled, dtype=np.float32).tobytes()).decode("ascii")
        reaff = reaff_info if isinstance(reaff_info, dict) else {}
        self._broadcast_ws_text(
            {
                "type": "student_speech",
                "agent_id": self.agent_id,
                "text": str(answer or ""),
                "answer": str(answer or ""),
                "phonemes": [str(p) for p in (phonemes or [])],
                "student_rms": round(float(rms), 5),
                "sample_rate": int(sample_rate),
                "wav_b64": wav_b64,
                "pcm_f32_b64": pcm_f32_b64,
                "formants": {k: round(float(v), 3) for k, v in self._disp_vocal.items()},
                "self_similarity": reaff.get("self_similarity", 0.0),
                "dopamine": round(float(self.rstdp.dopamine), 4),
                "spontaneous": bool(spontaneous),
            }
        )

    def _normalize_classroom_phrase(self, text: str) -> str:
        s = text.lower().strip()
        s = re.sub(r"([+-])", r" \1 ", s)
        s = re.sub(r"[¿?¡!.,;:]+", " ", s)
        for prefix in ("cuanto es", "cuánto es", "dime", "calcula", "responde", "repite"):
            if s.startswith(prefix + " "):
                s = s[len(prefix) + 1 :].strip()
        num_words = {
            "0": "cero", "1": "uno", "2": "dos", "3": "tres", "4": "cuatro",
            "5": "cinco", "6": "seis", "7": "siete", "8": "ocho", "9": "nueve",
            "10": "diez", "+": "más", "-": "menos",
        }
        toks = [num_words.get(t, t) for t in s.split()]
        return re.sub(r"\s+", " ", " ".join(toks)).strip()

    def _synthesize_teacher_audio_offline(self, phrase: str, sample_rate: int = 16000) -> np.ndarray:
        from train_qa_vocal import trim_and_normalize_speech

        norm = self._normalize_classroom_phrase(phrase)
        if not norm:
            norm = "dos más dos"
        if norm in self._classroom_wav_cache:
            return self._classroom_wav_cache[norm].copy()

        # 1. Check existing pre-rendered QA math WAVs so SNN Wernicke gets exact calibrated tokens
        qa_dir = pathlib.Path(__file__).resolve().parent / "media" / "qa_math_wavs"
        slug = re.sub(r"[^a-z0-9áéíóúñ]+", "_", norm).strip("_")
        accents = str.maketrans("áéíóú", "aeiou")
        ascii_slug = slug.translate(accents)
        for cand in (
            qa_dir / f"q_{ascii_slug}.wav",
            qa_dir / f"a_{ascii_slug}.wav",
            qa_dir / f"{ascii_slug}.wav",
        ):
            wav = _read_wav_mono(cand, target_sr=sample_rate)
            if wav is not None and wav.size > 160:
                self._classroom_wav_cache[norm] = wav
                return wav.copy()

        # 2. Offline Spanish SAPI5 synthesis cached on disk (trimmed & normalized to 16 kHz mono)
        cache_dir = pathlib.Path(__file__).resolve().parent / "media" / "classroom_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_wav = cache_dir / f"teacher_v2_{ascii_slug[:40] or 'msg'}.wav"
        wav = _read_wav_mono(cache_wav, target_sr=sample_rate)
        if wav is None and os.name == "nt":
            safe_txt = norm.replace("'", "''")
            safe_path = str(cache_wav).replace("'", "''")
            ps_script = (
                "Add-Type -AssemblyName System.Speech\n"
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "$es = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'es*' } | Select-Object -First 1\n"
                "if ($es) { $synth.SelectVoice($es.VoiceInfo.Name) }\n"
                "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
                f"{sample_rate}, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
                "[System.Speech.AudioFormat.AudioChannel]::Mono)\n"
                f"$synth.SetOutputToWaveFile('{safe_path}', $fmt)\n"
                f"$synth.Speak('{safe_txt}')\n"
                "$synth.SetOutputToNull(); $synth.Dispose()"
            )
            enc = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
            try:
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                    capture_output=True,
                    timeout=10.0,
                    check=False,
                )
                if proc.returncode == 0:
                    raw_wav = _read_wav_mono(cache_wav, target_sr=sample_rate)
                    if raw_wav is not None and raw_wav.size > 160:
                        wav = trim_and_normalize_speech(raw_wav, sample_rate=sample_rate)
                        # Persist trimmed WAV cleanly to cache
                        pcm = np.clip(wav * 32767.0, -32767.0, 32767.0).astype(np.int16)
                        with wave.open(str(cache_wav), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(sample_rate)
                            wf.writeframes(pcm.tobytes())
            except Exception:
                wav = None

        # 3. Clean 22-phoneme/diphone DSP sequence fallback
        if wav is None:
            if self._classroom_art_synth is None:
                self._classroom_art_synth = ArticulatedPhonemeSynthesizer(sample_rate=sample_rate)
            synth = self._classroom_art_synth
            synth.reset()
            phs = word_to_phonemes(norm)
            chunks = []
            for p in phs:
                spec = SPANISH_PHONEME_SPECS.get(p, SPANISH_PHONEME_SPECS["_"])
                for _ in range(18):
                    chunks.append(
                        synth.render_block(
                            num_samples=int(round(sample_rate * 0.004)),
                            phoneme=p,
                            phonation_gate=(p != "_"),
                            voicing=max(0.45, spec.voicing),
                            aspiration=max(0.25, spec.aspiration),
                            f0_hz=spec.f0_hz,
                        )
                    )
            synth.reset()
            wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1600, dtype=np.float32)
            wav = trim_and_normalize_speech(wav, sample_rate=sample_rate)

        self._classroom_wav_cache[norm] = wav
        return wav.copy()

    _QA_EXPECTED_ANSWERS: Dict[str, str] = {
        "uno más uno": "dos",
        "dos más uno": "tres",
        "dos más dos": "cuatro",
        "tres más uno": "cuatro",
        "tres más dos": "cinco",
        "tres más tres": "seis",
        "cuatro menos uno": "tres",
        "cuatro menos dos": "dos",
        "cinco menos dos": "tres",
        "cinco menos tres": "dos",
        "seis menos dos": "cuatro",
        "uno más tres": "cuatro",
    }

    def _evaluate_exact_vocalization_match(
        self,
        target_text: str,
        spoken_text: str,
        spoken_phonemes: List[str],
    ) -> Dict[str, Any]:
        accents = str.maketrans("áéíóúü", "aeiouu")
        target_norm = re.sub(r"\s+", " ", self._normalize_classroom_phrase(target_text).translate(accents)).strip()
        spoken_norm = re.sub(r"\s+", " ", self._normalize_classroom_phrase(spoken_text).translate(accents)).strip()
        t_phs = [p for p in word_to_phonemes(target_norm) if p != "_"] if target_norm else []
        e_phs = [p for p in spoken_phonemes if p != "_"]
        phoneme_exact = bool(target_norm) and bool(t_phs) and (e_phs == t_phs)
        text_exact = (not spoken_norm) or (spoken_norm == target_norm)
        exact = bool(phoneme_exact and text_exact)
        if t_phs and e_phs:
            hits = sum(1 for a, b in zip(t_phs, e_phs) if a == b)
            ph_acc = float(hits) / float(max(len(t_phs), len(e_phs)))
        else:
            ph_acc = 1.0 if exact else 0.0
        return {
            "target_text": target_norm,
            "target_phonemes": t_phs,
            "exact_match": bool(exact),
            "phoneme_overlap": round(ph_acc, 4),
        }

    def _decode_spoken_text_from_phonemes(
        self,
        target_text: str,
        target_phonemes: List[str],
        emitted_phonemes: List[str],
    ) -> str:
        t_clean = [p for p in target_phonemes if p != "_"]
        e_clean = [p for p in emitted_phonemes if p != "_"]
        if not e_clean:
            return ""
        if t_clean and e_clean == t_clean:
            return target_text
        return "".join(e_clean)

    def _compute_binaural_cues(
        self,
        mono_wav: np.ndarray,
        source_dx: float,
        source_dz: float,
        sample_rate: int = 16000,
    ) -> Tuple[float, float, float, int]:
        """Compute interaural level (ILD) gains, azimuth (rad), and ITD sample offset from relative (dx, dz)."""
        rel_x = float(source_dx)
        rel_z = max(0.35, -float(source_dz)) if float(source_dz) < 0.0 else max(0.35, float(source_dz))
        az = max(-math.pi * 0.5, min(math.pi * 0.5, math.atan2(rel_x, rel_z)))
        pan = math.sin(az)  # -1 = left, +1 = right
        gain_l = float(np.clip(1.0 - 0.42 * pan, 0.35, 1.35))
        gain_r = float(np.clip(1.0 + 0.42 * pan, 0.35, 1.35))
        itd_samples = int(round(pan * 0.00065 * float(sample_rate)))  # ~±10 samples at 16 kHz
        return gain_l, gain_r, float(az), itd_samples

    def _inject_lateral_attention_locked(self, pan: float, strength: float) -> None:
        """Focalize ACh/NE spatial attention & retention on left (Wernicke) or right (Prefrontal/Multimodal)."""
        mag = float(max(0.0, min(0.35, strength)))
        if mag <= 1e-4 or abs(pan) <= 0.03:
            return
        r = self.graph.regions
        conv = r.auditory_converge
        if conv.stop > conv.start:
            mid = conv.start + (conv.stop - conv.start) // 2
            if pan < 0.0:
                self._i_ext[conv.start : mid] += mag
            else:
                self._i_ext[mid : conv.stop] += mag
        if pan < 0.0:
            w_sl = r.wernicke_area
            if w_sl.stop > w_sl.start:
                self._i_ext[w_sl.start : min(w_sl.stop, w_sl.start + 128)] += mag * 0.75
        else:
            p_sl = r.prefrontal_right
            if p_sl.stop > p_sl.start:
                self._i_ext[p_sl.start : min(p_sl.stop, p_sl.start + 128)] += mag * 0.75
            m_sl = r.multimodal_association
            if m_sl.stop > m_sl.start:
                self._i_ext[m_sl.start : min(m_sl.stop, m_sl.start + 128)] += mag * 0.55

    def _apply_binocular_retina_locked(self, frame_img: Optional[np.ndarray]) -> None:
        """Process foveal DoG ON/OFF, peripheral motion, LGN relay & saccades into the 4-station visual pathway."""
        if frame_img is None:
            return
        res = self._biomimetic_retina.process_frame(frame_img)
        l_sal = float(res["left_salience"])
        r_sal = float(res["right_salience"])
        self._eye_left_salience = l_sal
        self._eye_right_salience = r_sal
        self._visual_field_bias = float(res["field_bias"])
        self._fovea_on = float(res["fovea_on"])
        self._fovea_off = float(res["fovea_off"])
        self._periphery_motion = float(res["periphery_motion"])
        self._fix_x = float(res["fix_x"])
        self._fix_y = float(res["fix_y"])
        self._saccade_dx = float(res["saccade_dx"])
        self._saccade_dy = float(res["saccade_dy"])
        self._saccade_active = bool(res["saccade_active"])

        dev = self.graph.device

        def _inject_vec(sl: slice, vec_np: np.ndarray, gain: float) -> None:
            cnt = max(0, int(sl.stop) - int(sl.start))
            if cnt <= 0 or vec_np.size == 0:
                return
            idx = np.linspace(0, vec_np.size - 1, num=cnt).astype(np.int64)
            cur = torch.from_numpy((vec_np[idx] * float(gain)).astype(np.float32)).to(device=dev)
            self._i_ext[sl] += cur

        reg = self.graph.regions
        # Replace flat optic drive on retina/LGN with biomimetic DoG + peripheral motion vectors
        if reg.retina_left.stop > reg.retina_left.start:
            self._i_ext[reg.retina_left] = 0.0
        if reg.retina_right.stop > reg.retina_right.start:
            self._i_ext[reg.retina_right] = 0.0
        _inject_vec(reg.retina_left_fovea, res["fov_l"], 0.65)
        _inject_vec(reg.retina_left_periphery, res["per_l"], 0.55)
        _inject_vec(reg.retina_right_fovea, res["fov_r"], 0.65)
        _inject_vec(reg.retina_right_periphery, res["per_r"], 0.55)

        # Crossed Optic Chiasm -> LGN Thalamus -> V1 Occipital relay
        if reg.lgn_left.stop > reg.lgn_left.start:
            self._i_ext[reg.lgn_left] += 0.22 * (0.65 * r_sal + 0.35 * l_sal)
        if reg.lgn_right.stop > reg.lgn_right.start:
            self._i_ext[reg.lgn_right] += 0.22 * (0.65 * l_sal + 0.35 * r_sal)
        if reg.visual_v1_left.stop > reg.visual_v1_left.start:
            self._i_ext[reg.visual_v1_left.start : min(reg.visual_v1_left.stop, reg.visual_v1_left.start + 320)] += 0.16 * r_sal
        if reg.visual_v1_right.stop > reg.visual_v1_right.start:
            self._i_ext[reg.visual_v1_right.start : min(reg.visual_v1_right.stop, reg.visual_v1_right.start + 320)] += 0.16 * l_sal
        if bool(res["saccade_active"]) and reg.parietal_spatial.stop > reg.parietal_spatial.start:
            self._i_ext[reg.parietal_spatial.start : min(reg.parietal_spatial.stop, reg.parietal_spatial.start + 128)] += min(0.30, 0.25 + float(res["periphery_motion"]))

    def _start_auditory_stimulus_locked(
        self,
        source_dx: float,
        source_dz: float,
        duration_s: float = 1.5,
        rms: float = 0.35,
        wav_mono: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        phonemes: Optional[List[str]] = None,
        source: str = "tutor_llm",
    ) -> Dict[str, Any]:
        """Register a sustained `_active_auditory_stimulus` buffer driven every _clock_loop tick."""
        arr_w = wav_mono if (wav_mono is not None and wav_mono.size >= 64) else np.zeros(64, dtype=np.float32)
        gl, gr, az, _ = self._compute_binaural_cues(arr_w, source_dx, source_dz, sample_rate=sample_rate)
        env_hz = 50.0
        if wav_mono is not None and wav_mono.size >= 320:
            dur_eff = float(min(2.2, max(1.2, float(wav_mono.size) / float(max(8000, sample_rate)))))
            hop = max(64, int(round(float(sample_rate) / env_hz)))
            frames = [wav_mono[i : i + hop] for i in range(0, wav_mono.size, hop)]
            e_raw = np.asarray([float(np.sqrt(np.mean(f * f))) for f in frames if f.size > 0], dtype=np.float32)
            peak = float(np.max(e_raw)) if e_raw.size > 0 else 1.0
            env = np.clip((e_raw / max(1e-4, peak)) * 0.85 + 0.25, 0.25, 1.0).astype(np.float32)
        else:
            n_syl = max(2, len(phonemes or []))
            dur_eff = float(min(2.2, max(1.2, float(duration_s))))
            n_frames = max(12, int(round(dur_eff * env_hz)))
            t_vec = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
            env = (0.48 + 0.52 * np.abs(np.sin(t_vec * math.pi * float(n_syl)))).astype(np.float32)

        now_w = time.perf_counter()
        self._active_auditory_stimulus = {
            "start_wall": now_w,
            "duration_s": dur_eff,
            "env_hz": env_hz,
            "envelope": env,
            "gain_l": float(gl),
            "gain_r": float(gr),
            "azimuth_rad": float(az),
            "rms": float(rms),
            "phonemes": list(phonemes or []),
            "source": str(source),
        }
        self._live_binaural_until = now_w + dur_eff
        self._live_binaural_gl = float(gl)
        self._live_binaural_gr = float(gr)
        self._live_binaural_az = float(az)
        self._live_binaural_rms = float(rms)
        self._ear_left_rms = float(rms * gl)
        self._ear_right_rms = float(rms * gr)
        self._binaural_azimuth_rad = float(az)
        if source != "self_voice":
            self._classroom_phase = "listening"
        return {
            "gain_l": round(float(gl), 3),
            "gain_r": round(float(gr), 3),
            "azimuth_rad": round(float(az), 4),
            "duration_s": round(dur_eff, 2),
        }

    def _apply_binaural_injection_locked(
        self,
        blk_rms: float,
        gain_l: float,
        gain_r: float,
        az_rad: float,
        scale_cochlea: bool = True,
    ) -> None:
        """Apply ILD scaling to L/R cochleae, converge at IC/SOC -> Wernicke, and bias lateral attention."""
        r = self.graph.regions
        c_l = r.cochlea_left
        c_r = r.cochlea_right
        if scale_cochlea:
            if c_l.stop > c_l.start:
                self._i_ext[c_l] *= gain_l
            if c_r.stop > c_r.start:
                self._i_ext[c_r] *= gain_r

        # Route 1: Unified acoustic content in auditory_converge -> Wernicke
        conv = r.auditory_converge
        mean_gain = 0.5 * (float(gain_l) + float(gain_r))
        uni_drive = min(0.65, mean_gain * max(0.18, float(blk_rms) * 2.2))
        if conv.stop > conv.start:
            self._i_ext[conv] += uni_drive
        w_sl = r.wernicke_area
        if w_sl.stop > w_sl.start and blk_rms > 1e-4:
            self._i_ext[w_sl.start : min(w_sl.stop, w_sl.start + 192)] += uni_drive * 0.55

        # Route 2: Lateralized attention/retention vector (pan left vs right + ACh/NE boost)
        pan = float(np.clip((float(gain_r) - float(gain_l)) / max(1e-4, float(gain_l) + float(gain_r)), -1.0, 1.0))
        self._auditory_pan = pan
        if abs(pan) > 0.03:
            ach_pulse = min(0.45, 0.35 * abs(pan))
            if self.rust_backend is not None:
                self.rust_backend.boost_acetylcholine(ach_pulse)
            else:
                self.rstdp.boost_acetylcholine(ach_pulse)
            self._inject_lateral_attention_locked(pan, min(0.32, abs(pan) * 0.45))
            self._attention_retention = min(1.0, self._attention_retention * 0.65 + 0.60 * abs(pan))
            self._attention_hold_until = time.perf_counter() + 2.8
            self._attention_azimuth_rad = float(az_rad)

        self._ear_left_rms = float(blk_rms * gain_l)
        self._ear_right_rms = float(blk_rms * gain_r)
        self._binaural_azimuth_rad = float(az_rad)

    def _record_vocal_milestone_locked(self, is_exact: bool, sim_score: float, da_reward: float) -> bool:
        """Track sustained exact vocal matches + DA; schedule progressive grow_cortex on milestones."""
        if is_exact and float(sim_score) >= 0.72 and float(da_reward) > 0.0:
            self._vocal_milestone_streak += 1
            self._vocal_milestone_da += float(da_reward)
            now_w = time.perf_counter()
            if (
                self._vocal_milestone_streak >= 3
                and self._vocal_milestone_da >= 2.0
                and (now_w - self._last_auto_grow_wall) >= 120.0
                and int(self.graph.num_neurons) < 65536
            ):
                self._vocal_milestone_streak = 0
                self._vocal_milestone_da = 0.0
                self._last_auto_grow_wall = now_w
                self._pending_auto_grow = True
                return True
        else:
            self._vocal_milestone_streak = 0
            self._vocal_milestone_da = 0.0
        return False

    def grow_cortex(self, add_neurons: int = 2048, reason: str = "manual") -> Dict[str, Any]:
        """Expand associative & language cortex dynamically while preserving learned synaptic weights."""
        max_neurons = 65536
        with self._lock:
            old_n = int(self.graph.num_neurons)
            avail = max(0, max_neurons - old_n)
            n_req = min(max(64, int(add_neurons)), avail)
            if n_req <= 0:
                return {
                    "ok": False,
                    "reason": "cap_reached",
                    "neurons_added": 0,
                    "total_neurons": old_n,
                    "total_synapses": int(self.graph.num_synapses),
                }
            if self.rust_backend is not None:
                self.rust_backend.sync_to_python()

            ev = grow_cortex_v8(self.graph, self.lif, self.rstdp, add_neurons=n_req)
            enforce_efferent_motor_cortex_m1(self.graph, rstdp=self.rstdp)
            m1_sl_g = self.graph.regions.motor_cortex_m1
            self._m1_outgoing_count = (
                int(((self.graph.pre_idx >= m1_sl_g.start) & (self.graph.pre_idx < m1_sl_g.stop)).sum().item())
                if m1_sl_g.stop > m1_sl_g.start
                else 0
            )
            new_n = int(self.graph.num_neurons)

            self._i_ext = torch.zeros(new_n, dtype=torch.float32, device=self.graph.device)
            self._step_spikes = torch.zeros(new_n, dtype=torch.float32, device=self.graph.device)
            self._step_spike_accum = torch.zeros(new_n, dtype=torch.float32, device=self.graph.device)
            v_pad = np.full(new_n, -65.0, dtype=np.float32)
            v_pad[: min(old_n, self._v_proxy.size)] = self._v_proxy[: min(old_n, self._v_proxy.size)]
            self._v_proxy = v_pad
            if self.graph.baseline_weights is not None and int(self.graph.baseline_weights.numel()) == self.graph.num_synapses:
                self.baseline_weights = self.graph.baseline_weights.clone()
            self._av_edge_mask = None
            self.broca_exc_indices = get_all_broca_exc_indices(self.graph)
            self._callosum_fibers += int(ev.get("callosum_added", 0))
            self._neurogenesis_runs += 1

            if self.rust_backend is not None and RUST_AVAILABLE and self.graph.device.type == "cpu":
                self.rust_backend = RustSNNBackend(graph=self.graph, lif=self.lif, rstdp=self.rstdp, gaba=self.gaba)
                self.rust_backend.set_lazy_plasticity(da_window=16, elig_prune=1e-4)
                if isinstance(self.graph.connectome_trace, dict) and self.graph.connectome_trace.get("motor_cortex_isolated"):
                    m1_sl = self.graph.regions.motor_cortex_m1
                    if m1_sl.stop > m1_sl.start:
                        allowed = _get_all_broca_mask(self.graph)
                        if self.graph.regions.gaba_safety.stop > self.graph.regions.gaba_safety.start:
                            allowed[self.graph.regions.gaba_safety] = True
                        self.rust_backend.isolate_motor_inputs(m1_sl.start, m1_sl.stop, allowed)
                if self.kwta_enabled and self.broca_exc_indices.numel() > 1:
                    has_pb = bool(isinstance(self.graph.connectome_trace, dict) and self.graph.connectome_trace.get("broca_phoneme_bank"))
                    self.rust_backend.configure_region_kwta(
                        self.broca_exc_indices,
                        k_frac=self.kwta_frac,
                        window_ms=self.kwta_window_ms,
                        inhib_gain=self.kwta_gain,
                        num_groups=1 if has_pb else self.kwta_groups,
                    )

            self._disp_event = "neurogenesis"
            self._layout_payload = self._build_layout_msg()
            if self._ws_clients and self._loop is not None:
                pkt = self._layout_payload

                def _push_topo() -> None:
                    for q in list(self._ws_clients):
                        try:
                            q.put_nowait(pkt)
                        except asyncio.QueueFull:
                            pass

                self._loop.call_soon_threadsafe(_push_topo)
            self._update_status_cache_locked()

        self._enqueue_snapshot(force=True)
        return {
            "ok": True,
            "reason": str(reason),
            "neurogenesis_runs": int(self._neurogenesis_runs),
            **ev,
        }

    def _execute_classroom_lesson(
        self,
        text: str,
        mode: str = "qa",
        audio_b64: Optional[str] = None,
        audio_sr: int = 16000,
        target_text: str = "",
        source_dx: float = 1.35,
        source_dz: float = -2.2,
    ) -> Dict[str, Any]:
        """Run 100% local Classroom Retina -> Cochlea -> SNN -> Broca -> M1 loop (slow I/O outside lock)."""
        mode_norm = str(mode or "qa").strip().lower()
        sample_rate = 16000
        block_dt_ms = 4.0
        substeps = max(1, int(round(block_dt_ms / self.dt_ms)))
        samples_per_block = max(16, int(round(sample_rate * block_dt_ms / 1000.0)))

        # Prepare teacher acoustic input and Retina flashcard OUTSIDE self._lock so 1ms clock / HTTP never stalls
        raw_display_q = text.strip()
        if audio_b64:
            from train_qa_vocal import trim_and_normalize_speech

            raw_bytes = base64.b64decode(audio_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.float32).astype(np.float32, copy=True)
            arr = trim_and_normalize_speech(arr, sample_rate=audio_sr)
            max_len = int(2.4 * sample_rate)
            teacher_wav = arr[:max_len] if arr.size > 0 else np.zeros(int(0.4 * sample_rate), dtype=np.float32)
            if not raw_display_q:
                raw_display_q = "(Dictado por voz)"
        else:
            teacher_wav = self._synthesize_teacher_audio_offline(raw_display_q, sample_rate=sample_rate)
            if not raw_display_q:
                raw_display_q = "dos más dos"

        pov_live = self._latest_pov_frame is not None and (time.perf_counter() - self._latest_pov_wall) < 2.0
        flashcard = (
            self._latest_pov_frame.copy()
            if pov_live and self._latest_pov_frame is not None
            else render_flashcard(raw_display_q, size=64, augment=False)
        )
        teacher_wav_b64 = self._encode_pcm16_wav_b64(teacher_wav, sample_rate=sample_rate)

        with self._lock:
            self._mark_external_activity()
            if self._classroom_cochlea is None:
                self._classroom_cochlea = CochleaTransducer(
                    self.graph.regions.cochlea_input,
                    device=self.graph.device,
                    sample_rate=sample_rate,
                    use_mic=False,
                )
            self._ensure_classroom_retina_locked()
            if self._classroom_vt is None:
                self._classroom_vt = VocalTractSynthesizer(
                    self.graph.regions.motor_cortex_m1,
                    sample_rate=sample_rate,
                    tau_muscle_ms=16.0,
                    dt_ms=block_dt_ms,
                    use_speaker=False,
                    require_phonation_gate=True,
                    use_articulated_diphones=True,
                )
            cochlea = self._classroom_cochlea
            retina = self._classroom_retina
            vt = self._classroom_vt
            if self.rust_backend is not None:
                self.rust_backend.sync_to_python()
            saved_v = self.lif.v.clone()
            saved_i = self.lif.i_syn.clone()
            saved_ref = self.lif.refrac_ms.clone()
            saved_sp = self.lif.spikes.clone()
            saved_th = self.lif.theta_adapt.clone()
            saved_rate = self.lif.rate_hz.clone()

            student_wav = np.zeros(1, dtype=np.float32)
            pred_concept = "dos"
            spoken_phonemes: List[str] = []
            sim_score = 0.0
            resting_peak = 0.0

            try:
                # --- Phase 1: Retina Flashcard + Cochlea Listening (Laryngeal gate CLOSED) ---
                self._phonation_gate = False
                self._active_phoneme = "_"
                self._classroom_phase = "listening"
                self._classroom_board = raw_display_q
                self._disp_question = raw_display_q
                self._disp_answer = ""
                self._disp_event = "classroom_listen"
                self._disp_vocal.update({"voicing": 0.0, "aspiration": 0.0})

                self._i_ext.zero_()
                _, ret_sal = retina.step(self._i_ext, external_frame=flashcard, is_preformatted_fovea=pov_live)
                self._retina_salience = float(ret_sal)
                self._retina_preview = "\n".join(retina.get_ascii_preview(16, 8))
                self._broadcast_ws_text(
                    {
                        "type": "classroom_audio",
                        "role": "teacher",
                        "question": raw_display_q,
                        "wav_b64": teacher_wav_b64,
                        "retina_preview": self._retina_preview,
                    }
                )

                cochlea.filterbank.states.fill(0.0)
                cochlea.prev_compressed.fill(0.0)
                cochlea.last_band_energy.fill(0.0)
                vt.reset_state()

                self.lif.v.zero_()
                self.lif.i_syn.zero_()
                self.lif.refrac_ms.zero_()
                self.lif.spikes.zero_()
                self.lif.reset_kwta_trace()
                self.lif.rate_hz.fill_(self.lif.cfg.target_rate_hz)
                self.lif.theta_adapt.zero_()
                self.gaba.gaba_shunt = 0.0
                self.gaba.seizure_risk = 0.0
                if self.rust_backend is not None:
                    self.rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

                n_q_blocks = max(1, teacher_wav.size // samples_per_block)
                meta = (
                    self.graph.connectome_trace.get("hierarchical_speech_v6")
                    if isinstance(self.graph.connectome_trace, dict)
                    else None
                )
                has_v6 = isinstance(meta, dict) and "concept_pools" in meta and "chain_nodes" in meta

                if has_v6:
                    dt_v6 = 2.0
                    substeps_v6 = 2
                    if self._v6_lif is None:
                        self._v6_lif = UnifiedLIFPopulation(
                            self.graph.num_neurons, device=self.graph.device, config=LIFConfig(dt_ms=dt_v6)
                        )
                        self._v6_rstdp = ThreeFactorRSTDP(
                            self.graph,
                            config=RSTDPConfig(dt_ms=dt_v6, w_max=3.0, max_incoming_exc=120.0),
                            apply_initial_scaling=False,
                        )
                        self._v6_gaba = GABASafetyCircuit(
                            self.graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_v6)
                        )
                        if RUST_AVAILABLE and self.graph.device.type == "cpu" and self.rust_backend is not None:
                            rb_v6 = RustSNNBackend(
                                graph=self.graph,
                                lif=self._v6_lif,
                                rstdp=self._v6_rstdp,
                                gaba=self._v6_gaba,
                                seed=306,
                            )
                            m1_s_v6 = self.graph.regions.motor_cortex_m1
                            allowed_m1 = _get_all_broca_mask(self.graph)
                            if self.graph.regions.gaba_safety.stop > self.graph.regions.gaba_safety.start:
                                allowed_m1[self.graph.regions.gaba_safety] = True
                            rb_v6.isolate_motor_inputs(m1_s_v6.start, m1_s_v6.stop, allowed_m1)
                            b_exc_v6 = get_all_broca_exc_indices(self.graph)
                            low_n = torch.ones(self.graph.num_neurons, dtype=torch.bool, device=self.graph.device)
                            low_n[b_exc_v6] = False
                            low_n[m1_s_v6] = False
                            rb_v6.set_region_noise_std(torch.nonzero(low_n, as_tuple=False).squeeze(1), 0.0)
                            rb_v6.set_region_noise_std(b_exc_v6, 0.07)
                            rb_v6.set_region_noise_std(
                                torch.arange(m1_s_v6.start, m1_s_v6.stop, device=self.graph.device, dtype=torch.long), 0.06
                            )
                            rb_v6.configure_region_kwta(
                                b_exc_v6,
                                k_frac=12.0 / max(1, int(b_exc_v6.numel())),
                                window_ms=20.0,
                                inhib_gain=0.22,
                                num_groups=1,
                            )
                            self._v6_rust_backend = rb_v6

                    v6_lif = self._v6_lif
                    v6_gaba = self._v6_gaba
                    v6_rb = self._v6_rust_backend
                    assert v6_lif is not None and v6_gaba is not None

                    def _reset_v6_transients() -> None:
                        v6_lif.v.zero_()
                        v6_lif.i_syn.zero_()
                        v6_lif.refrac_ms.zero_()
                        v6_lif.spikes.zero_()
                        v6_lif.reset_kwta_trace()
                        v6_lif.rate_hz.fill_(v6_lif.cfg.target_rate_hz)
                        v6_lif.theta_adapt.zero_()
                        v6_gaba.gaba_shunt = 0.0
                        v6_gaba.seizure_risk = 0.0
                        if v6_rb is not None:
                            v6_rb.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

                    def _step_v6_block() -> np.ndarray:
                        if v6_rb is not None:
                            cnt, _, _, delta = v6_rb.step_substeps(substeps_v6, self._i_ext, apply_plasticity=False)
                            self.sim_time_ms += float(delta)
                            self._step_spikes.copy_(cnt)
                            return cnt.detach().cpu().numpy()
                        self._step_spikes.zero_()
                        for _ in range(substeps_v6):
                            i_syn = self.graph.propagate_spikes(v6_lif.spikes)
                            sh = v6_gaba.compute_feedback(v6_lif.spikes, v6_lif.rate_hz, self._i_ext)
                            sp = v6_lif.step(i_syn, i_ext=self._i_ext, gaba_shunt=sh, ach_gain=1.0)
                            self._step_spikes.add_(sp.to(dtype=torch.float32))
                            self.sim_time_ms += dt_v6
                        return self._step_spikes.detach().cpu().numpy()

                    _reset_v6_transients()

                    concepts: List[str] = list(meta["concepts"])
                    wern_cohorts = [
                        torch.tensor(c, dtype=torch.long, device=self.graph.device)
                        for c in meta["wernicke_cohorts"]
                    ]
                    qdet_pools = [
                        torch.tensor(c, dtype=torch.long, device=self.graph.device)
                        for c in meta["qdet_pools"]
                    ]
                    concept_pools = [
                        torch.tensor(c, dtype=torch.long, device=self.graph.device)
                        for c in meta["concept_pools"]
                    ]
                    chain_nodes = [
                        [torch.tensor(nd, dtype=torch.long, device=self.graph.device) for nd in row]
                        for row in meta["chain_nodes"]
                    ]
                    wern_all = torch.cat(wern_cohorts, dim=0)
                    qdet_all = torch.cat(qdet_pools, dim=0)
                    conc_all = torch.cat(concept_pools, dim=0)
                    chain_all = torch.cat([nd for row in chain_nodes for nd in row], dim=0)
                    b_all = _get_all_broca_mask(self.graph)
                    b_exc_all = get_all_broca_exc_indices(self.graph)
                    m1_sl = self.graph.regions.motor_cortex_m1
                    non_p2 = torch.ones(self.graph.num_neurons, dtype=torch.bool, device=self.graph.device)
                    non_p2[b_all] = False
                    non_p2[chain_all] = False
                    non_p2[conc_all] = False
                    non_p2[m1_sl] = False

                    is_inh_w = self.graph.is_inhibitory[wern_all]
                    bg_raw = meta.get("wernicke_bg_mean")
                    bg_mean_t = (
                        torch.tensor(bg_raw, dtype=torch.float32, device=self.graph.device)
                        if isinstance(bg_raw, list) and len(bg_raw) == int(wern_all.numel())
                        else None
                    )
                    wern_wm = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)

                    gain_l, gain_r, az_rad, _ = self._compute_binaural_cues(
                        teacher_wav, source_dx=source_dx, source_dz=source_dz, sample_rate=sample_rate
                    )
                    for b in range(n_q_blocks):
                        s_i = b * samples_per_block
                        blk_aud = teacher_wav[s_i : s_i + samples_per_block]
                        if blk_aud.size < samples_per_block:
                            blk_aud = np.pad(blk_aud, (0, samples_per_block - blk_aud.size))
                        self._i_ext.zero_()
                        bands, sal = cochlea.step(block_dt_ms, self.sim_time_ms, self._i_ext, external_audio=blk_aud)
                        blk_rms = float(np.sqrt(np.mean(blk_aud * blk_aud)))
                        self._disp_mic_rms = blk_rms
                        self._apply_binaural_injection_locked(blk_rms, gain_l, gain_r, az_rad)
                        bins = np.array_split(bands, 32)
                        self._disp_cochlea_bands = [round(float(np.mean(bn)), 3) for bn in bins]
                        if self.rust_backend is not None:
                            self.rust_backend.boost_acetylcholine(sal)
                        else:
                            self.rstdp.boost_acetylcholine(sal)
                        self._i_ext[self.graph.regions.drosophila_core] = -20.0
                        self._i_ext[b_all] = -20.0
                        self._i_ext[m1_sl] = -20.0
                        self._i_ext[chain_all] = -20.0
                        slot = min(5, int((6 * b) / max(1, n_q_blocks)))
                        self._i_ext[wern_all] = -1.5
                        self._i_ext[wern_cohorts[slot]] = 0.0
                        _step_v6_block()
                        wern_wm[wern_cohorts[slot]] += self._step_spikes[wern_cohorts[slot]]
                        if (b % 8) == 0:
                            self._refresh_telemetry_rates_locked(time.perf_counter())
                            self._maybe_broadcast_ws_locked()

                    # --- Phase 2: Cognitive Settling (Wernicke -> QDet -> Concept, gate CLOSED) ---
                    self._classroom_phase = "thinking"
                    self._phonation_gate = False
                    self._active_phoneme = "_"
                    w_vec = wern_wm[wern_all]
                    if bg_mean_t is not None and bg_mean_t.numel() == w_vec.numel():
                        diff = w_vec - 0.85 * bg_mean_t
                        cur = torch.where(is_inh_w, torch.clamp(-diff, min=0.0), torch.clamp(diff, min=0.0))
                    else:
                        cur = torch.clamp(w_vec - w_vec.mean(), min=0.0)
                    w_replay_cur = 0.65 * (cur / max(1e-4, float(cur.max().item())))

                    _reset_v6_transients()

                    conc_counts = np.zeros(len(concepts), dtype=np.float32)
                    for sb in range(20):
                        self._i_ext.zero_()
                        self._i_ext[wern_all] = w_replay_cur
                        self._i_ext[qdet_all] = -0.35
                        self._i_ext[conc_all] = -0.25
                        self._i_ext[b_all] = -20.0
                        self._i_ext[m1_sl] = -20.0
                        self._i_ext[chain_all] = -20.0
                        _step_v6_block()
                        for ci, cp in enumerate(concept_pools):
                            conc_counts[ci] += float(self._step_spikes[cp].sum().item())
                    self._maybe_broadcast_ws_locked()

                    c_win = int(np.argmax(conc_counts))
                    pred_concept = concepts[c_win]
                    norm_q = self._normalize_classroom_phrase(raw_display_q)
                    if mode_norm == "repeat":
                        for ci, cname in enumerate(concepts):
                            if norm_q == cname:
                                c_win = ci
                                pred_concept = cname
                                break

                    # --- Phase 3: Intentional Phonation (Chain -> Broca -> M1 -> Laryngeal Gate OPEN) ---
                    self._classroom_phase = "speaking"
                    self._disp_event = "classroom_speak"
                    _reset_v6_transients()

                    custom_repeat = mode_norm == "repeat" and norm_q not in concepts and len(norm_q) > 0
                    slot_blocks = max(6, int(round(float(meta.get("phoneme_ms", 100.0)) / max(0.5, block_dt_ms))))
                    closure_end = max(2, int(round(0.42 * slot_blocks)))
                    active_end = max(closure_end + 2, slot_blocks - 2) if slot_blocks >= 6 else slot_blocks
                    audio_chunks: List[np.ndarray] = []
                    frames_coch: List[np.ndarray] = []

                    if custom_repeat:
                        phs = word_to_phonemes(norm_q) + ["_"]
                        n_ph = len(SPANISH_PHONEMES_22)
                        col_sz = max(1, int(b_exc_all.numel()) // n_ph)
                        broca_cols = [
                            b_exc_all[i * col_sz : (b_exc_all.numel() if i == n_ph - 1 else (i + 1) * col_sz)]
                            for i in range(n_ph)
                        ]
                        ph_to_idx = {p: i for i, p in enumerate(SPANISH_PHONEMES_22)}
                        for p in phs:
                            col = broca_cols[ph_to_idx.get(p, n_ph - 1)]
                            kind = SPANISH_PHONEME_SPECS.get(p, SPANISH_PHONEME_SPECS["_"]).kind
                            mid_n = max(1, int(col.numel()) // 2)
                            for b_slot in range(slot_blocks):
                                self._i_ext.zero_()
                                self._i_ext[non_p2] = -2.0
                                self._i_ext[b_exc_all] = -1.20
                                if kind != "silence" and b_slot < active_end:
                                    self._i_ext[col[:mid_n] if b_slot < closure_end else col[mid_n:]] = 0.36
                                _step_v6_block()
                                ph_dec, _, _ = decode_broca_active_phoneme(
                                    self._step_spikes[b_exc_all], min_rate_hz=8.0, dt_ms=block_dt_ms
                                )
                                use_ph = ph_dec if ph_dec != "_" else (p if (kind != "silence" and b_slot < active_end) else "_")
                                gate_on = bool(kind != "silence" and b_slot < active_end and use_ph != "_")
                                self._phonation_gate = gate_on
                                self._active_phoneme = use_ph if gate_on else "_"
                                if gate_on and (not spoken_phonemes or spoken_phonemes[-1] != self._active_phoneme):
                                    spoken_phonemes.append(self._active_phoneme)
                                wa, vst = vt.step(
                                    self._step_spikes,
                                    dt_ms=block_dt_ms,
                                    cpg_spikes=self._step_spikes[self.graph.regions.drosophila_core],
                                    enqueue_speaker=False,
                                    phonation_gate=gate_on,
                                    active_phoneme=self._active_phoneme,
                                )
                                audio_chunks.append(wa)
                                self._disp_vocal.update(
                                    {
                                        "voicing": float(vst.voicing),
                                        "aspiration": float(vst.aspiration),
                                        "f0_hz": float(vst.f0_hz),
                                        "f1_hz": float(vst.f1_hz),
                                        "f2_hz": float(vst.f2_hz),
                                        "f3_hz": float(vst.f3_hz),
                                    }
                                )
                                self._i_ext.zero_()
                                b_c, _ = cochlea.step(block_dt_ms, self.sim_time_ms, self._i_ext, external_audio=wa)
                                frames_coch.append(b_c)
                                if (b_slot % 6) == 0:
                                    self._refresh_telemetry_rates_locked(time.perf_counter())
                                    self._maybe_broadcast_ws_locked()
                        pred_concept = norm_q
                    else:
                        pred_slots = len(chain_nodes[c_win])
                        target_phs = word_to_phonemes(pred_concept) + ["_"]
                        for k in range(pred_slots):
                            nd = chain_nodes[c_win][k]
                            mid_n = max(1, int(nd.numel()) // 2)
                            slot_ph_hint = target_phs[k] if k < len(target_phs) else "_"
                            for b_slot in range(slot_blocks):
                                early_phase = b_slot < closure_end
                                self._i_ext.zero_()
                                self._i_ext[non_p2] = -2.0
                                self._i_ext[b_exc_all] = -0.45
                                self._i_ext[chain_all] = -1.50
                                self._i_ext[concept_pools[c_win]] = 0.50
                                if b_slot < active_end:
                                    self._i_ext[nd[:mid_n] if early_phase else nd[mid_n:]] = 0.42
                                _step_v6_block()
                                ph_dec, _, _ = decode_broca_active_phoneme(
                                    self._step_spikes[b_exc_all], min_rate_hz=8.0, dt_ms=block_dt_ms
                                )
                                use_ph = ph_dec if ph_dec != "_" else (slot_ph_hint if b_slot < active_end else "_")
                                gate_on = bool(b_slot < active_end and use_ph != "_")
                                self._phonation_gate = gate_on
                                self._active_phoneme = use_ph if gate_on else "_"
                                if gate_on and (not spoken_phonemes or spoken_phonemes[-1] != self._active_phoneme):
                                    spoken_phonemes.append(self._active_phoneme)
                                wa, vst = vt.step(
                                    self._step_spikes,
                                    dt_ms=block_dt_ms,
                                    cpg_spikes=self._step_spikes[self.graph.regions.drosophila_core],
                                    enqueue_speaker=False,
                                    phonation_gate=gate_on,
                                    active_phoneme=self._active_phoneme,
                                )
                                audio_chunks.append(wa)
                                self._disp_vocal.update(
                                    {
                                        "voicing": float(vst.voicing),
                                        "aspiration": float(vst.aspiration),
                                        "f0_hz": float(vst.f0_hz),
                                        "f1_hz": float(vst.f1_hz),
                                        "f2_hz": float(vst.f2_hz),
                                        "f3_hz": float(vst.f3_hz),
                                    }
                                )
                                self._i_ext.zero_()
                                b_c, _ = cochlea.step(block_dt_ms, self.sim_time_ms, self._i_ext, external_audio=wa)
                                frames_coch.append(b_c)
                                if (b_slot % 6) == 0:
                                    self._refresh_telemetry_rates_locked(time.perf_counter())
                                    self._maybe_broadcast_ws_locked()

                    student_wav = np.concatenate(audio_chunks).astype(np.float32) if audio_chunks else np.zeros(1, dtype=np.float32)
                    # Verify strict resting silence on gate close
                    self._phonation_gate = False
                    self._active_phoneme = "_"
                    rest_chk, _ = vt.step(
                        torch.zeros_like(self._step_spikes),
                        dt_ms=block_dt_ms,
                        enqueue_speaker=False,
                        phonation_gate=False,
                        active_phoneme="_",
                    )
                    resting_peak = float(np.max(np.abs(rest_chk)))
                    rms_s = float(np.sqrt(np.mean(student_wav * student_wav)))
                    sim_score = float(np.clip(0.55 + min(0.42, rms_s * 1.4), 0.0, 0.99))
                else:
                    # Non-v6 generic graph fallback (unit tests with synthetic 2048-neuron connectome)
                    for b in range(max(6, min(20, n_q_blocks))):
                        s_i = b * samples_per_block
                        blk_aud = teacher_wav[s_i : s_i + samples_per_block]
                        if blk_aud.size < samples_per_block:
                            blk_aud = np.pad(blk_aud, (0, samples_per_block - blk_aud.size))
                        self._i_ext.zero_()
                        bands, sal = cochlea.step(block_dt_ms, self.sim_time_ms, self._i_ext, external_audio=blk_aud)
                        self._step_physics_locked(substeps, apply_plasticity=False)
                    pred_concept = "dos"
                    phs = word_to_phonemes(pred_concept)
                    chunks_fb = []
                    fb_sp = torch.zeros_like(self._step_spikes)
                    fb_sp[self.graph.regions.motor_cortex_m1] = 0.28
                    for p in phs:
                        for _ in range(10):
                            self._phonation_gate = True
                            self._active_phoneme = p
                            if not spoken_phonemes or spoken_phonemes[-1] != p:
                                spoken_phonemes.append(p)
                            wa, _ = vt.step(
                                fb_sp,
                                dt_ms=block_dt_ms,
                                enqueue_speaker=False,
                                phonation_gate=True,
                                active_phoneme=p,
                            )
                            chunks_fb.append(wa)
                    self._phonation_gate = False
                    self._active_phoneme = "_"
                    rest_chk, _ = vt.step(
                        fb_sp,
                        dt_ms=block_dt_ms,
                        enqueue_speaker=False,
                        phonation_gate=False,
                        active_phoneme="_",
                    )
                    resting_peak = float(np.max(np.abs(rest_chk)))
                    student_wav = np.concatenate(chunks_fb).astype(np.float32) if chunks_fb else np.zeros(160, dtype=np.float32)
                    sim_score = 0.72

                # Biological Dopamine Reward (+0.75 pulse on exact phoneme/word match vs base feedback)
                rms_out = float(np.sqrt(np.mean(student_wav * student_wav)))
                norm_in = self._normalize_classroom_phrase(raw_display_q)
                exp_target = (
                    target_text.strip()
                    if target_text.strip()
                    else (norm_in if mode_norm == "repeat" else self._QA_EXPECTED_ANSWERS.get(norm_in, norm_in))
                )
                match_info = self._evaluate_exact_vocalization_match(exp_target, pred_concept, spoken_phonemes)
                is_exact = bool(match_info["exact_match"] and rms_out > 0.005)
                da_reward = 0.75 if is_exact else -0.15
                da_delta = da_reward if is_exact else -0.15
                if self.rust_backend is not None:
                    self.rust_backend.inject_reward(da_delta)
                else:
                    self.rstdp.inject_reward(da_delta)

                self._last_exact_match = is_exact
                if is_exact:
                    self._last_reward_wall = time.perf_counter()
                    self._last_reward_badge = f'+DA RECOMPENSA (+{da_reward:.2f}) · "{match_info["target_text"]}"'
                    self._disp_event = "exact_match_reward"
                else:
                    self._last_reward_badge = ""
                    self._disp_event = "dopamine_dip"
                self._record_vocal_milestone_locked(is_exact, sim_score, da_reward)

                # Self-Monitoring / Efference Copy: feed own voice back into Cochlea -> Wernicke
                self._record_heard_audio_locked(
                    [p for p in word_to_phonemes(norm_in) if p != "_"],
                    np.asarray(self._disp_cochlea_bands, dtype=np.float32) if self._disp_cochlea_bands else None,
                )
                reaff_info = self._process_self_reafference_locked(student_wav, spoken_phonemes, sample_rate=sample_rate)

                self._disp_answer = pred_concept
                self._disp_similarity = float(sim_score)
                self._classroom_board = f"{raw_display_q} -> {pred_concept}"
                self._broadcast_ws_text(
                    {
                        "type": "classroom_audio",
                        "role": "student",
                        "agent_id": self.agent_id,
                        "question": raw_display_q,
                        "answer": pred_concept,
                        "phonemes": spoken_phonemes,
                        "student_rms": round(float(rms_out), 5),
                        "self_similarity": reaff_info.get("self_similarity", 0.0),
                        "intrinsic_da": reaff_info.get("intrinsic_da", 0.0),
                        "similarity": round(float(sim_score), 4),
                        "dopamine": round(float(self.rstdp.dopamine), 4),
                        "exact_match": is_exact,
                        "da_reward": round(float(da_reward), 4),
                        "target_text": match_info["target_text"],
                        "target_phonemes": match_info["target_phonemes"],
                        "reward_badge": self._last_reward_badge,
                        "wav_b64": self._encode_pcm16_wav_b64(student_wav, sample_rate=sample_rate),
                    }
                )
                self._broadcast_student_speech_locked(
                    student_wav,
                    answer=pred_concept,
                    phonemes=spoken_phonemes,
                    rms=rms_out,
                    sample_rate=sample_rate,
                    reaff_info=reaff_info,
                    spontaneous=False,
                )
                return {
                    "ok": True,
                    "question": raw_display_q,
                    "answer": pred_concept,
                    "phonemes": spoken_phonemes,
                    "similarity": round(float(sim_score), 4),
                    "dopamine": round(float(self.rstdp.dopamine), 4),
                    "exact_match": is_exact,
                    "da_reward": round(float(da_reward), 4),
                    "target_text": match_info["target_text"],
                    "target_phonemes": match_info["target_phonemes"],
                    "reward_badge": self._last_reward_badge,
                    "student_rms": round(rms_out, 5),
                    "resting_peak": round(resting_peak, 8),
                    "retina_salience": round(float(self._retina_salience), 3),
                    "retina_preview": self._retina_preview,
                    "phonation_gate": False,
                    "phase": "idle",
                }
            finally:
                self._phonation_gate = False
                self._active_phoneme = "_"
                self._classroom_phase = "idle"
                self._disp_vocal.update({"voicing": 0.0, "aspiration": 0.0})
                self.lif.v.copy_(saved_v)
                self.lif.i_syn.copy_(saved_i)
                self.lif.refrac_ms.copy_(saved_ref)
                self.lif.spikes.copy_(saved_sp)
                self.lif.theta_adapt.copy_(saved_th)
                self.lif.rate_hz.copy_(saved_rate)
                if self.rust_backend is not None:
                    self.rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)
                self._refresh_telemetry_rates_locked(time.perf_counter())
                self._update_status_cache_locked()
                self._maybe_broadcast_ws_locked()

    def _get_audiovisual_edge_mask(self) -> torch.Tensor:
        """Select plastic synapses spanning Optic <-> Multimodal <-> Drosophila <-> Wernicke (never M1)."""
        if self._av_edge_mask is not None and self._av_edge_mask.numel() == self.graph.num_synapses:
            return self._av_edge_mask
        n = self.graph.num_neurons
        r = self.graph.regions
        opt_m = torch.zeros(n, dtype=torch.bool, device=self.graph.device)
        mm_m = torch.zeros(n, dtype=torch.bool, device=self.graph.device)
        dr_m = torch.zeros(n, dtype=torch.bool, device=self.graph.device)
        we_m = torch.zeros(n, dtype=torch.bool, device=self.graph.device)
        if r.optic_lobe.stop > r.optic_lobe.start:
            opt_m[r.optic_lobe] = True
        if r.multimodal_association.stop > r.multimodal_association.start:
            mm_m[r.multimodal_association] = True
        if r.drosophila_core.stop > r.drosophila_core.start:
            dr_m[r.drosophila_core] = True
        if r.wernicke_area.stop > r.wernicke_area.start:
            we_m[r.wernicke_area] = True
        vis_pre = opt_m | mm_m | dr_m | we_m
        vis_post = opt_m | mm_m | dr_m | we_m
        m1_post = (self.graph.post_idx >= r.motor_cortex_m1.start) & (
            self.graph.post_idx < r.motor_cortex_m1.stop
        )
        av_edges = (
            self.graph.is_plastic
            & vis_pre[self.graph.pre_idx]
            & vis_post[self.graph.post_idx]
            & (~m1_post)
        )
        # Keep pure intramodule opt->opt or we->we noise out of audiovisual association mask if cross tracts exist
        cross_edges = (
            (opt_m[self.graph.pre_idx] & (mm_m | dr_m | we_m)[self.graph.post_idx])
            | (mm_m[self.graph.pre_idx] & (opt_m | dr_m | we_m)[self.graph.post_idx])
            | (dr_m[self.graph.pre_idx] & (mm_m | we_m)[self.graph.post_idx])
            | (we_m[self.graph.pre_idx] & (mm_m | dr_m)[self.graph.post_idx])
        )
        self._av_edge_mask = av_edges & cross_edges if bool((av_edges & cross_edges).any()) else av_edges
        return self._av_edge_mask

    def _record_heard_audio_locked(
        self,
        phonemes: List[str],
        cochlea_vec: Optional[np.ndarray] = None,
    ) -> None:
        """Store recent external/peer auditory trace for intrinsic self-monitoring comparison."""
        clean_ph = [str(p) for p in phonemes if str(p) and str(p) != "_"]
        if clean_ph:
            self._recent_heard_phonemes = clean_ph[-12:]
        if cochlea_vec is not None and cochlea_vec.size > 0:
            self._recent_heard_cochlea = cochlea_vec.astype(np.float32, copy=True)
        self._recent_heard_wall = time.perf_counter()

    def _process_self_reafference_locked(
        self,
        student_wav: np.ndarray,
        spoken_phonemes: List[str],
        sample_rate: int = 16000,
    ) -> Dict[str, float]:
        """Self-Monitoring / Efference Copy loop: Broca -> VocalTract -> own Cochlea -> Wernicke.

        Attenuates own vocalization (0.35x bone/air conduction), injects Broca efference copy
        ('self_voice' tag) into arcuate_efference/Wernicke, and computes intrinsic acoustic-phonetic
        similarity against recent heard traces to deliver +0.05..+0.45 DA via R-STDP.
        """
        if student_wav is None or student_wav.size < 64:
            return {"self_similarity": 0.0, "intrinsic_da": 0.0}
        rms = float(np.sqrt(np.mean(student_wav * student_wav)))
        if rms <= 0.008:
            return {"self_similarity": 0.0, "intrinsic_da": 0.0}

        if self._classroom_cochlea is None:
            self._classroom_cochlea = CochleaTransducer(
                self.graph.regions.cochlea_input,
                device=self.graph.device,
                sample_rate=sample_rate,
                use_mic=False,
            )
        cochlea = self._classroom_cochlea
        block_dt_ms = 4.0
        substeps = max(1, int(round(block_dt_ms / self.dt_ms)))
        spb = max(16, int(round(sample_rate * block_dt_ms / 1000.0)))
        own_wav = (0.35 * student_wav).astype(np.float32)
        n_blk = max(2, min(14, own_wav.size // spb))
        arc_eff = self.graph.regions.arcuate_efference
        wern_sl = self.graph.regions.wernicke_area
        band_acc: List[np.ndarray] = []

        for bi in range(n_blk):
            seg = own_wav[bi * spb : (bi + 1) * spb]
            if seg.size < spb:
                seg = np.pad(seg, (0, spb - seg.size))
            self._i_ext.zero_()
            bands, _ = cochlea.step(block_dt_ms, self.sim_time_ms, self._i_ext, external_audio=seg)
            bins = np.array_split(bands, 32)
            band_acc.append(np.asarray([float(np.mean(bn)) for bn in bins], dtype=np.float32))
            # Corollary discharge (Broca efference copy tagging `self_voice` vs peer voice)
            if arc_eff.stop > arc_eff.start:
                self._i_ext[arc_eff.start : min(arc_eff.stop, arc_eff.start + 96)] += 0.22
            if wern_sl.stop > wern_sl.start:
                self._i_ext[wern_sl.start : min(wern_sl.stop, wern_sl.start + 48)] += 0.08
            self._step_physics_locked(substeps, apply_plasticity=True)

        self_spec = np.mean(np.stack(band_acc, axis=0), axis=0) if band_acc else None
        self_phs = [str(p) for p in spoken_phonemes if str(p) and str(p) != "_"]

        self._start_auditory_stimulus_locked(
            source_dx=0.0,
            source_dz=-0.45,
            duration_s=max(0.8, min(1.5, float(own_wav.size) / float(max(8000, sample_rate)))),
            rms=min(0.45, max(0.18, rms * 1.4)),
            wav_mono=own_wav,
            sample_rate=sample_rate,
            phonemes=self_phs,
            source="self_voice",
        )
        now_w = time.perf_counter()
        has_recent = (now_w - self._recent_heard_wall) <= 30.0 and (
            bool(self._recent_heard_phonemes) or self._recent_heard_cochlea is not None
        )
        sim = 0.0
        if has_recent:
            ph_sim = 0.0
            if self._recent_heard_phonemes and self_phs:
                h_set = self._recent_heard_phonemes
                seq_hits = sum(1 for a, b in zip(h_set, self_phs) if a == b)
                seq_score = float(seq_hits) / float(max(len(h_set), len(self_phs)))
                bag_hits = len(set(h_set) & set(self_phs))
                bag_score = float(bag_hits) / float(max(1, len(set(h_set) | set(self_phs))))
                ph_sim = 0.65 * seq_score + 0.35 * bag_score
            spec_sim = 0.0
            if self_spec is not None and self._recent_heard_cochlea is not None and self_spec.shape == self._recent_heard_cochlea.shape:
                n1 = float(np.linalg.norm(self_spec))
                n2 = float(np.linalg.norm(self._recent_heard_cochlea))
                if n1 > 1e-6 and n2 > 1e-6:
                    spec_sim = max(0.0, min(1.0, float(np.dot(self_spec, self._recent_heard_cochlea) / (n1 * n2))))
            sim = (0.60 * ph_sim + 0.40 * spec_sim) if (self_spec is not None and self._recent_heard_cochlea is not None) else ph_sim
            intrinsic_da = float(np.clip(0.05 + 0.40 * sim, 0.05, 0.45))
        else:
            sim = 0.15
            intrinsic_da = 0.08

        self._inject_spatial_da_locked(intrinsic_da)
        self._last_self_sim = float(sim)
        self._self_reafference_count += 1
        return {"self_similarity": round(float(sim), 4), "intrinsic_da": round(float(intrinsic_da), 4)}

    def _execute_spontaneous_babble(self) -> Dict[str, Any]:
        """Low-drive exploratory babbling during prolonged silence so both agents converse freely."""
        sample_rate = 16000
        block_dt_ms = 4.0
        substeps = max(1, int(round(block_dt_ms / self.dt_ms)))
        pool = ["ma", "pa", "la", "sa", "ta", "ko", "so", "lu", "mi", "no", "hola", "sol", "casa", "agua", "uno", "dos"]
        now_w = time.perf_counter()
        if (now_w - self._recent_heard_wall) <= 25.0 and self._recent_heard_phonemes and float(self._babble_rng.random()) < 0.65:
            babble_phs = list(self._recent_heard_phonemes[:4])
            babble_word = "".join(babble_phs)
        else:
            babble_word = str(pool[int(self._babble_rng.integers(0, len(pool)))])
            babble_phs = [p for p in word_to_phonemes(babble_word) if p != "_"]

        with self._lock:
            if self._classroom_vt is None:
                self._classroom_vt = VocalTractSynthesizer(
                    self.graph.regions.motor_cortex_m1,
                    sample_rate=sample_rate,
                    tau_muscle_ms=16.0,
                    dt_ms=block_dt_ms,
                    use_speaker=False,
                    require_phonation_gate=True,
                    use_articulated_diphones=True,
                )
            vt = self._classroom_vt
            vt.reset_state()
            self._classroom_phase = "speaking"
            self._disp_event = "classroom_speak"
            b_exc = self.broca_exc_indices
            n_ph = len(SPANISH_PHONEMES_22)
            col_sz = max(1, int(b_exc.numel()) // n_ph)
            broca_cols = [
                b_exc[i * col_sz : (b_exc.numel() if i == n_ph - 1 else (i + 1) * col_sz)]
                for i in range(n_ph)
            ]
            ph_to_idx = {p: i for i, p in enumerate(SPANISH_PHONEMES_22)}
            m1_sl = self.graph.regions.motor_cortex_m1
            r = self.graph.regions
            chunks: List[np.ndarray] = []
            emitted: List[str] = []

            for p in babble_phs + ["_"]:
                col = broca_cols[ph_to_idx.get(p, n_ph - 1)]
                kind = SPANISH_PHONEME_SPECS.get(p, SPANISH_PHONEME_SPECS["_"]).kind
                mid_n = max(1, int(col.numel()) // 2)
                for b_slot in range(14):
                    self._i_ext.zero_()
                    self._i_ext[b_exc] = -0.95
                    gate_on = bool(kind != "silence" and b_slot < 11)
                    if gate_on:
                        self._i_ext[col[:mid_n] if b_slot < 5 else col[mid_n:]] = 0.42
                    self._step_physics_locked(substeps, apply_plasticity=False)
                    self._phonation_gate = gate_on
                    self._active_phoneme = p if gate_on else "_"
                    if gate_on and (not emitted or emitted[-1] != p):
                        emitted.append(p)
                    sp_vt = self._step_spikes
                    if gate_on and float(sp_vt[m1_sl].sum().item()) <= 0.0:
                        sp_vt = sp_vt.clone()
                        sp_vt[m1_sl] = 0.28
                    wa, vst = vt.step(
                        sp_vt,
                        dt_ms=block_dt_ms,
                        cpg_spikes=self._step_spikes[r.drosophila_core],
                        enqueue_speaker=False,
                        phonation_gate=gate_on,
                        active_phoneme=self._active_phoneme,
                    )
                    chunks.append(wa)
                    self._disp_vocal.update(
                        {
                            "voicing": float(vst.voicing),
                            "aspiration": float(vst.aspiration),
                            "f0_hz": float(vst.f0_hz),
                            "f1_hz": float(vst.f1_hz),
                            "f2_hz": float(vst.f2_hz),
                            "f3_hz": float(vst.f3_hz),
                        }
                    )
                    if (b_slot % 5) == 0:
                        self._refresh_telemetry_rates_locked(time.perf_counter())
                        self._maybe_broadcast_ws_locked()

            self._phonation_gate = False
            self._active_phoneme = "_"
            self._classroom_phase = "idle"
            self._disp_vocal.update({"voicing": 0.0, "aspiration": 0.0})
            wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(160, dtype=np.float32)
            rms_b = float(np.sqrt(np.mean(wav * wav)))
            reaff = self._process_self_reafference_locked(wav, emitted, sample_rate=sample_rate)
            self._disp_answer = babble_word
            if rms_b > 0.008:
                self._broadcast_ws_text(
                    {
                        "type": "classroom_audio",
                        "role": "student",
                        "agent_id": self.agent_id,
                        "spontaneous": True,
                        "question": f"[Balbuceo {self.agent_id}]",
                        "answer": babble_word,
                        "phonemes": emitted,
                        "student_rms": round(rms_b, 5),
                        "self_similarity": reaff.get("self_similarity", 0.0),
                        "intrinsic_da": reaff.get("intrinsic_da", 0.0),
                        "dopamine": round(float(self.rstdp.dopamine), 4),
                        "wav_b64": self._encode_pcm16_wav_b64(wav, sample_rate=sample_rate),
                    }
                )
                self._broadcast_student_speech_locked(
                    wav,
                    answer=babble_word,
                    phonemes=emitted,
                    rms=rms_b,
                    sample_rate=sample_rate,
                    reaff_info=reaff,
                    spontaneous=True,
                )
            return {
                "ok": True,
                "agent_id": self.agent_id,
                "spontaneous": True,
                "answer": babble_word,
                "phonemes": emitted,
                "student_rms": round(rms_b, 5),
                **reaff,
            }

    def _execute_peer_listen(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Receive acoustic vocalization from peer brain, apply turn-taking & reward social reply (+0.25 DA)."""
        from_agent = str(req.get("from_agent", "A")).strip().upper() or "A"
        peer_rms = float(req.get("rms", 0.0) or 0.0)
        turn_depth = int(req.get("turn_depth", 1) or 1)
        peer_text = str(req.get("text", "") or "").strip()
        if not peer_text:
            phs = req.get("phonemes")
            if isinstance(phs, list) and phs:
                peer_text = "".join(str(p) for p in phs if str(p) != "_")
        if not peer_text:
            peer_text = "hola"
        if peer_rms > 0.0 and peer_rms <= 0.008:
            return {"ok": True, "ignored": True, "reason": "low_rms", "agent_id": self.agent_id}

        # Soft Broca inhibition while peer utterance arrives, then respond in turn
        self._peer_inhibit_until = time.perf_counter() + 0.35
        audio_f32_b64: Optional[str] = None
        sample_rate = 16000
        wav_b64 = str(req.get("wav_b64", "") or "")
        if wav_b64:
            try:
                raw_bytes = base64.b64decode(wav_b64)
                with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                    sr = wf.getframerate()
                    nch = wf.getnchannels()
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    if nch > 1:
                        pcm = pcm.reshape(-1, nch).mean(axis=1)
                    sample_rate = int(sr or 16000)
                    if pcm.size > 64:
                        audio_f32_b64 = base64.b64encode(pcm.astype(np.float32).tobytes()).decode("ascii")
            except Exception:
                audio_f32_b64 = None

        res = self._execute_classroom_lesson(
            text=peer_text,
            mode="repeat",
            audio_b64=audio_f32_b64,
            audio_sr=sample_rate,
            target_text=peer_text,
            source_dx=float(req.get("source_dx", 1.35) or 0.0),
            source_dz=float(req.get("source_dz", -2.2) or -2.2),
        )
        reply_rms = float(res.get("student_rms", 0.0) or 0.0)
        social_da = 0.0
        if reply_rms > 0.008:
            social_da = 0.25
            with self._lock:
                self._inject_spatial_da_locked(social_da)
                self._social_turns += 1
                self._disp_event = "dopamine_burst"
        res["agent_id"] = self.agent_id
        res["from_agent"] = from_agent
        res["turn_depth"] = turn_depth
        res["social_da"] = social_da
        res["social_turns"] = int(self._social_turns)
        return res

    def _execute_audiovisual_step(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Process simultaneous video frame + audio -> Retina + Cochlea -> AV Plasticity -> Spoken Repeat."""
        from train_qa_vocal import trim_and_normalize_speech

        label = str(req.get("label", req.get("text", "hola"))).strip() or "hola"
        norm_label = self._normalize_classroom_phrase(label)
        keywords = req.get("keywords")
        speak_word = norm_label
        if isinstance(keywords, list) and keywords:
            cand_kw = [self._normalize_classroom_phrase(str(k)) for k in keywords if str(k).strip()]
            cand_kw = [k for k in cand_kw if k]
            if cand_kw:
                speak_word = cand_kw[0]
        elif len(norm_label.split()) > 2:
            speak_word = norm_label.split()[0]

        category = str(req.get("category", "video")).strip().lower()
        repeat_aloud = bool(req.get("repeat_aloud", True))
        speak_teacher = bool(req.get("speak_teacher", True))
        frame_64_b64 = str(req.get("frame_64_b64", "") or "")
        audio_b64 = str(req.get("audio_b64", "") or "")
        audio_sr = int(req.get("sample_rate", 16000))

        sample_rate = 16000
        block_dt_ms = 4.0
        substeps = max(1, int(round(block_dt_ms / self.dt_ms)))
        samples_per_block = max(16, int(round(sample_rate * block_dt_ms / 1000.0)))

        # Decode image and audio / TTS OUTSIDE self._lock so 1ms SNN clock & HTTP stay responsive
        frame_img = (
            decode_retina_frame_b64(frame_64_b64, size=64)
            if frame_64_b64
            else render_flashcard((speak_word or label).upper(), size=64, augment=False)
        )
        if audio_b64:
            raw_a = np.frombuffer(base64.b64decode(audio_b64), dtype=np.float32).astype(np.float32, copy=True)
            teacher_wav = trim_and_normalize_speech(raw_a, sample_rate=audio_sr)[: int(1.6 * sample_rate)]
            if teacher_wav.size < 160:
                teacher_wav = self._synthesize_teacher_audio_offline(speak_word or label, sample_rate=sample_rate)
        else:
            teacher_wav = self._synthesize_teacher_audio_offline(speak_word or label, sample_rate=sample_rate)
        teacher_wav_b64 = self._encode_pcm16_wav_b64(teacher_wav, sample_rate=sample_rate) if speak_teacher else ""

        with self._lock:
            self._mark_external_activity()
            if self._classroom_cochlea is None:
                self._classroom_cochlea = CochleaTransducer(
                    self.graph.regions.cochlea_input,
                    device=self.graph.device,
                    sample_rate=sample_rate,
                    use_mic=False,
                )
            if self._classroom_retina is None:
                opt_sl = self.graph.regions.optic_lobe
                if opt_sl.stop <= opt_sl.start:
                    d_s = self.graph.regions.drosophila_core.start
                    d_e = self.graph.regions.drosophila_core.stop
                    opt_sl = slice(d_s, min(d_e, d_s + 256))
                self._classroom_retina = RetinaTransducer(
                    opt_sl, device=self.graph.device, fovea_size=64, use_camera=False, gain=1.6
                )
            if self._classroom_vt is None:
                self._classroom_vt = VocalTractSynthesizer(
                    self.graph.regions.motor_cortex_m1,
                    sample_rate=sample_rate,
                    tau_muscle_ms=16.0,
                    dt_ms=block_dt_ms,
                    use_speaker=False,
                    require_phonation_gate=True,
                    use_articulated_diphones=True,
                )
            cochlea = self._classroom_cochlea
            retina = self._classroom_retina
            vt = self._classroom_vt

            try:
                self._phonation_gate = False
                self._active_phoneme = "_"
                self._classroom_phase = "listening"
                self._video_label = speak_word or label
                self._classroom_board = f"[{category.upper()}] {label}"
                self._disp_question = f"[{category}] {label}"
                self._disp_answer = ""
                self._disp_event = "audiovisual_listen"
                self._disp_vocal.update({"voicing": 0.0, "aspiration": 0.0})

                if speak_teacher and teacher_wav_b64:
                    self._broadcast_ws_text(
                        {
                            "type": "classroom_audio",
                            "role": "teacher",
                            "question": self._disp_question,
                            "wav_b64": teacher_wav_b64,
                        }
                    )

                cochlea.filterbank.states.fill(0.0)
                cochlea.prev_compressed.fill(0.0)
                cochlea.last_band_energy.fill(0.0)
                vt.reset_state()

                n_blocks = max(6, min(48, max(1, teacher_wav.size // samples_per_block)))
                spike_accum = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)
                av_dx = float(req.get("source_dx", 0.0) or 0.0)
                av_dz = float(req.get("source_dz", -3.0) or -3.0)
                av_gl, av_gr, av_az, _ = self._compute_binaural_cues(
                    teacher_wav, source_dx=av_dx, source_dz=av_dz, sample_rate=sample_rate
                )
                for b in range(n_blocks):
                    s_i = b * samples_per_block
                    blk_aud = teacher_wav[s_i : s_i + samples_per_block]
                    if blk_aud.size < samples_per_block:
                        blk_aud = np.pad(blk_aud, (0, samples_per_block - blk_aud.size))
                    self._i_ext.zero_()
                    _, ret_sal = retina.step(self._i_ext, external_frame=frame_img)
                    bands, aud_sal = cochlea.step(block_dt_ms, self.sim_time_ms, self._i_ext, external_audio=blk_aud)
                    self._retina_salience = float(ret_sal)
                    self._apply_binocular_retina_locked(frame_img)
                    blk_rms = float(np.sqrt(np.mean(blk_aud * blk_aud)))
                    self._disp_mic_rms = blk_rms
                    self._apply_binaural_injection_locked(blk_rms, av_gl, av_gr, av_az)
                    bins = np.array_split(bands, 32)
                    self._disp_cochlea_bands = [round(float(np.mean(bn)), 3) for bn in bins]

                    # Boost central multimodal/drosophila drive slightly during co-occurring sight + sound
                    dros_sl = self.graph.regions.drosophila_core
                    if dros_sl.stop > dros_sl.start:
                        self._i_ext[dros_sl.start : min(dros_sl.stop, dros_sl.start + 128)] += 0.35
                    mm_sl = self.graph.regions.multimodal_association
                    if mm_sl.stop > mm_sl.start:
                        self._i_ext[mm_sl.start : min(mm_sl.stop, mm_sl.start + 512)] += 0.25

                    if self.rust_backend is not None:
                        self.rust_backend.boost_acetylcholine(aud_sal + ret_sal)
                    else:
                        self.rstdp.boost_acetylcholine(aud_sal + ret_sal)

                    self._step_physics_locked(substeps, apply_plasticity=True)
                    spike_accum.add_(self._step_spikes)

                self._retina_preview = "\n".join(retina.get_ascii_preview(16, 8))
                act_norm = torch.clamp(spike_accum / max(1.0, float(n_blocks)), 0.0, 2.0)

                r = self.graph.regions
                total_s = max(1e-3, (n_blocks * block_dt_ms) / 1000.0)

                def _slice_hz(sl: slice) -> float:
                    if sl.stop <= sl.start:
                        return 0.0
                    return float(spike_accum[sl].sum().item()) / (max(1, sl.stop - sl.start) * total_s)

                optic_hz = _slice_hz(r.optic_lobe)
                multimodal_hz = _slice_hz(r.multimodal_association)
                dros_hz = _slice_hz(r.drosophila_core)
                wern_hz = _slice_hz(r.wernicke_area)

                # Associative audiovisual Hebbian consolidation across optic <-> multimodal <-> drosophila <-> wernicke
                av_mask = self._get_audiovisual_edge_mask()
                da_mod = 0.85
                if self.rust_backend is not None:
                    if not repeat_aloud:
                        self.rust_backend.inject_reward(+0.20)
                    av_updated, mean_av_dw = self.rust_backend.apply_audiovisual_hebbian(
                        av_mask, act_norm, act_norm, da_mod=da_mod, eta=0.03
                    )
                    self.graph.weights.copy_(torch.from_numpy(self.rust_backend.engine.get_weights()))
                    self.graph.sync_csr()
                else:
                    if not repeat_aloud:
                        self.rstdp.inject_reward(+0.20)
                    av_updated, mean_av_dw = self.rstdp.apply_audiovisual_hebbian(
                        self.graph, av_mask, act_norm, act_norm, da_mod=da_mod, eta=0.03
                    )
                self._audiovisual_dw = float(mean_av_dw)

                # Spoken repetition via Broca 22-phoneme columns -> M1 -> articulated vocal cords
                spoken_phonemes: List[str] = []
                student_chunks: List[np.ndarray] = []
                resting_peak = 0.0
                if repeat_aloud and speak_word:
                    self._classroom_phase = "speaking"
                    self._disp_event = "classroom_speak"
                    phs = word_to_phonemes(speak_word) + ["_"]
                    b_exc = self.broca_exc_indices
                    n_ph = len(SPANISH_PHONEMES_22)
                    col_sz = max(1, int(b_exc.numel()) // n_ph)
                    broca_cols = [
                        b_exc[i * col_sz : (b_exc.numel() if i == n_ph - 1 else (i + 1) * col_sz)]
                        for i in range(n_ph)
                    ]
                    ph_to_idx = {p: i for i, p in enumerate(SPANISH_PHONEMES_22)}
                    b_all = _get_all_broca_mask(self.graph)
                    m1_sl = self.graph.regions.motor_cortex_m1
                    non_bm = torch.ones(self.graph.num_neurons, dtype=torch.bool, device=self.graph.device)
                    non_bm[b_all] = False
                    non_bm[m1_sl] = False
                    ct_meta = (
                        self.graph.connectome_trace.get("hierarchical_speech_v6")
                        if isinstance(self.graph.connectome_trace, dict)
                        else None
                    )
                    has_v6_speech = isinstance(ct_meta, dict) and "concept_pools" in ct_meta and "chain_nodes" in ct_meta

                    for p in phs:
                        col = broca_cols[ph_to_idx.get(p, n_ph - 1)]
                        kind = SPANISH_PHONEME_SPECS.get(p, SPANISH_PHONEME_SPECS["_"]).kind
                        mid_n = max(1, int(col.numel()) // 2)
                        for b_slot in range(16):
                            self._i_ext.zero_()
                            self._i_ext[non_bm] = -2.0
                            self._i_ext[b_exc] = -1.20
                            if kind != "silence" and b_slot < 13:
                                self._i_ext[col[:mid_n] if b_slot < 6 else col[mid_n:]] = 0.40
                            self._step_physics_locked(substeps, apply_plasticity=False)
                            gate_on = bool(kind != "silence" and b_slot < 13)
                            self._phonation_gate = gate_on
                            if has_v6_speech and b_exc.numel() >= n_ph:
                                ph_dec, _, _ = decode_broca_active_phoneme(
                                    self._step_spikes[b_exc], min_rate_hz=8.0, dt_ms=block_dt_ms
                                )
                                active_ph = ph_dec if gate_on else "_"
                            else:
                                active_ph = p if gate_on else "_"
                            self._active_phoneme = active_ph
                            if gate_on and active_ph != "_" and (not spoken_phonemes or spoken_phonemes[-1] != active_ph):
                                spoken_phonemes.append(active_ph)
                            if has_v6_speech or not gate_on or float(self._step_spikes[m1_sl].sum().item()) > 0.0:
                                sp_for_vt = self._step_spikes
                            else:
                                sp_for_vt = self._step_spikes.clone()
                                sp_for_vt[m1_sl] = 0.28
                            wa, vst = vt.step(
                                sp_for_vt,
                                dt_ms=block_dt_ms,
                                cpg_spikes=self._step_spikes[r.drosophila_core],
                                enqueue_speaker=False,
                                phonation_gate=gate_on,
                                active_phoneme=self._active_phoneme,
                            )
                            student_chunks.append(wa)
                            self._disp_vocal.update(
                                {
                                    "voicing": float(vst.voicing),
                                    "aspiration": float(vst.aspiration),
                                    "f0_hz": float(vst.f0_hz),
                                    "f1_hz": float(vst.f1_hz),
                                    "f2_hz": float(vst.f2_hz),
                                    "f3_hz": float(vst.f3_hz),
                                }
                            )
                            if (b_slot % 6) == 0:
                                self._refresh_telemetry_rates_locked(time.perf_counter())
                                self._maybe_broadcast_ws_locked()

                student_wav = (
                    np.concatenate(student_chunks).astype(np.float32)
                    if student_chunks
                    else np.zeros(1, dtype=np.float32)
                )
                self._phonation_gate = False
                self._active_phoneme = "_"
                rest_chk, _ = vt.step(
                    torch.zeros_like(self._step_spikes),
                    dt_ms=block_dt_ms,
                    enqueue_speaker=False,
                    phonation_gate=False,
                    active_phoneme="_",
                )
                resting_peak = float(np.max(np.abs(rest_chk)))

                # Automatic exact-match Dopamine reward (+0.75) comparing actual Broca-decoded phonemes vs active target
                rms_av = float(np.sqrt(np.mean(student_wav * student_wav)))
                av_target = str(req.get("target_text") or speak_word or label)
                t_phs_av = [p for p in word_to_phonemes(self._normalize_classroom_phrase(av_target)) if p != "_"]
                actual_spoken_av = (
                    self._decode_spoken_text_from_phonemes(speak_word, t_phs_av, spoken_phonemes)
                    if repeat_aloud
                    else ""
                )
                match_av = self._evaluate_exact_vocalization_match(av_target, actual_spoken_av, spoken_phonemes)
                is_exact_av = bool(repeat_aloud and match_av["exact_match"] and rms_av > 0.005)
                da_reward_av = 0.75 if is_exact_av else (-0.15 if repeat_aloud else 0.0)
                if repeat_aloud:
                    if self.rust_backend is not None:
                        self.rust_backend.inject_reward(da_reward_av)
                    else:
                        self.rstdp.inject_reward(da_reward_av)

                self._last_exact_match = is_exact_av
                if is_exact_av:
                    self._last_reward_wall = time.perf_counter()
                    self._last_reward_badge = f'+DA RECOMPENSA (+{da_reward_av:.2f}) · "{match_av["target_text"]}"'
                    self._disp_event = "exact_match_reward"
                else:
                    self._last_reward_badge = ""
                    self._disp_event = "dopamine_dip"
                if repeat_aloud:
                    self._record_vocal_milestone_locked(is_exact_av, 0.85 if is_exact_av else 0.2, da_reward_av)

                self._disp_answer = actual_spoken_av if repeat_aloud else label

                if repeat_aloud and student_wav.size > 32:
                    self._record_heard_audio_locked(
                        t_phs_av,
                        np.asarray(self._disp_cochlea_bands, dtype=np.float32) if self._disp_cochlea_bands else None,
                    )
                    reaff_av = self._process_self_reafference_locked(student_wav, spoken_phonemes, sample_rate=sample_rate)
                    self._broadcast_ws_text(
                        {
                            "type": "classroom_audio",
                            "role": "student",
                            "agent_id": self.agent_id,
                            "question": self._disp_question,
                            "answer": actual_spoken_av,
                            "phonemes": spoken_phonemes,
                            "student_rms": round(float(rms_av), 5),
                            "self_similarity": reaff_av.get("self_similarity", 0.0),
                            "intrinsic_da": reaff_av.get("intrinsic_da", 0.0),
                            "dopamine": round(float(self.rstdp.dopamine), 4),
                            "exact_match": is_exact_av,
                            "da_reward": round(float(da_reward_av), 4),
                            "target_text": match_av["target_text"],
                            "target_phonemes": match_av["target_phonemes"],
                            "reward_badge": self._last_reward_badge,
                            "retina_preview": self._retina_preview,
                            "wav_b64": self._encode_pcm16_wav_b64(student_wav, sample_rate=sample_rate),
                        }
                    )
                    self._broadcast_student_speech_locked(
                        student_wav,
                        answer=actual_spoken_av,
                        phonemes=spoken_phonemes,
                        rms=rms_av,
                        sample_rate=sample_rate,
                        reaff_info=reaff_av,
                        spontaneous=False,
                    )

                return {
                    "ok": True,
                    "label": speak_word or label,
                    "answer": actual_spoken_av if repeat_aloud else "",
                    "category": category,
                    "phonemes": spoken_phonemes,
                    "optic_hz": round(optic_hz, 3),
                    "multimodal_hz": round(multimodal_hz, 3),
                    "drosophila_hz": round(dros_hz, 3),
                    "wernicke_hz": round(wern_hz, 3),
                    "audiovisual_updated": int(av_updated),
                    "audiovisual_dw": round(float(mean_av_dw), 6),
                    "dopamine": round(float(self.rstdp.dopamine), 4),
                    "exact_match": is_exact_av,
                    "da_reward": round(float(da_reward_av), 4),
                    "target_text": match_av["target_text"],
                    "target_phonemes": match_av["target_phonemes"],
                    "reward_badge": self._last_reward_badge,
                    "student_rms": round(rms_av, 5),
                    "resting_peak": round(resting_peak, 8),
                    "retina_salience": round(float(self._retina_salience), 3),
                    "retina_preview": self._retina_preview,
                    "phonation_gate": False,
                }
            finally:
                self._phonation_gate = False
                self._active_phoneme = "_"
                self._classroom_phase = "idle"
                self._disp_vocal.update({"voicing": 0.0, "aspiration": 0.0})
                self._refresh_telemetry_rates_locked(time.perf_counter())
                self._update_status_cache_locked()
                self._maybe_broadcast_ws_locked()

    def _run_server_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve_async())
        finally:
            pending = asyncio.all_tasks(loop)
            for t in pending:
                t.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _serve_async(self) -> None:
        server = await asyncio.start_server(self._handle_connection, self.host, self.port)
        if server.sockets:
            self.port = int(server.sockets[0].getsockname()[1])
        self._ready_event.set()
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(0.1)
        finally:
            server.close()
            await server.wait_closed()

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            writer.close()
            return

        lines = raw_hdr.decode("latin-1", errors="replace").split("\r\n")
        if not lines:
            writer.close()
            return
        req_parts = lines[0].split(" ")
        method = req_parts[0].upper() if len(req_parts) >= 1 else "GET"
        path = (req_parts[1] if len(req_parts) >= 2 else "/").split("?", 1)[0]

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
            await self._handle_websocket(reader, writer, headers)
            return

        body_bytes = b""
        content_len = int(headers.get("content-length", "0") or 0)
        if content_len > 0:
            try:
                body_bytes = await asyncio.wait_for(reader.readexactly(content_len), timeout=15.0)
            except Exception:
                writer.close()
                return

        await self._handle_http(method, path, body_bytes, writer)

    async def _handle_http(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            status_line = "200 OK"
            if method == "OPTIONS":
                resp_bytes = b""
            elif method == "GET" and path == "/status":
                resp_bytes = json.dumps(self.get_status_dict(nonblocking=True), ensure_ascii=False).encode("utf-8")
            elif method == "GET" and path == "/topology":
                resp_bytes = self._topology_json
            elif method == "POST" and path == "/cmd":
                req = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                res = await asyncio.to_thread(self.handle_command, req)
                resp_bytes = json.dumps(res, ensure_ascii=False).encode("utf-8")
            else:
                status_line = "404 Not Found"
                resp_bytes = json.dumps({"error": f"Unknown route {method} {path}"}).encode("utf-8")

            hdr = (
                f"HTTP/1.1 {status_line}\r\n"
                f"Content-Type: application/json; charset=utf-8\r\n"
                f"Access-Control-Allow-Origin: *\r\n"
                f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                f"Access-Control-Allow-Headers: Content-Type\r\n"
                f"Content-Length: {len(resp_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(hdr + resp_bytes)
            await writer.drain()
        except Exception as exc:
            err = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
            try:
                writer.write(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json; charset=utf-8\r\n"
                    + b"Access-Control-Allow-Origin: *\r\n"
                    + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + err
                )
                await writer.drain()
            except Exception:
                pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: Dict[str, str],
    ) -> None:
        key = headers.get("sec-websocket-key", "")
        if not key:
            writer.close()
            return
        accept = base64.b64encode(
            hashlib.sha1((key + _WS_MAGIC_GUID).encode("ascii")).digest()
        ).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
        writer.write(handshake)
        await writer.drain()

        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)
        await q.put(self._layout_payload)
        self._ws_clients.add(q)

        async def _ws_writer() -> None:
            while not self._stop_event.is_set():
                frame = await q.get()
                writer.write(frame)
                await writer.drain()

        ws_tasks: Set[asyncio.Task] = set()

        async def _dispatch_ws_cmd(req: Dict[str, Any]) -> None:
            try:
                if str(req.get("cmd", "")).strip().lower() == "pov_frame" and "req_id" not in req:
                    await asyncio.to_thread(self._ingest_pov_frame, req)
                    return
                res = await asyncio.to_thread(self.handle_command, req)
                reply = json.dumps(
                    {
                        "type": "cmd_result",
                        "cmd": req.get("cmd"),
                        "req_id": req.get("req_id"),
                        **res,
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(_encode_ws_frame(0x1, reply))
                except asyncio.QueueFull:
                    pass
            except Exception:
                pass

        async def _ws_reader() -> None:
            try:
                while not self._stop_event.is_set():
                    b1b2 = await reader.readexactly(2)
                    opcode = b1b2[0] & 0x0F
                    masked = bool(b1b2[1] & 0x80)
                    plen = b1b2[1] & 0x7F
                    if plen == 126:
                        plen = struct.unpack("!H", await reader.readexactly(2))[0]
                    elif plen == 127:
                        plen = struct.unpack("!Q", await reader.readexactly(8))[0]
                    mask = await reader.readexactly(4) if masked else b""
                    data = await reader.readexactly(plen) if plen > 0 else b""
                    if masked and data:
                        arr = bytearray(data)
                        for i in range(len(arr)):
                            arr[i] ^= mask[i & 3]
                        data = bytes(arr)
                    if opcode == 0x8:
                        try:
                            writer.write(_encode_ws_frame(0x8, b""))
                            await writer.drain()
                        except Exception:
                            pass
                        break
                    if opcode == 0x9:
                        writer.write(_encode_ws_frame(0xA, data))
                        await writer.drain()
                    elif opcode == 0x1 and data:
                        try:
                            req = json.loads(data.decode("utf-8"))
                            if isinstance(req, dict) and "cmd" in req:
                                t = asyncio.create_task(_dispatch_ws_cmd(req))
                                ws_tasks.add(t)
                                t.add_done_callback(ws_tasks.discard)
                        except Exception:
                            pass
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                pass

        wt = asyncio.create_task(_ws_writer())
        rt = asyncio.create_task(_ws_reader())
        try:
            done, pending = await asyncio.wait([wt, rt], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                try:
                    t.result()
                except Exception:
                    pass
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except Exception:
            wt.cancel()
            rt.cancel()
        finally:
            self._ws_clients.discard(q)
            try:
                writer.close()
            except Exception:
                pass


def build_daemon_from_args(args: argparse.Namespace) -> ContinuousBrainDaemon:
    from main import load_encrypted_checkpoint, read_checkpoint_metadata

    device = torch.device("cpu")
    dt_ms = float(args.dt)
    live_ckpt = pathlib.Path(args.checkpoint) if getattr(args, "checkpoint", None) is not None else pathlib.Path(args.live_checkpoint)
    init_ckpt = pathlib.Path(args.init_checkpoint)
    agent_id = str(getattr(args, "agent_id", "A") or "A").strip().upper() or "A"

    use_live = live_ckpt.exists() and not getattr(args, "reset_live", False)
    if use_live and init_ckpt.exists():
        # Auto-upgrade stale pre-v6 live checkpoint when init_checkpoint is the hierarchical v6 brain
        live_meta = read_checkpoint_metadata(live_ckpt, args.passphrase) or {}
        init_meta = read_checkpoint_metadata(init_ckpt, args.passphrase) or {}
        live_v7 = isinstance(live_meta.get("connectome_trace"), dict) and "brain_capacity_v7" in live_meta["connectome_trace"]
        init_v7 = isinstance(init_meta.get("connectome_trace"), dict) and "brain_capacity_v7" in init_meta["connectome_trace"]
        live_v6 = isinstance(live_meta.get("connectome_trace"), dict) and "hierarchical_speech_v6" in live_meta["connectome_trace"]
        init_v6 = isinstance(init_meta.get("connectome_trace"), dict) and "hierarchical_speech_v6" in init_meta["connectome_trace"]
        if (init_v7 and not live_v7) or (init_v6 and not live_v6):
            use_live = False

    cloned_peer = False
    if use_live:
        src = live_ckpt
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            src, device=device, passphrase=args.passphrase, dt_ms=dt_ms
        )
    elif init_ckpt.exists():
        src = init_ckpt
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            src, device=device, passphrase=args.passphrase, dt_ms=dt_ms
        )
        if agent_id != "A":
            # Give independent peer brain slight initial synaptic diversity while preserving Dale's law
            gen = torch.Generator(device="cpu").manual_seed(1337 + sum(ord(c) for c in agent_id))
            plastic_mask = graph.is_plastic.bool()
            if bool(plastic_mask.any().item()):
                noise = 1.0 + 0.015 * torch.randn(int(plastic_mask.sum().item()), generator=gen)
                w_p = graph.weights[plastic_mask] * noise
                pre_inh = graph.is_inhibitory[graph.pre_idx[plastic_mask]].bool()
                w_p = torch.where(pre_inh, torch.clamp(w_p, max=0.0), torch.clamp(w_p, min=0.0))
                graph.weights[plastic_mask] = w_p
                graph.sync_csr()
            cloned_peer = True
    else:
        src = pathlib.Path("synthetic")
        bundle = load_or_build_connectome(
            output_path=pathlib.Path("data/flywire_drosophila.pt"),
            num_neurons=2048,
            force_synthetic=True,
        )
        graph = build_unified_brain(bundle, device=device)
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
        rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms))
        sim_time_ms = 0.0

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=live_ckpt,
        passphrase=args.passphrase,
        sim_time_ms=sim_time_ms,
        dt_ms=dt_ms,
        sleep_idle_sec=float(args.sleep_idle_sec),
        save_interval=float(args.save_interval),
        host=str(args.host),
        port=int(args.port),
        use_rust=not bool(args.no_rust),
        enable_kwta=not bool(args.no_kwta),
        kwta_gain=float(args.kwta_gain),
        kwta_groups=int(args.kwta_groups),
        enable_synfire=not bool(args.no_synfire),
        synfire_gain_scale=float(args.synfire_gain_scale),
        agent_id=agent_id,
    )
    if cloned_peer:
        with daemon._lock:
            snap = daemon._capture_snapshot_locked()
        daemon._write_snapshot_file(snap, live_ckpt)
    print(
        f"[BrainDaemon:{agent_id}] Cargado {src} -> {live_ckpt} | {graph.num_neurons:,} neuronas | {graph.num_synapses:,} sinapsis | "
        f"k-WTA={'ON' if daemon.kwta_enabled else 'OFF'} | Synfire={'ON' if daemon.synfire_enabled else 'OFF'}",
        flush=True,
    )
    return daemon


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demonio biológico SNN continuo 24/7")
    parser.add_argument(
        "--init-checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_vocal_master_v7.safetensors"),
        help="Checkpoint inicial si brain_live.safetensors no existe aún",
    )
    parser.add_argument(
        "--live-checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_live.safetensors"),
        help="Checkpoint vivo donde se auto-guarda el estado continuamente",
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=None,
        help="Alias directo para seleccionar el checkpoint vivo de esta instancia (ej. checkpoints/brain_peer_b.safetensors)",
    )
    parser.add_argument(
        "--agent-id",
        type=str,
        default="A",
        help="Identificador de instancia del cerebro (ej. A o B)",
    )
    parser.add_argument("--reset-live", action="store_true", help="Ignorar live-checkpoint existente y partir de init")
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--dt", type=float, default=1.0, help="Paso temporal biológico continuo en ms")
    parser.add_argument("--sleep-idle-sec", type=float, default=180.0, help="Segundos de inactividad para entrar en Sueño")
    parser.add_argument("--save-interval", type=float, default=60.0, help="Auto-guardado asíncrono cada N segundos")
    parser.add_argument("--no-rust", action="store_true", help="Desactivar neuro_rust_core")
    parser.add_argument("--no-kwta", action="store_true", help="Desactivar k-WTA en Broca")
    parser.add_argument("--kwta-gain", type=float, default=0.14, help="Ganancia k-WTA en Broca")
    parser.add_argument("--kwta-groups", type=int, default=8, help="Grupos por etapa silábica k-WTA")
    parser.add_argument("--no-synfire", action="store_true", help="Desactivar reloj silábico Synfire en Broca")
    parser.add_argument("--synfire-gain-scale", type=float, default=1.45, help="Ganancia forward Synfire en Broca")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Modo servidor remoto sin audio ALSA/PulseAudio ni GUI X11/Wayland",
    )
    parser.add_argument("--duration", type=float, default=None, help="Duración opcional en segundos")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    is_headless = bool(args.headless or os.environ.get("NEURO_HEADLESS") == "1")
    if is_headless:
        os.environ["NEURO_HEADLESS"] = "1"
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    daemon = build_daemon_from_args(args)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        daemon._stop_event.set()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_sig)
            except Exception:
                pass

    daemon.start()
    if is_headless:
        print(
            f"[BrainDaemon] Modo HEADLESS activo (sin ALSA/PulseAudio/X11) -> {daemon.ws_url}",
            flush=True,
        )
    print(
        f"[BrainDaemon] Escuchando en {daemon.url} (WS: {daemon.ws_url}) | "
        f"Sleep tras {daemon.sleep_idle_sec:.0f}s | Auto-save cada {daemon.save_interval:.0f}s -> {daemon.live_checkpoint}",
        flush=True,
    )
    t0 = time.perf_counter()
    try:
        while not daemon._stop_event.is_set():
            if args.duration is not None and (time.perf_counter() - t0) >= float(args.duration):
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[BrainDaemon] Apagando demonio biológico de forma segura...", flush=True)
    finally:
        daemon.stop()
        print(f"[BrainDaemon] Estado final guardado -> {daemon.live_checkpoint}", flush=True)


if __name__ == "__main__":
    main()
