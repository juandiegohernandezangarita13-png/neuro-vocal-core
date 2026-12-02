"""RTF benchmark: 1,000 x 1 ms ticks (1 s biological) on the live daemon hot path.

Usage:
    python bench_rtf.py [--checkpoint checkpoints/brain_vocal_master_v7.safetensors] [--steps 1000]

Scenarios:
    baseline_da : dopamine at baseline (pure spike propagation + LIF + trace bookkeeping)
    active_da   : dopamine pulses every 50 ms (what WAKE sees with spatial/gaze DA injections)
    daemon_tick : `ContinuousBrainDaemon._step_physics_locked(1)` incl. Python <-> Rust copies
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import brain_daemon  # noqa: E402


def _build(checkpoint: pathlib.Path):
    argv_bak = sys.argv
    sys.argv = [
        "brain_daemon.py",
        "--init-checkpoint",
        str(checkpoint),
        "--live-checkpoint",
        str(pathlib.Path(os.devnull if os.name != "nt" else "checkpoints/__bench_nonexistent__.safetensors")),
        "--reset-live",
    ]
    try:
        args = brain_daemon.parse_args()
    finally:
        sys.argv = argv_bak
    return brain_daemon.build_daemon_from_args(args)


def _run(daemon, steps: int, da_pulse_every: int, through_daemon: bool, substeps: int = 1) -> float:
    rb = daemon.rust_backend
    n = daemon.graph.num_neurons
    rng = np.random.default_rng(1234)
    i_ext = torch.zeros(n, dtype=torch.float32)
    total_spikes = 0.0
    iters = max(1, steps // substeps)
    t0 = time.perf_counter()
    for s in range(iters):
        if da_pulse_every > 0 and (s * substeps) % da_pulse_every == 0:
            rb.inject_reward(0.12)
        i_ext.copy_(torch.from_numpy(rng.normal(0.0, 0.04, size=n).astype(np.float32)))
        if through_daemon:
            daemon._i_ext.copy_(i_ext)
            sp = daemon._step_physics_locked(substeps, apply_plasticity=True)
            total_spikes += float(sp.sum())
        else:
            cnt, _, _, _ = rb.step_substeps(substeps, i_ext, apply_plasticity=True)
            total_spikes += float(cnt.sum().item())
    wall = time.perf_counter() - t0
    sim_s = (iters * substeps) * daemon.dt_ms / 1000.0
    rtf = sim_s / max(1e-9, wall)
    mean_hz = total_spikes / (n * sim_s)
    print(f"    wall={wall:7.3f}s  RTF={rtf:6.3f}x  ms/tick={1000.0 * wall / (iters * substeps):7.3f}  mean_rate={mean_hz:6.2f}Hz")
    return rtf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_vocal_master_v7.safetensors"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    a = ap.parse_args()

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    daemon = _build(a.checkpoint)
    if daemon.rust_backend is None:
        raise SystemExit("neuro_rust_core no disponible: compila con maturin develop --release")
    print(f"[bench] {daemon.graph.num_neurons:,} neuronas | {daemon.graph.num_synapses:,} sinapsis | dt={daemon.dt_ms} ms")

    _run(daemon, a.warmup, 0, False, 1)
    results = {}
    for name, pulse, thru, sub in (
        ("baseline_da", 0, False, 1),
        ("active_da", 50, False, 1),
        ("daemon_tick", 50, True, 1),
        ("clock_batch4", 50, True, 4),
    ):
        print(f"  [{name}]")
        results[name] = _run(daemon, a.steps, pulse, thru, sub)
    print("[bench] RESULT " + " ".join(f"{k}={v:.3f}x" for k, v in results.items()))


if __name__ == "__main__":
    main()
