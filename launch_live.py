"""Single-command unified launcher for the 24/7 pure-SNN brain + audio bridge + 3D WebGL cockpit.

Launches cleanly in one command:
1. `brain_daemon.py`: continuous 1 ms Rust/PyTorch brain engine (`checkpoints/brain_live.safetensors`
   if present, otherwise bootstrapping from `checkpoints/brain_vocal_master_v6.safetensors`)
2. `main.py --attach-live --no-tui`: microphone Cochlea -> daemon -> M1 VocalTract speaker bridge
3. `visualizer_3d/server.py --attach-live`: unified GPU 3D brain + full TUI telemetry & live
   controls at `http://127.0.0.1:8765/`, opened automatically in the browser.

Shuts down all child processes cleanly on Ctrl+C / SIGTERM / `--duration`, flushing `brain_live.safetensors`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Any, Dict, List, Optional


def _daemon_cmd(host: str, port: int, payload: Dict[str, Any], timeout: float = 2.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://{host}:{port}/cmd",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


_ROOT = pathlib.Path(__file__).resolve().parent


def _default_init_checkpoint() -> pathlib.Path:
    for rel in (
        "checkpoints/brain_vocal_master_v7.safetensors",
        "checkpoints/brain_vocal_master_v6.safetensors",
        "checkpoints/brain_vocal_master_v1.safetensors",
        "checkpoints/brain_conversational_v11.safetensors",
    ):
        p = _ROOT / rel
        if p.exists():
            return p
    return _ROOT / "checkpoints" / "brain_vocal_master_v7.safetensors"


def _wait_http_ok(url: str, timeout_s: float = 20.0, procs: Optional[List[subprocess.Popen]] = None) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if procs:
            for p in procs:
                if p.poll() is not None:
                    return False
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.10)
    return False


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    else:
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _stop_all(procs: List[subprocess.Popen], host: str, daemon_port: int) -> None:
    # 1. Flush brain_live.safetensors cleanly then ask brain_daemon to shut down
    try:
        _daemon_cmd(host, daemon_port, {"cmd": "save_now"}, timeout=3.0)
    except Exception:
        pass
    try:
        _daemon_cmd(host, daemon_port, {"cmd": "shutdown"}, timeout=1.5)
    except Exception:
        pass

    daemon_proc = procs[0] if procs else None
    if daemon_proc is not None and daemon_proc.poll() is None:
        deadline = time.perf_counter() + 2.5
        while time.perf_counter() < deadline:
            if daemon_proc.poll() is not None:
                break
            time.sleep(0.05)

    # 2. Terminate client peripherals & any remaining process tree cleanly (clients first)
    for p in reversed(procs):
        if p.poll() is None:
            _kill_proc_tree(p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lanzador único: Cerebro 24/7 + Audio + Cockpit 3D Unificado")
    parser.add_argument(
        "--init-checkpoint",
        type=pathlib.Path,
        default=_default_init_checkpoint(),
        help="Checkpoint inicial si brain_live.safetensors no existe aún",
    )
    parser.add_argument(
        "--live-checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_live.safetensors"),
        help="Checkpoint vivo persistente de brain_daemon.py",
    )
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--daemon-port", type=int, default=8766)
    parser.add_argument("--viz-port", type=int, default=8765)
    parser.add_argument("--sleep-idle-sec", type=float, default=180.0)
    parser.add_argument("--save-interval", type=float, default=60.0)
    parser.add_argument("--mic-device", type=str, default=None)
    parser.add_argument("--mic-gain", type=float, default=25.0)
    parser.add_argument("--headless", action="store_true", help="Desactivar hardware micrófono/altavoz en el puente de audio")
    parser.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente")
    parser.add_argument(
        "--view",
        type=str,
        default="classroom",
        choices=["classroom", "brain", "split"],
        help="Vista inicial del cockpit WebGL (classroom por defecto)",
    )
    parser.add_argument(
        "--no-audio",
        "--no-audio-bridge",
        dest="no_audio",
        action="store_true",
        help="No lanzar el puente de audio main.py --attach-live",
    )
    parser.add_argument("--no-rust", action="store_true", help="Desactivar neuro_rust_core")
    parser.add_argument("--duration", type=float, default=None, help="Duración opcional en segundos antes de apagar limpio")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    py = sys.executable
    procs: List[subprocess.Popen] = []
    stop_requested = False

    def _sig_handler(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    daemon_cmd = [
        py,
        str(_ROOT / "brain_daemon.py"),
        "--init-checkpoint",
        str(args.init_checkpoint),
        "--live-checkpoint",
        str(args.live_checkpoint),
        "--passphrase",
        str(args.passphrase),
        "--host",
        str(args.host),
        "--port",
        str(args.daemon_port),
        "--sleep-idle-sec",
        str(args.sleep_idle_sec),
        "--save-interval",
        str(args.save_interval),
    ]
    if args.no_rust:
        daemon_cmd.append("--no-rust")

    print(f"[LaunchLive] 1/3 Iniciando demonio SNN continuo en http://{args.host}:{args.daemon_port} ...", flush=True)
    daemon_proc = subprocess.Popen(daemon_cmd, cwd=str(_ROOT), stdin=subprocess.DEVNULL)
    procs.append(daemon_proc)

    if not _wait_http_ok(f"http://{args.host}:{args.daemon_port}/status", timeout_s=25.0, procs=[daemon_proc]):
        print("[LaunchLive] Error: brain_daemon.py no respondió a tiempo.", flush=True)
        _stop_all(procs, args.host, args.daemon_port)
        return 1

    try:
        if not args.no_audio:
            bridge_cmd = [
                py,
                str(_ROOT / "main.py"),
                "--attach-live",
                "--no-tui",
                "--live-host",
                str(args.host),
                "--live-port",
                str(args.daemon_port),
                "--mic-gain",
                str(args.mic_gain),
            ]
            if args.mic_device is not None:
                bridge_cmd.extend(["--mic-device", str(args.mic_device)])
            if args.headless:
                bridge_cmd.append("--headless")
            print("[LaunchLive] 2/3 Acoplando puente acústico (micrófono/altavoz, --no-tui)...", flush=True)
            bridge_proc = subprocess.Popen(bridge_cmd, cwd=str(_ROOT), stdin=subprocess.DEVNULL)
            procs.append(bridge_proc)

        viz_cmd = [
            py,
            str(_ROOT / "visualizer_3d" / "server.py"),
            "--attach-live",
            "--live-host",
            str(args.host),
            "--live-port",
            str(args.daemon_port),
            "--host",
            str(args.host),
            "--port",
            str(args.viz_port),
        ]
        viz_base = f"http://{args.host}:{args.viz_port}/"
        viz_url = f"{viz_base}?view={args.view}"
        print(f"[LaunchLive] 3/3 Iniciando cockpit 3D unificado en {viz_url} ...", flush=True)
        viz_proc = subprocess.Popen(viz_cmd, cwd=str(_ROOT), stdin=subprocess.DEVNULL)
        procs.append(viz_proc)

        if not _wait_http_ok(viz_base, timeout_s=15.0, procs=procs):
            print("[LaunchLive] Error: visualizer_3d/server.py no respondió a tiempo.", flush=True)
            _stop_all(procs, args.host, args.daemon_port)
            return 1

        if not args.no_browser:
            try:
                webbrowser.open(viz_url)
            except Exception:
                pass

        print(f"[LaunchLive] Cockpit 3D unificado listo -> {viz_url} (Ctrl+C para apagar limpio)", flush=True)
        t0 = time.perf_counter()
        while not stop_requested:
            if args.duration is not None and (time.perf_counter() - t0) >= float(args.duration):
                break
            if any(p.poll() is not None for p in procs):
                print("[LaunchLive] Un subproceso terminó inesperadamente; cerrando...", flush=True)
                break
            time.sleep(0.15)
    except KeyboardInterrupt:
        print("\n[LaunchLive] Detención solicitada por el usuario...", flush=True)
    finally:
        _stop_all(procs, args.host, args.daemon_port)
        print("[LaunchLive] Todos los procesos detenidos limpiamente.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
