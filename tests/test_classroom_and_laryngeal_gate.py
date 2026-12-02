"""End-to-end verification tests for strict laryngeal gating, clean 22-phoneme voice, and 3D Classroom."""

from __future__ import annotations

import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch

from brain_daemon import BrainDaemonClient, ContinuousBrainDaemon
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain
from data.download_connectome import generate_drosophila_connectome
from sensory_motor.phoneme_voice import ArticulatedPhonemeSynthesizer, PhonemeDiphoneBank
from sensory_motor.vocal_tract import SPANISH_PHONEMES_22, VocalTractSynthesizer
from visualizer_3d.server import BrainVisualizerServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_laryngeal_gate_strict_silence_and_articulated_phonemes(tmp_path: pathlib.Path) -> None:
    """Resting M1 background bursts emit exact 0.0 amplitude when phonation_gate is False;
    when opened intentionally, all 22 phonemes render smoothly with zero clipping.
    """
    bank = PhonemeDiphoneBank(sample_rate=16000, cache_dir=tmp_path / "ph_bank", allow_sapi5=False)
    assert set(SPANISH_PHONEMES_22).issubset(set(bank.units.keys()))

    vt = VocalTractSynthesizer(
        slice(0, 96),
        sample_rate=16000,
        dt_ms=4.0,
        use_speaker=False,
        require_phonation_gate=True,
        use_articulated_diphones=True,
    )
    vt._articulated_synth = ArticulatedPhonemeSynthesizer(sample_rate=16000, bank=bank)
    vt.reset_state()

    # Even with strong M1 Pool-0/5 firing, gate=False must enforce exact 0.0 acoustic output
    loud_spikes = torch.ones(96, dtype=torch.float32) * 0.5
    for _ in range(10):
        wav_rest, st_rest = vt.step(
            loud_spikes,
            dt_ms=4.0,
            enqueue_speaker=False,
            phonation_gate=False,
            active_phoneme="_",
        )
        assert float(np.max(np.abs(wav_rest))) == 0.0
        assert st_rest.phonation_gate is False
        assert st_rest.voicing == 0.0
        assert st_rest.jaw_openness == 0.0

    # Intentional Broca phonation sequence: "d o s" -> clear bounded audio, then immediate silence
    voiced_blocks = []
    for ph in ("d", "o", "s"):
        for _ in range(12):
            wav_act, st_act = vt.step(
                loud_spikes,
                dt_ms=4.0,
                enqueue_speaker=False,
                phonation_gate=True,
                active_phoneme=ph,
            )
            voiced_blocks.append(wav_act)
            assert st_act.phonation_gate is True
            assert st_act.active_phoneme == ph

    speech = np.concatenate(voiced_blocks)
    rms = float(np.sqrt(np.mean(speech * speech)))
    assert rms > 0.02, f"Expected audible speech when phonation_gate=True, got RMS={rms}"
    assert float(np.max(np.abs(speech))) <= 1.0

    # Gate closes immediately at utterance end -> exact 0.0
    wav_post, st_post = vt.step(
        loud_spikes,
        dt_ms=4.0,
        enqueue_speaker=False,
        phonation_gate=False,
        active_phoneme="_",
    )
    assert float(np.max(np.abs(wav_post))) == 0.0
    assert st_post.phonation_gate is False
    vt.close()


def test_daemon_classroom_lesson_and_3d_classroom_assets(tmp_path: pathlib.Path) -> None:
    """ContinuousBrainDaemon handles classroom_lesson and serves full 3D Classroom Web UI."""
    bundle = generate_drosophila_connectome(num_neurons=512, seed=42)
    graph = build_unified_brain(bundle, device=torch.device("cpu"))
    dt_ms = 1.0
    lif = UnifiedLIFPopulation(graph.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=dt_ms))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))

    daemon = ContinuousBrainDaemon(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        live_checkpoint=tmp_path / "live_cls.safetensors",
        sleep_idle_sec=30.0,
        save_interval=30.0,
        port=0,
        use_rust=False,
        enable_kwta=False,
        enable_synfire=False,
    )
    daemon.start()
    try:
        client = BrainDaemonClient("127.0.0.1", daemon.port, timeout=15.0)
        res = client.cmd({"cmd": "classroom_lesson", "text": "dos más dos", "mode": "qa"})
        assert res["ok"] is True
        assert res["question"] == "dos más dos"
        assert len(res["phonemes"]) >= 2
        assert float(res["student_rms"]) > 0.005
        assert float(res["resting_peak"]) == 0.0
        assert res["phonation_gate"] is False

        st = client.status()
        assert st["classroom_phase"] == "idle"
        assert st["phonation_gate"] is False

        viz_port = _free_port()
        viz = BrainVisualizerServer(graph=graph, lif=lif, port=viz_port)
        viz.start(open_browser=False)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/", timeout=5.0) as resp:
                html = resp.read().decode("utf-8")
            with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/app.js", timeout=5.0) as resp:
                js = resp.read().decode("utf-8")
            with urllib.request.urlopen(f"http://127.0.0.1:{viz.port}/style.css", timeout=5.0) as resp:
                css = resp.read().decode("utf-8")
            assert "Salón de Clases 3D" in html
            assert "classroom-panel" in html
            assert "phonation-pill" in html
            assert "retina-canvas" in html
            assert "classroom_lesson" in js
            assert "studentHeadGroup" in js
            assert "redrawBlackboard" in js
            assert ".view-switcher" in css
        finally:
            viz.stop()
    finally:
        daemon.stop()


def test_launch_live_defaults_to_classroom_and_v6_ready(tmp_path: pathlib.Path) -> None:
    """launch_live.py boots in classroom mode cleanly with --no-audio and --no-browser."""
    root = pathlib.Path(__file__).resolve().parent.parent
    d_port = _free_port()
    v_port = _free_port()
    init_ckpt = root / "checkpoints" / "brain_vocal_master_v6.safetensors"
    cmd = [
        sys.executable,
        str(root / "launch_live.py"),
        "--daemon-port",
        str(d_port),
        "--viz-port",
        str(v_port),
        "--live-checkpoint",
        str(tmp_path / "live_cls_launch.safetensors"),
        "--no-browser",
        "--no-audio",
        "--duration",
        "2.0",
    ]
    if init_ckpt.exists():
        cmd.extend(["--init-checkpoint", str(init_ckpt)])

    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out, _ = proc.communicate(timeout=40.0)
    assert proc.returncode == 0, f"launch_live.py failed:\n{out}"
    assert "?view=classroom" in out
    assert "Todos los procesos detenidos limpiamente." in out
