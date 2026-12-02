"""Tests for the autonomous video/audio immersion trainer and mirror-neuron loop."""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from scipy.io import wavfile

from core.imitation_drive import ImitationDrive
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain
from data.download_connectome import generate_drosophila_connectome
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.media_feeder import MediaFeeder
from sensory_motor.vocal_tract import VocalTractSynthesizer


def _make_synthetic_vowel_phrase(sample_rate: int = 16000, duration_s: float = 0.6) -> np.ndarray:
    """Synthesize a clean harmonic vowel-like phrase (F0=150Hz, F1=500Hz, F2=1500Hz)."""
    t = np.arange(int(sample_rate * duration_s), dtype=np.float64) / sample_rate
    env = np.sin(np.pi * t / duration_s) ** 0.5
    sig = env * (
        0.45 * np.sin(2.0 * np.pi * 150.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 500.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1500.0 * t)
    )
    return sig.astype(np.float32)


def test_media_feeder_vad_skips_silence(tmp_path: pathlib.Path) -> None:
    sr = 16000
    silence = np.zeros(int(sr * 1.0), dtype=np.float32)
    phrase = _make_synthetic_vowel_phrase(sr, duration_s=0.6)
    audio = np.concatenate([silence, phrase, silence, phrase, silence])
    wav_path = tmp_path / "vad_test.wav"
    wavfile.write(wav_path, sr, (audio * 32767.0).astype(np.int16))

    feeder = MediaFeeder(str(wav_path), sample_rate=sr, min_chunk_sec=0.35, max_chunk_sec=1.0)
    chunks = list(feeder.iter_chunks(epochs=1))
    assert len(chunks) == 2
    for ch in chunks:
        assert ch.samples.size >= int(0.35 * sr)
        assert float(np.sqrt(np.mean(ch.samples ** 2))) > 0.05


def test_imitation_drive_50_cycles_learns_and_modifies_motor_weights() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    bundle = generate_drosophila_connectome(num_neurons=256, avg_degree=12, seed=5)
    graph = build_unified_brain(
        bundle,
        num_cochlea=64,
        num_a1=256,
        num_wernicke=256,
        num_arcuate=64,
        num_broca=192,
        num_motor=48,
        num_gaba_safety=32,
        device=device,
        seed=5,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(
        graph,
        config=RSTDPConfig(dt_ms=1.0, learning_rate=0.025, tau_elig_ms=500.0),
    )
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    vocal = VocalTractSynthesizer(graph.regions.motor_cortex_m1, dt_ms=4.0, use_speaker=False)

    drive = ImitationDrive(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        cochlea=cochlea,
        vocal_tract=vocal,
        dt_ms=1.0,
        speed_steps=4,
        prune_every=25,
        prune_min_weight=0.005,
    )

    # Track incoming weights to motor_cortex_m1
    motor_start = graph.regions.motor_cortex_m1.start
    motor_stop = graph.regions.motor_cortex_m1.stop
    motor_edge_mask = (graph.post_idx >= motor_start) & (graph.post_idx < motor_stop)
    initial_motor_weights = graph.weights[motor_edge_mask].clone()
    initial_synapses = graph.num_synapses

    phrase = _make_synthetic_vowel_phrase(duration_s=0.35)
    sims = []
    voicings = []
    for _ in range(50):
        m = drive.run_cycle(phrase, sample_rate=16000, preview_audio=False)
        sims.append(m.similarity)
        voicings.append(m.vocal_state.voicing)

    late_sim = float(np.mean(sims[-10:]))

    # Re-evaluate motor weights (note: pruning may have changed edge count, so compare total L1/count or mean)
    motor_edge_mask_after = (graph.post_idx >= motor_start) & (graph.post_idx < motor_stop)
    after_motor_weights = graph.weights[motor_edge_mask_after]

    assert drive.rolling_baseline > 0.45
    assert late_sim > 0.45
    assert gaba.seizure_risk < 0.15, f"Seizure risk too high: {gaba.seizure_risk:.3f}"
    assert (max(voicings) - min(voicings)) > 0.08, "Voicing appears locked rather than syllabically modulated"
    assert max(sims) > 0.35
    assert (
        after_motor_weights.numel() != initial_motor_weights.numel()
        or not torch.allclose(after_motor_weights, initial_motor_weights)
    )
    assert graph.num_synapses <= initial_synapses
