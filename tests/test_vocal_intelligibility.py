"""Tests for physical VocalTractSynthesizer acoustics and anti-reward-hacking MFCC+ΔMFCC similarity."""

from __future__ import annotations

import numpy as np
import torch

from core.imitation_drive import compute_mfcc_delta_similarity
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import VocalTractSynthesizer, extract_oracle_motor_trajectory


def _to_cochleagram(samples: np.ndarray, sample_rate: int = 16000, dt_ms: float = 4.0) -> np.ndarray:
    coch = CochleaTransducer(slice(0, 64), device=torch.device("cpu"), use_mic=False)
    i_ext = torch.zeros(64, dtype=torch.float32)
    hop = max(16, int(round(sample_rate * dt_ms / 1000.0)))
    frames = []
    for s in range(0, len(samples) - hop + 1, hop):
        i_ext.zero_()
        bands, _ = coch.step(dt_ms, (s * 1000.0) / sample_rate, i_ext, external_audio=samples[s : s + hop])
        frames.append(bands)
    return np.asarray(frames, dtype=np.float32)


def _make_dynamic_word(sample_rate: int = 16000, dt_ms: float = 4.0) -> np.ndarray:
    """Create a dynamic speech-like trajectory (vowel glide -> voiceless burst -> vowel glide)."""
    vt = VocalTractSynthesizer(slice(0, 96), sample_rate=sample_rate, dt_ms=dt_ms, use_speaker=False)
    hop = max(16, int(round(sample_rate * dt_ms / 1000.0)))
    n_frames = 140  # 560 ms
    chunks = []
    for i in range(n_frames):
        t_frac = i / float(n_frames - 1)
        if i < 55:
            p = i / 54.0
            f0 = 168.0 - 10.0 * p
            f1 = 360.0 + 440.0 * p
            f2 = 880.0 + 520.0 * p
            f3 = 2500.0 + 180.0 * p
            v = 0.72 * np.sin(np.pi * min(1.0, (i + 3) / 55.0))
            asp = 0.01
            ff = 3200.0
        elif i < 72:
            f0 = 158.0
            f1, f2, f3 = 520.0, 1550.0, 2650.0
            v = 0.0
            asp = 0.50 if i >= 62 else 0.02
            ff = 4200.0
        else:
            p = (i - 72) / float(n_frames - 73)
            f0 = 156.0 - 18.0 * p
            f1 = 740.0 - 300.0 * p
            f2 = 1350.0 + 750.0 * p
            f3 = 2600.0 + 350.0 * p
            v = 0.68 * np.sin(np.pi * max(0.08, 1.0 - 0.85 * p))
            asp = 0.01
            ff = 3200.0
        chunks.append(
            vt.synthesize_frame(
                num_samples=hop,
                f0_hz=float(f0),
                f1_hz=float(f1),
                f2_hz=float(f2),
                f3_hz=float(f3),
                voicing=float(v),
                aspiration=float(asp),
                fric_freq_hz=float(ff),
                fric_bw_hz=1100.0,
                glottal_tension=0.45,
                gain=1.0,
            )
        )
    out = np.concatenate(chunks).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out * (0.60 / peak)).astype(np.float32)
    return out


def test_vocal_tract_broadband_harmonics_frication_and_silence() -> None:
    sr = 16000
    vt = VocalTractSynthesizer(slice(0, 96), sample_rate=sr, dt_ms=1.0, use_speaker=False)

    # 1. Exact silence when unstimulated
    zero_sp = torch.zeros(96, dtype=torch.bool)
    silent, silent_state = vt.step(zero_sp, dt_ms=1.0, enqueue_speaker=False)
    assert silent_state.voicing == 0.0
    assert float(np.sqrt(np.mean(silent * silent))) == 0.0

    # 2. Low-F0 (~100 Hz) + front vowel M1 pattern still carries >10% energy in 1000-3500 Hz
    sp_front = torch.zeros(96, dtype=torch.bool)
    sp_front[0:16] = True   # Pool 0 voicing active
    sp_front[16:24] = True  # Pool 1 low half active -> low F0 (~90-115 Hz)
    sp_front[32:40] = True  # Pool 2 agonist (open)
    sp_front[48:56] = True  # Pool 3 agonist (front vowel F2 ~ 2400 Hz)
    sp_front[64:72] = True  # Pool 4 agonist (spread lips F3 ~ 3100 Hz)

    voiced_blocks = [vt.step(sp_front, dt_ms=1.0, enqueue_speaker=False)[0] for _ in range(180)]
    voiced = np.concatenate(voiced_blocks[25:])
    assert vt.state.f0_hz < 130.0
    spec = np.abs(np.fft.rfft(voiced)) ** 2
    freqs = np.fft.rfftfreq(len(voiced), 1.0 / sr)
    tot = float(spec[freqs >= 80.0].sum()) + 1e-12
    mid_hi_ratio = float(spec[(freqs >= 1000.0) & (freqs <= 3500.0)].sum()) / tot
    assert mid_hi_ratio > 0.10, f"Expected broadband harmonics >10% in 1-3.5kHz, got {mid_hi_ratio:.3f}"

    # 3. Pool 5 voiceless frication branch produces high-frequency >2500 Hz consonant energy
    vt.reset_state()
    sp_fric = torch.zeros(96, dtype=torch.bool)
    sp_fric[80:96] = True
    fric_blocks = [vt.step(sp_fric, dt_ms=1.0, enqueue_speaker=False)[0] for _ in range(120)]
    fric = np.concatenate(fric_blocks[20:])
    assert vt.state.aspiration > 0.15
    assert float(np.sqrt(np.mean(fric * fric))) > 0.01
    fspec = np.abs(np.fft.rfft(fric)) ** 2
    ffreqs = np.fft.rfftfreq(len(fric), 1.0 / sr)
    hi_fric = float(fspec[ffreqs >= 2500.0].sum()) / (float(fspec.sum()) + 1e-12)
    assert hi_fric > 0.35, f"Expected fricative >2.5kHz ratio >0.35, got {hi_fric:.3f}"


def test_mfcc_delta_similarity_blocks_reward_hacking() -> None:
    sr = 16000
    x_dyn = _make_dynamic_word(sample_rate=sr, dt_ms=4.0)
    c_tgt = _to_cochleagram(x_dyn, sample_rate=sr, dt_ms=4.0)

    sim_self, det_self = compute_mfcc_delta_similarity(c_tgt, c_tgt)
    assert sim_self > 0.99
    assert det_self["var_penalty"] > 0.95

    t = np.arange(len(x_dyn), dtype=np.float64) / sr
    flat_hum = (0.15 * np.sin(2.0 * np.pi * 145.0 * t) + 0.11 * np.sin(2.0 * np.pi * 435.0 * t)).astype(np.float32)
    c_hum = _to_cochleagram(flat_hum, sample_rate=sr, dt_ms=4.0)
    sim_hum, det_hum = compute_mfcc_delta_similarity(c_tgt, c_hum)
    assert sim_hum < 0.20, f"Flat hum scored too high: {sim_hum:.3f}"
    assert det_hum["var_penalty"] < 0.25, f"Flat hum var_penalty too lenient: {det_hum['var_penalty']:.3f}"

    rng = np.random.default_rng(7)
    white_noise = (0.08 * rng.standard_normal(len(x_dyn))).astype(np.float32)
    c_wn = _to_cochleagram(white_noise, sample_rate=sr, dt_ms=4.0)
    sim_wn, _ = compute_mfcc_delta_similarity(c_tgt, c_wn)
    assert sim_wn < 0.20, f"White noise scored too high: {sim_wn:.3f}"


def test_oracle_reconstruction_physical_ceiling() -> None:
    sr = 16000
    dt_ms = 4.0
    x_dyn = _make_dynamic_word(sample_rate=sr, dt_ms=dt_ms)
    traj = extract_oracle_motor_trajectory(x_dyn, sample_rate=sr, dt_ms=dt_ms)
    hop = max(16, int(round(sr * dt_ms / 1000.0)))

    vt = VocalTractSynthesizer(slice(0, 96), sample_rate=sr, dt_ms=dt_ms, use_speaker=False)
    chunks = [
        vt.synthesize_frame(
            num_samples=hop,
            f0_hz=float(traj["f0_hz"][i]),
            f1_hz=float(traj["f1_hz"][i]),
            f2_hz=float(traj["f2_hz"][i]),
            f3_hz=float(traj["f3_hz"][i]),
            voicing=float(traj["voicing"][i]),
            aspiration=float(traj["aspiration"][i]),
            fric_freq_hz=float(traj["fric_freq_hz"][i]),
            fric_bw_hz=1100.0,
            glottal_tension=0.45,
            gain=1.0,
        )
        for i in range(len(traj["f0_hz"]))
    ]
    x_rec = np.concatenate(chunks).astype(np.float32)
    assert np.isfinite(x_rec).all()

    c_tgt = _to_cochleagram(x_dyn, sample_rate=sr, dt_ms=dt_ms)
    c_rec = _to_cochleagram(x_rec, sample_rate=sr, dt_ms=dt_ms)
    sim, details = compute_mfcc_delta_similarity(c_tgt, c_rec)
    assert sim > 0.55, f"Oracle reconstruction similarity too low: {sim:.3f} ({details})"
