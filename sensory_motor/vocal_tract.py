"""Motor Cortex (M1) spike trains -> Organic Liljencrants-Fant (LF) physical vocal tract.

Pure spiking neuromuscular synthesis (ZERO canned words, ZERO phonetic strings):
- Reads 6 functional neural pools in `motor_cortex_m1` in dt-invariant firing rate (Hz):
  * Pool 0: Glottal Voicing gate (silent at rest below `voicing_threshold_hz`)
  * Pool 1: Glottal F0 pitch (push-pull [lo_half, hi_half] -> 80..225 Hz)
  * Pool 2: Jaw openness / F1 formant (push-pull [open, close] -> 250..920 Hz)
  * Pool 3: Tongue frontness / F2 formant (push-pull [front, back] -> 700..2550 Hz)
  * Pool 4: Lip spread/round / F3 formant (push-pull [spread, round] -> 2050..3250 Hz)
  * Pool 5: Frication / aspiration & turbulence spectral locus (rate -> intensity,
            push-pull -> fricative center frequency 2200..6400 Hz for bursts/sibilants)
- Liljencrants-Fant (LF) broadband glottal source with harmonics up to Nyquist
  (~45+ harmonics at speech F0) + micro-jitter & shimmer.
- Cascaded 2nd-order all-pole Klatt digital formant resonators (F1 -> F2 -> F3 -> F4)
  + lip radiation filter + parallel high-frequency fricative/plosive branch.
- Non-blocking real-time speaker output via `sounddevice`.
"""

from __future__ import annotations

import collections
import pathlib
import threading
from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile

if os.environ.get("NEURO_HEADLESS") == "1":
    sd = None
else:
    try:
        import sounddevice as sd
    except Exception:  # pragma: no cover
        sd = None


@dataclass
class VocalState:
    """Instantaneous physical vocal tract parameters decoded from M1 spikes."""

    voicing: float = 0.0
    f0_hz: float = 150.0
    f1_hz: float = 550.0
    f2_hz: float = 1575.0
    f3_hz: float = 2625.0
    aspiration: float = 0.0
    motor_rate_hz: float = 0.0
    voicing_pool_hz: float = 0.0
    jaw_openness: float = 0.5
    tongue_frontness: float = 0.5
    lip_spread: float = 0.5
    glottal_tension: float = 0.5
    fric_freq_hz: float = 4200.0
    phonation_gate: bool = False
    active_phoneme: str = "_"


def _bandpass_resonator_coeffs(
    freq_hz: float, bw_hz: float, sample_rate: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Unity-peak 2nd-order digital bandpass resonator for fricative/burst shaping."""
    f = float(np.clip(freq_hz, 200.0, 0.46 * sample_rate))
    bw = float(np.clip(bw_hz, 80.0, 4000.0))
    r = float(np.exp(-np.pi * bw / sample_rate))
    theta = float(2.0 * np.pi * f / sample_rate)
    gain = 1.0 - r
    b = np.array([gain, 0.0, -gain * r], dtype=np.float64)
    a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
    return b, a


def _allpole_resonator_coeffs(
    freq_hz: float, bw_hz: float, sample_rate: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Unity-DC-gain 2nd-order all-pole Klatt formant resonator (cascade-safe)."""
    f = float(np.clip(freq_hz, 80.0, 0.45 * sample_rate))
    bw = float(np.clip(bw_hz, 30.0, 2200.0))
    r = float(np.exp(-np.pi * bw / sample_rate))
    theta = float(2.0 * np.pi * f / sample_rate)
    c = float(-2.0 * r * np.cos(theta))
    r2 = float(r * r)
    a = np.array([1.0, c, r2], dtype=np.float64)
    b = np.array([max(1e-6, 1.0 + c + r2), 0.0, 0.0], dtype=np.float64)
    return b, a


class VocalTractSynthesizer:
    """Converts motor_cortex_m1 spike trains into real-time glottal + oral cavity audio."""

    def __init__(
        self,
        motor_slice: slice,
        sample_rate: int = 16000,
        tau_muscle_ms: float = 10.0,
        dt_ms: float = 1.0,
        use_speaker: bool = True,
        voicing_threshold_hz: float = 12.0,
        require_phonation_gate: bool = False,
        use_articulated_diphones: bool = False,
    ) -> None:
        self.motor_slice = motor_slice
        self.num_motor = max(0, motor_slice.stop - motor_slice.start)
        self.sample_rate = int(sample_rate)
        self.tau_muscle_ms = float(tau_muscle_ms)
        self.dt_ms = float(dt_ms)
        self.voicing_threshold_hz = float(voicing_threshold_hz)
        self.require_phonation_gate = bool(require_phonation_gate)
        self.use_articulated_diphones = bool(use_articulated_diphones)
        self._articulated_synth = None
        if self.use_articulated_diphones:
            from sensory_motor.phoneme_voice import ArticulatedPhonemeSynthesizer

            self._articulated_synth = ArticulatedPhonemeSynthesizer(sample_rate=self.sample_rate)

        # 6 equal functional pools (+ push-pull halves for Pools 1..5)
        self.pool_size = max(1, self.num_motor // 6)
        self.pool_rates_hz = np.zeros(6, dtype=np.float32)
        # Push-pull differences (Hz): [F0 hi-lo, F1 open-close, F2 front-back, F3 spread-round, Fric hi-lo]
        self.push_pull_hz = np.zeros(5, dtype=np.float32)

        # Theta-band (3.2 - 5.5 Hz) subglottal respiratory oscillator gated by CPG spikes
        self._syllabic_phase: float = 0.0
        self._cpg_rate_hz: float = 10.0

        self.state = VocalState()
        self._glottal_phase: float = 0.0

        # Continuous filter states for 4 cascaded all-pole oral formants + parallel fricative + lip + HPF
        self._zi_f1 = np.zeros(2, dtype=np.float64)
        self._zi_f2 = np.zeros(2, dtype=np.float64)
        self._zi_f3 = np.zeros(2, dtype=np.float64)
        self._zi_f4 = np.zeros(2, dtype=np.float64)
        self._zi_fric = np.zeros(2, dtype=np.float64)
        self._prev_lip_x: float = 0.0

        self._hp_sos = signal.butter(
            2, 85.0, btype="highpass", fs=self.sample_rate, output="sos"
        )
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)
        self._pres_sos = signal.butter(
            2,
            [1100.0, min(4800.0, 0.45 * self.sample_rate)],
            btype="bandpass",
            fs=self.sample_rate,
            output="sos",
        )
        self._pres_zi = np.zeros((self._pres_sos.shape[0], 2), dtype=np.float64)

        self._smooth_f1: float = 550.0
        self._smooth_f2: float = 1575.0
        self._smooth_f3: float = 2625.0
        self._smooth_f0: float = 150.0
        self._smooth_fric_freq: float = 4200.0
        self.jaw_openness: float = 0.50
        self.tongue_frontness: float = 0.50
        self.lip_spread: float = 0.50
        self.glottal_tension: float = 0.50

        self._subglottal_p: float = 0.0
        self._voicing_env: float = 0.0
        self._last_voicing: float = 0.0
        self._last_aspiration: float = 0.0
        self._last_f0: float = 150.0
        self._last_f1: float = 550.0
        self._last_f2: float = 1575.0
        self._last_f3: float = 2625.0
        self._last_fric_freq: float = 4200.0
        self._last_out_sample: float = 0.0
        self._jitter_val: float = 0.0
        self._shimmer_val: float = 0.0
        self._prev_jitter: float = 0.0
        self._prev_shimmer: float = 0.0
        self._tremor_phase: float = 0.0
        self._fric_env: float = 0.0
        self._fric_lp_prev: float = 0.0
        self._plosive_pressure: float = 0.0
        self._prev_asp_target: float = 0.0
        self._rng_art = np.random.default_rng(1337)

        # Non-blocking speaker output buffer
        self._lock = threading.Lock()
        self._out_queue: collections.deque[np.ndarray] = collections.deque(maxlen=2048)
        self._stream = None
        self.speaker_active = False

        if use_speaker and sd is not None:
            self._start_speaker_stream()

    def reset_state(self) -> None:
        """Reset acoustic filter/muscle transients to silent resting baseline."""
        self.pool_rates_hz.fill(0.0)
        self.push_pull_hz.fill(0.0)
        self._syllabic_phase = 0.0
        self._cpg_rate_hz = 10.0
        self._glottal_phase = 0.0
        self._zi_f1.fill(0.0)
        self._zi_f2.fill(0.0)
        self._zi_f3.fill(0.0)
        self._zi_f4.fill(0.0)
        self._zi_fric.fill(0.0)
        self._hp_zi.fill(0.0)
        self._pres_zi.fill(0.0)
        self._prev_lip_x = 0.0
        self._smooth_f0 = 150.0
        self._smooth_f1 = 550.0
        self._smooth_f2 = 1575.0
        self._smooth_f3 = 2625.0
        self._smooth_fric_freq = 4200.0
        self._subglottal_p = 0.0
        self._voicing_env = 0.0
        self._last_voicing = 0.0
        self._last_aspiration = 0.0
        self._last_f0 = 150.0
        self._last_f1 = 550.0
        self._last_f2 = 1575.0
        self._last_f3 = 2625.0
        self._last_fric_freq = 4200.0
        self._last_out_sample = 0.0
        self._jitter_val = 0.0
        self._shimmer_val = 0.0
        self._prev_jitter = 0.0
        self._prev_shimmer = 0.0
        self._tremor_phase = 0.0
        self._fric_env = 0.0
        self._fric_lp_prev = 0.0
        self._plosive_pressure = 0.0
        self._prev_asp_target = 0.0
        if self._articulated_synth is not None:
            self._articulated_synth.reset()
        self.state = VocalState()

    def _audio_callback(self, outdata, frames, time_info, status) -> None:  # pragma: no cover
        buf = np.zeros(frames, dtype=np.float32)
        filled = 0
        with self._lock:
            while self._out_queue and filled < frames:
                chunk = self._out_queue.popleft()
                take = min(len(chunk), frames - filled)
                buf[filled : filled + take] = chunk[:take]
                filled += take
                if take < len(chunk):
                    self._out_queue.appendleft(chunk[take:])
        if filled > 0:
            self._last_out_sample = float(buf[filled - 1])
        if filled < frames and abs(self._last_out_sample) > 1e-6:
            tail = frames - filled
            decay = (0.985 ** np.arange(1, tail + 1, dtype=np.float32)) * self._last_out_sample
            buf[filled:] = decay
            self._last_out_sample = float(decay[-1])
        outdata[:, 0] = buf

    def _start_speaker_stream(self) -> None:
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=max(512, int(self.sample_rate * 0.032)),
                callback=self._audio_callback,
            )
            self._stream.start()
            self.speaker_active = True
        except Exception:
            self._stream = None
            self.speaker_active = False

    def clear_speaker_queue(self) -> None:
        with self._lock:
            self._out_queue.clear()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            self.speaker_active = False

    def _lf_glottal_pulse(
        self,
        num_samples: int,
        f0_hz: float | np.ndarray,
        glottal_tension: float = 0.5,
        voicing_level: float = 1.0,
    ) -> np.ndarray:
        """Broadband Liljencrants-Fant (LF) glottal flow source with smooth ~0.4% organic jitter & shimmer."""
        t_vec = np.arange(num_samples, dtype=np.float64) / float(self.sample_rate)
        if voicing_level > 0.1:
            self._jitter_val = float(
                np.clip(
                    0.82 * self._jitter_val + 0.18 * self._rng_art.uniform(-0.0025, 0.0025),
                    -0.0025,
                    0.0025,
                )
            )
            self._shimmer_val = float(
                np.clip(
                    0.82 * self._shimmer_val + 0.18 * self._rng_art.uniform(-0.0025, 0.0025),
                    -0.0025,
                    0.0025,
                )
            )
            tremor_ang = 2.0 * np.pi * (self._tremor_phase + 5.4 * t_vec)
            self._tremor_phase = float((self._tremor_phase + 5.4 * (num_samples / float(self.sample_rate))) % 1.0)
            jitter_arr = np.linspace(self._prev_jitter, self._jitter_val, num_samples) + 0.0015 * np.sin(tremor_ang)
            shimmer_arr = np.linspace(self._prev_shimmer, self._shimmer_val, num_samples) + 0.0015 * np.cos(tremor_ang)
        else:
            self._jitter_val *= 0.6
            self._shimmer_val *= 0.6
            jitter_arr = np.linspace(self._prev_jitter, self._jitter_val, num_samples)
            shimmer_arr = np.linspace(self._prev_shimmer, self._shimmer_val, num_samples)

        self._prev_jitter = self._jitter_val
        self._prev_shimmer = self._shimmer_val

        f0_arr = np.asarray(f0_hz, dtype=np.float64) * (1.0 + jitter_arr)
        f0_arr = np.maximum(65.0, f0_arr)
        min_f0 = float(np.min(f0_arr))
        if f0_arr.ndim == 0:
            phase_incs = np.full(num_samples, float(f0_arr) / self.sample_rate, dtype=np.float64)
        else:
            phase_incs = f0_arr / self.sample_rate
        raw_phases = self._glottal_phase + np.cumsum(phase_incs)
        phases = (raw_phases - phase_incs[0]) % 1.0
        self._glottal_phase = float(raw_phases[-1] % 1.0)

        # Harmonics all the way to ~0.46 * sample_rate so F2/F3/F4 receive voiced excitation
        max_k = int(min(60, max(12, int(0.46 * self.sample_rate / max(65.0, min_f0)))))
        ks = np.arange(1, max_k + 1, dtype=np.float64)
        tilt = 1.84 - 0.35 * float(np.clip(glottal_tension, 0.0, 1.0))
        amps = 1.0 / (ks ** tilt)
        # Gentle anti-aliasing cosine roll-off above 0.38 * sample_rate
        harm_freqs = ks * min_f0
        nyq_limit = 0.46 * self.sample_rate
        roll_start = 0.36 * self.sample_rate
        taper = np.ones_like(ks)
        hi = harm_freqs > roll_start
        if np.any(hi):
            frac = np.clip((harm_freqs[hi] - roll_start) / max(1.0, nyq_limit - roll_start), 0.0, 1.0)
            taper[hi] = 0.5 * (1.0 + np.cos(np.pi * frac))
        amps *= taper

        two_pi_ph = (2.0 * np.pi) * phases[:, None]
        arg = two_pi_ph * ks[None, :] - 0.14 * (ks[None, :] - 1.0)
        pulse = np.sin(arg) @ amps
        return pulse * (1.0 + shimmer_arr) * 1.10

    def synthesize_frame(
        self,
        num_samples: int,
        f0_hz: float,
        f1_hz: float,
        f2_hz: float,
        f3_hz: float,
        voicing: float,
        aspiration: float,
        fric_freq_hz: float = 4200.0,
        fric_bw_hz: float = 1200.0,
        glottal_tension: float = 0.55,
        gain: float = 1.0,
        enqueue_speaker: bool = False,
    ) -> np.ndarray:
        """Render a physical acoustic block from instantaneous articulatory parameters."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)

        voicing_clamped = float(np.clip(voicing, 0.0, 1.0))
        asp_clamped = float(np.clip(aspiration, 0.0, 1.0))

        # Smooth raised-cosine + physiological attack/release envelope on fricatives/plosives
        block_ms = (1000.0 * num_samples) / float(self.sample_rate)
        tau_fric = 3.5 if asp_clamped >= self._fric_env else 5.0
        alpha_fric = float(np.exp(-block_ms / tau_fric))
        target_fric_env = self._fric_env * alpha_fric + asp_clamped * (1.0 - alpha_fric)
        cos_ramp = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, num_samples, dtype=np.float64))

        f0_arr = np.linspace(self._last_f0, float(f0_hz), num_samples, dtype=np.float64)
        voicing_arr = np.linspace(self._last_voicing, voicing_clamped, num_samples, dtype=np.float64)
        asp_arr = self._fric_env + (target_fric_env - self._fric_env) * cos_ramp
        self._fric_env = float(target_fric_env)
        f1_mid = 0.5 * (self._last_f1 + float(f1_hz))
        f2_mid = 0.5 * (self._last_f2 + float(f2_hz))
        f3_mid = 0.5 * (self._last_f3 + float(f3_hz))
        fric_mid = 0.5 * (self._last_fric_freq + float(fric_freq_hz))

        self._last_f0 = float(f0_hz)
        self._last_voicing = voicing_clamped
        self._last_aspiration = asp_clamped
        self._last_f1 = float(f1_hz)
        self._last_f2 = float(f2_hz)
        self._last_f3 = float(f3_hz)
        self._last_fric_freq = float(fric_freq_hz)

        # 1. Voiced LF excitation + soft glottal breathiness -> Cascaded all-pole tract (F1 -> F2 -> F3 -> F4)
        glottal = (
            self._lf_glottal_pulse(
                num_samples, f0_arr, glottal_tension=glottal_tension, voicing_level=voicing_clamped
            )
            * voicing_arr
        )
        breath_noise = self._rng_art.normal(0.0, 0.10, size=num_samples) * (0.04 * voicing_arr + 0.18 * asp_arr)
        src_voiced = glottal + breath_noise

        # Bandwidths match acoustic cavity losses; lip radiation provides natural +6 dB/oct
        b1, a1 = _allpole_resonator_coeffs(f1_mid, 68.0 + 0.03 * f1_mid, self.sample_rate)
        y1, self._zi_f1 = signal.lfilter(b1, a1, src_voiced, zi=self._zi_f1)

        b2, a2 = _allpole_resonator_coeffs(f2_mid, 85.0 + 0.025 * f2_mid, self.sample_rate)
        y2, self._zi_f2 = signal.lfilter(b2, a2, y1, zi=self._zi_f2)

        b3, a3 = _allpole_resonator_coeffs(f3_mid, 125.0 + 0.02 * f3_mid, self.sample_rate)
        y3, self._zi_f3 = signal.lfilter(b3, a3, y2, zi=self._zi_f3)

        b4, a4 = _allpole_resonator_coeffs(3550.0, 260.0, self.sample_rate)
        y4, self._zi_f4 = signal.lfilter(b4, a4, y3, zi=self._zi_f4)

        # Lip radiation (+6 dB/oct)
        y_lip = np.empty_like(y4)
        y_lip[0] = y4[0] - 0.96 * self._prev_lip_x
        if num_samples > 1:
            y_lip[1:] = y4[1:] - 0.96 * y4[:-1]
        self._prev_lip_x = float(y4[-1])

        y_pres, self._pres_zi = signal.sosfilt(self._pres_sos, y_lip, zi=self._pres_zi)
        voiced_out = 0.30 * (y_lip + 0.14 * y_pres)

        # Crisp plosive closure pressure buildup and short release burst transient
        if asp_clamped < 0.06 and voicing_clamped < 0.42 and f1_mid < 360.0:
            self._plosive_pressure = float(min(1.0, self._plosive_pressure + (block_ms / 18.0)))
        else:
            self._plosive_pressure = float(self._plosive_pressure * np.exp(-block_ms / 16.0))
        burst_env = np.ones(num_samples, dtype=np.float64)
        if (
            (asp_clamped - self._prev_asp_target > 0.06 and asp_clamped >= 0.24)
            and self._plosive_pressure > 0.25
        ):
            t_b = np.arange(num_samples, dtype=np.float64) / float(self.sample_rate)
            burst_env += 1.45 * self._plosive_pressure * np.exp(-t_b / 0.004)
            self._plosive_pressure *= float(np.exp(-block_ms / 8.0))
        self._prev_asp_target = asp_clamped

        # 2. Parallel high-frequency fricative / plosive burst tract with gentle de-harshing
        fric_src = self._rng_art.normal(0.0, 0.42, size=num_samples) * asp_arr * burst_env
        bf, af = _bandpass_resonator_coeffs(fric_mid, fric_bw_hz, self.sample_rate)
        y_fric, self._zi_fric = signal.lfilter(bf, af, fric_src, zi=self._zi_fric)
        y_fric_warm = np.empty_like(y_fric)
        y_fric_warm[0] = 0.82 * y_fric[0] + 0.18 * self._fric_lp_prev
        if num_samples > 1:
            y_fric_warm[1:] = 0.82 * y_fric[1:] + 0.18 * y_fric[:-1]
        self._fric_lp_prev = float(y_fric[-1])

        y_mix = (voiced_out + 0.28 * y_fric_warm) * float(max(0.0, gain))
        y_hp, self._hp_zi = signal.sosfilt(self._hp_sos, y_mix, zi=self._hp_zi)
        audio = np.tanh(y_hp * 1.10).astype(np.float32)

        if self.speaker_active and enqueue_speaker:
            with self._lock:
                self._out_queue.append(audio)
        return audio

    @torch.no_grad()
    def step(
        self,
        spikes: torch.Tensor,
        dt_ms: Optional[float] = None,
        cpg_spikes: Optional[torch.Tensor] = None,
        enqueue_speaker: bool = True,
        phonation_gate: Optional[bool] = None,
        active_phoneme: Optional[str] = None,
    ) -> Tuple[np.ndarray, VocalState]:
        """Decode M1 spike rates (Hz) -> continuous vocal tract control -> PCM audio block."""
        dt = float(dt_ms or self.dt_ms)
        num_samples = max(1, int(round(self.sample_rate * dt / 1000.0)))

        # Strict laryngeal / expiratory gate: exact 0.0 silence at rest/listening/sleep
        gate_blocked = (phonation_gate is False) or (
            self.require_phonation_gate and not bool(phonation_gate)
        )
        if gate_blocked:
            self.pool_rates_hz.fill(0.0)
            self.push_pull_hz.fill(0.0)
            self._subglottal_p = 0.0
            self._voicing_env = 0.0
            self._last_voicing = 0.0
            self._last_aspiration = 0.0
            self.jaw_openness = 0.0
            if self._articulated_synth is not None:
                self._articulated_synth.reset()
            self.state = VocalState(
                voicing=0.0,
                f0_hz=float(self._smooth_f0),
                f1_hz=float(self._smooth_f1),
                f2_hz=float(self._smooth_f2),
                f3_hz=float(self._smooth_f3),
                aspiration=0.0,
                motor_rate_hz=0.0,
                voicing_pool_hz=0.0,
                jaw_openness=0.0,
                tongue_frontness=float(self.tongue_frontness),
                lip_spread=0.35,
                glottal_tension=0.15,
                fric_freq_hz=float(self._smooth_fric_freq),
                phonation_gate=False,
                active_phoneme="_",
            )
            return np.zeros(num_samples, dtype=np.float32), self.state
        alpha_m = float(np.exp(-dt / self.tau_muscle_ms))
        hz_scale = 1000.0 / max(1e-3, dt)

        motor_spikes = spikes[self.motor_slice].detach().cpu().numpy().astype(np.float32)
        overall_m1_hz = float(np.mean(motor_spikes)) * hz_scale if motor_spikes.size > 0 else 0.0

        # dt-invariant spike-rate integration across 6 M1 neuromuscular pools
        for p in range(6):
            s = p * self.pool_size
            e = self.num_motor if p == 5 else min(self.num_motor, (p + 1) * self.pool_size)
            inst_hz = float(np.mean(motor_spikes[s:e])) * hz_scale if e > s else 0.0
            self.pool_rates_hz[p] = self.pool_rates_hz[p] * alpha_m + inst_hz * (1.0 - alpha_m)
            if p in (1, 2, 3, 4, 5) and (e - s) >= 2:
                mid = (s + e) // 2
                # Half 0 vs Half 1 push-pull differential
                diff_hz = (float(np.mean(motor_spikes[mid:e])) - float(np.mean(motor_spikes[s:mid]))) * hz_scale
                if p in (2, 3, 4):
                    # Pools 2 (open - close), 3 (front - back), 4 (spread - round) have agonist in first half
                    diff_hz = -diff_hz
                idx_pp = p - 1
                self.push_pull_hz[idx_pp] = self.push_pull_hz[idx_pp] * alpha_m + diff_hz * (1.0 - alpha_m)

        v_hz = float(self.pool_rates_hz[0])
        asp_hz = float(self.pool_rates_hz[5])

        above_v = max(0.0, v_hz - self.voicing_threshold_hz)
        above_asp = max(0.0, asp_hz - self.voicing_threshold_hz)
        motor_voicing = float(np.clip(above_v / 55.0, 0.0, 0.95))
        motor_asp = float(np.clip(above_asp / 50.0, 0.0, 0.85))

        # Push-pull neuromuscular targets across wide Spanish vowel + fricative ranges
        f0_tgt = float(np.clip(150.0 + 75.0 * np.tanh(float(self.push_pull_hz[0]) / 30.0), 80.0, 225.0))
        jaw_open = float(0.5 + 0.5 * np.tanh(float(self.push_pull_hz[1]) / 25.0))
        tongue_front = float(0.5 + 0.5 * np.tanh(float(self.push_pull_hz[2]) / 25.0))
        lip_spread = float(0.5 + 0.5 * np.tanh(float(self.push_pull_hz[3]) / 25.0))
        fric_locus = float(0.5 + 0.5 * np.tanh(float(self.push_pull_hz[4]) / 25.0))

        f1_tgt = 250.0 + 670.0 * jaw_open
        f2_tgt = 700.0 + 1850.0 * tongue_front
        f3_tgt = 2050.0 + 1200.0 * lip_spread
        fric_freq_tgt = 2200.0 + 4200.0 * fric_locus

        # Crisp single-stage articulatory inertia (6 ms) instead of double 22ms smearing
        alpha_art = float(np.exp(-dt / 6.0))
        self._smooth_f0 = self._smooth_f0 * alpha_art + f0_tgt * (1.0 - alpha_art)
        self._smooth_f1 = self._smooth_f1 * alpha_art + f1_tgt * (1.0 - alpha_art)
        self._smooth_f2 = self._smooth_f2 * alpha_art + f2_tgt * (1.0 - alpha_art)
        self._smooth_f3 = self._smooth_f3 * alpha_art + f3_tgt * (1.0 - alpha_art)
        self._smooth_fric_freq = self._smooth_fric_freq * alpha_art + fric_freq_tgt * (1.0 - alpha_art)
        self.jaw_openness = self.jaw_openness * alpha_art + jaw_open * (1.0 - alpha_art)
        self.tongue_frontness = self.tongue_frontness * alpha_art + tongue_front * (1.0 - alpha_art)
        self.lip_spread = self.lip_spread * alpha_art + lip_spread * (1.0 - alpha_art)
        self.glottal_tension = float(np.clip(0.35 + 0.50 * motor_voicing, 0.15, 0.90))

        # Optional CPG respiratory theta envelope when motor cortex drives voicing
        if cpg_spikes is not None and cpg_spikes.numel() > 0:
            cpg_hz = float(cpg_spikes.float().mean().item()) * hz_scale
            self._cpg_rate_hz = self._cpg_rate_hz * alpha_m + cpg_hz * (1.0 - alpha_m)
        resp_gate = 1.0
        if cpg_spikes is not None and motor_voicing > 0.0:
            theta_hz = 3.2 + 2.3 * min(1.0, self._cpg_rate_hz / 40.0)
            self._syllabic_phase = (self._syllabic_phase + theta_hz * (dt / 1000.0)) % 1.0
            resp_gate = 0.50 + 0.50 * (0.5 + 0.5 * float(np.sin(2.0 * np.pi * self._syllabic_phase)))

        p_sub_tgt = motor_voicing * resp_gate
        alpha_v = float(np.exp(-dt / 8.0))
        self._subglottal_p = self._subglottal_p * alpha_v + p_sub_tgt * (1.0 - alpha_v)
        self._voicing_env = self._subglottal_p

        # Strict threshold-gated silence at rest (zero background hiss when M1 is quiet)
        if motor_voicing == 0.0 and motor_asp == 0.0 and self._voicing_env < 1e-3:
            self._subglottal_p = 0.0
            self._voicing_env = 0.0
            self._last_voicing = 0.0
            self._last_aspiration = 0.0
            self.state = VocalState(
                voicing=0.0,
                f0_hz=float(self._smooth_f0),
                f1_hz=float(self._smooth_f1),
                f2_hz=float(self._smooth_f2),
                f3_hz=float(self._smooth_f3),
                aspiration=0.0,
                motor_rate_hz=overall_m1_hz,
                voicing_pool_hz=v_hz,
                jaw_openness=float(self.jaw_openness),
                tongue_frontness=float(self.tongue_frontness),
                lip_spread=float(self.lip_spread),
                glottal_tension=float(self.glottal_tension),
                fric_freq_hz=float(self._smooth_fric_freq),
                phonation_gate=bool(phonation_gate) if phonation_gate is not None else False,
                active_phoneme=str(active_phoneme or "_"),
            )
            silence = np.zeros(num_samples, dtype=np.float32)
            return silence, self.state

        voicing = float(np.clip(self._voicing_env, 0.0, 0.95))
        aspiration = float(np.clip(0.025 * voicing + motor_asp, 0.0, 0.85))
        gate_is_open = bool(phonation_gate) if phonation_gate is not None else (voicing > 0.01 or aspiration > 0.01)
        ph_sym = str(active_phoneme or "_")

        self.state = VocalState(
            voicing=voicing,
            f0_hz=float(self._smooth_f0),
            f1_hz=float(self._smooth_f1),
            f2_hz=float(self._smooth_f2),
            f3_hz=float(self._smooth_f3),
            aspiration=aspiration,
            motor_rate_hz=overall_m1_hz,
            voicing_pool_hz=v_hz,
            jaw_openness=float(self.jaw_openness),
            tongue_frontness=float(self.tongue_frontness),
            lip_spread=float(self.lip_spread),
            glottal_tension=float(self.glottal_tension),
            fric_freq_hz=float(self._smooth_fric_freq),
            phonation_gate=gate_is_open,
            active_phoneme=ph_sym,
        )

        if self._articulated_synth is not None and gate_is_open and ph_sym != "_":
            audio = self._articulated_synth.render_block(
                num_samples=num_samples,
                phoneme=ph_sym,
                phonation_gate=True,
                voicing=voicing,
                aspiration=aspiration,
                f0_hz=float(self._smooth_f0),
            )
            if self.speaker_active and enqueue_speaker and float(np.max(np.abs(audio))) > 0.0:
                with self._lock:
                    self._out_queue.append(audio)
            return audio, self.state

        audio = self.synthesize_frame(
            num_samples=num_samples,
            f0_hz=float(self._smooth_f0),
            f1_hz=float(self._smooth_f1),
            f2_hz=float(self._smooth_f2),
            f3_hz=float(self._smooth_f3),
            voicing=voicing,
            aspiration=aspiration,
            fric_freq_hz=float(self._smooth_fric_freq),
            fric_bw_hz=1200.0,
            glottal_tension=float(self.glottal_tension),
            gain=1.0,
            enqueue_speaker=enqueue_speaker,
        )
        return audio, self.state


def _median_smooth(arr: np.ndarray, kernel: int = 3) -> np.ndarray:
    if arr.size < kernel or kernel < 3:
        return arr.copy()
    pad = kernel // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    out = np.empty_like(arr)
    for i in range(arr.size):
        out[i] = float(np.median(padded[i : i + kernel]))
    return out


def extract_oracle_motor_trajectory(
    audio: np.ndarray,
    sample_rate: int = 16000,
    dt_ms: float = 4.0,
) -> Dict[str, np.ndarray]:
    """Extract ideal frame-by-frame articulatory parameters from a target waveform."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    hop = max(16, int(round(sample_rate * dt_ms / 1000.0)))
    n_frames = max(1, arr.size // hop)
    win = max(256, int(round(sample_rate * 0.025)))
    pad_arr = np.pad(arr, (win // 2, win // 2 + hop))
    hamm = np.hamming(win).astype(np.float64)
    freqs = np.fft.rfftfreq(win, 1.0 / sample_rate)

    rms_arr = np.zeros(n_frames, dtype=np.float32)
    voicing_arr = np.zeros(n_frames, dtype=np.float32)
    asp_arr = np.zeros(n_frames, dtype=np.float32)
    f0_arr = np.full(n_frames, np.nan, dtype=np.float64)
    f1_arr = np.full(n_frames, np.nan, dtype=np.float64)
    f2_arr = np.full(n_frames, np.nan, dtype=np.float64)
    f3_arr = np.full(n_frames, np.nan, dtype=np.float64)
    fric_freq_arr = np.full(n_frames, 4200.0, dtype=np.float64)

    lag_min = max(2, sample_rate // 280)
    lag_max = max(lag_min + 2, sample_rate // 70)
    lpc_order = 18

    for i in range(n_frames):
        s = i * hop
        fr = pad_arr[s : s + win].astype(np.float64)
        rms = float(np.sqrt(np.mean(fr * fr)))
        rms_arr[i] = rms
        if rms < 0.008:
            continue

        zcr = float(np.mean(fr[:-1] * fr[1:] < 0.0))
        sp = np.abs(np.fft.rfft(fr * hamm)) ** 2
        tot_e = float(sp.sum()) + 1e-12
        hi_ratio = float(sp[freqs > 2400.0].sum() / tot_e)

        # Spectral centroid for high-frequency bursts/fricatives
        hi_mask = freqs >= 1800.0
        if sp[hi_mask].sum() > 1e-12:
            fric_freq_arr[i] = float(
                np.clip(
                    np.sum(freqs[hi_mask] * sp[hi_mask]) / (sp[hi_mask].sum() + 1e-12),
                    2200.0,
                    6400.0,
                )
            )

        # Autocorrelation F0 + periodicity
        ac = np.correlate(fr, fr, mode="full")[win - 1 :]
        seg = ac[lag_min:lag_max]
        pk = int(np.argmax(seg)) + lag_min
        v_score = float(ac[pk] / (ac[0] + 1e-12))

        is_voiced = (v_score > 0.30 and hi_ratio < 0.48 and zcr < 0.30) or (
            v_score > 0.22 and hi_ratio < 0.20 and rms > 0.03
        )
        if is_voiced:
            f0_arr[i] = float(np.clip(sample_rate / float(pk), 80.0, 240.0))
            voicing_arr[i] = float(np.clip(rms * 4.5, 0.08, 0.95))
            if hi_ratio > 0.15:
                asp_arr[i] = float(np.clip(hi_ratio * rms * 3.0, 0.0, 0.35))
        elif hi_ratio >= 0.22 or zcr >= 0.20:
            asp_arr[i] = float(np.clip(rms * 6.0, 0.10, 0.85))
        else:
            # Soft release / nasal murmur
            voicing_arr[i] = float(np.clip(rms * 3.0, 0.0, 0.50))

        # Order-18 Levinson-Durbin LPC roots for F1, F2, F3
        pre_emp = np.empty_like(fr)
        pre_emp[0] = fr[0]
        pre_emp[1:] = fr[1:] - 0.97 * fr[:-1]
        y = pre_emp * hamm
        r = np.correlate(y, y, mode="full")[win - 1 : win + lpc_order]
        if r[0] > 1e-10:
            a = np.zeros(lpc_order + 1, dtype=np.float64)
            a[0] = 1.0
            err = r[0]
            for k in range(1, lpc_order + 1):
                acc = r[k] + float(np.dot(a[1:k], r[k - 1 : 0 : -1]))
                refl = -acc / (err + 1e-12)
                a_new = a.copy()
                a_new[1:k] = a[1:k] + refl * a[k - 1 : 0 : -1]
                a_new[k] = refl
                a = a_new
                err *= 1.0 - refl * refl
                if err <= 1e-12:
                    break
            roots = np.roots(a)
            roots = roots[np.imag(roots) > 0.001]
            angs = np.arctan2(np.imag(roots), np.real(roots))
            r_freqs = angs * (sample_rate / (2.0 * np.pi))
            r_bws = -0.5 * (sample_rate / (2.0 * np.pi)) * np.log(np.abs(roots) + 1e-12)
            cand = sorted(
                [(float(f), float(bw)) for f, bw in zip(r_freqs, r_bws) if 220.0 <= f <= 3500.0 and bw < 600.0],
                key=lambda item: item[0],
            )
            if len(cand) >= 1:
                f1_arr[i] = float(np.clip(cand[0][0], 240.0, 950.0))
            if len(cand) >= 2:
                # Avoid splitting one broad peak into F1+F2 < 200Hz apart when possible
                f2_cand = cand[1][0]
                if len(cand) >= 3 and (f2_cand - f1_arr[i]) < 180.0:
                    f2_arr[i] = float(np.clip(cand[2][0], 680.0, 2600.0))
                    if len(cand) >= 4:
                        f3_arr[i] = float(np.clip(cand[3][0], 2000.0, 3300.0))
                else:
                    f2_arr[i] = float(np.clip(f2_cand, 680.0, 2600.0))
            if len(cand) >= 3 and np.isnan(f3_arr[i]):
                f3_arr[i] = float(np.clip(cand[2][0], 2000.0, 3300.0))

    idx = np.arange(n_frames, dtype=np.float64)

    def _interp_and_smooth(vec: np.ndarray, default_val: float, med_k: int = 3) -> np.ndarray:
        valid = np.isfinite(vec)
        if not np.any(valid):
            return np.full(n_frames, default_val, dtype=np.float32)
        filled = np.interp(idx, idx[valid], vec[valid])
        return _median_smooth(filled, kernel=med_k).astype(np.float32)

    def _smooth3(vec: np.ndarray) -> np.ndarray:
        if vec.size < 3:
            return vec
        return np.convolve(np.pad(vec, (1, 1), mode="edge"), [0.25, 0.5, 0.25], mode="valid").astype(np.float32)

    return {
        "f0_hz": _interp_and_smooth(f0_arr, 155.0, med_k=5),
        "f1_hz": _interp_and_smooth(f1_arr, 550.0, med_k=5),
        "f2_hz": _interp_and_smooth(f2_arr, 1450.0, med_k=5),
        "f3_hz": _interp_and_smooth(f3_arr, 2650.0, med_k=5),
        "voicing": _smooth3(voicing_arr),
        "aspiration": _smooth3(asp_arr),
        "fric_freq_hz": fric_freq_arr.astype(np.float32),
        "rms": rms_arr,
    }


def run_oracle_reconstruction(
    target_wav_path: pathlib.Path,
    out_wav_path: pathlib.Path,
    dt_ms: float = 4.0,
) -> Dict[str, object]:
    """Reconstruct a target WAV from ideal articulatory parameters via VocalTractSynthesizer."""
    sr, raw = wavfile.read(target_wav_path)
    arr = raw.astype(np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if np.issubdtype(raw.dtype, np.integer):
        arr /= float(max(1, abs(np.iinfo(raw.dtype).min)))

    traj = extract_oracle_motor_trajectory(arr, sample_rate=int(sr), dt_ms=dt_ms)
    hop = max(16, int(round(sr * dt_ms / 1000.0)))
    n_frames = len(traj["f0_hz"])

    vt = VocalTractSynthesizer(
        slice(0, 96), sample_rate=int(sr), dt_ms=dt_ms, use_speaker=False
    )
    vt.reset_state()

    chunks = []
    for i in range(n_frames):
        chunk = vt.synthesize_frame(
            num_samples=hop,
            f0_hz=float(traj["f0_hz"][i]),
            f1_hz=float(traj["f1_hz"][i]),
            f2_hz=float(traj["f2_hz"][i]),
            f3_hz=float(traj["f3_hz"][i]),
            voicing=float(traj["voicing"][i]),
            aspiration=float(traj["aspiration"][i]),
            fric_freq_hz=float(traj["fric_freq_hz"][i]),
            fric_bw_hz=1100.0,
            glottal_tension=0.55,
            gain=1.0,
            enqueue_speaker=False,
        )
        chunks.append(chunk)

    out_wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)
    tgt_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0
    out_rms = float(np.sqrt(np.mean(out_wav * out_wav))) if out_wav.size > 0 else 0.0
    if out_rms > 1e-6 and tgt_rms > 1e-6:
        out_wav = np.clip(out_wav * min(2.5, tgt_rms / out_rms), -0.98, 0.98).astype(np.float32)
        out_rms = float(np.sqrt(np.mean(out_wav * out_wav)))

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(
        out_wav_path,
        int(sr),
        np.clip(out_wav * 32767.0, -32767.0, 32767.0).astype(np.int16),
    )
    return {
        "target_wav": str(target_wav_path),
        "out_wav": str(out_wav_path),
        "sample_rate": int(sr),
        "frames": int(n_frames),
        "duration_sec": float(out_wav.size / sr),
        "target_rms": tgt_rms,
        "oracle_rms": out_rms,
    }


@dataclass(frozen=True)
class PhonemeArticulation:
    """Articulatory motor target specification for one Spanish phoneme."""

    symbol: str
    kind: str  # 'vowel', 'cont', 'plosive', 'affricate', 'tap', 'silence'
    voicing: float
    aspiration: float
    f0_hz: float
    f1_hz: float
    f2_hz: float
    f3_hz: float
    fric_freq_hz: float
    release_voicing: float
    release_aspiration: float


SPANISH_PHONEMES_22: List[str] = [
    "a", "e", "i", "o", "u",
    "k", "t", "p", "s", "r",
    "d", "n", "l", "m", "b",
    "g", "f", "x", "j", "ch",
    "ñ", "_",
]

SPANISH_PHONEME_SPECS: Dict[str, PhonemeArticulation] = {
    "a":  PhonemeArticulation("a",  "vowel",     0.82, 0.01, 148.0, 760.0, 1320.0, 2550.0, 3200.0, 0.82, 0.01),
    "e":  PhonemeArticulation("e",  "vowel",     0.80, 0.01, 150.0, 470.0, 2020.0, 2720.0, 3600.0, 0.80, 0.01),
    "i":  PhonemeArticulation("i",  "vowel",     0.78, 0.01, 155.0, 290.0, 2350.0, 3050.0, 4000.0, 0.78, 0.01),
    "o":  PhonemeArticulation("o",  "vowel",     0.82, 0.01, 145.0, 490.0,  920.0, 2520.0, 2800.0, 0.82, 0.01),
    "u":  PhonemeArticulation("u",  "vowel",     0.78, 0.01, 148.0, 310.0,  780.0, 2350.0, 2500.0, 0.78, 0.01),
    "k":  PhonemeArticulation("k",  "plosive",   0.00, 0.02, 150.0, 300.0, 1850.0, 2550.0, 2600.0, 0.00, 0.72),
    "t":  PhonemeArticulation("t",  "plosive",   0.00, 0.02, 152.0, 320.0, 1800.0, 2700.0, 4400.0, 0.00, 0.75),
    "p":  PhonemeArticulation("p",  "plosive",   0.00, 0.02, 148.0, 280.0, 1050.0, 2300.0, 2250.0, 0.00, 0.65),
    "s":  PhonemeArticulation("s",  "cont",      0.00, 0.78, 155.0, 320.0, 1750.0, 2800.0, 5800.0, 0.00, 0.78),
    "r":  PhonemeArticulation("r",  "tap",       0.32, 0.04, 148.0, 330.0, 1500.0, 2200.0, 3200.0, 0.68, 0.05),
    "d":  PhonemeArticulation("d",  "plosive",   0.35, 0.02, 144.0, 290.0, 1780.0, 2650.0, 4000.0, 0.62, 0.45),
    "n":  PhonemeArticulation("n",  "cont",      0.62, 0.02, 144.0, 310.0, 1680.0, 2580.0, 3200.0, 0.62, 0.02),
    "l":  PhonemeArticulation("l",  "cont",      0.70, 0.02, 146.0, 360.0, 1550.0, 2720.0, 3400.0, 0.70, 0.02),
    "m":  PhonemeArticulation("m",  "cont",      0.60, 0.02, 142.0, 280.0, 1020.0, 2280.0, 2400.0, 0.60, 0.02),
    "b":  PhonemeArticulation("b",  "plosive",   0.38, 0.02, 140.0, 270.0, 1020.0, 2250.0, 2300.0, 0.62, 0.38),
    "g":  PhonemeArticulation("g",  "plosive",   0.35, 0.02, 142.0, 290.0, 1850.0, 2450.0, 2650.0, 0.62, 0.42),
    "f":  PhonemeArticulation("f",  "cont",      0.00, 0.58, 150.0, 340.0, 1300.0, 2450.0, 4700.0, 0.00, 0.58),
    "x":  PhonemeArticulation("x",  "cont",      0.00, 0.68, 146.0, 420.0, 1250.0, 2450.0, 2550.0, 0.00, 0.68),
    "j":  PhonemeArticulation("j",  "cont",      0.65, 0.16, 152.0, 310.0, 2280.0, 3000.0, 3600.0, 0.65, 0.16),
    "ch": PhonemeArticulation("ch", "affricate", 0.00, 0.02, 152.0, 320.0, 1950.0, 2750.0, 3600.0, 0.00, 0.78),
    "ñ":  PhonemeArticulation("ñ",  "cont",      0.64, 0.03, 148.0, 300.0, 2200.0, 2950.0, 3500.0, 0.64, 0.03),
    "_":  PhonemeArticulation("_",  "silence",   0.00, 0.00, 150.0, 550.0, 1575.0, 2625.0, 4200.0, 0.00, 0.00),
}

WORD_TO_PHONEMES: Dict[str, List[str]] = {
    "dos": ["d", "o", "s"],
    "tres": ["t", "r", "e", "s"],
    "cuatro": ["k", "u", "a", "t", "r", "o"],
    "cinco": ["s", "i", "n", "k", "o"],
    "seis": ["s", "e", "i", "s"],
    "uno": ["u", "n", "o"],
    "cero": ["s", "e", "r", "o"],
    "ocho": ["o", "ch", "o"],
    "nueve": ["n", "u", "e", "b", "e"],
    "siete": ["s", "i", "e", "t", "e"],
    "diez": ["d", "i", "e", "s"],
    "o": ["o"],
    "a u": ["a", "u"],
    "ce": ["s", "e"],
    "ene a": ["e", "n", "e", "a"],
    "efe e": ["e", "f", "e", "e"],
    "hache dos o": ["a", "ch", "e", "d", "o", "s", "o"],
}


def word_to_phonemes(text: str) -> List[str]:
    """Convert Spanish word/symbol text into canonical 22-phoneme sequence."""
    norm = text.strip().lower()
    if norm in WORD_TO_PHONEMES:
        return list(WORD_TO_PHONEMES[norm])
    accents = str.maketrans("áéíóúü", "aeiouu")
    norm = norm.translate(accents)
    out: List[str] = []
    i = 0
    while i < len(norm):
        if norm.startswith("ch", i):
            out.append("ch")
            i += 2
        elif norm.startswith("ll", i):
            out.append("j")
            i += 2
        elif norm.startswith("qu", i) and i + 2 < len(norm) and norm[i + 2] in ("e", "i"):
            out.append("k")
            i += 2
        elif norm.startswith("gu", i) and i + 2 < len(norm) and norm[i + 2] in ("e", "i"):
            out.append("g")
            i += 2
        else:
            ch = norm[i]
            if ch == "c":
                nxt = norm[i + 1] if i + 1 < len(norm) else ""
                out.append("s" if nxt in ("e", "i") else "k")
            elif ch == "v":
                out.append("b")
            elif ch == "z":
                out.append("s")
            elif ch == "y":
                nxt = norm[i + 1] if i + 1 < len(norm) else ""
                out.append("j" if nxt in ("a", "e", "i", "o", "u") else "i")
            elif ch == "h":
                pass
            elif ch == " ":
                out.append("_")
            elif ch in SPANISH_PHONEME_SPECS:
                out.append(ch)
            i += 1
    return out or ["_"]


def decode_broca_active_phoneme(
    broca_spikes: torch.Tensor,
    phoneme_count: int = 22,
    min_rate_hz: float = 8.0,
    dt_ms: float = 4.0,
) -> Tuple[str, float, np.ndarray]:
    """Decode which of the 22 Spanish phoneme pools in Broca is actively firing."""
    n = int(broca_spikes.numel())
    if n < phoneme_count:
        return "_", 0.0, np.zeros(phoneme_count, dtype=np.float32)
    arr = broca_spikes.detach().cpu().numpy().astype(np.float32).reshape(-1)
    hz_scale = 1000.0 / max(0.5, float(dt_ms))
    pool_sz = max(1, n // phoneme_count)
    rates = np.zeros(phoneme_count, dtype=np.float32)
    for k in range(phoneme_count):
        s = k * pool_sz
        e = n if k == phoneme_count - 1 else min(n, (k + 1) * pool_sz)
        if e > s:
            rates[k] = float(np.mean(arr[s:e])) * hz_scale
    best_k = int(np.argmax(rates))
    best_hz = float(rates[best_k])
    if best_hz < min_rate_hz:
        return "_", best_hz, rates
    sym = SPANISH_PHONEMES_22[best_k] if best_k < len(SPANISH_PHONEMES_22) else "_"
    return sym, best_hz, rates


def exact_articulatory_to_12hz(
    voicing: float,
    f0_hz: float,
    f1_hz: float,
    f2_hz: float,
    f3_hz: float,
    aspiration: float,
    fric_freq_hz: float,
    base_hz: float = 1.0,
) -> np.ndarray:
    """Invert VocalTractSynthesizer.step 6-pool push-pull equations into reciprocal 12 target M1 rates (Hz)."""
    r = np.zeros(12, dtype=np.float32)
    r[0] = r[1] = 0.0 if voicing <= 0.02 else float(np.clip(12.0 + 55.0 * min(0.95, voicing), 14.0, 72.0))

    def _set_pp(diff_hz: float, idx_ag: int, idx_ant: int) -> None:
        if diff_hz >= 0.0:
            r[idx_ag] = float(np.clip(base_hz + diff_hz, 0.0, 90.0))
            r[idx_ant] = float(base_hz)
        else:
            r[idx_ag] = float(base_hz)
            r[idx_ant] = float(np.clip(base_hz - diff_hz, 0.0, 90.0))

    d1 = 30.0 * float(np.arctanh(np.clip((f0_hz - 150.0) / 75.0, -0.92, 0.92)))
    _set_pp(d1, 3, 2)
    jaw = float(np.clip((f1_hz - 250.0) / 670.0, 0.03, 0.97))
    d2 = 25.0 * float(np.arctanh(np.clip(2.0 * jaw - 1.0, -0.94, 0.94)))
    _set_pp(d2, 4, 5)
    front = float(np.clip((f2_hz - 700.0) / 1850.0, 0.03, 0.97))
    d3 = 25.0 * float(np.arctanh(np.clip(2.0 * front - 1.0, -0.94, 0.94)))
    _set_pp(d3, 6, 7)
    spread = float(np.clip((f3_hz - 2050.0) / 1200.0, 0.03, 0.97))
    d4 = 25.0 * float(np.arctanh(np.clip(2.0 * spread - 1.0, -0.94, 0.94)))
    _set_pp(d4, 8, 9)
    if aspiration <= 0.02:
        r[10] = r[11] = 0.0
    else:
        m5 = float(np.clip(12.0 + 50.0 * min(0.85, aspiration), 14.0, 65.0))
        fl = float(np.clip((fric_freq_hz - 2200.0) / 4200.0, 0.03, 0.97))
        d5 = 25.0 * float(np.arctanh(np.clip(2.0 * fl - 1.0, -0.94, 0.94)))
        r[10] = float(np.clip(m5 - 0.5 * d5, 0.0, 90.0))
        r[11] = float(np.clip(m5 + 0.5 * d5, 0.0, 90.0))
    return r


def phoneme_articulatory_trajectory(
    symbol: str,
    duration_ms: float = 144.0,
    dt_ms: float = 4.0,
) -> Dict[str, np.ndarray]:
    """Generate frame-by-frame articulatory target trajectory for one isolated Spanish phoneme."""
    spec = SPANISH_PHONEME_SPECS[symbol]
    n_frames = max(4, int(round(float(duration_ms) / max(0.5, float(dt_ms)))))
    v_arr = np.zeros(n_frames, dtype=np.float32)
    asp_arr = np.zeros(n_frames, dtype=np.float32)
    f0_arr = np.zeros(n_frames, dtype=np.float32)
    f1_arr = np.full(n_frames, spec.f1_hz, dtype=np.float32)
    f2_arr = np.full(n_frames, spec.f2_hz, dtype=np.float32)
    f3_arr = np.full(n_frames, spec.f3_hz, dtype=np.float32)
    ff_arr = np.full(n_frames, spec.fric_freq_hz, dtype=np.float32)

    closure_end = max(1, int(round(0.42 * n_frames)))
    off_start = max(closure_end + 4, n_frames - 4) if n_frames >= 8 else n_frames
    for b in range(n_frames):
        if spec.kind == "silence" or b >= off_start:
            vv, aa = 0.0, 0.0
        elif spec.kind in ("plosive", "affricate", "tap"):
            if b < closure_end:
                vv, aa = spec.voicing, spec.aspiration
            else:
                vv, aa = spec.release_voicing, spec.release_aspiration
        else:
            vv, aa = spec.voicing, spec.aspiration
        v_arr[b] = float(vv)
        asp_arr[b] = float(aa)
        f0_arr[b] = float(spec.f0_hz)

    return {
        "voicing": v_arr,
        "aspiration": asp_arr,
        "f0_hz": f0_arr,
        "f1_hz": f1_arr,
        "f2_hz": f2_arr,
        "f3_hz": f3_arr,
        "fric_freq_hz": ff_arr,
    }


def synthesize_phoneme_reference(
    symbol: str,
    duration_ms: float = 144.0,
    sample_rate: int = 16000,
    dt_ms: float = 4.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Render an isolated phoneme reference waveform via VocalTractSynthesizer.step continuous rates."""
    traj = phoneme_articulatory_trajectory(symbol, duration_ms=duration_ms, dt_ms=dt_ms)
    n_m1 = 224
    pool_sz = n_m1 // 6
    rel = np.arange(n_m1)
    p_arr = np.clip(rel // pool_sz, 0, 5)
    ps = p_arr * pool_sz
    pe = np.where(p_arr == 5, n_m1, np.minimum((p_arr + 1) * pool_sz, n_m1))
    pm = (ps + pe) // 2
    sub_idx = p_arr * 2 + (rel >= pm).astype(np.int64)
    sub_slices = [np.nonzero(sub_idx == s)[0] for s in range(12)]

    vt = VocalTractSynthesizer(
        slice(0, n_m1), sample_rate=int(sample_rate), tau_muscle_ms=16.0, dt_ms=dt_ms, use_speaker=False
    )
    vt.reset_state()
    chunks = []
    n_frames = len(traj["voicing"])
    closure_end = max(1, int(round(0.42 * n_frames)))
    off_start = max(closure_end + 4, n_frames - 4) if n_frames >= 8 else n_frames
    for b in range(n_frames):
        if SPANISH_PHONEME_SPECS[symbol].kind == "silence" or b >= off_start:
            sp = torch.zeros(n_m1, dtype=torch.float32)
        else:
            r12 = exact_articulatory_to_12hz(
                float(traj["voicing"][b]),
                float(traj["f0_hz"][b]),
                float(traj["f1_hz"][b]),
                float(traj["f2_hz"][b]),
                float(traj["f3_hz"][b]),
                float(traj["aspiration"][b]),
                float(traj["fric_freq_hz"][b]),
            )
            sp_np = np.zeros(n_m1, dtype=np.float32)
            for s in range(12):
                sp_np[sub_slices[s]] = r12[s] * (float(dt_ms) / 1000.0)
            sp = torch.from_numpy(sp_np)
        wav_blk, _ = vt.step(sp, dt_ms=dt_ms, enqueue_speaker=False)
        chunks.append(wav_blk)
    vt.close()
    wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)
    return wav, traj
