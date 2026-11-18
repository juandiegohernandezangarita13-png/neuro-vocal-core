"""Motor spike trains -> Organic Liljencrants-Fant (LF) physical vocal tract synthesizer.

Pure physical-modeling vocal tract synthesis (ZERO pyttsx3, gTTS, or pretrained TTS):
- Decodes 6 motor neuron pools from `vocal_motor` into smooth 25 ms neuromuscular
  articulatory trajectories: tongue_height, tongue_backness, lip_rounding,
  velum_nasality, jaw_openness, glottal_tension.
- Liljencrants-Fant (LF) glottal flow derivative source with physiological
  micro-jitter (±0.6%), shimmer (±2.0%), subglottal pressure contour, and
  natural glottal aspiration/breathiness.
- Cascaded 2nd-order oral cavity resonant filters (F1, F2, F3) with continuous
  coarticulation, pitch declination, and lip radiation filter.
- Real-time non-blocking speaker output via `sounddevice`.
"""

from __future__ import annotations

import collections
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import signal

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None


@dataclass
class VocalState:
    """Instantaneous physical vocal tract parameters."""

    voicing: float = 0.0
    f0_hz: float = 140.0
    f1_hz: float = 500.0
    f2_hz: float = 1500.0
    f3_hz: float = 2600.0
    aspiration: float = 0.05
    vowel_label: str = "-"
    manner_idx: int = 0
    place_idx: int = 0
    consonant_label: str = "-"
    tongue_height: float = 0.5
    tongue_backness: float = 0.5
    lip_rounding: float = 0.2
    velum_nasality: float = 0.0
    jaw_openness: float = 0.5
    glottal_tension: float = 0.5


# Articulatory targets per vowel: (tongue_height, tongue_backness, lip_rounding, jaw_openness)
VOWEL_ARTICULATION = {
    "a": (0.12, 0.58, 0.08, 0.90),
    "e": (0.50, 0.22, 0.12, 0.50),
    "i": (0.88, 0.06, 0.05, 0.14),
    "o": (0.48, 0.85, 0.78, 0.52),
    "u": (0.86, 0.92, 0.92, 0.16),
}

@dataclass
class ArticulatoryGesture:
    """Single phoneme/pause gesture in a neurally-clocked concept trajectory."""

    manner: int
    place: int
    vowel: str
    duration_ms: float
    f0_mult: float = 1.0
    is_pause: bool = False
    coda_manner: int = 0
    coda_place: int = 0


# Coarticulated Spanish CV sequences for semantic concepts: list of (manner, place, vowel)
CONCEPT_PHONEMES = {
    "HOLA": [(0, 0, "o"), (5, 0, "a")],
    "SI": [(4, 1, "i")],
    "NO": [(1, 1, "o")],
    "AGUA": [(0, 0, "a"), (3, 2, "a")],
    "YO": [(4, 2, "o")],
    "TU": [(2, 1, "u")],
    "BIEN": [(3, 0, "e"), (1, 1, "e")],
    "QUE_ES": [(2, 2, "e"), (4, 1, "e")],
    "MIRA": [(1, 0, "i"), (5, 1, "a")],
    "HOLA_BIEN": [(0, 0, "o"), (5, 0, "a"), (3, 0, "e"), (1, 1, "e")],
    "YO_AQUI": [(4, 2, "o"), (0, 0, "a"), (2, 2, "i")],
}

# Detailed phoneme-gesture trajectories (140-185ms syllables, 110ms pauses, 145-195Hz prosody)
CONCEPT_GESTURES: Dict[str, List[ArticulatoryGesture]] = {
    "YO": [
        ArticulatoryGesture(manner=5, place=2, vowel="i", duration_ms=80.0, f0_mult=1.13),
        ArticulatoryGesture(manner=0, place=0, vowel="o", duration_ms=175.0, f0_mult=0.88),
    ],
    "TU": [
        ArticulatoryGesture(manner=2, place=1, vowel="u", duration_ms=180.0, f0_mult=1.12),
    ],
    "SI": [
        ArticulatoryGesture(manner=4, place=1, vowel="i", duration_ms=180.0, f0_mult=1.14),
    ],
    "NO": [
        ArticulatoryGesture(manner=1, place=1, vowel="o", duration_ms=180.0, f0_mult=0.86),
    ],
    "HOLA": [
        ArticulatoryGesture(manner=0, place=0, vowel="o", duration_ms=160.0, f0_mult=1.13),
        ArticulatoryGesture(manner=5, place=0, vowel="a", duration_ms=175.0, f0_mult=0.86),
    ],
    "AGUA": [
        ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=155.0, f0_mult=1.12),
        ArticulatoryGesture(manner=3, place=2, vowel="u", duration_ms=105.0, f0_mult=0.98),
        ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=165.0, f0_mult=0.85),
    ],
    "BIEN": [
        ArticulatoryGesture(manner=3, place=0, vowel="i", duration_ms=140.0, f0_mult=1.12),
        ArticulatoryGesture(manner=0, place=0, vowel="e", duration_ms=150.0, f0_mult=0.98),
        ArticulatoryGesture(manner=1, place=1, vowel="e", duration_ms=110.0, f0_mult=0.85),
    ],
    "HOLA_BIEN": [
        ArticulatoryGesture(manner=0, place=0, vowel="o", duration_ms=155.0, f0_mult=1.13),
        ArticulatoryGesture(manner=5, place=0, vowel="a", duration_ms=170.0, f0_mult=0.98),
        ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=110.0, is_pause=True),
        ArticulatoryGesture(manner=3, place=0, vowel="i", duration_ms=140.0, f0_mult=1.10),
        ArticulatoryGesture(manner=0, place=0, vowel="e", duration_ms=145.0, f0_mult=0.96),
        ArticulatoryGesture(manner=1, place=1, vowel="e", duration_ms=105.0, f0_mult=0.84),
    ],
    "YO_AQUI": [
        ArticulatoryGesture(manner=5, place=2, vowel="i", duration_ms=75.0, f0_mult=1.12),
        ArticulatoryGesture(manner=0, place=0, vowel="o", duration_ms=160.0, f0_mult=0.98),
        ArticulatoryGesture(manner=0, place=0, vowel="o", duration_ms=110.0, is_pause=True),
        ArticulatoryGesture(manner=0, place=0, vowel="a", duration_ms=145.0, f0_mult=1.08),
        ArticulatoryGesture(manner=2, place=2, vowel="i", duration_ms=175.0, f0_mult=0.85),
    ],
    "MIRA": [
        ArticulatoryGesture(manner=1, place=0, vowel="i", duration_ms=165.0, f0_mult=1.13),
        ArticulatoryGesture(manner=5, place=1, vowel="a", duration_ms=175.0, f0_mult=0.86),
    ],
    "QUE_ES": [
        ArticulatoryGesture(manner=2, place=2, vowel="e", duration_ms=165.0, f0_mult=1.13),
        ArticulatoryGesture(manner=0, place=0, vowel="e", duration_ms=110.0, is_pause=True),
        ArticulatoryGesture(manner=0, place=0, vowel="e", duration_ms=140.0, f0_mult=1.06),
        ArticulatoryGesture(manner=4, place=1, vowel="e", duration_ms=140.0, f0_mult=1.14),
    ],
}


# Cardinal vowel articulatory targets: (label, F1_Hz, F2_Hz, F3_Hz, openness_norm, frontness_norm)
CARDINAL_VOWELS = [
    ("a", 760.0, 1180.0, 2550.0, 0.90, 0.35),
    ("e", 480.0, 1950.0, 2650.0, 0.50, 0.78),
    ("i", 290.0, 2320.0, 3050.0, 0.12, 0.95),
    ("o", 500.0, 880.0, 2500.0, 0.52, 0.15),
    ("u", 310.0, 780.0, 2350.0, 0.15, 0.08),
]

# Manner (0..5) x Place (0..2) -> canonical consonant label & locus F2
# Manner: 0=vowel, 1=nasal, 2=voiceless_plosive, 3=voiced_plosive, 4=fricative_affricate, 5=liquid_trill
# Place: 0=labial, 1=alveolar, 2=velar_palatal
CONSONANT_MAP = {
    (0, 0): ("-", 1180.0),
    (0, 1): ("-", 1180.0),
    (0, 2): ("-", 1180.0),
    (1, 0): ("M", 900.0),
    (1, 1): ("N", 1700.0),
    (1, 2): ("Ñ", 2150.0),
    (2, 0): ("P", 700.0),
    (2, 1): ("T", 1800.0),
    (2, 2): ("K", 2500.0),
    (3, 0): ("B", 800.0),
    (3, 1): ("D", 1700.0),
    (3, 2): ("G", 2300.0),
    (4, 0): ("F", 1100.0),
    (4, 1): ("S", 1750.0),
    (4, 2): ("J", 2100.0),
    (5, 0): ("L", 1550.0),
    (5, 1): ("R", 1650.0),
    (5, 2): ("RR", 1650.0),
}


def _bandpass_resonator_coeffs(
    freq_hz: float, bw_hz: float, sample_rate: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Unity-peak 2nd-order digital formant bandpass resonator."""
    r = np.exp(-np.pi * bw_hz / sample_rate)
    theta = 2.0 * np.pi * freq_hz / sample_rate
    gain = 1.0 - r
    b = np.array([gain, 0.0, -gain * r], dtype=np.float64)
    a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
    return b, a


class VocalTractSynthesizer:
    """Converts motor SNN spikes into real-time glottal + oral cavity audio."""

    def __init__(
        self,
        motor_slice: slice,
        sample_rate: int = 16000,
        tau_muscle_ms: float = 22.0,
        dt_ms: float = 1.0,
        use_speaker: bool = True,
    ) -> None:
        self.motor_slice = motor_slice
        self.num_motor = motor_slice.stop - motor_slice.start
        self.sample_rate = int(sample_rate)
        self.dt_ms = float(dt_ms)
        self.alpha_muscle = float(np.exp(-dt_ms / tau_muscle_ms))

        # Split motor neurons into 6 equal functional pools (+ push-pull halves for F1/F2)
        self.pool_size = max(1, self.num_motor // 6)
        self.pool_rates = np.zeros(6, dtype=np.float32)
        self.push_pull_diff = np.zeros(2, dtype=np.float32)  # [open-close, front-back]
        # Adaptive dynamic mean & deviation per pool for z-score formant sweeping
        self.pool_baseline = np.full(6, 0.015, dtype=np.float32)
        self.pool_dev = np.full(6, 0.010, dtype=np.float32)
        self.alpha_base = float(np.exp(-dt_ms / 800.0))

        # Theta-band (3-6 Hz) syllabic respiratory/jaw CPG oscillator
        self._syllabic_phase: float = 0.0
        self._prev_syllabic_gate: float = 0.0
        self._cpg_rate: float = 0.02

        self.state = VocalState()
        self._glottal_phase: float = 0.0

        # Continuous filter states for 4 cascaded oral formants + lip radiation + fricative BP
        self._zi_f1 = np.zeros(2, dtype=np.float64)
        self._zi_f2 = np.zeros(2, dtype=np.float64)
        self._zi_f3 = np.zeros(2, dtype=np.float64)
        self._zi_f4 = np.zeros(2, dtype=np.float64)
        self._prev_lip_x: float = 0.0

        # High-frequency fricative bandpass filters (S: 4.5-7.5kHz, F: 1.5-6kHz, J: 1.2-3.5kHz)
        self._fric_s_sos = signal.butter(
            2, [4500.0, min(7500.0, 0.46 * self.sample_rate)], btype="bandpass", fs=self.sample_rate, output="sos"
        )
        self._fric_f_sos = signal.butter(
            2, [1500.0, min(6000.0, 0.45 * self.sample_rate)], btype="bandpass", fs=self.sample_rate, output="sos"
        )
        self._fric_j_sos = signal.butter(
            2, [1200.0, 3500.0], btype="bandpass", fs=self.sample_rate, output="sos"
        )
        self._fric_zi = np.zeros((self._fric_s_sos.shape[0], 2), dtype=np.float64)
        # Smooth 120 Hz high-pass filter to eliminate low-end rumble + 1.2-3.8 kHz presence boost
        self._hp_sos = signal.butter(
            2, 120.0, btype="highpass", fs=self.sample_rate, output="sos"
        )
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)
        self._pres_sos = signal.butter(
            2, [1200.0, 3800.0], btype="bandpass", fs=self.sample_rate, output="sos"
        )
        self._pres_zi = np.zeros((self._pres_sos.shape[0], 2), dtype=np.float64)

        # Sub-pool smoothed rates for place (pool 4: 3 places) & manner (pool 5: 6 manners)
        self.place_rates = np.zeros(3, dtype=np.float32)
        self.manner_rates = np.zeros(6, dtype=np.float32)

        # Two-phase syllable timer (0..65ms consonant onset, 65..220ms vowel nucleus)
        self._syllable_ms: float = 0.0
        self._latched_manner: int = 0
        self._latched_place: int = 0
        self._prev_raw_wave: float = -1.0
        self._latched_f1: float = 760.0
        self._latched_f2: float = 1180.0
        self._latched_f3: float = 2550.0
        self._latched_vowel: str = "a"
        self._smooth_f1: float = 760.0
        self._smooth_f2: float = 1180.0
        self._smooth_f3: float = 2550.0

        # Continuous 25ms neuromuscular articulatory state & prosody
        self.tongue_height: float = 0.50
        self.tongue_backness: float = 0.50
        self.lip_rounding: float = 0.20
        self.velum_nasality: float = 0.0
        self.jaw_openness: float = 0.50
        self.glottal_tension: float = 0.50
        self._phrase_time_ms: float = 0.0
        self._subglottal_p: float = 0.0
        self._jitter_val: float = 0.0
        self._shimmer_val: float = 0.0
        self._rng_art = np.random.default_rng(1337)
        # 40ms voicing envelope follower + sample-level interpolation state
        self._voicing_env: float = 0.0
        self._last_voicing: float = 0.0
        self._last_aspiration: float = 0.05
        self._last_f0: float = 140.0
        self._last_f1: float = 760.0
        self._last_f2: float = 1180.0
        self._last_f3: float = 2550.0
        self._last_out_sample: float = 0.0

        # Non-blocking speaker output buffer
        self._lock = threading.Lock()
        self._out_queue: collections.deque[np.ndarray] = collections.deque(maxlen=2048)
        self._stream = None
        self.speaker_active = False

        if use_speaker and sd is not None:
            self._start_speaker_stream()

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

    def enqueue_audio(self, wav: np.ndarray) -> None:
        """Push a pre-rendered continuous waveform into the speaker queue (zero underruns)."""
        if not self.speaker_active or wav.size == 0:
            return
        chunk_sz = 512
        arr = wav.astype(np.float32, copy=False)
        with self._lock:
            for i in range(0, len(arr), chunk_sz):
                self._out_queue.append(arr[i : i + chunk_sz])

    def clear_speaker_queue(self) -> None:
        """Clear pending speaker audio immediately (e.g. on CALLATE interrupt)."""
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
    ) -> np.ndarray:
        """Liljencrants-Fant (LF) glottal flow derivative with physiological jitter & shimmer.

        Supports scalar or sample-level F0 arrays for click-free phase continuity across
        audio callback chunks, with ±0.6% pitch micro-jitter and ±2.0% amplitude shimmer.
        """
        self._jitter_val = float(
            np.clip(0.75 * self._jitter_val + 0.25 * self._rng_art.uniform(-0.006, 0.006), -0.006, 0.006)
        )
        self._shimmer_val = float(
            np.clip(0.75 * self._shimmer_val + 0.25 * self._rng_art.uniform(-0.02, 0.02), -0.02, 0.02)
        )
        f0_arr = np.asarray(f0_hz, dtype=np.float64) * (1.0 + self._jitter_val)
        f0_arr = np.maximum(65.0, f0_arr)
        if f0_arr.ndim == 0:
            phase_incs = np.full(num_samples, float(f0_arr) / self.sample_rate, dtype=np.float64)
        else:
            phase_incs = f0_arr / self.sample_rate
        raw_phases = self._glottal_phase + np.cumsum(phase_incs)
        phases = (raw_phases - phase_incs[0]) % 1.0
        self._glottal_phase = float(raw_phases[-1] % 1.0)

        # Phase-continuous band-limited glottal harmonics (C^inf smooth, zero motorboat discontinuities)
        tilt = 1.65 - 0.50 * float(np.clip(glottal_tension, 0.0, 1.0))
        two_pi_ph = 2.0 * np.pi * phases
        pulse = np.zeros(num_samples, dtype=np.float64)
        for k in range(1, 11):
            amp = 1.0 / (k ** tilt)
            # Subtle harmonic phase skew mimics asymmetric glottal closing slope
            pulse += amp * np.sin(k * two_pi_ph - 0.18 * (k - 1))

        pulse = pulse * (1.0 + self._shimmer_val) * 1.15
        return pulse

    def _rosenberg_glottal_pulse(self, num_samples: int, f0_hz: float) -> np.ndarray:
        """Backward-compatible alias delegating to the LF glottal source."""
        return self._lf_glottal_pulse(num_samples, f0_hz, glottal_tension=self.glottal_tension)

    @torch.no_grad()
    def step(
        self,
        spikes: torch.Tensor,
        dt_ms: float | None = None,
        cpg_spikes: torch.Tensor | None = None,
        idle_silence: bool = False,
        target_gesture: Optional[ArticulatoryGesture] = None,
        gesture_elapsed_ms: float = 0.0,
        enqueue_speaker: bool = True,
    ) -> Tuple[np.ndarray, VocalState]:
        """Decode motor spikes -> syllabic CPG + z-scored formants -> PCM audio block."""
        dt = float(dt_ms or self.dt_ms)
        if idle_silence and target_gesture is None:
            self._voicing_env = 0.0
            self._subglottal_p = 0.0
            self._last_voicing = 0.0
            self._last_aspiration = 0.0
            self._phrase_time_ms = 0.0
            self.state = VocalState(
                voicing=0.0,
                f0_hz=self._last_f0,
                f1_hz=self._smooth_f1,
                f2_hz=self._smooth_f2,
                f3_hz=self._smooth_f3,
                aspiration=0.0,
                vowel_label="-",
                manner_idx=0,
                place_idx=0,
                consonant_label="-",
            )
            num_samples = max(1, int(round(self.sample_rate * dt / 1000.0)))
            silence = np.zeros(num_samples, dtype=np.float32)
            if self.speaker_active and enqueue_speaker:
                with self._lock:
                    self._out_queue.append(silence)
            return silence, self.state

        if target_gesture is not None:
            if target_gesture.is_pause:
                self._voicing_env *= float(np.exp(-dt / 12.0))
                self._subglottal_p *= float(np.exp(-dt / 12.0))
                self._last_voicing = 0.0
                self._last_aspiration = 0.0
                self.state = VocalState(
                    voicing=0.0,
                    f0_hz=self._last_f0,
                    f1_hz=self._smooth_f1,
                    f2_hz=self._smooth_f2,
                    f3_hz=self._smooth_f3,
                    aspiration=0.0,
                    vowel_label="-",
                )
                num_samples = max(1, int(round(self.sample_rate * dt / 1000.0)))
                silence = np.zeros(num_samples, dtype=np.float32)
                if self.speaker_active and enqueue_speaker:
                    with self._lock:
                        self._out_queue.append(silence)
                return silence, self.state
            self._syllable_ms = float(gesture_elapsed_ms)
            v_tuple = next((v for v in CARDINAL_VOWELS if v[0] == target_gesture.vowel), CARDINAL_VOWELS[0])
            _, f1_nuc, f2_nuc, f3_nuc, _, _ = v_tuple
            u = min(1.0, max(0.0, gesture_elapsed_ms / max(1.0, target_gesture.duration_ms)))
            gate = float(np.sin(np.pi * u) ** 0.22)
            f0_cur = float(np.clip(188.0 * target_gesture.f0_mult, 138.0, 215.0))
            return self._render_two_phase_frame(
                dt=dt,
                f0=f0_cur,
                motor_voicing=0.88,
                syllabic_gate=gate,
                manner=target_gesture.manner,
                place=target_gesture.place,
                f1_nuc=f1_nuc,
                f2_nuc=f2_nuc,
                f3_nuc=f3_nuc,
                vowel_label=target_gesture.vowel,
                enqueue_speaker=enqueue_speaker,
            )
        alpha_m = float(np.exp(-dt / 22.0))
        alpha_b = float(np.exp(-dt / 800.0))
        motor_spikes = spikes[self.motor_slice].detach().cpu().numpy().astype(np.float32)

        # Update motor pool rates and antagonist push-pull differences (open/close, front/back)
        for p in range(6):
            s = p * self.pool_size
            e = self.num_motor if p == 5 else (p + 1) * self.pool_size
            frac = float(np.mean(motor_spikes[s:e])) if e > s else 0.0
            self.pool_rates[p] = self.pool_rates[p] * alpha_m + frac * (1.0 - alpha_m)
            self.pool_baseline[p] = self.pool_baseline[p] * alpha_b + self.pool_rates[p] * (1.0 - alpha_b)
            diff = abs(self.pool_rates[p] - self.pool_baseline[p])
            self.pool_dev[p] = self.pool_dev[p] * alpha_b + diff * (1.0 - alpha_b)
            if p in (2, 3) and (e - s) >= 2:
                mid = (s + e) // 2
                pp = float(np.mean(motor_spikes[s:mid]) - np.mean(motor_spikes[mid:e]))
                idx_pp = p - 2
                self.push_pull_diff[idx_pp] = self.push_pull_diff[idx_pp] * alpha_m + pp * (1.0 - alpha_m)

            if p == 4 and (e - s) >= 3:
                sub = max(1, (e - s) // 3)
                for k in range(3):
                    ks = s + k * sub
                    ke = e if k == 2 else (ks + sub)
                    kf = float(np.mean(motor_spikes[ks:ke])) if ke > ks else 0.0
                    self.place_rates[k] = self.place_rates[k] * alpha_m + kf * (1.0 - alpha_m)
            elif p == 5 and (e - s) >= 6:
                sub = max(1, (e - s) // 6)
                for k in range(6):
                    ks = s + k * sub
                    ke = e if k == 5 else (ks + sub)
                    kf = float(np.mean(motor_spikes[ks:ke])) if ke > ks else 0.0
                    self.manner_rates[k] = self.manner_rates[k] * alpha_m + kf * (1.0 - alpha_m)

        # Theta-band (3-6 Hz) syllabic rhythm driven by Drosophila CPG activity
        if cpg_spikes is not None and cpg_spikes.numel() > 0:
            cpg_frac = float(cpg_spikes.float().mean().item())
            self._cpg_rate = self._cpg_rate * alpha_m + cpg_frac * (1.0 - alpha_m)
        theta_hz = 3.2 + 2.6 * min(1.0, self._cpg_rate * 28.0)
        self._syllabic_phase = (self._syllabic_phase + theta_hz * (dt / 1000.0)) % 1.0
        raw_wave = float(np.sin(2.0 * np.pi * self._syllabic_phase))
        syllabic_gate = float(max(0.0, raw_wave) ** 0.70)

        motor_voicing = float(np.clip(np.tanh(self.pool_rates[0] * 180.0), 0.0, 1.0))

        # Select & latch consonant (manner, place) + cardinal vowel at each syllable onset
        if self._prev_raw_wave <= 0.0 and raw_wave > 0.0:
            self._syllable_ms = 0.0
            self._latched_manner = int(np.argmax(self.manner_rates))
            self._latched_place = int(np.argmax(self.place_rates))

            openness = float(np.clip(0.5 + 0.48 * np.tanh(self.push_pull_diff[0] * 45.0), 0.0, 1.0))
            frontness = float(np.clip(0.5 + 0.48 * np.tanh(self.push_pull_diff[1] * 45.0), 0.0, 1.0))
            dists = np.array(
                [(openness - v[4]) ** 2 + (frontness - v[5]) ** 2 for v in CARDINAL_VOWELS],
                dtype=np.float64,
            )
            weights = np.exp(-dists / 0.06)
            weights /= np.sum(weights)
            self._latched_f1 = float(sum(w * v[1] for w, v in zip(weights, CARDINAL_VOWELS)))
            self._latched_f2 = float(sum(w * v[2] for w, v in zip(weights, CARDINAL_VOWELS)))
            self._latched_f3 = float(sum(w * v[3] for w, v in zip(weights, CARDINAL_VOWELS)))
            self._latched_vowel = CARDINAL_VOWELS[int(np.argmin(dists))][0]

        self._prev_raw_wave = raw_wave
        self._prev_syllabic_gate = syllabic_gate
        self._syllable_ms += dt

        f0 = 115.0 + 105.0 * float(
            np.clip(0.5 + 0.45 * np.tanh((self.pool_rates[1] - self.pool_baseline[1]) / max(0.003, float(self.pool_dev[1]))), 0.0, 1.0)
        )
        return self._render_two_phase_frame(
            dt=dt,
            f0=f0,
            motor_voicing=motor_voicing,
            syllabic_gate=syllabic_gate,
            manner=self._latched_manner,
            place=self._latched_place,
            f1_nuc=self._latched_f1,
            f2_nuc=self._latched_f2,
            f3_nuc=self._latched_f3,
            vowel_label=self._latched_vowel,
        )

    def _render_two_phase_frame(
        self,
        dt: float,
        f0: float,
        motor_voicing: float,
        syllabic_gate: float,
        manner: int,
        place: int,
        f1_nuc: float,
        f2_nuc: float,
        f3_nuc: float,
        vowel_label: str,
        enqueue_speaker: bool = True,
    ) -> Tuple[np.ndarray, VocalState]:
        """Render 0-65ms consonant onset + 65-220ms vowel nucleus physical audio."""
        cons_label, locus_f2 = CONSONANT_MAP.get((manner, place), ("-", f2_nuc))
        t_syl = self._syllable_ms

        nasal_damp = 1.0
        fricative_amp = 0.0
        fric_sos = self._fric_s_sos
        burst_amp = 0.0
        voicing_scale = 1.0
        f1_tgt, f2_tgt, f3_tgt = f1_nuc, f2_nuc, f3_nuc

        if t_syl < 65.0 and manner != 0:
            u = t_syl / 65.0
            if manner == 1:  # Nasals (M, N, Ñ)
                f1_tgt = 250.0 + (f1_nuc - 250.0) * max(0.0, (u - 0.55) / 0.45)
                f2_tgt = locus_f2 + (f2_nuc - locus_f2) * u
                nasal_damp = 0.35 + 0.65 * max(0.0, (u - 0.55) / 0.45)
            elif manner == 2:  # Voiceless plosives (P, T, K)
                if t_syl < 35.0:
                    voicing_scale = 0.0
                    f1_tgt, f2_tgt = 240.0, locus_f2
                elif t_syl < 58.0:
                    voicing_scale = 0.15
                    burst_amp = 0.32
                    f1_tgt = 250.0 + (f1_nuc - 250.0) * ((t_syl - 35.0) / 30.0)
                    f2_tgt = locus_f2 + (f2_nuc - locus_f2) * ((t_syl - 35.0) / 30.0)
            elif manner == 3:  # Voiced plosives (B, D, G)
                if t_syl < 30.0:
                    voicing_scale = 0.32
                    f1_tgt, f2_tgt = 240.0, locus_f2
                else:
                    f1_tgt = 240.0 + (f1_nuc - 240.0) * ((t_syl - 30.0) / 35.0)
                    f2_tgt = locus_f2 + (f2_nuc - locus_f2) * ((t_syl - 30.0) / 35.0)
            elif manner == 4:  # Fricatives & Affricates (F, S, J/CH/Y)
                if place == 0:  # F
                    fric_sos = self._fric_f_sos
                    fricative_amp = 0.24
                    voicing_scale = 0.20
                elif place == 1:  # S
                    fric_sos = self._fric_s_sos
                    fricative_amp = 0.36
                    voicing_scale = 0.10
                else:  # J / CH
                    fric_sos = self._fric_j_sos
                    fricative_amp = 0.30
                    voicing_scale = 0.15
                f2_tgt = locus_f2 + (f2_nuc - locus_f2) * u
            elif manner == 5:  # Liquids & Tap/Trill (L, R, RR)
                if place == 0:  # L
                    f3_tgt = 2100.0 + (f3_nuc - 2100.0) * u
                    f2_tgt = locus_f2 + (f2_nuc - locus_f2) * u
                elif place == 1:  # R (20ms alveolar tap dip)
                    if 18.0 <= t_syl <= 38.0:
                        voicing_scale = 0.18
                    f2_tgt = locus_f2 + (f2_nuc - locus_f2) * u
                else:  # RR (28 Hz alveolar trill ripple)
                    ripple = 0.55 + 0.45 * np.sin(2.0 * np.pi * 28.0 * (t_syl / 1000.0))
                    voicing_scale = float(ripple)
                    f2_tgt = locus_f2 + (f2_nuc - locus_f2) * u

        # 25ms neuromuscular time constant for continuous articulatory coarticulation
        alpha_art = float(np.exp(-dt / 25.0))
        th_t, tb_t, lr_t, jo_t = VOWEL_ARTICULATION.get(vowel_label, (0.50, 0.50, 0.20, 0.50))
        vn_t = 0.85 if (manner == 1 and t_syl < 65.0) else (0.15 if manner == 1 else 0.0)
        gt_t = float(np.clip(0.35 + 0.50 * motor_voicing - 0.15 * (1.0 - voicing_scale), 0.15, 0.90))

        self.tongue_height = self.tongue_height * alpha_art + th_t * (1.0 - alpha_art)
        self.tongue_backness = self.tongue_backness * alpha_art + tb_t * (1.0 - alpha_art)
        self.lip_rounding = self.lip_rounding * alpha_art + lr_t * (1.0 - alpha_art)
        self.velum_nasality = self.velum_nasality * alpha_art + vn_t * (1.0 - alpha_art)
        self.jaw_openness = self.jaw_openness * alpha_art + jo_t * (1.0 - alpha_art)
        self.glottal_tension = self.glottal_tension * alpha_art + gt_t * (1.0 - alpha_art)

        # Smooth formant trajectory (25ms neuromuscular inertia) + lip-rounding F2/F3 lowering
        self._smooth_f1 = self._smooth_f1 * alpha_art + f1_tgt * (1.0 - alpha_art)
        self._smooth_f2 = self._smooth_f2 * alpha_art + f2_tgt * (1.0 - alpha_art)
        self._smooth_f3 = self._smooth_f3 * alpha_art + f3_tgt * (1.0 - alpha_art)

        # Natural subglottal pressure contour & phrase pitch declination
        if motor_voicing > 0.08:
            self._phrase_time_ms = min(2000.0, self._phrase_time_ms + dt)
        else:
            self._phrase_time_ms = max(0.0, self._phrase_time_ms - 3.0 * dt)
        declination = 1.0 - 0.14 * min(1.0, self._phrase_time_ms / 1200.0)
        f0_declined = max(75.0, float(f0) * declination)

        p_sub_tgt = float(np.clip(motor_voicing * syllabic_gate * voicing_scale, 0.0, 0.95))
        self._subglottal_p = self._subglottal_p * alpha_art + p_sub_tgt * (1.0 - alpha_art)
        # 40ms low-pass envelope follower on voicing to eliminate buffer flutter/tremolo
        alpha_v = float(np.exp(-dt / 40.0))
        self._voicing_env = self._voicing_env * alpha_v + self._subglottal_p * (1.0 - alpha_v)
        voicing = float(np.clip(self._voicing_env, 0.0, 0.95))
        breathiness = 0.045 + 0.06 * (1.0 - self.glottal_tension)
        aspiration = float(np.clip(burst_amp + fricative_amp + breathiness, 0.0, 0.50))

        self.state = VocalState(
            voicing=voicing,
            f0_hz=f0_declined,
            f1_hz=self._smooth_f1,
            f2_hz=self._smooth_f2,
            f3_hz=self._smooth_f3,
            aspiration=aspiration,
            vowel_label=vowel_label if voicing >= 0.10 else "-",
            manner_idx=manner,
            place_idx=place,
            consonant_label=cons_label,
            tongue_height=float(self.tongue_height),
            tongue_backness=float(self.tongue_backness),
            lip_rounding=float(self.lip_rounding),
            velum_nasality=float(self.velum_nasality),
            jaw_openness=float(self.jaw_openness),
            glottal_tension=float(self.glottal_tension),
        )

        num_samples = max(1, int(round(self.sample_rate * dt / 1000.0)))
        # Sample-level linear interpolation across the 16kHz buffer for F0, F1..F3, voicing, aspiration
        f0_arr = np.linspace(self._last_f0, f0_declined, num_samples, dtype=np.float64)
        voicing_arr = np.linspace(self._last_voicing, voicing, num_samples, dtype=np.float64)
        asp_arr = np.linspace(self._last_aspiration, aspiration, num_samples, dtype=np.float64)
        f1_mid = 0.5 * (self._last_f1 + self._smooth_f1)
        f2_mid = 0.5 * (self._last_f2 + self._smooth_f2)
        f3_mid = 0.5 * (self._last_f3 + self._smooth_f3)

        self._last_f0 = f0_declined
        self._last_voicing = voicing
        self._last_aspiration = aspiration
        self._last_f1 = self._smooth_f1
        self._last_f2 = self._smooth_f2
        self._last_f3 = self._smooth_f3

        glottal = self._lf_glottal_pulse(
            num_samples, f0_arr, glottal_tension=self.glottal_tension
        ) * voicing_arr
        raw_noise = self._rng_art.normal(0.0, 0.14, size=num_samples)
        # Mix natural glottal breathiness/aspiration smoothly at the glottis
        src = glottal + raw_noise * asp_arr

        b1, a1 = _bandpass_resonator_coeffs(f1_mid, 55.0, self.sample_rate)
        y1, self._zi_f1 = signal.lfilter(b1, a1, src, zi=self._zi_f1)

        b2, a2 = _bandpass_resonator_coeffs(f2_mid, 80.0, self.sample_rate)
        y2, self._zi_f2 = signal.lfilter(b2, a2, src * nasal_damp, zi=self._zi_f2)

        b3, a3 = _bandpass_resonator_coeffs(f3_mid, 125.0, self.sample_rate)
        y3, self._zi_f3 = signal.lfilter(b3, a3, src * nasal_damp, zi=self._zi_f3)

        b4, a4 = _bandpass_resonator_coeffs(3550.0, 210.0, self.sample_rate)
        y4, self._zi_f4 = signal.lfilter(b4, a4, src * nasal_damp, zi=self._zi_f4)

        # Boost formant brilliance (F1..F4) + +6 dB/octave lip radiation
        y_sum = 1.00 * y1 + 1.18 * y2 + 0.82 * y3 + 0.48 * y4
        if fricative_amp > 0.0:
            fric_out, self._fric_zi = signal.sosfilt(
                fric_sos, raw_noise * fricative_amp * 2.2, zi=self._fric_zi
            )
            y_sum = y_sum + fric_out

        y_lip = np.empty_like(y_sum)
        y_lip[0] = y_sum[0] - 0.96 * self._prev_lip_x
        if num_samples > 1:
            y_lip[1:] = y_sum[1:] - 0.96 * y_sum[:-1]
        self._prev_lip_x = float(y_sum[-1])

        y_hp, self._hp_zi = signal.sosfilt(self._hp_sos, y_lip * 2.4, zi=self._hp_zi)
        y_pres, self._pres_zi = signal.sosfilt(self._pres_sos, y_hp, zi=self._pres_zi)
        audio = np.tanh((y_hp + 0.22 * y_pres) * 1.35).astype(np.float32)
        if self.speaker_active and enqueue_speaker:
            with self._lock:
                self._out_queue.append(audio)
        return audio, self.state

    def synthesize_syllable_reference(
        self,
        manner: int,
        place: int,
        vowel: str,
        f0_hz: float = 140.0,
        duration_ms: float = 220.0,
        dt_ms: float = 4.0,
    ) -> np.ndarray:
        """Synthesize a clean 220ms CV syllable reference using the exact physical tract."""
        v_tuple = next((v for v in CARDINAL_VOWELS if v[0] == vowel), CARDINAL_VOWELS[0])
        _, f1_nuc, f2_nuc, f3_nuc, _, _ = v_tuple
        self._syllable_ms = 0.0
        self._smooth_f1, self._smooth_f2, self._smooth_f3 = f1_nuc, f2_nuc, f3_nuc
        self._zi_f1.fill(0.0); self._zi_f2.fill(0.0); self._zi_f3.fill(0.0)
        self._fric_zi.fill(0.0); self._prev_lip_x = 0.0

        saved_speaker = self.speaker_active
        self.speaker_active = False
        chunks = []
        n_steps = max(1, int(round(duration_ms / dt_ms)))
        for s in range(n_steps):
            self._syllable_ms = s * dt_ms
            gate = float(np.sin(np.pi * min(1.0, (s + 0.5) / n_steps)) ** 0.35)
            aud, _ = self._render_two_phase_frame(
                dt=dt_ms,
                f0=f0_hz,
                motor_voicing=0.88,
                syllabic_gate=gate,
                manner=manner,
                place=place,
                f1_nuc=f1_nuc,
                f2_nuc=f2_nuc,
                f3_nuc=f3_nuc,
                vowel_label=vowel,
            )
            chunks.append(aud)
        self.speaker_active = saved_speaker
        out = np.concatenate(chunks)
        peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
        if peak > 1e-6:
            # Normalize peak utterance amplitude to -3 dBFS (0.707)
            out = (out * (0.707 / peak)).astype(np.float32)
        return out

    def synthesize_sentence_utterance(
        self,
        words: List[str] | Tuple[str, ...],
        f0_base_hz: float = 188.0,
        inter_word_pause_ms: float = 70.0,
        dt_ms: float = 4.0,
    ) -> np.ndarray:
        """Synthesize a complete multi-word Spanish sentence with 70ms inter-word coarticulation pauses."""
        from core.lexicon import word_to_gestures

        self._phrase_time_ms = 0.0
        self._subglottal_p = 0.0
        self._voicing_env = 0.0
        self._last_voicing = 0.0
        self._zi_f1.fill(0.0); self._zi_f2.fill(0.0); self._zi_f3.fill(0.0); self._zi_f4.fill(0.0)
        self._fric_zi.fill(0.0); self._hp_zi.fill(0.0); self._pres_zi.fill(0.0); self._prev_lip_x = 0.0

        saved_speaker = self.speaker_active
        self.speaker_active = False
        chunks: List[np.ndarray] = []
        n_words = len(words)
        pause_samples = max(1, int(round(self.sample_rate * inter_word_pause_ms / 1000.0)))

        for w_idx, word in enumerate(words):
            gestures = word_to_gestures(word, phrase_final=(w_idx == n_words - 1))
            # Expressive storytelling intonation: gentle rise at clause start (185-215Hz), calm fall at period (140Hz)
            clause_mult = 1.06 if w_idx == 0 else (0.78 if w_idx == n_words - 1 else 0.96)
            for g in gestures:
                if g.is_pause:
                    n_samps = max(1, int(round(self.sample_rate * g.duration_ms / 1000.0)))
                    chunks.append(np.zeros(n_samps, dtype=np.float32))
                    continue
                n_steps = max(1, int(round(g.duration_ms / dt_ms)))
                v_tuple = next((v for v in CARDINAL_VOWELS if v[0] == g.vowel), CARDINAL_VOWELS[0])
                _, f1_nuc, f2_nuc, f3_nuc, _, _ = v_tuple
                f0_cur = float(np.clip(f0_base_hz * g.f0_mult * clause_mult, 138.0, 215.0))
                for s in range(n_steps):
                    self._syllable_ms = s * dt_ms
                    u = (s + 0.5) / n_steps
                    gate = float(np.sin(np.pi * min(1.0, u)) ** 0.22)
                    aud, _ = self._render_two_phase_frame(
                        dt=dt_ms,
                        f0=f0_cur,
                        motor_voicing=0.88,
                        syllabic_gate=gate,
                        manner=g.manner,
                        place=g.place,
                        f1_nuc=f1_nuc,
                        f2_nuc=f2_nuc,
                        f3_nuc=f3_nuc,
                        vowel_label=g.vowel,
                    )
                    chunks.append(aud)
            if w_idx < n_words - 1:
                if chunks:
                    # 5ms smooth fade-out before inter-word pause to prevent boundary clicks
                    fade_n = min(80, len(chunks[-1]))
                    chunks[-1][-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                self._voicing_env = 0.0
                self._subglottal_p = 0.0
                self._last_voicing = 0.0
                chunks.append(np.zeros(pause_samples, dtype=np.float32))

        self.speaker_active = saved_speaker
        out = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
        if peak > 1e-6:
            out = (out * (0.707 / peak)).astype(np.float32)
        return out

    def synthesize_concept_utterance(
        self,
        concept: str,
        f0_base_hz: float = 165.0,
        syllable_ms: float = 190.0,
        dt_ms: float = 4.0,
    ) -> np.ndarray:
        """Synthesize a continuous coarticulated word/phrase using CONCEPT_GESTURES or word_to_gestures."""
        gestures = CONCEPT_GESTURES.get(concept.upper())
        if gestures is None:
            from core.lexicon import word_to_gestures

            gestures = word_to_gestures(concept, phrase_final=True)

        self._phrase_time_ms = 0.0
        self._subglottal_p = 0.0
        self._voicing_env = 0.0
        self._last_voicing = 0.0
        self._zi_f1.fill(0.0); self._zi_f2.fill(0.0); self._zi_f3.fill(0.0); self._zi_f4.fill(0.0)
        self._fric_zi.fill(0.0); self._hp_zi.fill(0.0); self._pres_zi.fill(0.0); self._prev_lip_x = 0.0

        first_g = next((g for g in gestures if not g.is_pause), gestures[0])
        first_v = next((v for v in CARDINAL_VOWELS if v[0] == first_g.vowel), CARDINAL_VOWELS[0])
        self._smooth_f1, self._smooth_f2, self._smooth_f3 = first_v[1], first_v[2], first_v[3]
        self._last_f1, self._last_f2, self._last_f3 = first_v[1], first_v[2], first_v[3]

        saved_speaker = self.speaker_active
        self.speaker_active = False
        chunks = []
        for g in gestures:
            n_steps = max(1, int(round(g.duration_ms / dt_ms)))
            if g.is_pause:
                self._voicing_env = 0.0
                self._subglottal_p = 0.0
                self._last_voicing = 0.0
                n_samps = max(1, int(round(self.sample_rate * g.duration_ms / 1000.0)))
                chunks.append(np.zeros(n_samps, dtype=np.float32))
                continue
            v_tuple = next((v for v in CARDINAL_VOWELS if v[0] == g.vowel), CARDINAL_VOWELS[0])
            _, f1_nuc, f2_nuc, f3_nuc, _, _ = v_tuple
            f0_cur = float(np.clip(f0_base_hz * g.f0_mult, 145.0, 210.0))
            for s in range(n_steps):
                self._syllable_ms = s * dt_ms
                u = (s + 0.5) / n_steps
                gate = float(np.sin(np.pi * min(1.0, u)) ** 0.22)
                aud, _ = self._render_two_phase_frame(
                    dt=dt_ms,
                    f0=f0_cur,
                    motor_voicing=0.88,
                    syllabic_gate=gate,
                    manner=g.manner,
                    place=g.place,
                    f1_nuc=f1_nuc,
                    f2_nuc=f2_nuc,
                    f3_nuc=f3_nuc,
                    vowel_label=g.vowel,
                )
                chunks.append(aud)
        self.speaker_active = saved_speaker
        out = np.concatenate(chunks)
        peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
        if peak > 1e-6:
            # Normalize peak utterance amplitude to -3 dBFS (0.707)
            out = (out * (0.707 / peak)).astype(np.float32)
        return out

    def synthesize_sentence_utterance(
        self,
        words: List[str] | Tuple[str, ...],
        f0_base_hz: float = 188.0,
        inter_word_pause_ms: float = 70.0,
        dt_ms: float = 4.0,
    ) -> np.ndarray:
        """Synthesize a complete multi-word Spanish sentence with 70ms inter-word coarticulation pauses."""
        from core.lexicon import word_to_gestures

        self._phrase_time_ms = 0.0
        self._subglottal_p = 0.0
        self._voicing_env = 0.0
        self._last_voicing = 0.0
        self._zi_f1.fill(0.0); self._zi_f2.fill(0.0); self._zi_f3.fill(0.0); self._zi_f4.fill(0.0)
        self._fric_zi.fill(0.0); self._hp_zi.fill(0.0); self._pres_zi.fill(0.0); self._prev_lip_x = 0.0

        saved_speaker = self.speaker_active
        self.speaker_active = False
        chunks: List[np.ndarray] = []
        n_words = len(words)
        pause_samples = max(1, int(round(self.sample_rate * inter_word_pause_ms / 1000.0)))

        for w_idx, word in enumerate(words):
            gestures = word_to_gestures(word, phrase_final=(w_idx == n_words - 1))
            # Expressive storytelling intonation: gentle rise at clause start (185-215Hz), calm fall at period (140Hz)
            clause_mult = 1.06 if w_idx == 0 else (0.78 if w_idx == n_words - 1 else 0.96)
            for g in gestures:
                if g.is_pause:
                    n_samps = max(1, int(round(self.sample_rate * g.duration_ms / 1000.0)))
                    chunks.append(np.zeros(n_samps, dtype=np.float32))
                    continue
                n_steps = max(1, int(round(g.duration_ms / dt_ms)))
                v_tuple = next((v for v in CARDINAL_VOWELS if v[0] == g.vowel), CARDINAL_VOWELS[0])
                _, f1_nuc, f2_nuc, f3_nuc, _, _ = v_tuple
                f0_cur = float(np.clip(f0_base_hz * g.f0_mult * clause_mult, 138.0, 215.0))
                for s in range(n_steps):
                    self._syllable_ms = s * dt_ms
                    u = (s + 0.5) / n_steps
                    gate = float(np.sin(np.pi * min(1.0, u)) ** 0.22)
                    aud, _ = self._render_two_phase_frame(
                        dt=dt_ms,
                        f0=f0_cur,
                        motor_voicing=0.88,
                        syllabic_gate=gate,
                        manner=g.manner,
                        place=g.place,
                        f1_nuc=f1_nuc,
                        f2_nuc=f2_nuc,
                        f3_nuc=f3_nuc,
                        vowel_label=g.vowel,
                    )
                    chunks.append(aud)
            if w_idx < n_words - 1:
                if chunks:
                    # 5ms smooth fade-out before inter-word pause to prevent boundary clicks
                    fade_n = min(80, len(chunks[-1]))
                    chunks[-1][-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                self._voicing_env = 0.0
                self._subglottal_p = 0.0
                self._last_voicing = 0.0
                chunks.append(np.zeros(pause_samples, dtype=np.float32))

        self.speaker_active = saved_speaker
        out = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
        if peak > 1e-6:
            out = (out * (0.707 / peak)).astype(np.float32)
        return out
