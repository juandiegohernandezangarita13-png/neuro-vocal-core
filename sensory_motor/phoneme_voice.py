"""Clean 22-phoneme/diphone Spanish articulatory synthesizer with TD-PSOLA & crossfade.

Replaces raw metallic formant buzz during intentional Broca-driven phonation while
enforcing an absolute 0.0 amplitude laryngeal/expiratory gate at rest or during
listening/sleep.

Units are extracted offline from local Spanish SAPI5 carriers when available (and
cached as 16 kHz mono WAVs under ``media/phoneme_bank_v6``), with a warm,
band-limited Rosenberg-glottal DSP fallback so unit synthesis works offline on any
machine without external APIs or LLMs.
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


_DEFAULT_BANK_DIR = (
    pathlib.Path(__file__).resolve().parent.parent / "media" / "phoneme_bank_v6"
)

# 22-phoneme articulatory defaults matching sensory_motor.vocal_tract.SPANISH_PHONEME_SPECS
_FALLBACK_SPECS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # phon: (voicing, asp, f0, f1, f2, f3)
    "a": (0.85, 0.02, 152.0, 740.0, 1280.0, 2600.0),
    "e": (0.84, 0.02, 156.0, 480.0, 1950.0, 2650.0),
    "i": (0.82, 0.02, 162.0, 300.0, 2320.0, 2950.0),
    "o": (0.84, 0.02, 148.0, 480.0, 920.0, 2500.0),
    "u": (0.80, 0.02, 145.0, 320.0, 760.0, 2400.0),
    "k": (0.04, 0.58, 158.0, 360.0, 1650.0, 2400.0),
    "t": (0.04, 0.62, 160.0, 340.0, 1780.0, 2750.0),
    "p": (0.04, 0.55, 150.0, 320.0, 1080.0, 2350.0),
    "s": (0.04, 0.78, 165.0, 380.0, 1850.0, 2850.0),
    "r": (0.68, 0.14, 152.0, 440.0, 1420.0, 2280.0),
    "d": (0.58, 0.18, 148.0, 360.0, 1650.0, 2600.0),
    "n": (0.72, 0.05, 146.0, 310.0, 1560.0, 2550.0),
    "l": (0.76, 0.04, 150.0, 380.0, 1520.0, 2650.0),
    "m": (0.72, 0.04, 144.0, 290.0, 1120.0, 2380.0),
    "b": (0.62, 0.14, 146.0, 310.0, 1050.0, 2320.0),
    "g": (0.60, 0.16, 146.0, 330.0, 1380.0, 2350.0),
    "f": (0.05, 0.70, 160.0, 400.0, 1320.0, 2550.0),
    "x": (0.05, 0.74, 158.0, 460.0, 1280.0, 2450.0),
    "j": (0.78, 0.05, 158.0, 330.0, 2180.0, 2880.0),
    "ch": (0.04, 0.72, 164.0, 360.0, 1980.0, 2780.0),
    "ñ": (0.74, 0.04, 150.0, 300.0, 2040.0, 2780.0),
    "_": (0.00, 0.00, 145.0, 500.0, 1500.0, 2500.0),
}

_BANK_VERSION = 2

# Sustained Spanish vowel carriers ONLY (consonants are synthesized cleanly without trailing vowel bleed)
_SPANISH_CARRIERS: Dict[str, str] = {
    "a": "aaaa",
    "e": "eeee",
    "i": "iiii",
    "o": "oooo",
    "u": "uuuu",
}


@dataclass
class PhonemeUnit:
    """Single cached acoustic realization of a Spanish phoneme or diphone."""

    symbol: str
    waveform: np.ndarray  # float32 mono 16 kHz
    f0_hz: float
    voiced: bool
    aspiration: float
    duration_ms: float


def _read_wav_mono(path: pathlib.Path, target_sr: int = 16000) -> Optional[np.ndarray]:
    """Read a PCM WAV file into float32 mono normalized to [-1, 1] at target_sr."""
    if not path.exists() or path.stat().st_size < 44:
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return None

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if data.size == 0:
        return None

    if sr != target_sr:
        x_old = np.linspace(0.0, 1.0, num=data.size, endpoint=False)
        n_new = max(1, int(round(data.size * target_sr / float(sr))))
        x_new = np.linspace(0.0, 1.0, num=n_new, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return data.astype(np.float32, copy=False)


def _write_wav_mono(path: pathlib.Path, audio: np.ndarray, sample_rate: int = 16000) -> None:
    """Save float32 mono audio to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _apply_hann_edges(x: np.ndarray, fade_ms: float = 10.0, sample_rate: int = 16000) -> np.ndarray:
    """Apply smooth raised-cosine edge tapers to eliminate click discontinuities."""
    if x.size < 8:
        return x
    n_fade = min(x.size // 3, max(4, int(round(fade_ms * 1e-3 * sample_rate))))
    out = x.astype(np.float32, copy=True)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_fade, dtype=np.float32)))
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _td_psola_pitch_shift(
    waveform: np.ndarray,
    src_f0: float,
    dst_f0: float,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Lightweight time-domain PSOLA pitch/formant-preserving shift for voiced frames."""
    if waveform.size < 64 or src_f0 <= 50.0 or dst_f0 <= 50.0:
        return waveform
    ratio = float(np.clip(dst_f0 / src_f0, 0.78, 1.32))
    if abs(ratio - 1.0) < 0.03:
        return waveform

    src_period = max(40, int(round(sample_rate / src_f0)))
    dst_period = max(32, int(round(sample_rate / (src_f0 * ratio))))
    win_len = 2 * src_period
    if win_len >= waveform.size:
        return waveform

    hann = np.hanning(win_len).astype(np.float32)
    out = np.zeros(waveform.size, dtype=np.float32)
    norm = np.zeros(waveform.size, dtype=np.float32)

    out_pos = src_period
    while out_pos < waveform.size - src_period:
        # Map output pitch mark back to nearest input period center
        in_pos = int(np.clip(out_pos, src_period, waveform.size - src_period - 1))
        seg = waveform[in_pos - src_period : in_pos + src_period]
        if seg.size != win_len:
            break
        lo = out_pos - src_period
        hi = out_pos + src_period
        out[lo:hi] += seg * hann
        norm[lo:hi] += hann
        out_pos += dst_period

    valid = norm > 1e-4
    result = np.where(valid, out / np.maximum(norm, 1e-4), waveform * 0.5)
    return result.astype(np.float32)


def _synthesize_rosenberg_phoneme_dsp(
    phoneme: str,
    spec: Tuple[float, float, float, float, float, float],
    sample_rate: int = 16000,
    duration_ms: float = 150.0,
) -> np.ndarray:
    """Generate a warm, non-buzzy Rosenberg-glottal + smooth-cavity unit for offline fallback."""
    voicing, asp, f0, f1, f2, f3 = spec
    n = max(160, int(round(duration_ms * 1e-3 * sample_rate)))
    if phoneme == "_" or (voicing <= 0.01 and asp <= 0.01):
        return np.zeros(n, dtype=np.float32)

    rng = np.random.default_rng(abs(hash(phoneme)) % (2**31 - 1) + 7)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Smooth Rosenberg-C glottal derivative pulse (bandlimited, rich warm voice, zero harsh buzz)
    out = np.zeros(n, dtype=np.float64)
    if voicing > 0.05:
        oq = 0.62
        sq = 0.22
        phase = np.zeros(n, dtype=np.float64)
        p = 0.0
        for i in range(n):
            vib = 1.0 + 0.008 * np.sin(2.0 * np.pi * 5.2 * t[i])
            p += (f0 * vib) / float(sample_rate)
            if p >= 1.0:
                p -= 1.0
            phase[i] = p
        glottal = np.zeros(n, dtype=np.float64)
        open_mask = phase < oq
        rise_mask = open_mask & (phase < (oq * (1.0 - sq)))
        fall_mask = open_mask & (~rise_mask)
        t_rise = phase[rise_mask] / max(oq * (1.0 - sq), 1e-4)
        glottal[rise_mask] = np.sin(0.5 * np.pi * t_rise) * np.cos(0.5 * np.pi * t_rise) * 2.2
        t_fall = (phase[fall_mask] - oq * (1.0 - sq)) / max(oq * sq, 1e-4)
        glottal[fall_mask] = -np.sin(0.5 * np.pi * t_fall) * 1.4
        # Smooth spectral tilt (one-pole lowpass)
        tilted = np.zeros(n, dtype=np.float64)
        prev = 0.0
        for i in range(n):
            prev = 0.62 * prev + 0.38 * glottal[i]
            tilted[i] = prev

        # Three softly damped acoustic resonances
        def _resonate(sig: np.ndarray, fc: float, bw: float) -> np.ndarray:
            r = np.exp(-np.pi * bw / float(sample_rate))
            w0 = 2.0 * np.pi * fc / float(sample_rate)
            a1 = -2.0 * r * np.cos(w0)
            a2 = r * r
            gain = (1.0 - a1 + a2) * 0.14
            y = np.zeros_like(sig)
            y1, y2 = 0.0, 0.0
            for k in range(sig.size):
                yk = gain * sig[k] - a1 * y1 - a2 * y2
                y[k] = yk
                y2 = y1
                y1 = yk
            return y

        v_sig = (
            1.00 * _resonate(tilted, f1, 95.0)
            + 0.45 * _resonate(tilted, f2, 130.0)
            + 0.18 * _resonate(tilted, f3, 180.0)
        )
        out += voicing * v_sig

    # Band-shaped unvoiced turbulence / burst envelope for consonants
    if asp > 0.04:
        noise = rng.standard_normal(n)
        # Pink-ish smoothing + highpass shaping depending on consonant class
        fc_noise = 4400.0 if phoneme in ("s", "f", "ch") else 2200.0
        w0 = 2.0 * np.pi * fc_noise / float(sample_rate)
        r = np.exp(-np.pi * 1100.0 / float(sample_rate))
        a1 = -2.0 * r * np.cos(w0)
        a2 = r * r
        f_sig = np.zeros(n, dtype=np.float64)
        y1, y2 = 0.0, 0.0
        for k in range(n):
            yk = 0.22 * noise[k] - a1 * y1 - a2 * y2
            f_sig[k] = yk
            y2 = y1
            y1 = yk
        if phoneme in ("k", "t", "p", "ch"):
            # Crisp burst envelope in first 35% of unit
            burst_env = np.exp(-np.maximum(0.0, t - 0.015) / 0.025)
            burst_env[t < 0.012] = t[t < 0.012] / 0.012
            f_sig *= burst_env * 1.4
        out += asp * 0.48 * f_sig

    out -= np.mean(out)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = out / peak * 0.55
    return _apply_hann_edges(out.astype(np.float32), fade_ms=12.0, sample_rate=sample_rate)


def _extract_core_segment(
    wav: np.ndarray,
    phoneme: str,
    sample_rate: int = 16000,
    target_ms: float = 150.0,
) -> Optional[np.ndarray]:
    """Trim silence and extract clean acoustic core from a Spanish carrier WAV."""
    if wav is None or wav.size < int(0.04 * sample_rate):
        return None
    x = wav.astype(np.float32, copy=False) - float(np.mean(wav))
    abs_x = np.abs(x)
    peak = float(np.max(abs_x))
    if peak < 1e-4:
        return None
    # Active bounds above 8% peak
    active = np.where(abs_x > peak * 0.08)[0]
    if active.size < int(0.03 * sample_rate):
        return None
    lo = int(active[0])
    hi = int(active[-1]) + 1
    core = x[lo:hi]
    target_len = int(round(target_ms * 1e-3 * sample_rate))

    if phoneme in ("a", "e", "i", "o", "u", "n", "m", "l", "r", "ñ"):
        # Steady-state middle region of sustained carrier
        mid = core.size // 2
        half = target_len // 2
        s0 = max(0, mid - half)
        s1 = min(core.size, s0 + target_len)
        seg = core[s0:s1]
    elif phoneme in ("k", "t", "p", "ch"):
        # Capture consonant release + vowel onset (first ~140 ms of active carrier)
        s1 = min(core.size, target_len)
        seg = core[:s1]
    else:
        # Fricatives / voiced stops: capture middle-early active transition
        s0 = min(max(0, core.size // 6), max(0, core.size - target_len))
        s1 = min(core.size, s0 + target_len)
        seg = core[s0:s1]

    if seg.size < int(0.045 * sample_rate):
        return None
    seg = seg - float(np.mean(seg))
    seg_peak = float(np.max(np.abs(seg)))
    if seg_peak > 1e-5:
        seg = seg / seg_peak * 0.62
    return _apply_hann_edges(seg.astype(np.float32), fade_ms=10.0, sample_rate=sample_rate)


def _batch_synthesize_sapi5_carriers(
    carriers: Dict[str, str],
    out_dir: pathlib.Path,
    sample_rate: int = 16000,
    timeout_sec: float = 20.0,
) -> Dict[str, pathlib.Path]:
    """Batch-synthesize Spanish carrier WAVs offline via Windows SAPI5 (-EncodedCommand)."""
    results: Dict[str, pathlib.Path] = {}
    if os.name != "nt":
        return results

    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$es = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'es*' } | Select-Object -First 1",
        "if ($es) { $synth.SelectVoice($es.VoiceInfo.Name) }",
        "$synth.Rate = 0",
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        f"{sample_rate}, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono)",
    ]
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="nvc_ph_"))
    pending: Dict[str, pathlib.Path] = {}
    for sym, text in carriers.items():
        if not text:
            continue
        p = tmp_dir / f"raw_{sym.encode('utf-8').hex()}.wav"
        pending[sym] = p
        safe_txt = text.replace("'", "''")
        safe_path = str(p).replace("'", "''")
        lines.append(f"$synth.SetOutputToWaveFile('{safe_path}', $fmt)")
        lines.append(f"$synth.Speak('{safe_txt}')")
    lines.append("$synth.SetOutputToNull()")
    lines.append("$synth.Dispose()")

    ps_script = "\n".join(lines)
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0:
            for sym, p in pending.items():
                if p.exists() and p.stat().st_size > 200:
                    results[sym] = p
    except Exception:
        pass
    return results


class PhonemeDiphoneBank:
    """Manages cached 16 kHz units for all 22 Spanish phonemes + coarticulated diphones."""

    def __init__(
        self,
        sample_rate: int = 16000,
        cache_dir: Optional[pathlib.Path] = None,
        allow_sapi5: bool = True,
        phoneme_specs: Optional[Dict[str, Tuple[float, float, float, float, float, float]]] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else _DEFAULT_BANK_DIR
        self.specs = dict(phoneme_specs or _FALLBACK_SPECS)
        self.units: Dict[str, PhonemeUnit] = {}
        self._diphone_cache: Dict[str, PhonemeUnit] = {}
        self._build_or_load(allow_sapi5=bool(allow_sapi5))

    def _build_or_load(self, allow_sapi5: bool) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.cache_dir / "manifest.json"
        force_rebuild = True
        if manifest_path.exists():
            try:
                old_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                force_rebuild = int(old_meta.get("bank_version", 0)) != _BANK_VERSION
            except Exception:
                force_rebuild = True
        missing: Dict[str, str] = {}

        for sym, spec in self.specs.items():
            hex_name = sym.encode("utf-8").hex()
            wav_path = self.cache_dir / f"ph_{hex_name}.wav"
            wav = None if force_rebuild else _read_wav_mono(wav_path, target_sr=self.sample_rate)
            if wav is not None and wav.size >= 64:
                self.units[sym] = PhonemeUnit(
                    symbol=sym,
                    waveform=wav,
                    f0_hz=float(spec[2]),
                    voiced=bool(spec[0] > 0.15),
                    aspiration=float(spec[1]),
                    duration_ms=1000.0 * wav.size / float(self.sample_rate),
                )
            elif sym in _SPANISH_CARRIERS:
                missing[sym] = _SPANISH_CARRIERS[sym]

        raw_sapi5: Dict[str, pathlib.Path] = {}
        if missing and allow_sapi5:
            raw_sapi5 = _batch_synthesize_sapi5_carriers(
                missing, self.cache_dir, sample_rate=self.sample_rate
            )

        updated_manifest = False
        for sym, spec in self.specs.items():
            if sym in self.units:
                continue
            wav: Optional[np.ndarray] = None
            if sym in raw_sapi5:
                raw = _read_wav_mono(raw_sapi5[sym], target_sr=self.sample_rate)
                if raw is not None:
                    wav = _extract_core_segment(
                        raw, sym, sample_rate=self.sample_rate, target_ms=150.0
                    )
                try:
                    raw_sapi5[sym].unlink(missing_ok=True)
                except Exception:
                    pass
            if wav is None:
                dur_ms = 58.0 if sym in ("k", "t", "p", "d", "b", "g", "ch", "r") else (110.0 if sym in ("a", "e", "i", "o", "u") else 90.0)
                wav = _synthesize_rosenberg_phoneme_dsp(
                    sym, spec, sample_rate=self.sample_rate, duration_ms=dur_ms
                )

            hex_name = sym.encode("utf-8").hex()
            wav_path = self.cache_dir / f"ph_{hex_name}.wav"
            _write_wav_mono(wav_path, wav, sample_rate=self.sample_rate)
            self.units[sym] = PhonemeUnit(
                symbol=sym,
                waveform=wav,
                f0_hz=float(spec[2]),
                voiced=bool(spec[0] > 0.15),
                aspiration=float(spec[1]),
                duration_ms=1000.0 * wav.size / float(self.sample_rate),
            )
            updated_manifest = True

        if updated_manifest or force_rebuild or not manifest_path.exists():
            meta = {
                "bank_version": _BANK_VERSION,
                "sample_rate": self.sample_rate,
                "phonemes": sorted(self.units.keys()),
                "sapi5_extracted": sorted(raw_sapi5.keys()),
            }
            manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def get_unit(self, phoneme: str) -> PhonemeUnit:
        """Return cached PhonemeUnit for a given symbol (falls back to '_')."""
        return self.units.get(phoneme) or self.units["_"]

    def get_diphone(
        self,
        prev_phoneme: str,
        curr_phoneme: str,
        crossfade_ms: float = 12.0,
    ) -> PhonemeUnit:
        """Return a smoothed diphone transition from prev_phoneme into curr_phoneme."""
        if not prev_phoneme or prev_phoneme == curr_phoneme or prev_phoneme == "_":
            return self.get_unit(curr_phoneme)
        if curr_phoneme == "_":
            return self.get_unit("_")

        key = f"{prev_phoneme}>{curr_phoneme}"
        if key in self._diphone_cache:
            return self._diphone_cache[key]

        u_prev = self.get_unit(prev_phoneme)
        u_curr = self.get_unit(curr_phoneme)
        n_xfade = max(8, int(round(crossfade_ms * 1e-3 * self.sample_rate)))

        tail_len = min(n_xfade, u_prev.waveform.size)
        head_len = min(n_xfade, u_curr.waveform.size)
        xfade = min(tail_len, head_len)

        w_curr = u_curr.waveform.astype(np.float32, copy=True)
        if xfade >= 8:
            t_tail = u_prev.waveform[-xfade:]
            fade_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, xfade, dtype=np.float32)))
            fade_out = 1.0 - fade_in
            w_curr[:xfade] = t_tail * fade_out + w_curr[:xfade] * fade_in

        diphone = PhonemeUnit(
            symbol=curr_phoneme,
            waveform=w_curr,
            f0_hz=u_curr.f0_hz,
            voiced=u_curr.voiced,
            aspiration=u_curr.aspiration,
            duration_ms=1000.0 * w_curr.size / float(self.sample_rate),
        )
        self._diphone_cache[key] = diphone
        return diphone


class ArticulatedPhonemeSynthesizer:
    """Streams real-time 4–12 ms blocks of clean 22-phoneme/diphone speech.

    Strictly gated by ``phonation_gate``:
      - ``phonation_gate == False``: resets acoustic cursors and returns exact
        ``0.0`` amplitude (zero hiss, zero buzz, zero clicks).
      - ``phonation_gate == True``: synthesizes smoothed diphone units aligned
        with Broca's active phoneme, TD-PSOLA pitch-shifted by M1's ``f0_hz``,
        amplitude-modulated by M1's ``voicing`` and ``aspiration``, and softly
        crossfaded over 12 ms across phoneme boundaries.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        bank: Optional[PhonemeDiphoneBank] = None,
        crossfade_ms: float = 12.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.bank = bank if bank is not None else PhonemeDiphoneBank(sample_rate=self.sample_rate)
        self.crossfade_samples = max(16, int(round(crossfade_ms * 1e-3 * self.sample_rate)))

        self._active_phoneme: str = "_"
        self._prev_phoneme: str = "_"
        self._cursor: int = 0
        self._cached_pitched_key: Optional[Tuple[str, str, int]] = None
        self._cached_pitched_wave: Optional[np.ndarray] = None
        self._last_tail: np.ndarray = np.zeros(self.crossfade_samples, dtype=np.float32)
        self._transition_left: int = 0

    def reset(self) -> None:
        """Zero all internal vocal fold buffers and cursors."""
        self._active_phoneme = "_"
        self._prev_phoneme = "_"
        self._cursor = 0
        self._cached_pitched_key = None
        self._cached_pitched_wave = None
        self._last_tail.fill(0.0)
        self._transition_left = 0

    def _get_pitched_waveform(self, prev_p: str, curr_p: str, f0_hz: float) -> np.ndarray:
        f0_bucket = int(round(f0_hz / 6.0) * 6)
        key = (prev_p, curr_p, f0_bucket)
        if key == self._cached_pitched_key and self._cached_pitched_wave is not None:
            return self._cached_pitched_wave

        unit = self.bank.get_diphone(prev_p, curr_p)
        wav = unit.waveform
        if unit.voiced and wav.size >= 128:
            wav = _td_psola_pitch_shift(
                wav,
                src_f0=unit.f0_hz,
                dst_f0=float(np.clip(f0_bucket, 95.0, 240.0)),
                sample_rate=self.sample_rate,
            )
        self._cached_pitched_key = key
        self._cached_pitched_wave = wav
        return wav

    def render_block(
        self,
        num_samples: int,
        phoneme: str,
        phonation_gate: bool,
        voicing: float,
        aspiration: float,
        f0_hz: float,
    ) -> np.ndarray:
        """Render ``num_samples`` float32 mono audio, strictly 0.0 when gated off."""
        if not phonation_gate:
            self.reset()
            return np.zeros(num_samples, dtype=np.float32)

        sym = phoneme if phoneme in self.bank.units else "_"
        if sym == "_" or (voicing <= 0.02 and aspiration <= 0.02):
            if self._active_phoneme != "_":
                self._prev_phoneme = self._active_phoneme
                self._active_phoneme = "_"
                self._cursor = 0
                self._transition_left = 0
                self._last_tail.fill(0.0)
            return np.zeros(num_samples, dtype=np.float32)

        if sym != self._active_phoneme:
            self._prev_phoneme = self._active_phoneme
            self._active_phoneme = sym
            self._cursor = 0
            self._transition_left = self.crossfade_samples
            self._cached_pitched_key = None

        unit = self.bank.get_unit(sym)
        wav = self._get_pitched_waveform(self._prev_phoneme, sym, f0_hz=f0_hz)
        if wav.size < 32:
            return np.zeros(num_samples, dtype=np.float32)

        # Extract slice with seamless sustained middle-loop if sustained longer than unit
        out = np.zeros(num_samples, dtype=np.float32)
        loop_start = max(16, wav.size // 4)
        loop_end = max(loop_start + 32, (wav.size * 3) // 4)
        loop_len = max(16, loop_end - loop_start)

        for i in range(num_samples):
            if self._cursor < wav.size:
                idx = self._cursor
                self._cursor += 1
            else:
                idx = loop_start + ((self._cursor - loop_start) % loop_len)
                self._cursor += 1
            out[i] = wav[idx]

        # 12 ms smooth Hann crossfade across phoneme switch
        if self._transition_left > 0:
            n_xf = min(num_samples, self._transition_left)
            offset = self.crossfade_samples - self._transition_left
            idx_tail = np.arange(offset, offset + n_xf) % self._last_tail.size
            alpha = 0.5 * (
                1.0
                - np.cos(
                    np.pi
                    * np.linspace(
                        offset / float(self.crossfade_samples),
                        (offset + n_xf) / float(self.crossfade_samples),
                        n_xf,
                        dtype=np.float32,
                    )
                )
            )
            out[:n_xf] = self._last_tail[idx_tail] * (1.0 - alpha) + out[:n_xf] * alpha
            self._transition_left -= n_xf

        # Record tail for next possible phoneme boundary
        if num_samples >= self._last_tail.size:
            self._last_tail[:] = out[-self._last_tail.size :]
        else:
            self._last_tail = np.roll(self._last_tail, -num_samples)
            self._last_tail[-num_samples:] = out

        # M1 respiratory & phonatory drive modulation
        if unit.voiced:
            drive = float(np.clip(0.32 + 0.85 * voicing + 0.15 * aspiration, 0.0, 1.15))
        else:
            drive = float(np.clip(0.28 + 0.95 * max(aspiration, voicing * 0.65), 0.0, 1.15))

        out = np.tanh(out * drive * 1.15).astype(np.float32)
        return out
