"""Real-time Gammatone Cochlea (80 Hz - 8000 Hz) -> Tonotopic SNN input.

Pure DSP transduction (no Whisper, Vosk, or pretrained speech models):
- 64 ERB-spaced 4th-order complex Gammatone filters (80 Hz to 8000 Hz)
- Inner-hair-cell half-wave rectification + logarithmic compression
- Onset-sensitive adaptation + tonotopic current/spike injection into `cochlea_input`
- Full-duplex non-blocking microphone capture via `sounddevice`, with synthetic
  harmonic/formant fallback for headless simulation.
"""

from __future__ import annotations

import collections
import threading
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy import signal

if os.environ.get("NEURO_HEADLESS") == "1":
    sd = None
else:
    try:
        import sounddevice as sd
    except Exception:  # pragma: no cover - optional in headless environments
        sd = None


def hz_to_erb(f_hz: np.ndarray | float) -> np.ndarray | float:
    return 21.4 * np.log10(4.37e-3 * np.asarray(f_hz) + 1.0)


def erb_to_hz(erb: np.ndarray | float) -> np.ndarray | float:
    return (np.power(10.0, np.asarray(erb) / 21.4) - 1.0) / 4.37e-3


class GammatoneFilterbank:
    """Streaming 4th-order complex Gammatone filterbank (80 Hz - 8000 Hz)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        num_bands: int = 64,
        f_min: float = 80.0,
        f_max: float = 8000.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_bands = int(num_bands)
        self.f_min = float(f_min)
        self.f_max = float(min(f_max, 0.48 * sample_rate))

        erbs = np.linspace(hz_to_erb(self.f_min), hz_to_erb(self.f_max), self.num_bands)
        self.center_freqs = erb_to_hz(erbs).astype(np.float64)
        erb_bw = 24.7 * (4.37e-3 * self.center_freqs + 1.0)
        b = 1.019 * erb_bw

        # Complex pole for each Gammatone channel
        dt = 1.0 / self.sample_rate
        self.poles = np.exp((-2.0 * np.pi * b + 1j * 2.0 * np.pi * self.center_freqs) * dt)
        # Unity peak gain normalization for 4-stage one-pole cascade
        self.gains = np.power(1.0 - np.abs(self.poles), 4).astype(np.complex128)

        # Streaming filter states: [num_bands, 4]
        self.states = np.zeros((self.num_bands, 4), dtype=np.complex128)

    def process_block(self, samples: np.ndarray) -> np.ndarray:
        """Process a 1D float32 audio block and return instantaneous band envelopes [num_bands]."""
        if samples.size == 0:
            return np.zeros(self.num_bands, dtype=np.float32)

        x = samples.astype(np.complex128, copy=False) * self.gains[:, None]  # [B, T]
        p = self.poles
        s0, s1, s2, s3 = (
            self.states[:, 0],
            self.states[:, 1],
            self.states[:, 2],
            self.states[:, 3],
        )
        energy = np.zeros(self.num_bands, dtype=np.float64)
        n_samples = samples.size

        for t in range(n_samples):
            s0 = x[:, t] + p * s0
            s1 = s0 + p * s1
            s2 = s1 + p * s2
            s3 = s2 + p * s3
            energy += s3.real * s3.real + s3.imag * s3.imag

        self.states[:, 0] = s0
        self.states[:, 1] = s1
        self.states[:, 2] = s2
        self.states[:, 3] = s3
        return np.sqrt(energy / n_samples).astype(np.float32)


class CochleaTransducer:
    """Real-time microphone -> Gammatone filterbank -> tonotopic SNN currents."""

    def __init__(
        self,
        cochlea_slice: slice,
        device: torch.device,
        sample_rate: int = 16000,
        num_bands: int = 64,
        use_mic: bool = True,
        gain: float = 2.6,
        mic_gain: float = 25.0,
        auto_gain: bool = True,
        mic_device: Optional[Union[int, str]] = None,
    ) -> None:
        self.cochlea_slice = cochlea_slice
        self.num_neurons = cochlea_slice.stop - cochlea_slice.start
        self.device = device
        self.sample_rate = int(sample_rate)
        self.num_bands = int(num_bands)
        self.gain = float(gain)
        self.mic_gain = float(mic_gain)
        self.auto_gain = bool(auto_gain)
        self.requested_mic_device = mic_device
        self._stream_samplerate: int = self.sample_rate
        self._agc_rms: float = 0.02
        self.last_mic_rms: float = 0.0
        self.mic_device_name: str = "Synthetic/Headless"
        self._residual_buf = np.empty(0, dtype=np.float32)

        self.filterbank = GammatoneFilterbank(
            sample_rate=self.sample_rate,
            num_bands=self.num_bands,
            f_min=80.0,
            f_max=8000.0,
        )

        # Map each cochlear neuron to a frequency band
        self.neuron_to_band = torch.linspace(
            0, self.num_bands - 1, steps=self.num_neurons, device=self.device
        ).long()

        # Short-term adaptation state + 500ms ambient noise-floor calibration
        self.prev_compressed = np.zeros(self.num_bands, dtype=np.float32)
        self.last_band_energy = np.zeros(self.num_bands, dtype=np.float32)
        self.noise_floor = np.zeros(self.num_bands, dtype=np.float32)
        self.normalized_spectrum = np.zeros(self.num_bands, dtype=np.float32)
        self.cepstral_features = np.zeros(16, dtype=np.float32)
        self._noise_cal_remaining_ms: float = 500.0 if use_mic else 0.0
        self._noise_cal_frames: int = 0

        # Ring buffer for incoming microphone audio
        self._lock = threading.Lock()
        self._audio_queue: collections.deque[np.ndarray] = collections.deque(maxlen=64)
        self._stream = None
        self.mic_active = False
        self._synth_phase = 0.0

        if use_mic and sd is not None:
            self._start_mic_stream()

    def _audio_callback(self, indata, frames, time_info, status) -> None:  # pragma: no cover
        mono = indata[:, 0].copy()
        if self._stream_samplerate != self.sample_rate and mono.size > 0:
            n_out = max(1, int(round(mono.size * self.sample_rate / self._stream_samplerate)))
            idx = np.linspace(0, mono.size - 1, num=n_out, dtype=np.float32)
            mono = np.interp(idx, np.arange(mono.size, dtype=np.float32), mono).astype(np.float32)
        with self._lock:
            self._audio_queue.append(mono)

    @staticmethod
    def list_input_devices() -> List[Dict[str, object]]:
        """Return available hardware audio input devices."""
        if sd is None:
            return []
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        out: List[Dict[str, object]] = []
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0:
                api_idx = int(dev.get("hostapi", 0))
                api_name = str(hostapis[api_idx]["name"]) if api_idx < len(hostapis) else "Unknown"
                out.append(
                    {
                        "index": idx,
                        "name": str(dev["name"]),
                        "hostapi": api_name,
                        "channels": int(dev["max_input_channels"]),
                        "default_samplerate": int(dev.get("default_samplerate", 16000)),
                    }
                )
        return out

    def _resolve_requested_device(self, inputs: List[Dict[str, object]]) -> Optional[int]:
        req = self.requested_mic_device
        if req is None:
            return None
        try:
            idx = int(req)
            if any(int(d["index"]) == idx for d in inputs):
                return idx
        except (TypeError, ValueError):
            pass
        needle = str(req).lower()
        for d in inputs:
            if needle in str(d["name"]).lower():
                return int(d["index"])
        return None

    def _select_active_mic_device(self) -> Tuple[Optional[int], int]:  # pragma: no cover
        """Prioritize real hardware microphones, probing for 200 ms with high gain."""
        if sd is None:
            return None, self.sample_rate
        try:
            inputs = self.list_input_devices()
            if not inputs:
                return None, self.sample_rate

            explicit_idx = self._resolve_requested_device(inputs)
            if explicit_idx is not None:
                dev_info = next(d for d in inputs if int(d["index"]) == explicit_idx)
                self.mic_device_name = f"[{explicit_idx}] {dev_info['name']} ({dev_info['hostapi']})"
                return explicit_idx, int(dev_info["default_samplerate"])

            try:
                default_in = sd.default.device[0]
            except Exception:
                default_in = None
            # Order candidates: default input first, then real mic names, then others (avoid Stereo Mix first)
            def _priority(d: Dict[str, object]) -> Tuple[int, int]:
                idx = int(d["index"])
                name_l = str(d["name"]).lower()
                is_def = 0 if (default_in is not None and idx == int(default_in)) else 1
                is_stereo_mix = 1 if ("stereo" in name_l or "miks" in name_l) else 0
                return (is_def, is_stereo_mix)

            ordered = sorted(inputs, key=_priority)
            best_idx: Optional[int] = None
            best_sr: int = self.sample_rate
            best_energy: float = -1.0

            for d in ordered[:6]:
                idx = int(d["index"])
                native_sr = int(d["default_samplerate"])
                for try_sr in (self.sample_rate, native_sr):
                    try:
                        frames_buf = []

                        def _probe_cb(indata, frames, time_info, status):
                            frames_buf.append(indata[:, 0].copy())

                        with sd.InputStream(
                            samplerate=try_sr,
                            channels=1,
                            dtype="float32",
                            device=idx,
                            blocksize=max(16, int(try_sr * 0.02)),
                            callback=_probe_cb,
                        ):
                            sd.sleep(200)

                        if frames_buf:
                            arr = np.concatenate(frames_buf) * self.mic_gain
                            energy = float(np.sqrt(np.mean(arr * arr)))
                        else:
                            energy = 0.0

                        if best_idx is None or energy > best_energy:
                            best_idx = idx
                            best_sr = try_sr
                            best_energy = energy
                        break
                    except Exception:
                        continue

            if best_idx is not None:
                dev_info = next(d for d in inputs if int(d["index"]) == best_idx)
                self.mic_device_name = f"[{best_idx}] {dev_info['name']} ({dev_info['hostapi']})"
                return best_idx, best_sr
            return None, self.sample_rate
        except Exception:
            return None, self.sample_rate

    def _start_mic_stream(self) -> None:
        mic_idx, stream_sr = self._select_active_mic_device()
        if mic_idx is None:
            self._stream = None
            self.mic_active = False
            return
        for try_sr in (self.sample_rate, stream_sr):
            try:
                self._stream_samplerate = int(try_sr)
                self._stream = sd.InputStream(
                    samplerate=self._stream_samplerate,
                    channels=1,
                    dtype="float32",
                    device=mic_idx,
                    blocksize=max(16, int(self._stream_samplerate * 0.01)),
                    callback=self._audio_callback,
                )
                self._stream.start()
                self.mic_active = True
                return
            except Exception:
                self._stream = None
                self.mic_active = False

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            self.mic_active = False

    def _pop_samples(self, num_samples: int, sim_time_ms: float) -> np.ndarray:
        if self.mic_active:
            with self._lock:
                while self._audio_queue:
                    self._residual_buf = np.concatenate([self._residual_buf, self._audio_queue.popleft()])
                    # Cap backlog to <= 80 ms to prevent latency buildup
                    max_backlog = int(self.sample_rate * 0.08)
                    if self._residual_buf.size > max_backlog:
                        self._residual_buf = self._residual_buf[-max_backlog:]

            if self._residual_buf.size >= num_samples:
                buf = self._residual_buf[:num_samples]
                self._residual_buf = self._residual_buf[num_samples:]
            elif self._residual_buf.size > 0:
                buf = np.pad(self._residual_buf, (0, num_samples - self._residual_buf.size))
                self._residual_buf = np.empty(0, dtype=np.float32)
            else:
                self.last_mic_rms = 0.0
                return np.zeros(num_samples, dtype=np.float32)

            raw_rms = float(np.sqrt(np.mean(buf * buf)))
            self.last_mic_rms = raw_rms
            buf = buf * self.mic_gain
            if self.auto_gain:
                blk_rms = float(np.sqrt(np.mean(buf * buf)))
                self._agc_rms = 0.96 * self._agc_rms + 0.04 * blk_rms
                # Noise gate + RMS-to-spike normalization targeting ~0.28 RMS when speaking
                if blk_rms > 0.015:
                    agc_scale = float(np.clip(0.28 / max(1e-4, self._agc_rms), 0.3, 8.0))
                    buf = np.tanh(buf * agc_scale).astype(np.float32)
                else:
                    buf = np.tanh(buf).astype(np.float32)
            return buf

        # Headless synthetic acoustic environment: gentle harmonic vowel-like sweep
        t = (np.arange(num_samples, dtype=np.float64) + self._synth_phase) / self.sample_rate
        self._synth_phase += num_samples
        f0 = 140.0 + 35.0 * np.sin(2.0 * np.pi * 0.35 * (sim_time_ms / 1000.0))
        sig = (
            0.08 * np.sin(2.0 * np.pi * f0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
            + 0.04 * np.sin(2.0 * np.pi * 7.0 * f0 * t)
        )
        return sig.astype(np.float32)

    @torch.no_grad()
    def step(
        self,
        dt_ms: float,
        sim_time_ms: float,
        i_ext: torch.Tensor,
        external_audio: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Process dt_ms of audio and inject tonotopic currents into `cochlea_input`."""
        num_samples = max(1, int(round(self.sample_rate * dt_ms / 1000.0)))
        samples = (
            external_audio.astype(np.float32, copy=False)
            if external_audio is not None
            else self._pop_samples(num_samples, sim_time_ms)
        )

        env = self.filterbank.process_block(samples)
        # Logarithmic inner-hair-cell compression
        compressed = np.log1p(env * 45.0) / np.log1p(45.0)
        compressed = np.clip(compressed, 0.0, 1.0).astype(np.float32)

        # 500ms startup ambient noise-floor calibration (capped so RMS >= 0.008 speech always passes)
        if self._noise_cal_remaining_ms > 0.0 and external_audio is None:
            self._noise_cal_frames += 1
            alpha_n = 1.0 / self._noise_cal_frames
            updated_nf = (1.0 - alpha_n) * self.noise_floor + alpha_n * compressed
            self.noise_floor = np.clip(updated_nf, 0.0, 0.16).astype(np.float32)
            self._noise_cal_remaining_ms = max(0.0, self._noise_cal_remaining_ms - dt_ms)

        denoised = np.maximum(0.0, compressed - 0.55 * self.noise_floor).astype(np.float32)

        # Onset emphasis (transient boost)
        onset = np.maximum(0.0, denoised - self.prev_compressed)
        self.prev_compressed = 0.88 * self.prev_compressed + 0.12 * denoised
        drive = np.clip(denoised + 1.5 * onset, 0.0, 1.2)
        self.last_band_energy = denoised
        norm = float(np.linalg.norm(denoised))
        self.normalized_spectrum = (
            (denoised / norm).astype(np.float32) if norm > 1e-6 else np.zeros_like(denoised)
        )
        # Cepstral normalization (16-bin DCT-II on log spectrum, invariant to pitch & volume)
        log_spec = np.log1p(denoised * 12.0)
        log_spec = log_spec - float(np.mean(log_spec))
        cep = np.fft.rfft(log_spec).real[:16].astype(np.float32)
        c_norm = float(np.linalg.norm(cep))
        self.cepstral_features = (cep / c_norm).astype(np.float32) if c_norm > 1e-6 else np.zeros(16, dtype=np.float32)

        drive_t = torch.from_numpy(drive).to(device=self.device)
        # Scale cochlear drive so normal speech reliably drives 25-60 Hz in cochlea_input
        neuron_drive = drive_t[self.neuron_to_band] * (self.gain * 1.95)
        i_ext[self.cochlea_slice] += neuron_drive

        salience = float(np.mean(onset) * 3.0 + np.max(denoised) * 0.4)
        return denoised, salience
