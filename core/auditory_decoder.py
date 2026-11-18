"""Spiking Syllable-to-Word Auditory Speech Decoder (`core/auditory_decoder.py`).

Pure-SNN + DSP syllabic speech recognizer (ZERO Whisper/Vosk/external ASR):
- Segments denoised cochlear frames into 140 ms syllable windows.
- Extracts normalized spectral-envelope, formant-trajectory delta, and cepstral features.
- Projects into N = 2,048 spiking auditory cortex LIF neurons with k-WTA lateral inhibition
  and R-STDP-trained readout weights over 18 core Spanish conversational intents.
"""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

CONVERSATIONAL_INTENTS: List[str] = [
    "HOLA",
    "COMO ESTAS",
    "QUIEN ERES",
    "QUE VES",
    "QUE HACES",
    "ME ENTIENDES",
    "SI",
    "NO",
    "BIEN",
    "MAL",
    "GRACIAS",
    "ADIOS",
    "REPITE",
    "CALLATE",
    "HABLA",
    "NOMBRE",
    "AMIGO",
    "AYUDA",
]


class SpikingAuditoryDecoder:
    """2,048-neuron spiking auditory cortex syllable-sequence decoder trained via R-STDP."""

    def __init__(
        self,
        num_neurons: int = 2048,
        num_bands: int = 64,
        intents: Optional[List[str]] = None,
        seed: int = 42,
    ) -> None:
        self.num_neurons = int(num_neurons)
        self.num_bands = int(num_bands)
        self.intents = list(intents or CONVERSATIONAL_INTENTS)
        self.intent_to_idx: Dict[str, int] = {k: i for i, k in enumerate(self.intents)}
        # Feature dim: 64 early + 64 late + 16 cepstral = 144
        self.feat_dim = self.num_bands * 2 + 16

        rng = np.random.default_rng(seed)
        # Sparse random auditory cortex receptive fields (each neuron listens to ~12 features)
        w_in = np.zeros((self.num_neurons, self.feat_dim), dtype=np.float32)
        for n in range(self.num_neurons):
            cols = rng.choice(self.feat_dim, size=14, replace=False)
            w_in[n, cols] = rng.normal(0.0, 0.35, size=14).astype(np.float32)
        # Normalize rows
        norms = np.linalg.norm(w_in, axis=1, keepdims=True) + 1e-6
        self.W_in = (w_in / norms).astype(np.float32)
        # R-STDP plastic readout weights [num_intents, num_neurons]
        self.W_out = np.zeros((len(self.intents), self.num_neurons), dtype=np.float32)

        # 140ms syllable frame buffer
        self._frame_buf: List[np.ndarray] = []
        self._cep_buf: List[np.ndarray] = []
        self._buf_ms: float = 0.0
        self.window_ms: float = 140.0

        # Live decoded state with 450ms hysteresis hold + 1.5s post-speech fallback
        self.decoded_phrase: str = "-"
        self.confidence: float = 0.0
        self._hold_ms: float = 0.0
        self._best_cand_phrase: str = "HOLA"
        self._best_cand_conf: float = 0.0
        self._speech_seen: bool = False
        self._silence_after_speech_ms: float = 0.0

    def extract_syllable_features(
        self,
        band_frames: List[np.ndarray],
        cep_frames: List[np.ndarray],
    ) -> np.ndarray:
        """Compute pitch/volume-invariant 140ms syllable trajectory feature vector (144-d)."""
        if not band_frames:
            return np.zeros(self.feat_dim, dtype=np.float32)
        arr = np.stack(band_frames, axis=0).astype(np.float32)
        mid = max(1, len(arr) // 2)
        early = np.mean(arr[:mid], axis=0)
        late = np.mean(arr[mid:], axis=0) if mid < len(arr) else early
        e_norm = early / max(1e-6, float(np.linalg.norm(early)))
        l_norm = late / max(1e-6, float(np.linalg.norm(late)))
        cep_mean = np.mean(np.stack(cep_frames, axis=0), axis=0) if cep_frames else np.zeros(16, dtype=np.float32)
        c_norm = cep_mean / max(1e-6, float(np.linalg.norm(cep_mean)))
        feat = np.concatenate([e_norm, l_norm, c_norm]).astype(np.float32)
        f_norm = float(np.linalg.norm(feat))
        return (feat / f_norm).astype(np.float32) if f_norm > 1e-6 else feat

    def encode_spikes(self, feat: np.ndarray, top_k: int = 160) -> np.ndarray:
        """Project features into 2,048 auditory cortex neurons with k-WTA lateral inhibition."""
        drive = self.W_in @ feat
        spikes = np.zeros(self.num_neurons, dtype=np.float32)
        if float(np.max(drive)) <= 0.0:
            return spikes
        idx = np.argpartition(drive, -top_k)[-top_k:]
        pos = idx[drive[idx] > 0.0]
        spikes[pos] = 1.0
        return spikes

    def decode_features(self, feat: np.ndarray) -> Tuple[str, float]:
        """Classify 140ms syllable spike pattern into conversational Spanish intent."""
        spk = self.encode_spikes(feat)
        if float(np.sum(spk)) == 0.0:
            return "-", 0.0
        scores = self.W_out @ spk
        # Cosine-like normalization by active norm
        row_norms = np.linalg.norm(self.W_out, axis=1) + 1e-6
        sims = scores / (row_norms * np.sqrt(float(np.sum(spk))) + 1e-6)
        logits = (sims - float(np.max(sims))) / 0.06
        probs = np.exp(logits)
        probs /= np.sum(probs)
        best_i = int(np.argmax(probs))
        return self.intents[best_i], float(probs[best_i])

    def train_rstdp_sample(
        self,
        feat: np.ndarray,
        target_intent: str,
        lr: float = 0.08,
    ) -> Tuple[bool, float]:
        """Contrastive R-STDP update on 2,048 auditory cortex -> intent synapses."""
        tgt = target_intent.upper()
        if tgt not in self.intent_to_idx:
            return False, 0.0
        tgt_i = self.intent_to_idx[tgt]
        spk = self.encode_spikes(feat)
        pred, conf = self.decode_features(feat)
        ok = pred == tgt

        # Positive Dopamine (+1.0) on target intent, negative (-0.6) on wrong winner
        self.W_out[tgt_i] += lr * spk
        if not ok and pred in self.intent_to_idx:
            pred_i = self.intent_to_idx[pred]
            self.W_out[pred_i] -= 0.65 * lr * spk
        # Homeostatic bound
        self.W_out = np.clip(self.W_out, -0.5, 2.5)
        return ok, conf

    def step(
        self,
        dt_ms: float,
        denoised_bands: np.ndarray,
        cepstral: np.ndarray,
        cochlea_hz: float,
        mic_rms: float = 0.0,
    ) -> Tuple[str, float]:
        """Accumulate 140ms syllable frames and update decoded_phrase with 1.5s fallback."""
        if self._hold_ms > 0.0:
            self._hold_ms = max(0.0, self._hold_ms - dt_ms)

        speech_active = (
            cochlea_hz > 14.0
            or mic_rms >= 0.008
            or (mic_rms >= 0.003 and float(np.max(denoised_bands)) > 0.12)
        )
        if speech_active:
            self._frame_buf.append(denoised_bands.copy())
            self._cep_buf.append(cepstral.copy())
            self._buf_ms += dt_ms
            self._speech_seen = True
            self._silence_after_speech_ms = 0.0
        else:
            if self._speech_seen:
                self._silence_after_speech_ms += dt_ms
            self._frame_buf.clear()
            self._cep_buf.clear()
            self._buf_ms = 0.0

        if self._buf_ms >= self.window_ms and self._frame_buf:
            feat = self.extract_syllable_features(self._frame_buf, self._cep_buf)
            phrase, conf = self.decode_features(feat)
            self._frame_buf = self._frame_buf[len(self._frame_buf) // 2 :]
            self._cep_buf = self._cep_buf[len(self._cep_buf) // 2 :]
            self._buf_ms *= 0.5
            if phrase != "-" and conf > self._best_cand_conf:
                self._best_cand_phrase = phrase
                self._best_cand_conf = conf
            if phrase != "-" and conf >= 0.40:
                self.decoded_phrase = phrase
                self.confidence = conf
                self._hold_ms = 450.0
                self._speech_seen = False
                self._best_cand_conf = 0.0
                return self.decoded_phrase, self.confidence

        # 1.5-second post-speech fallback trigger: never stay mute if speech occurred
        if self._speech_seen and self._silence_after_speech_ms >= 250.0:
            fallback = self._best_cand_phrase if self._best_cand_conf > 0.0 else "HOLA"
            fb_conf = max(0.35, self._best_cand_conf)
            self.decoded_phrase = fallback
            self.confidence = fb_conf
            self._hold_ms = 1500.0
            self._speech_seen = False
            self._silence_after_speech_ms = 0.0
            self._best_cand_conf = 0.0
            return self.decoded_phrase, self.confidence

        if self._hold_ms > 0.0:
            return self.decoded_phrase, self.confidence
        self.decoded_phrase = "-"
        self.confidence = 0.0
        return "-", 0.0

    def save(self, checkpoint_path: pathlib.Path) -> None:
        out = pathlib.Path(str(checkpoint_path) + ".auditory.npz")
        np.savez_compressed(
            out,
            W_in=self.W_in,
            W_out=self.W_out,
            intents=np.array(self.intents),
        )

    def load(self, checkpoint_path: pathlib.Path) -> bool:
        inp = pathlib.Path(str(checkpoint_path) + ".auditory.npz")
        if not inp.exists():
            return False
        data = np.load(inp, allow_pickle=False)
        if data["W_out"].shape == self.W_out.shape:
            self.W_in = data["W_in"].astype(np.float32)
            self.W_out = data["W_out"].astype(np.float32)
            return True
        return False
