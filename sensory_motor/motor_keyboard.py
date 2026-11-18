"""28-Pool Competitive Character Motor Keyboard & Auto-Regressive Synfire Typist (`sensory_motor/motor_keyboard.py`).

Pure-SNN text output & visual-reading-to-writing cortex (ZERO OCR, ZERO LLMs):
- Divides `motor_cortex` (`vocal_motor` slice) into 28 competitive character attractor
  pools: `A-Z` (0..25), `SPACE` (26), and `END_OF_UTTERANCE` (27).
- Governed by lateral GABAergic Winner-Take-All (`apply_character_wta`) so one clear
  character fires per ~40 ms cortical step.
- Auto-regressive Synfire character chaining feeds each typed letter + position back
  into working memory until `<END>` terminates the utterance cleanly.
"""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

CHAR_VOCAB: List[str] = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [" ", "<END>"]
CHAR_TO_IDX: Dict[str, int] = {ch: i for i, ch in enumerate(CHAR_VOCAB)}
SPACE_IDX: int = CHAR_TO_IDX[" "]
END_IDX: int = CHAR_TO_IDX["<END>"]


def text_to_char_indices(text: str) -> List[int]:
    """Convert a Spanish prompt/reply string into 28-vocab indices ending with <END>."""
    cleaned = text.upper().strip()
    for src, dst in (("Á", "A"), ("É", "E"), ("Í", "I"), ("Ó", "O"), ("Ú", "U"), ("Ü", "U"), ("Ñ", "N")):
        cleaned = cleaned.replace(src, dst)
    out: List[int] = []
    for ch in cleaned:
        if ch in CHAR_TO_IDX and ch != "<END>":
            out.append(CHAR_TO_IDX[ch])
    out.append(END_IDX)
    return out


class MotorKeyboard:
    """Decodes 28 competitive character pools from `motor_cortex` spikes (~40ms/char)."""

    def __init__(
        self,
        motor_slice: slice,
        dt_ms: float = 4.0,
        char_step_ms: float = 40.0,
    ) -> None:
        self.motor_slice = motor_slice
        self.num_motor = motor_slice.stop - motor_slice.start
        self.num_pools = len(CHAR_VOCAB)  # 28
        self.dt_ms = float(dt_ms)
        self.char_step_ms = float(char_step_ms)

        self.pool_sz = max(1, self.num_motor // self.num_pools)
        self.pool_bounds: List[Tuple[int, int]] = []
        for k in range(self.num_pools):
            ss = k * self.pool_sz
            ee = self.num_motor if k == self.num_pools - 1 else (ss + self.pool_sz)
            self.pool_bounds.append((ss, ee))

        self.pool_accum = np.zeros(self.num_pools, dtype=np.float32)
        self.pool_rates = np.zeros(self.num_pools, dtype=np.float32)
        self._elapsed_ms: float = 0.0
        self.last_char: str = ""

    def reset(self) -> None:
        self.pool_accum.fill(0.0)
        self.pool_rates.fill(0.0)
        self._elapsed_ms = 0.0
        self.last_char = ""

    @torch.no_grad()
    def inject_char_drive(
        self,
        i_ext: torch.Tensor,
        char_idx: int,
        strength: float = 0.55,
    ) -> None:
        """Excite target character pool and laterally suppress the other 27 pools."""
        m_s = self.motor_slice.start
        for k, (ss, ee) in enumerate(self.pool_bounds):
            if k == char_idx:
                i_ext[m_s + ss : m_s + ee] += strength
            else:
                i_ext[m_s + ss : m_s + ee] -= 0.45

    @torch.no_grad()
    def step(
        self,
        spikes: torch.Tensor,
        dt_ms: Optional[float] = None,
    ) -> Tuple[Optional[str], np.ndarray, bool]:
        """Accumulate motor spikes and emit winning character every `char_step_ms` (~40ms)."""
        dt = float(dt_ms or self.dt_ms)
        motor_spk = spikes[self.motor_slice].detach().cpu().numpy().astype(np.float32)
        for k, (ss, ee) in enumerate(self.pool_bounds):
            frac = float(np.mean(motor_spk[ss:ee])) if ee > ss else 0.0
            self.pool_accum[k] += frac
            self.pool_rates[k] = 0.70 * self.pool_rates[k] + 0.30 * frac

        self._elapsed_ms += dt
        if self._elapsed_ms < self.char_step_ms:
            return None, self.pool_rates.copy(), False

        self._elapsed_ms = 0.0
        win_k = int(np.argmax(self.pool_accum))
        win_val = float(self.pool_accum[win_k])
        self.pool_accum.fill(0.0)
        if win_val <= 1e-4:
            return None, self.pool_rates.copy(), False

        ch = CHAR_VOCAB[win_k]
        self.last_char = ch
        is_end = win_k == END_IDX
        return ch, self.pool_rates.copy(), is_end


class ReadWriteSynfireCortex:
    """Pure-SNN Visual Reading -> Concept Association -> Auto-Regressive Character Chaining.

    Trains and runs:
    1. `W_vis`: `multimodal_association` spikes -> Concept recognition (trained via R-STDP)
    2. `W_assoc`: Concept -> Reply Concept association (Stage 1 copy + Stage 2 Q&A)
    3. `W_type`: Auto-regressive `(reply_concept, pos, prev_char) -> next_char` driving `MotorKeyboard`
    """

    def __init__(
        self,
        multi_size: int,
        concepts: Sequence[str],
        max_len: int = 24,
        seed: int = 42,
    ) -> None:
        self.multi_size = int(multi_size)
        self.concepts = [c.upper() for c in concepts]
        self.c_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.concepts)}
        self.num_concepts = len(self.concepts)
        self.max_len = int(max_len)

        # R-STDP plastic visual-to-concept readout [num_concepts, multi_size]
        self.W_vis = np.zeros((self.num_concepts, self.multi_size), dtype=np.float32)
        # Tonic APL common-mode inhibition baseline across visual stimuli
        self.vis_baseline = np.zeros(self.multi_size, dtype=np.float32)
        # R-STDP plastic concept-to-reply association [num_concepts, num_concepts]
        self.W_assoc = np.zeros((self.num_concepts, self.num_concepts), dtype=np.float32)
        # Auto-regressive character Synfire matrix [num_concepts, max_len, 28, 28]
        # (concept, step_pos, prev_char) -> next_char drive into 28 motor_cortex pools
        self.W_type = np.zeros((self.num_concepts, self.max_len, len(CHAR_VOCAB), len(CHAR_VOCAB)), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def set_visual_baseline(self, mean_spikes: np.ndarray) -> None:
        """Set tonic APL common-mode inhibition baseline across visual stimuli."""
        self.vis_baseline = mean_spikes.astype(np.float32).copy()

    def _normalize_vis(self, multi_spikes: np.ndarray) -> np.ndarray:
        """Subtract tonic common-mode baseline + APL global mean, then L2-normalize."""
        spk = multi_spikes.astype(np.float32)
        if float(np.max(self.vis_baseline)) > 0.0:
            spk = spk - self.vis_baseline
        if float(np.max(np.abs(spk))) > 0.0:
            spk = spk - float(np.mean(spk))
        s_norm = float(np.linalg.norm(spk))
        if s_norm > 1e-6:
            spk = spk / s_norm
        return spk

    def train_visual_concept(
        self,
        multi_spikes: np.ndarray,
        target_concept: str,
        lr: float = 0.08,
    ) -> Tuple[str, float]:
        """Contrastive margin R-STDP update on `multimodal_association -> concept` synapses."""
        tgt = target_concept.upper()
        if tgt not in self.c_to_idx:
            return "-", 0.0
        tgt_i = self.c_to_idx[tgt]
        pred, conf = self.decode_visual_concept(multi_spikes)
        spk = self._normalize_vis(multi_spikes)
        s_norm = float(np.linalg.norm(spk))
        if s_norm > 1e-6:
            w_norms = np.linalg.norm(self.W_vis, axis=1) + 1e-6
            sims = (self.W_vis @ spk) / (w_norms * s_norm)
        else:
            sims = np.zeros(self.num_concepts, dtype=np.float32)
        tgt_sim = float(sims[tgt_i])

        self.W_vis[tgt_i] += lr * spk
        row_norm = float(np.linalg.norm(self.W_vis[tgt_i]))
        if row_norm > 1.0:
            self.W_vis[tgt_i] /= row_norm

        # Margin-based lateral inhibition against top confuser
        sims_other = sims.copy()
        sims_other[tgt_i] = -999.0
        wrong_i = int(np.argmax(sims_other))
        if sims_other[wrong_i] > tgt_sim - 0.18:
            self.W_vis[wrong_i] -= 0.85 * lr * spk
            w_norm = float(np.linalg.norm(self.W_vis[wrong_i]))
            if w_norm > 1.0:
                self.W_vis[wrong_i] /= w_norm

        self.W_vis = np.clip(self.W_vis, -1.5, 1.5)
        return pred, conf

    def decode_visual_concept(self, multi_spikes: np.ndarray) -> Tuple[str, float]:
        """Decode winning concept from `multimodal_association` spike counts."""
        best_c, prob, _ = self.decode_visual_concept_with_sim(multi_spikes)
        return best_c, prob

    def decode_visual_concept_with_sim(self, multi_spikes: np.ndarray) -> Tuple[str, float, float]:
        """Decode winning concept returning (concept, softmax_prob, raw_cosine_sim)."""
        spk = self._normalize_vis(multi_spikes)
        s_norm = float(np.linalg.norm(spk))
        if s_norm < 1e-6:
            return "-", 0.0, 0.0
        dots = self.W_vis @ spk
        w_norms = np.linalg.norm(self.W_vis, axis=1) + 1e-6
        sims = dots / (w_norms * s_norm)
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        logits = (sims - float(np.max(sims))) / 0.06
        probs = np.exp(logits)
        probs /= np.sum(probs)
        return self.concepts[best_i], float(probs[best_i]), best_sim

    def train_association(self, prompt_concept: str, reply_concept: str, lr: float = 0.25) -> None:
        """Potentiate `prompt_concept -> reply_concept` via R-STDP."""
        p = prompt_concept.upper()
        r = reply_concept.upper()
        if p in self.c_to_idx and r in self.c_to_idx:
            pi, ri = self.c_to_idx[p], self.c_to_idx[r]
            self.W_assoc[pi, :] *= 0.92
            self.W_assoc[pi, ri] = min(2.0, self.W_assoc[pi, ri] + lr)

    def predict_reply_concept(self, prompt_concept: str) -> str:
        """Select reply concept via associative synapses (or identity copy if Stage 1)."""
        p = prompt_concept.upper()
        if p not in self.c_to_idx:
            return self.concepts[0]
        pi = self.c_to_idx[p]
        row = self.W_assoc[pi]
        if float(np.max(row)) <= 1e-5:
            return p
        return self.concepts[int(np.argmax(row))]

    def train_character_chain(self, reply_concept: str, target_text: str, lr: float = 0.35) -> None:
        """Train auto-regressive `(reply_concept, pos, prev_char) -> next_char` Synfire chain."""
        r = reply_concept.upper()
        if r not in self.c_to_idx:
            return
        ri = self.c_to_idx[r]
        seq = text_to_char_indices(target_text)[: self.max_len]
        prev_c = SPACE_IDX  # BOS sentinel
        for pos, nxt_c in enumerate(seq):
            self.W_type[ri, pos, prev_c, :] *= 0.85
            self.W_type[ri, pos, prev_c, nxt_c] = min(2.5, self.W_type[ri, pos, prev_c, nxt_c] + lr)
            prev_c = nxt_c

    def next_char_index(self, reply_concept: str, pos: int, prev_char_idx: int) -> int:
        """Predict next character pool index from working-memory `(concept, pos, prev_char)`."""
        r = reply_concept.upper()
        if r not in self.c_to_idx or pos >= self.max_len:
            return END_IDX
        ri = self.c_to_idx[r]
        row = self.W_type[ri, pos, prev_char_idx]
        if float(np.max(row)) <= 1e-5:
            return END_IDX
        return int(np.argmax(row))

    def save(self, checkpoint_path: pathlib.Path) -> None:
        out = pathlib.Path(str(checkpoint_path) + ".rw.npz")
        np.savez_compressed(
            out,
            W_vis=self.W_vis,
            vis_baseline=self.vis_baseline,
            W_assoc=self.W_assoc,
            W_type=self.W_type,
            concepts=np.array(self.concepts),
        )

    def load(self, checkpoint_path: pathlib.Path) -> bool:
        inp = pathlib.Path(str(checkpoint_path) + ".rw.npz")
        if not inp.exists():
            return False
        data = np.load(inp, allow_pickle=False)
        self.concepts = [str(c) for c in data["concepts"].tolist()]
        self.c_to_idx = {c: i for i, c in enumerate(self.concepts)}
        self.num_concepts = len(self.concepts)
        self.W_vis = data["W_vis"].astype(np.float32)
        if "vis_baseline" in data:
            self.vis_baseline = data["vis_baseline"].astype(np.float32)
        else:
            self.vis_baseline = np.zeros(self.multi_size, dtype=np.float32)
        self.W_assoc = data["W_assoc"].astype(np.float32)
        self.W_type = data["W_type"].astype(np.float32)
        return True
