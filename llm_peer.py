"""Cognitive Spanish Tutor LLM peer for the Unified Bicameral SNN Student.

Loads a lightweight real local instruct model on ARM/CPU when installed & cached
(`NEURO_LLM_MODEL`, defaulting to `Qwen/Qwen2.5-1.5B-Instruct` or local
`models/*.gguf` via `llama_cpp` or `HuggingFaceTB/SmolLM2-1.7B-Instruct`), and
operates seamlessly with a stateful cognitive Spanish tutor engine when models
are still downloading or unavailable offline so the server never blocks.

Maintains:
- Recent interaction history (`history`)
- Per-word/phoneme mastery (`word_mastery`) updated from acoustic self-similarity & dopamine
- Pedagogical intent (`"teach_board"` | `"listen_student"` | `"praise"`) and live `board_word`
"""

from __future__ import annotations

import os
import pathlib
import re
import threading
import unicodedata
from typing import Any, Callable, Dict, List, Optional


def _fallback_word_to_phonemes(word: str) -> List[str]:
    norm = unicodedata.normalize("NFD", str(word or "").lower())
    norm = "".join(c for c in norm if unicodedata.category(c) != "Mn" or c == "\u0303")
    norm = re.sub(r"[^a-zñáéíóúü]+", "", norm)
    if not norm:
        return ["m", "a"]
    out: List[str] = []
    i = 0
    while i < len(norm):
        dig = norm[i : i + 2]
        if dig == "ch":
            out.append("ch")
            i += 2
            continue
        if dig == "ll":
            out.append("j")
            i += 2
            continue
        if dig == "qu":
            out.append("k")
            i += 2
            continue
        if dig == "rr":
            out.append("r")
            i += 2
            continue
        ch = norm[i]
        mapping = {
            "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
            "c": "k", "q": "k", "k": "k", "v": "b", "b": "b",
            "z": "s", "s": "s", "j": "x", "h": "", "y": "j",
            "w": "u", "ñ": "ñ", "t": "t", "p": "p", "r": "r",
            "d": "d", "n": "n", "l": "l", "m": "m", "g": "g", "f": "f",
        }
        ph = mapping.get(ch, ch)
        if ph:
            out.append(ph)
        i += 1
    return out or ["m", "a"]


class LLMTutorPeer:
    """Cognitive Tutor companion driving spoken lessons, blackboard words, and adaptive feedback."""

    _CURRICULUM_TIERS: List[List[str]] = [
        ["ma", "pa", "la", "sa", "hola"],
        ["agua", "sol", "casa", "luna", "mano"],
        ["uno", "dos", "tres", "rojo", "azul"],
        ["gato", "perro", "libro", "verde", "cinco"],
    ]

    _ALL_WORDS: List[str] = [w for tier in _CURRICULUM_TIERS for w in tier]

    def __init__(self, word_phonemes_fn: Optional[Callable[[str], List[str]]] = None) -> None:
        self._lock = threading.Lock()
        self._turn = 0
        self._history: List[Dict[str, str]] = []
        self._word_mastery: Dict[str, float] = {w: 0.0 for w in self._ALL_WORDS}
        self._tier_idx = 0
        self._word_idx = 0
        self._streak_on_word = 0
        self.current_target: str = "hola"
        self.backend_name: str = "cognitive_es_tutor"
        self._word_phonemes_fn = word_phonemes_fn
        self._hf_pipe = None
        self._llama = None
        self._start_async_loader()

    def _phonemes_for(self, word: str) -> List[str]:
        if self._word_phonemes_fn is not None:
            try:
                phs = [str(p) for p in self._word_phonemes_fn(word) if str(p) != "_"]
                if phs:
                    return phs
            except Exception:
                pass
        return _fallback_word_to_phonemes(word)

    def _start_async_loader(self) -> None:
        if os.environ.get("NEURO_LLM_DISABLE", "0") == "1":
            return

        def _load() -> None:
            # 1. Local GGUF (Qwen2.5-1.5B / SmolLM2-1.7B) via llama_cpp
            try:
                import llama_cpp  # type: ignore

                models_dir = pathlib.Path(__file__).resolve().parent / "models"
                ggufs = sorted(models_dir.glob("*.gguf")) if models_dir.is_dir() else []
                if ggufs:
                    llm = llama_cpp.Llama(
                        model_path=str(ggufs[0]),
                        n_ctx=768,
                        n_threads=2,
                        verbose=False,
                    )
                    with self._lock:
                        self._llama = llm
                        self.backend_name = f"llama_cpp:{ggufs[0].name}"
                    return
            except Exception:
                pass

            # 2. Local cached / reachable Transformers instruct model on CPU
            try:
                import torch
                from transformers import pipeline  # type: ignore

                candidates = []
                env_m = os.environ.get("NEURO_LLM_MODEL", "").strip()
                if env_m:
                    candidates.append(env_m)
                candidates.extend(
                    [
                        "Qwen/Qwen2.5-1.5B-Instruct",
                        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                        "HuggingFaceTB/SmolLM2-360M-Instruct",
                    ]
                )
                for model_id in candidates:
                    try:
                        pipe = pipeline(
                            "text-generation",
                            model=model_id,
                            torch_dtype=torch.float32,
                            device=-1,
                        )
                        with self._lock:
                            self._hf_pipe = pipe
                            self.backend_name = f"transformers:{model_id.split('/')[-1]}"
                        return
                    except Exception:
                        continue
            except Exception:
                pass

        threading.Thread(target=_load, daemon=True).start()

    def _pick_adaptive_target_locked(self, avoid: str = "") -> str:
        # Unlock higher tiers as average mastery grows
        avg_mastery = sum(self._word_mastery.values()) / max(1, len(self._word_mastery))
        unlocked_tiers = 1
        if avg_mastery >= 0.12:
            unlocked_tiers = 2
        if avg_mastery >= 0.25:
            unlocked_tiers = 3
        if avg_mastery >= 0.40:
            unlocked_tiers = 4
        pool: List[str] = []
        for t in self._CURRICULUM_TIERS[:unlocked_tiers]:
            pool.extend(t)
        # Prefer least-mastered words first so the tutor adapts to weak phonemes
        candidates = [w for w in pool if w != avoid] or pool
        candidates.sort(key=lambda w: (round(self._word_mastery.get(w, 0.0), 2), w))
        pick_pool = candidates[: max(1, min(4, len(candidates)))]
        w = pick_pool[self._word_idx % len(pick_pool)]
        self._word_idx += 1
        return w

    def _clean_short_reply(self, raw: str, fallback_reply: str) -> str:
        txt = re.sub(r"[\r\n]+", " ", str(raw or "")).strip()
        txt = re.sub(r'["*#`]', "", txt)
        words = txt.split()
        if not words:
            return fallback_reply
        if len(words) > 6:
            txt = " ".join(words[:6]).rstrip(",;:") + "."
        return txt

    def _generate_with_local_llm(
        self,
        prompt_user: str,
        history: List[Dict[str, str]],
        fallback_reply: str,
    ) -> str:
        with self._lock:
            hf = self._hf_pipe
            llama = self._llama

        if llama is None and hf is None:
            return fallback_reply

        hist_txt = "; ".join(f"Alumno:{h['student']} -> Tutor:{h['llm']}" for h in history[-3:])
        sys_msg = (
            "Eres un maestro amable y paciente en un salón de clases. "
            "Responde en español con 1 frase muy corta (máximo 5 palabras claras) "
            "para guiar al alumno con la palabra de la pizarra."
        )
        full_user = f"Historial: [{hist_txt}]. {prompt_user}" if hist_txt else prompt_user

        if llama is not None:
            try:
                out = llama.create_chat_completion(
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": full_user},
                    ],
                    max_tokens=22,
                    temperature=0.45,
                )
                return self._clean_short_reply(out["choices"][0]["message"]["content"], fallback_reply)
            except Exception:
                pass

        if hf is not None:
            try:
                out = hf(
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": full_user},
                    ],
                    max_new_tokens=22,
                    do_sample=True,
                    temperature=0.5,
                )
                gen = out[0]["generated_text"]
                content = str(gen[-1].get("content", "")) if (isinstance(gen, list) and gen) else str(gen)
                return self._clean_short_reply(content, fallback_reply)
            except Exception:
                pass

        return fallback_reply

    def _extract_target_word(self, reply: str, default_target: str) -> str:
        toks = re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]+", reply.lower())
        for tok in reversed(toks):
            if tok in self._ALL_WORDS:
                return tok
        return default_target

    def reply_to_student(
        self,
        student_text: str,
        phonemes: Optional[List[str]] = None,
        rms: float = 0.0,
        self_similarity: float = 0.0,
        dopamine: float = 0.1,
    ) -> Dict[str, Any]:
        """Adaptively evaluate student utterance, update word mastery, update blackboard & reply."""
        heard_clean = re.sub(r"[^a-zA-ZáéíóúñÁÉÍÓÚÑ0-9 ]+", "", str(student_text or "")).strip().lower()
        if not heard_clean and phonemes:
            heard_clean = "".join(str(p) for p in phonemes if str(p) != "_")

        with self._lock:
            self._turn += 1
            turn_num = self._turn
            prev_target = self.current_target
            prev_phs = self._phonemes_for(prev_target)
            clean_phs = [str(p) for p in (phonemes or []) if str(p) != "_"]
            ph_overlap = 0.0
            if prev_phs and clean_phs:
                hits = sum(1 for a, b in zip(prev_phs, clean_phs) if a == b)
                ph_overlap = float(hits) / float(max(len(prev_phs), len(clean_phs)))
            da_bonus = max(0.0, min(0.3, float(dopamine) * 0.25))
            score = max(float(self_similarity), ph_overlap, 1.0 if heard_clean == prev_target else 0.0)

            old_m = float(self._word_mastery.get(prev_target, 0.0))
            if heard_clean == prev_target or score >= 0.70:
                new_m = min(1.0, 0.55 * old_m + 0.45 * max(0.75, score) + da_bonus * 0.2)
                self._word_mastery[prev_target] = new_m
                next_target = self._pick_adaptive_target_locked(avoid=prev_target)
                self._streak_on_word = 0
                intent = "praise"
                fallback_reply = f"¡Muy bien {prev_target}! Di {next_target}"
                prompt_user = f"El alumno dijo bien '{prev_target}'. Felicítalo y pídele decir '{next_target}'."
            elif heard_clean and self._streak_on_word < 1:
                self._word_mastery[prev_target] = min(1.0, 0.7 * old_m + 0.3 * max(0.1, score))
                self._streak_on_word += 1
                next_target = prev_target
                intent = "teach_board"
                fallback_reply = f"Casi; escucha: {prev_target}"
                prompt_user = f"El alumno intentó decir '{prev_target}' pero dijo '{heard_clean}'. Repítele '{prev_target}'."
            elif heard_clean:
                self._word_mastery[prev_target] = min(1.0, 0.75 * old_m + 0.25 * score)
                self._streak_on_word = 0
                next_target = self._pick_adaptive_target_locked(avoid=prev_target)
                intent = "teach_board"
                fallback_reply = f"Probemos otra: di {next_target}"
                prompt_user = f"Pasemos a una palabra nueva: '{next_target}'."
            else:
                next_target = prev_target
                intent = "teach_board"
                fallback_reply = f"Mira la pizarra: {next_target}"
                prompt_user = f"Invita al alumno a mirar la pizarra y repetir '{next_target}'."

            self.current_target = next_target
            mastery_val = float(self._word_mastery.get(next_target, 0.0))
            history_snap = list(self._history)
            backend = self.backend_name

        reply = self._generate_with_local_llm(prompt_user, history_snap, fallback_reply)
        board_word = self._extract_target_word(reply, next_target)
        with self._lock:
            self.current_target = board_word
            self._history.append({"student": heard_clean or "—", "llm": reply})
            if len(self._history) > 16:
                self._history = self._history[-16:]

        return {
            "ok": True,
            "reply": reply,
            "target_word": board_word,
            "board_word": board_word,
            "intent": intent,
            "mastery": round(mastery_val, 3),
            "phonemes": self._phonemes_for(board_word),
            "backend": backend,
            "student_heard": heard_clean,
            "student_rms": round(float(rms or 0.0), 5),
            "turn": turn_num,
        }

    def initiate_prompt(self) -> Dict[str, Any]:
        """Initiate a purposeful lesson turn pointing at the blackboard."""
        return self.reply_to_student(student_text="", phonemes=[], rms=0.0, self_similarity=0.0)
