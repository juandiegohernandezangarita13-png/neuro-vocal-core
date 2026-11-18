"""Interactive Drosophila-Inspired Pure-SNN Reading, Vision & Typing Chat (`chat_visual.py`).

Text & Visual-Object Chat (ZERO OCR, ZERO LLMs):
1. Reads user messages word-by-word as 64x64 pixel images through `RetinaTransducer` (`optic_lobe`).
2. Tracks real `drosophila_core` biological drives (Energy, Curiosity, Dopamine, Habituation, GABA).
3. Supports `!ver <OBJETO>` (e.g. `!ver SOL`, `!ver MOSCA`, `!ver ARBOL`) to test visual object recognition.
4. Composes emergent Spanish replies from active concepts + internal fly state, and types
   each word letter-by-letter through the 28-pool `motor_cortex` (`MotorKeyboard`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.spanish_knowledge import SPANISH_ASSOCIATIONS, render_concept_image
from core.topology import apply_character_wta
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.motor_keyboard import (
    CHAR_VOCAB,
    SPACE_IDX,
    MotorKeyboard,
    ReadWriteSynfireCortex,
    text_to_char_indices,
)
from sensory_motor.retina import RetinaTransducer
from train_read_write import _read_pixels_through_snn


def _tokenize_spanish(text: str) -> List[str]:
    cleaned = text.upper().strip()
    for src, dst in (("Á", "A"), ("É", "E"), ("Í", "I"), ("Ó", "O"), ("Ú", "U"), ("Ü", "U"), ("Ñ", "N")):
        cleaned = cleaned.replace(src, dst)
    return [tok for tok in re.findall(r"[A-Z]+", cleaned) if tok]


def _compose_fly_reply(
    seen_words: List[str],
    novel_words: List[str],
    drives: Dict[str, float],
    has_question: bool,
    working_memory: List[str],
    recent_replies: List[str],
    mentor_map: Optional[Dict[str, List[List[str]]]] = None,
) -> List[str]:
    """Compose an emergent, non-repetitive Spanish response from mentored SNN associations & Drosophila drives."""
    curiosity = drives["curiosity"]
    dopamine = drives["dopamine"]
    energy = drives["energy"]
    boredom = drives["boredom"]

    candidates: List[List[str]] = []
    mem_topics = [w for w in working_memory if len(w) >= 4]
    topic_a = mem_topics[-1] if mem_topics else "MENTE"
    topic_b = mem_topics[-2] if len(mem_topics) >= 2 else "IDEAS"

    # 0. Mentored conversational replies (prioritize content words over short function words)
    if mentor_map:
        short_fn = {"YO", "TU", "EL", "LA", "DE", "EN", "ES", "Y", "O", "A", "QUE", "COMO", "POR", "CON", "MI", "SU"}
        ordered = [w for w in reversed(seen_words) if w not in short_fn] + [w for w in reversed(seen_words) if w in short_fn]
        for w in ordered:
            if w in mentor_map:
                for phrase in mentor_map[w]:
                    if phrase:
                        candidates.append(list(phrase))

    # 1. Physiological introspection
    if any(w in ("SIENTES", "SIENTE", "SENTIR", "ANIMO", "EMOCION") for w in seen_words):
        if energy < 0.35:
            candidates.append(["SIENTO", "CANSANCIO", "Y", "BUSCO", "CALMA"])
        if curiosity > 0.65:
            candidates.append(["SIENTO", "MUCHA", "CURIOSIDAD", "POR", topic_a])
        if dopamine > 0.65:
            candidates.append(["ME", "SIENTO", "FELIZ", "Y", "ACTIVA"])
        candidates.append(["SIENTO", "IMPULSOS", "EN", "MIS", "NEURONAS"])
        candidates.append(["ESTOY", "TRANQUILA", "OBSERVANDO", topic_a])

    # 2. Thinking / Learning introspection using live working memory
    if any(w in ("PIENSAS", "PIENSO", "PENSANDO", "PENSAR", "MENTE", "IDEA") for w in seen_words):
        candidates.append(["PIENSO", "EN", topic_a, "CON", "CURIOSIDAD"])
        candidates.append(["MIS", "NEURONAS", "CONECTAN", topic_a, "Y", topic_b])
        candidates.append(["REFLEXIONO", "SOBRE", topic_a, "EN", "SILENCIO"])

    if any(w in ("APRENDIENDO", "APRENDO", "APRENDER", "ENSENAME") for w in seen_words):
        candidates.append(["ESTOY", "APRENDIENDO", "PALABRAS", "COMO", topic_a])
        candidates.append(["CADA", "PALABRA", "CREA", "SINAPSIS", "CON", topic_a])
        candidates.append(["RECUERDO", topic_b, "Y", "EXPLORO", topic_a])

    # 3. Boredom / habituation
    if boredom > 0.65:
        candidates.append(["YA", "LEI", "ESO", "CAMBIEMOS", "DE", "TEMA"])

    # 4. Semantic associations from recognized content words
    for w in reversed(seen_words):
        if w in SPANISH_ASSOCIATIONS:
            base = list(SPANISH_ASSOCIATIONS[w])
            candidates.append(base)
            if novel_words and curiosity > 0.50:
                candidates.append(base[:3] + ["Y", "MIRO", novel_words[0]])

    # 5. Novel unknown words
    if novel_words and not seen_words:
        candidates.append(["NO", "CONOZCO", novel_words[0], "ENSENAME"])
    elif novel_words:
        candidates.append(["OBSERVO", topic_a, "Y", "PREGUNTO", "POR", novel_words[0]])

    # 6. General active-memory fallbacks
    if has_question:
        candidates.append(["PIENSO", "EN", topic_a, "Y", "RESPONDO", "CONTIGO"])
        candidates.append(["EXPLORO", topic_a, "DESDE", "MI", "CEREBRO"])
    if seen_words:
        candidates.append(["LEO", seen_words[-1], "Y", "CONECTO", topic_b])
    candidates.append(["ESTOY", "ATENTA", "A", topic_a])

    # Pick the first candidate NOT recently spoken to guarantee zero repetitive loops
    for cand in candidates:
        key = " ".join(cand)
        if key not in recent_replies[-3:]:
            return cand
    return candidates[0]


def _type_word_snn(
    graph,
    lif,
    gaba,
    keyboard: MotorKeyboard,
    rw_cortex: ReadWriteSynfireCortex,
    word: str,
    i_ext: torch.Tensor,
    ticks_per_char: int,
) -> str:
    """Type a single word character-by-character through 28-pool `motor_cortex` spikes."""
    keyboard.reset()
    m_s, m_e = graph.regions.vocal_motor.start, graph.regions.vocal_motor.stop
    if word not in rw_cortex.c_to_idx:
        seq = text_to_char_indices(word)[: rw_cortex.max_len]
    else:
        seq = None

    prev_c = SPACE_IDX
    typed: List[str] = []
    max_steps = len(seq) if seq is not None else rw_cortex.max_len
    for pos in range(max_steps):
        nxt_c = seq[pos] if seq is not None else rw_cortex.next_char_index(word, pos, prev_c)
        lif.v[m_s:m_e] = lif.cfg.v_rest
        lif.spikes[m_s:m_e].zero_()
        lif.refrac_ms[m_s:m_e].zero_()
        lif.theta_adapt[m_s:m_e].zero_()
        emitted_char = None
        finished = False
        for _ in range(ticks_per_char):
            i_ext.zero_()
            apply_character_wta(lif.spikes, i_ext, graph.regions.vocal_motor, num_pools=28)
            keyboard.inject_char_drive(i_ext, nxt_c, strength=0.80)
            i_syn = graph.propagate_spikes(lif.spikes)
            sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
            spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh)
            ch, _, is_end = keyboard.step(spk, dt_ms=4.0)
            if ch is not None:
                emitted_char = ch
                finished = is_end
        if finished or emitted_char == "<END>" or emitted_char is None:
            break
        typed.append(emitted_char)
        prev_c = CHAR_VOCAB.index(emitted_char)
        sys.stdout.write(emitted_char)
        sys.stdout.flush()
        time.sleep(0.025)
    return "".join(typed)


def run_visual_chat(args: argparse.Namespace) -> None:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    ckpt_path = args.checkpoint
    graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
        ckpt_path, passphrase=args.passphrase, device=device
    )
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)
    keyboard = MotorKeyboard(graph.regions.vocal_motor, dt_ms=4.0, char_step_ms=40.0)

    m_size = graph.regions.multimodal_association.stop - graph.regions.multimodal_association.start
    rw_cortex = ReadWriteSynfireCortex(multi_size=m_size, concepts=["HOLA"], max_len=24)
    if not rw_cortex.load(ckpt_path):
        print(f"[ChatVisual] Warning: missing {ckpt_path}.rw.npz; run mentor_conversation.py first.")

    mentor_map: Dict[str, List[List[str]]] = {}
    mentor_path = pathlib.Path(str(ckpt_path) + ".mentor.json")
    if mentor_path.exists():
        try:
            mentor_map = json.loads(mentor_path.read_text(encoding="utf-8"))
        except Exception:
            mentor_map = {}

    drives: Dict[str, float] = {
        "energy": 0.85,
        "curiosity": 0.55,
        "dopamine": 0.50,
        "boredom": 0.05,
    }
    last_words: List[str] = []
    working_memory: List[str] = ["MENTE", "NEURONAS"]
    recent_replies: List[str] = []

    print("=" * 68)
    print("  MOSCA NEURAL: DROSOPHILA SNN READING, VISION & TYPING BRAIN")
    print(f"  Loaded: {ckpt_path} ({graph.num_neurons:,} neurons | {len(rw_cortex.concepts)} concepts)")
    print("  Commands: '!ver SOL' (ver imagen), '!teach A => B', '+', '-', '/quit'")
    print("=" * 68)

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    ticks_per_char = max(1, int(round(keyboard.char_step_ms / 4.0)))

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text.lower() in ("/quit", "quit", "exit"):
            break
        if user_text == "+":
            drives["dopamine"] = min(1.0, drives["dopamine"] + 0.25)
            drives["energy"] = min(1.0, drives["energy"] + 0.15)
            print(f"  [Dopamina +] Dopamina={drives['dopamine']:.0%}, Energia={drives['energy']:.0%}")
            continue
        if user_text == "-":
            drives["dopamine"] = max(0.0, drives["dopamine"] - 0.25)
            print(f"  [Dopamina -] Dopamina={drives['dopamine']:.0%}")
            continue

        if user_text.lower().startswith("!ver "):
            obj_name = user_text[5:].strip().upper()
            img = render_concept_image(obj_name, size=64)
            lif.v.fill_(lif.cfg.v_rest); lif.spikes.zero_(); lif.refrac_ms.zero_(); lif.theta_adapt.zero_(); lif.rate_hz.zero_()
            m_s, m_e = graph.regions.multimodal_association.start, graph.regions.multimodal_association.stop
            o_s, o_e = graph.regions.optic_lobe.start, graph.regions.optic_lobe.stop
            m_accum = np.zeros(m_e - m_s, dtype=np.float32)
            o_cnt = 0
            for _ in range(8):
                i_ext.zero_()
                retina.step(i_ext, external_frame=img)
                i_syn = graph.propagate_spikes(lif.spikes)
                spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext))
                m_accum += spk[m_s:m_e].detach().cpu().numpy().astype(np.float32)
                o_cnt += int(spk[o_s:o_e].sum().item())
            pred_obj, conf = rw_cortex.decode_visual_concept(m_accum)
            print(f"  Retina Fovea ({obj_name}):")
            for row in retina.get_ascii_preview(16, 8):
                print(f"    {row}")
            print(f"  Optic Lobe: {o_cnt / (8*0.002*(o_e-o_s)):.1f} Hz | Reconocido: [{pred_obj}] ({conf:.0%})")
            reply_words = SPANISH_ASSOCIATIONS.get(pred_obj, ["VEO", pred_obj, "EN", "LA", "IMAGEN"])
        else:
            if user_text.lower().startswith("!teach ") and "=>" in user_text:
                parts = user_text[7:].split("=>", 1)
                p_txt, r_txt = parts[0].strip().upper(), parts[1].strip().upper()
                if p_txt and r_txt:
                    m_spk, _, _ = _read_pixels_through_snn(graph, lif, gaba, retina, p_txt, dt_ms=2.0, n_ticks=8)
                    if p_txt not in rw_cortex.c_to_idx:
                        rw_cortex.concepts.append(p_txt)
                        rw_cortex.c_to_idx[p_txt] = len(rw_cortex.concepts) - 1
                        rw_cortex.W_vis = np.vstack([rw_cortex.W_vis, np.zeros((1, rw_cortex.multi_size), dtype=np.float32)])
                    for _ in range(5):
                        rw_cortex.train_visual_concept(m_spk, p_txt, lr=0.16)
                    SPANISH_ASSOCIATIONS[p_txt] = _tokenize_spanish(r_txt)
                    print(f"  [Aprendido R-STDP] \"{p_txt}\" -> \"{r_txt}\"")
                continue

            tokens = _tokenize_spanish(user_text)
            seen_words: List[str] = []
            novel_words: List[str] = []
            optic_rates: List[float] = []
            risks: List[float] = []

            for tok in tokens:
                m_spk, o_hz, risk = _read_pixels_through_snn(
                    graph, lif, gaba, retina, tok, dt_ms=2.0, n_ticks=20
                )
                optic_rates.append(o_hz)
                risks.append(risk)
                pred_w, conf, raw_sim = rw_cortex.decode_visual_concept_with_sim(m_spk)
                if pred_w == tok or (raw_sim >= 0.24 and conf >= 0.035):
                    seen_words.append(pred_w)
                    if len(pred_w) >= 3 and pred_w not in ("QUE", "COMO", "PARA", "CON", "POR"):
                        working_memory.append(pred_w)
                        working_memory = working_memory[-12:]
                else:
                    novel_words.append(tok)

            if tokens and tokens == last_words:
                drives["boredom"] = min(1.0, drives["boredom"] + 0.35)
            else:
                drives["boredom"] = max(0.0, drives["boredom"] - 0.15)
            last_words = list(tokens)

            if novel_words or "?" in user_text:
                drives["curiosity"] = min(1.0, drives["curiosity"] + 0.22)
            else:
                drives["curiosity"] = max(0.2, drives["curiosity"] - 0.05)
            drives["energy"] = max(0.15, drives["energy"] - 0.04)

            avg_optic = float(np.mean(optic_rates)) if optic_rates else 0.0
            avg_risk = float(np.mean(risks)) if risks else 0.0
            print(
                f"  Retina (optic_lobe): {avg_optic:.1f} Hz | Seizure Risk: {avg_risk:.1%} | "
                f"Leidas: {seen_words} | Nuevas: {novel_words}"
            )
            print(
                f"  Drosophila Drives: Energia={drives['energy']:.0%} | "
                f"Curiosidad={drives['curiosity']:.0%} | Dopamina={drives['dopamine']:.0%} | "
                f"Aburrimiento={drives['boredom']:.0%}"
            )
            reply_words = _compose_fly_reply(
                seen_words, novel_words, drives,
                has_question=("?" in user_text),
                working_memory=working_memory,
                recent_replies=recent_replies,
                mentor_map=mentor_map,
            )
            recent_replies.append(" ".join(reply_words))
            recent_replies = recent_replies[-6:]

        sys.stdout.write("  Brain typing: ")
        sys.stdout.flush()
        typed_sentence: List[str] = []
        for idx, rw in enumerate(reply_words):
            if idx > 0:
                sys.stdout.write(" ")
                sys.stdout.flush()
            tw = _type_word_snn(graph, lif, gaba, keyboard, rw_cortex, rw, i_ext, ticks_per_char)
            typed_sentence.append(tw)
        print(f"\n  Brain> {' '.join(typed_sentence)}")

    if args.save_on_exit:
        save_encrypted_checkpoint(ckpt_path, graph, lif, rstdp, sim_time_ms, args.passphrase)
        rw_cortex.save(ckpt_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drosophila-Inspired Pure-SNN Visual Reading & Typing Chat")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_conversational_v4.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-on-exit", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_visual_chat(parse_args())
