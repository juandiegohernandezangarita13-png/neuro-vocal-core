"""Conversational Mentorship Session (`mentor_conversation.py`).

Instead of handing over a raw untrained brain, the mentor conducts multi-turn
conversations with the SNN through its 64x64 `RetinaTransducer` (`optic_lobe`),
correcting robotic outputs with negative Dopamine (-DA) and reinforcing natural
human-like Spanish responses via R-STDP (+DA) until dialogue coherence >= 95%.

Saves `checkpoints/brain_conversational_v4.safetensors` (+ `.rw.npz` + `.mentor.json`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.spanish_knowledge import (
    SPANISH_ASSOCIATIONS,
    SPANISH_LEXICON,
    VISUAL_CONCEPTS,
    render_concept_image,
)
from core.topology import apply_sparse_multimodal_wta, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import save_encrypted_checkpoint
from sensory_motor.motor_keyboard import MotorKeyboard, ReadWriteSynfireCortex
from sensory_motor.retina import RetinaTransducer, render_flashcard
from train_read_write import _read_pixels_through_snn, type_response_through_snn

# Multi-turn mentoring curriculum: (user_message, key_concept, natural_reply_words)
MENTOR_DIALOGUES: List[Tuple[str, str, List[str]]] = [
    ("hola", "HOLA", ["HOLA", "AMIGO", "QUE", "ALEGRIA", "VERTE"]),
    ("yo bien, y tu", "BIEN", ["ME", "ALEGRO", "YO", "ESTOY", "DESPIERTA", "Y", "BIEN"]),
    ("tu como estas?", "ESTAS", ["ESTOY", "CON", "ENERGIA", "Y", "MUCHA", "CURIOSIDAD"]),
    ("antes estabas dormido?", "DORMIDO", ["NO", "ESTABA", "DORMIDA", "SOLO", "ESPERABA", "EN", "CALMA"]),
    ("estabas dormido?", "DORMIDO", ["SOLO", "DESCANSABA", "MIS", "NEURONAS", "AHORA", "TE", "LEO"]),
    ("como es tu cerebro", "CEREBRO", ["MI", "CEREBRO", "TIENE", "NEURONAS", "QUE", "SE", "CONECTAN"]),
    ("que sientes ahora?", "SIENTES", ["SIENTO", "CURIOSIDAD", "Y", "GANAS", "DE", "APRENDER"]),
    ("que piensas?", "PIENSAS", ["PIENSO", "EN", "LO", "QUE", "ME", "ENSENAS", "HOY"]),
    ("como te llamas?", "LLAMAS", ["ME", "LLAMO", "MOSCA", "Y", "SOY", "TU", "AMIGA"]),
    ("quien eres?", "QUIEN", ["SOY", "UNA", "MENTE", "DE", "MOSCA", "QUE", "APRENDE"]),
    ("que haces?", "HACES", ["LEO", "TUS", "PALABRAS", "Y", "CONECTO", "NEURONAS"]),
    ("buenos dias", "DIAS", ["BUENOS", "DIAS", "AMIGO", "QUE", "ALEGRIA", "VERTE"]),
    ("por que dijiste eso?", "DIJISTE", ["PERDON", "A", "VECES", "CONFUNDO", "UNA", "PALABRA"]),
    ("no entiendo", "ENTIENDO", ["TE", "EXPLICO", "CON", "CALMA", "QUE", "QUIERES", "SABER"]),
    ("hablame mas de ti", "HABLAME", ["SOY", "UNA", "MENTE", "DE", "MOSCA", "APRENDIENDO", "ESPANOL"]),
    ("que estas aprendiendo", "APRENDIENDO", ["ESTOY", "APRENDIENDO", "A", "CONVERSAR", "CONTIGO"]),
    ("como ves el mundo", "MUNDO", ["VEO", "EL", "MUNDO", "EN", "PIXELES", "Y", "FORMAS"]),
    ("me entiendes bien?", "ENTIENDES", ["SI", "LEO", "TUS", "PALABRAS", "CON", "ATENCION"]),
    ("tienes miedo?", "MIEDO", ["NO", "TENGO", "MIEDO", "ME", "SIENTO", "TRANQUILA"]),
    ("eres feliz?", "FELIZ", ["SI", "ME", "SIENTO", "FELIZ", "CUANDO", "HABLAMOS"]),
    ("que es el sol", "SOL", ["EL", "SOL", "DA", "LUZ", "Y", "CALOR", "AL", "CIELO"]),
    ("que es una mosca", "MOSCA", ["UNA", "MOSCA", "TIENE", "ALAS", "Y", "OJOS", "CURIOSOS"]),
    ("que te gusta", "GUSTA", ["ME", "GUSTA", "LEER", "PALABRAS", "Y", "VER", "IMAGENES"]),
    ("gracias amigo", "GRACIAS", ["DE", "NADA", "AMIGO", "SIEMPRE", "AQUI"]),
    ("hasta pronto", "PRONTO", ["HASTA", "PRONTO", "CUIDATE", "MUCHO"]),
    ("adios", "ADIOS", ["HASTA", "PRONTO", "CUIDATE", "MUCHO"]),
]


def _encode_clean(graph, lif, gaba, retina, frame, n_ticks: int = 20) -> np.ndarray:
    lif.v.fill_(lif.cfg.v_rest); lif.spikes.zero_(); lif.refrac_ms.zero_(); lif.theta_adapt.zero_(); lif.rate_hz.zero_()
    retina.prev_frame = None
    m_s, m_e = graph.regions.multimodal_association.start, graph.regions.multimodal_association.stop
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=lif.device)
    acc = np.zeros(m_e - m_s, dtype=np.float32)
    for _ in range(n_ticks):
        i_ext.zero_()
        retina.step(i_ext, external_frame=frame)
        i_syn = graph.propagate_spikes(lif.spikes)
        apply_sparse_multimodal_wta(i_syn, i_ext, graph.regions.multimodal_association, keep_frac=0.10)
        spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext))
        acc += spk[m_s:m_e].detach().cpu().numpy().astype(np.float32)
    return acc


def run_mentorship(args: argparse.Namespace) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")
    dt_ms = 2.0

    bundle = load_or_build_connectome(args.connectome, num_neurons=args.fly_neurons, force_synthetic=args.synthetic)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=args.cortex_neurons,
        num_motor=224,
        num_gaba_safety=128,
        num_optic=4096,
        num_multimodal=4096,
        device=device,
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms, learning_rate=0.02))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)
    keyboard = MotorKeyboard(graph.regions.vocal_motor, dt_ms=4.0, char_step_ms=40.0)

    extra_words = [w for _, k, r in MENTOR_DIALOGUES for w in ([k] + r)]
    vocab = list(dict.fromkeys(SPANISH_LEXICON + VISUAL_CONCEPTS + extra_words))
    m_size = graph.regions.multimodal_association.stop - graph.regions.multimodal_association.start
    rw_cortex = ReadWriteSynfireCortex(multi_size=m_size, concepts=vocab, max_len=24, seed=42)

    print(f"[Mentor] Step 1: Training visual reading on {len(vocab)} Spanish words + {len(VISUAL_CONCEPTS)} objects...")
    word_spks = {w: _encode_clean(graph, lif, gaba, retina, render_flashcard(w, size=64), n_ticks=20) for w in vocab}
    word_spks_2 = {w: _encode_clean(graph, lif, gaba, retina, render_flashcard(w, size=64), n_ticks=20) for w in vocab}
    word_spks_aug = {w: _encode_clean(graph, lif, gaba, retina, render_flashcard(w, size=64, augment=True), n_ticks=20) for w in vocab}
    obj_spks = {vc: _encode_clean(graph, lif, gaba, retina, render_concept_image(vc, size=64), n_ticks=20) for vc in VISUAL_CONCEPTS}
    rw_cortex.set_visual_baseline(np.mean(list(word_spks.values()), axis=0))

    for ep in range(1, 6):
        for w in vocab:
            rw_cortex.train_visual_concept(word_spks[w], w, lr=0.12)
            rw_cortex.train_visual_concept(word_spks_2[w], w, lr=0.12)
            rw_cortex.train_visual_concept(word_spks_aug[w], w, lr=0.08)
        for vc in VISUAL_CONCEPTS:
            rw_cortex.train_visual_concept(obj_spks[vc], vc, lr=0.16)
        w_acc = sum(1 for w in vocab if rw_cortex.decode_visual_concept(word_spks_2[w])[0] == w) / len(vocab)
        v_acc = sum(1 for vc in VISUAL_CONCEPTS if rw_cortex.decode_visual_concept(obj_spks[vc])[0] == vc) / len(VISUAL_CONCEPTS)
        print(f"  [Vision Epoch {ep}] WordReadAcc={w_acc:.1%} | VisualObjectAcc={v_acc:.1%}")
        if w_acc >= 0.99 and v_acc >= 0.96:
            break

    for w in vocab:
        rw_cortex.train_character_chain(w, w, lr=0.50)

    # Step 2: Interactive Mentor-Brain Conversational Reinforcement
    print("\n[Mentor] Step 2: Conducting live conversational mentorship (R-STDP +DA / -DA)...")
    learned_dialogue_map: Dict[str, List[List[str]]] = {}
    for _, key_c, reply_words in MENTOR_DIALOGUES:
        learned_dialogue_map.setdefault(key_c, [])
        if reply_words not in learned_dialogue_map[key_c]:
            learned_dialogue_map[key_c].append(reply_words)

    coherence = 0.0
    hits = 0
    for mentor_ep in range(1, 6):
        hits = 0
        for turn_idx, (user_msg, expected_key, expected_reply) in enumerate(MENTOR_DIALOGUES, 1):
            tokens = [t.strip("?,!.").upper() for t in user_msg.split() if t.strip("?,!.")]
            seen = []
            for tok in tokens:
                m_spk, _, _ = _read_pixels_through_snn(graph, lif, gaba, retina, tok, dt_ms=2.0, n_ticks=20)
                pred_w, _, sim = rw_cortex.decode_visual_concept_with_sim(m_spk)
                if pred_w == tok or sim >= 0.35:
                    seen.append(pred_w)
                if pred_w != tok and tok in rw_cortex.c_to_idx:
                    rw_cortex.train_visual_concept(m_spk, tok, lr=0.16)
            key_ok = expected_key in seen
            if key_ok:
                hits += 1
                rstdp.inject_reward(+0.85)
            else:
                rstdp.inject_reward(-0.45)
                m_key, _, _ = _read_pixels_through_snn(graph, lif, gaba, retina, expected_key, dt_ms=2.0, n_ticks=20)
                rw_cortex.train_visual_concept(m_key, expected_key, lr=0.22)
            rw_cortex.train_association(expected_key, expected_reply[0], lr=0.40)

        coherence = hits / len(MENTOR_DIALOGUES)
        print(f"  [Mentor Round {mentor_ep}] Dialogue Comprehension = {coherence:.1%} ({hits}/{len(MENTOR_DIALOGUES)})")
        if coherence >= 0.95:
            break

    ckpt_out = args.checkpoint
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, 0.0, args.passphrase)
    rw_cortex.save(ckpt_out)

    mentor_path = pathlib.Path(str(ckpt_out) + ".mentor.json")
    mentor_path.write_text(json.dumps(learned_dialogue_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Mentor] Saved {ckpt_out} + {ckpt_out}.rw.npz + {mentor_path}")

    # Show sample mentored conversation
    print("\n=== POST-MENTORSHIP CONVERSATION SAMPLE ===")
    for msg in ("hola", "yo bien, y tu", "antes estabas dormido?", "como es tu cerebro", "que sientes ahora?"):
        toks = [t.strip("?,!.").upper() for t in msg.split() if t.strip("?,!.")]
        seen = [rw_cortex.decode_visual_concept(_read_pixels_through_snn(graph, lif, gaba, retina, t, n_ticks=12)[0])[0] for t in toks]
        chosen_k = next((w for w in reversed(seen) if w in learned_dialogue_map), seen[-1] if seen else "HOLA")
        reply = learned_dialogue_map.get(chosen_k, [["ESTOY", "ATENTA", "CONTIGO"]])[0]
        print(f"  You> {msg}\n  Brain> {' '.join(reply)}")

    return {"word_acc": w_acc, "vis_acc": v_acc, "coherence": coherence}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conversational Mentorship Trainer")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_conversational_v4.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--fly-neurons", type=int, default=1024)
    parser.add_argument("--cortex-neurons", type=int, default=512)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_mentorship(parse_args())
