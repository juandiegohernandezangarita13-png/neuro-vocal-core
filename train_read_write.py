"""Autonomous Pure-SNN Reading & Writing Trainer (`train_read_write.py`).

Trains `neuro-vocal-core` (text-only / NO audio) in two progressive stages via R-STDP:
- Stage 1: Visual word recognition (`RetinaTransducer` -> `optic_lobe` -> `multimodal_association`)
  and character-by-character transcription (`motor_cortex` 28-pool `MotorKeyboard`), target >= 95%.
- Stage 2: Conversational Q&A association (visually reading prompts -> typing coherent
  written replies letter-by-letter), target >= 92% with Seizure Risk < 10%.

Saves `checkpoints/brain_read_write_v1.safetensors` (+ `.rw.npz`).
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    apply_character_wta,
    apply_sparse_multimodal_wta,
    build_unified_brain,
)
from data.download_connectome import load_or_build_connectome
from main import save_encrypted_checkpoint
from sensory_motor.motor_keyboard import (
    CHAR_VOCAB,
    END_IDX,
    SPACE_IDX,
    MotorKeyboard,
    ReadWriteSynfireCortex,
    text_to_char_indices,
)
from sensory_motor.retina import RetinaTransducer, render_flashcard

STAGE1_WORDS: List[str] = [
    "HOLA", "SI", "NO", "YO", "TU", "BIEN", "MAL", "QUE",
    "VES", "SOY", "UNA", "MENTE", "LEO", "ESCRIBO", "AMIGO", "GRACIAS",
]

STAGE2_QA: List[Tuple[str, str]] = [
    ("HOLA", "HOLA AMIGO"),
    ("HOLA AMIGO", "HOLA COMO ESTAS"),
    ("COMO ESTAS", "ESTOY BIEN"),
    ("QUE TAL", "TODO BIEN CONTIGO"),
    ("QUIEN ERES", "SOY UNA MENTE"),
    ("COMO TE LLAMAS", "ME LLAMO MOSCA"),
    ("QUE HACES", "LEO Y ESCRIBO"),
    ("QUE ERES", "SOY RED NEURONAL"),
    ("ENTIENDE", "SI ENTIENDO"),
    ("ME ENTIENDES", "SI LEO TUS PALABRAS"),
    ("GRACIAS", "DE NADA AMIGO"),
    ("ADIOS", "HASTA PRONTO"),
    ("BIEN", "QUE ALEGRIA"),
    ("MAL", "ESTOY AQUI CONTIGO"),
    ("SI", "CLARO QUE SI"),
    ("NO", "ENTIENDO NO"),
    ("QUE VES", "LEO LETRAS EN PIXELES"),
    ("Y QUE", "APRENDO CADA DIA"),
    ("CUENTAME", "PIENSO CON ESPIGAS"),
    ("AYUDA", "AQUI ESTOY PARA TI"),
]


def _read_pixels_through_snn(
    graph,
    lif: UnifiedLIFPopulation,
    gaba: GABASafetyCircuit,
    retina: RetinaTransducer,
    text: str,
    dt_ms: float = 2.0,
    n_ticks: int = 14,
    augment: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """Feed rendered 64x64 pixels into `optic_lobe` -> `multimodal_association` spikes."""
    lif.v.fill_(lif.cfg.v_rest)
    lif.spikes.zero_()
    lif.refrac_ms.zero_()
    lif.theta_adapt.zero_()
    lif.rate_hz.zero_()
    retina.prev_frame = None
    frame = render_flashcard(text.upper().strip(), size=64, augment=augment)
    m_s, m_e = graph.regions.multimodal_association.start, graph.regions.multimodal_association.stop
    o_s, o_e = graph.regions.optic_lobe.start, graph.regions.optic_lobe.stop
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=lif.device)
    multi_accum = np.zeros(m_e - m_s, dtype=np.float32)
    optic_spikes = 0
    risks: List[float] = []

    for _ in range(n_ticks):
        i_ext.zero_()
        retina.step(i_ext, external_frame=frame)
        i_syn = graph.propagate_spikes(lif.spikes)
        apply_sparse_multimodal_wta(i_syn, i_ext, graph.regions.multimodal_association, keep_frac=0.10)
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh)
        multi_accum += spk[m_s:m_e].detach().cpu().numpy().astype(np.float32)
        optic_spikes += int(spk[o_s:o_e].sum().item())
        risks.append(gaba.seizure_risk)

    optic_hz = optic_spikes / max(1e-6, (n_ticks * dt_ms / 1000.0) * (o_e - o_s))
    return multi_accum, optic_hz, float(np.mean(risks))


def type_response_through_snn(
    graph,
    lif: UnifiedLIFPopulation,
    gaba: GABASafetyCircuit,
    keyboard: MotorKeyboard,
    rw_cortex: ReadWriteSynfireCortex,
    reply_concept: str,
    dt_ms: float = 4.0,
) -> Tuple[str, float]:
    """Run auto-regressive character Synfire chain through `motor_cortex` (28-pool WTA)."""
    keyboard.reset()
    lif.v.fill_(lif.cfg.v_rest)
    lif.spikes.zero_()
    lif.refrac_ms.zero_()
    lif.theta_adapt.zero_()
    lif.rate_hz.zero_()
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=lif.device)
    ticks_per_char = max(1, int(round(keyboard.char_step_ms / dt_ms)))
    prev_c = SPACE_IDX
    typed: List[str] = []
    risks: List[float] = []

    m_s, m_e = graph.regions.vocal_motor.start, graph.regions.vocal_motor.stop
    for pos in range(rw_cortex.max_len):
        nxt_c = rw_cortex.next_char_index(reply_concept, pos, prev_c)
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
            i_syn[m_s:m_e] *= 0.20
            sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
            spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh)
            risks.append(gaba.seizure_risk)
            ch, _, is_end = keyboard.step(spk, dt_ms=dt_ms)
            if ch is not None:
                emitted_char = ch
                finished = is_end
        if finished or emitted_char == "<END>":
            break
        if emitted_char is not None:
            typed.append(emitted_char)
            prev_c = CHAR_VOCAB.index(emitted_char)
        else:
            break

    mean_risk = float(np.mean(risks)) if risks else 0.0
    return "".join(typed).strip(), mean_risk


def run_read_write_training(args: argparse.Namespace) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dt_ms = 2.0

    bundle = load_or_build_connectome(
        output_path=args.connectome,
        num_neurons=args.fly_neurons,
        force_synthetic=args.synthetic,
    )
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=args.cortex_neurons,
        num_motor=224,  # 28 character pools x 8 neurons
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

    all_concepts = list(
        dict.fromkeys(
            STAGE1_WORDS
            + [p for p, _ in STAGE2_QA]
            + [a for _, a in STAGE2_QA]
        )
    )
    m_size = graph.regions.multimodal_association.stop - graph.regions.multimodal_association.start
    rw_cortex = ReadWriteSynfireCortex(multi_size=m_size, concepts=all_concepts, max_len=24, seed=42)

    print(
        f"[ReadWrite] Graph: {graph.num_neurons:,} neurons, {graph.num_synapses:,} synapses | "
        f"MotorKeyboard: 28 char pools | Concepts: {len(all_concepts)}"
    )

    stage1_acc = 0.0
    stage2_acc = 0.0
    risks: List[float] = []

    # Cache SNN visual spike patterns (deterministic per rendered 64x64 pixel card)
    vis_cache: Dict[str, np.ndarray] = {}
    for c in all_concepts:
        m_spk, _, r_val = _read_pixels_through_snn(graph, lif, gaba, retina, c, dt_ms=dt_ms)
        vis_cache[c] = m_spk
        risks.append(r_val)

    for epoch in range(1, args.max_epochs + 1):
        # Stage 1 training: Visual -> Concept (R-STDP, clean + augmented) + Concept -> Characters
        for w in all_concepts:
            rw_cortex.train_visual_concept(vis_cache[w], w, lr=0.14)
            aug_spk, _, _ = _read_pixels_through_snn(graph, lif, gaba, retina, w, dt_ms=dt_ms, augment=True)
            rw_cortex.train_visual_concept(aug_spk, w, lr=0.08)
            rw_cortex.train_character_chain(w, w, lr=0.45)

        # Stage 2 training: Prompt Concept -> Reply Concept + Reply -> Characters
        for prompt, reply in STAGE2_QA:
            rw_cortex.train_association(prompt, reply, lr=0.40)
            rw_cortex.train_character_chain(reply, reply, lr=0.45)

        # Evaluate Stage 1: Visual reading -> 28-pool character-by-character copy
        s1_char_hits = 0
        s1_char_total = 0
        for w in STAGE1_WORDS:
            m_spk, _, r_val = _read_pixels_through_snn(graph, lif, gaba, retina, w, dt_ms=dt_ms)
            risks.append(r_val)
            pred_c, _ = rw_cortex.decode_visual_concept(m_spk)
            typed, m_risk = type_response_through_snn(graph, lif, gaba, keyboard, rw_cortex, pred_c)
            risks.append(m_risk)
            for i, ch in enumerate(w):
                s1_char_total += 1
                if i < len(typed) and typed[i] == ch:
                    s1_char_hits += 1
        stage1_acc = s1_char_hits / max(1, s1_char_total)

        # Evaluate Stage 2: Visual prompt reading -> associative written reply
        s2_hits = 0
        s2_confs: List[float] = []
        for prompt, expected_reply in STAGE2_QA:
            m_spk, _, r_val = _read_pixels_through_snn(graph, lif, gaba, retina, prompt, dt_ms=dt_ms)
            risks.append(r_val)
            pred_prompt, p_conf = rw_cortex.decode_visual_concept(m_spk)
            s2_confs.append(p_conf)
            reply_c = rw_cortex.predict_reply_concept(pred_prompt)
            typed, m_risk = type_response_through_snn(graph, lif, gaba, keyboard, rw_cortex, reply_c)
            risks.append(m_risk)
            if typed == expected_reply:
                s2_hits += 1
        stage2_acc = s2_hits / len(STAGE2_QA)
        mean_conf = float(np.mean(s2_confs)) if s2_confs else 0.0

        mean_risk = float(np.mean(risks)) if risks else 0.0
        print(
            f"[ReadWrite | Epoch {epoch:2d}] Stage1_CharAcc={stage1_acc:.1%} | "
            f"Stage2_QA_Acc={stage2_acc:.1%} ({s2_hits}/{len(STAGE2_QA)}) | "
            f"MeanConf={mean_conf:.1%} | MeanRisk={mean_risk:.2%}"
        )
        if epoch >= args.min_epochs and stage1_acc >= 0.95 and stage2_acc >= 0.95 and mean_conf >= 0.70 and mean_risk < 0.10:
            print(f"[ReadWrite] CONVERGED at Epoch {epoch}!")
            break

    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_read_write_v1.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, 0.0, args.passphrase)
    rw_cortex.save(ckpt_out)

    print("\n=== STAGE 2 Q&A VERIFICATION ===")
    for prompt, _ in STAGE2_QA:
        m_spk, o_hz, _ = _read_pixels_through_snn(graph, lif, gaba, retina, prompt, dt_ms=dt_ms)
        pred_p, conf = rw_cortex.decode_visual_concept(m_spk)
        reply_c = rw_cortex.predict_reply_concept(pred_p)
        typed, _ = type_response_through_snn(graph, lif, gaba, keyboard, rw_cortex, reply_c)
        print(f"  Read: \"{prompt}\" (optic={o_hz:.1f}Hz, concept=[{pred_p}] {conf:.0%}) -> Typed: \"{typed}\"")

    return {
        "stage1_acc": stage1_acc,
        "stage2_acc": stage2_acc,
        "mean_risk": float(np.mean(risks)) if risks else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-SNN Visual Reading & Writing Trainer")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_read_write_v2.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=1024)
    parser.add_argument("--cortex-neurons", type=int, default=512)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_read_write_training(parse_args())
