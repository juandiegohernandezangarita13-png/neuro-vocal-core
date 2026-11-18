"""Full Spanish Lexicon & Visual-Object Image Trainer (`train_spanish_brain.py`).

Trains the unified SNN (`RetinaTransducer` -> `optic_lobe` -> `multimodal_association`
-> `drosophila_core` -> `motor_cortex` 28-pool `MotorKeyboard`) on:
1. All 400+ Spanish words in `SPANISH_LEXICON` (written pixel flashcards).
2. All 32 visual object illustrations in `VISUAL_CONCEPTS` (`render_concept_image`:
   SOL, LUNA, ARBOL, MOSCA, AGUA, CASA, CORAZON, OJO, CEREBRO, ROBOT, etc.)
   bound into the SAME concept assemblies as their written words.
3. Semantic associations (`SPANISH_ASSOCIATIONS`) + character-by-character typing.

Saves `checkpoints/brain_spanish_v3.safetensors` (+ `.rw.npz`).
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Dict, List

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
from train_read_write import type_response_through_snn


def _encode_image_snn(
    graph,
    lif: UnifiedLIFPopulation,
    gaba: GABASafetyCircuit,
    retina: RetinaTransducer,
    frame: np.ndarray,
    dt_ms: float = 2.0,
    n_ticks: int = 8,
) -> np.ndarray:
    """Propagate a 64x64 pixel image through `optic_lobe` -> `multimodal_association`."""
    lif.v.fill_(lif.cfg.v_rest)
    lif.spikes.zero_()
    lif.refrac_ms.zero_()
    lif.theta_adapt.zero_()
    lif.rate_hz.zero_()
    retina.prev_frame = None
    m_s, m_e = graph.regions.multimodal_association.start, graph.regions.multimodal_association.stop
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=lif.device)
    multi_accum = np.zeros(m_e - m_s, dtype=np.float32)

    for _ in range(n_ticks):
        i_ext.zero_()
        retina.step(i_ext, external_frame=frame)
        i_syn = graph.propagate_spikes(lif.spikes)
        apply_sparse_multimodal_wta(i_syn, i_ext, graph.regions.multimodal_association, keep_frac=0.10)
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh)
        multi_accum += spk[m_s:m_e].detach().cpu().numpy().astype(np.float32)
    return multi_accum


def run_spanish_training(args: argparse.Namespace) -> Dict[str, float]:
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

    vocab = list(dict.fromkeys(SPANISH_LEXICON + VISUAL_CONCEPTS))
    m_size = graph.regions.multimodal_association.stop - graph.regions.multimodal_association.start
    rw_cortex = ReadWriteSynfireCortex(multi_size=m_size, concepts=vocab, max_len=24, seed=42)

    print(
        f"[SpanishBrain] Graph: {graph.num_neurons:,} neurons, {graph.num_synapses:,} synapses | "
        f"SpanishWords={len(vocab)} | VisualObjects={len(VISUAL_CONCEPTS)}"
    )

    # Encode clean + slightly jittered retinal passes so W_vis generalizes to fresh reads
    word_spks: Dict[str, np.ndarray] = {}
    word_spks_2: Dict[str, np.ndarray] = {}
    for w in vocab:
        word_spks[w] = _encode_image_snn(graph, lif, gaba, retina, render_flashcard(w, size=64))
        word_spks_2[w] = _encode_image_snn(graph, lif, gaba, retina, render_flashcard(w, size=64, augment=True))

    obj_spks: Dict[str, np.ndarray] = {}
    for vc in VISUAL_CONCEPTS:
        obj_spks[vc] = _encode_image_snn(graph, lif, gaba, retina, render_concept_image(vc, size=64))

    word_acc = 0.0
    vis_obj_acc = 0.0
    for epoch in range(1, args.max_epochs + 1):
        for w in vocab:
            rw_cortex.train_visual_concept(word_spks[w], w, lr=0.14)
            rw_cortex.train_visual_concept(word_spks_2[w], w, lr=0.08)
        for vc in VISUAL_CONCEPTS:
            rw_cortex.train_visual_concept(obj_spks[vc], vc, lr=0.16)
        if epoch <= 2:
            # Train character-by-character typing & semantic associations
            for w in vocab:
                rw_cortex.train_character_chain(w, w, lr=0.50)
            for src, dst_words in SPANISH_ASSOCIATIONS.items():
                if src in rw_cortex.c_to_idx and dst_words:
                    rw_cortex.train_association(src, dst_words[0], lr=0.40)

        # Evaluate written word reading across ALL 495+ words + all visual objects
        w_hits = sum(1 for w in vocab if rw_cortex.decode_visual_concept(word_spks[w])[0] == w)
        v_hits = sum(1 for vc in VISUAL_CONCEPTS if rw_cortex.decode_visual_concept(obj_spks[vc])[0] == vc)
        word_acc = w_hits / len(vocab)
        vis_obj_acc = v_hits / len(VISUAL_CONCEPTS)
        print(
            f"[SpanishBrain | Epoch {epoch:2d}] WordReadAcc={word_acc:.1%} ({w_hits}/{len(vocab)}) | "
            f"VisualObjectAcc={vis_obj_acc:.1%} ({v_hits}/{len(VISUAL_CONCEPTS)})"
        )
        if word_acc >= 0.98 and vis_obj_acc >= 0.96:
            print(f"[SpanishBrain] CONVERGED at Epoch {epoch}!")
            break

    # Verify typing a couple of words through 28-pool MotorKeyboard
    for test_w in ("MOSCA", "CEREBRO", "CURIOSIDAD"):
        typed, _ = type_response_through_snn(graph, lif, gaba, keyboard, rw_cortex, test_w)
        print(f"  MotorKeyboard check: \"{test_w}\" -> \"{typed}\"")

    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_spanish_v3.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, 0.0, args.passphrase)
    rw_cortex.save(ckpt_out)
    print(f"[SpanishBrain] Saved {ckpt_out} + {ckpt_out}.rw.npz")
    return {"word_acc": word_acc, "vis_obj_acc": vis_obj_acc}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full Spanish Lexicon & Visual Object SNN Trainer")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_spanish_v3.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=1024)
    parser.add_argument("--cortex-neurons", type=int, default=512)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_spanish_training(parse_args())
