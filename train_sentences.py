"""Autonomous Sentence Curriculum Trainer (`train_sentences.py`).

Trains `neuro-vocal-core` (building on `checkpoints/brain_semantic_v8.safetensors`)
across 120+ diverse Spanish conversational sentences using 4-pool Cortical Synfire
Chains (Pool A -> Pool B -> Pool C -> Pool D) + R-STDP + repetition-suppression
refractory traces until:
- Sentence coherence & grammatical transition accuracy >= 90%
- Lexical diversity across consecutive utterances > 85% unique words
- Mean Seizure Risk < 15%

Saves `checkpoints/brain_sentences_v9.safetensors` and exports `exports/sentences_demo.wav`.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Dict, List

import numpy as np
import torch
from scipy.io import wavfile

from core.lexicon import (
    ALL_LEXICON_WORDS,
    WORD_TO_POOL,
    build_auto_sentence_curriculum,
)
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.semantic_mind import SemanticMind
from core.topology import apply_lateral_motor_wta, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.vocal_tract import VocalTractSynthesizer


def _sentence_is_coherent(words: List[str]) -> bool:
    """Verify grammatical Pool A -> Pool B -> Pool C -> Pool D flow & zero repeats."""
    if len(words) < 4 or len(set(words)) != len(words):
        return False
    pools = [WORD_TO_POOL.get(w, "C") for w in words]
    # First word from A, last from D, and contains at least one B verb and one C noun
    return pools[0] == "A" and pools[-1] == "D" and ("B" in pools) and ("C" in pools)


def run_sentence_training(args: argparse.Namespace) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dt_ms = 1.0
    speed_steps = max(1, int(args.speed_steps))
    block_dt_ms = dt_ms * speed_steps

    init_path = args.init_checkpoint
    if init_path is not None and init_path.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            init_path, passphrase=args.passphrase, device=device
        )
        lif.cfg.dt_ms = dt_ms
        rstdp.cfg.dt_ms = dt_ms
        print(
            f"[Sentences] Loaded {init_path} -> {graph.num_neurons:,} neurons, "
            f"{graph.num_synapses:,} synapses"
        )
    else:
        bundle = load_or_build_connectome(
            output_path=args.connectome,
            num_neurons=args.fly_neurons,
            force_synthetic=args.synthetic,
        )
        graph = build_unified_brain(
            connectome_bundle=bundle,
            num_cochlea=256,
            num_cortex=args.cortex_neurons,
            num_motor=192,
            num_gaba_safety=128,
            num_optic=4096,
            num_multimodal=4096,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
        rstdp = ThreeFactorRSTDP(
            graph, config=RSTDPConfig(dt_ms=dt_ms, learning_rate=0.018, tau_elig_ms=300.0)
        )
        sim_time_ms = 0.0

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor, dt_ms=block_dt_ms, use_speaker=False
    )
    mind = SemanticMind(graph, concepts=ALL_LEXICON_WORDS, assembly_size=60, seed=42, wire_synapses=True)
    if rstdp.eligibility.numel() != graph.num_synapses:
        new_elig = torch.zeros(graph.num_synapses, dtype=rstdp.eligibility.dtype, device=device)
        n_copy = min(rstdp.eligibility.numel(), graph.num_synapses)
        new_elig[:n_copy] = rstdp.eligibility[:n_copy]
        rstdp.eligibility = new_elig
    rstdp.rebuild_edge_masks(graph)

    curriculum = build_auto_sentence_curriculum()
    print(f"[Sentences] Lexicon={len(ALL_LEXICON_WORDS)} words | Curriculum={len(curriculum)} sentences")

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    rng = np.random.default_rng(2026)
    risks: List[float] = []
    coherence = 0.0
    diversity = 0.0

    for epoch in range(1, args.max_epochs + 1):
        order = rng.permutation(len(curriculum))
        # Train across curriculum batches
        for idx in order[: min(len(order), 60)]:
            sample = curriculum[int(idx)]
            mind.reset_traces()
            lif.spikes.zero_()
            rstdp.eligibility.zero_()
            for w in sample.words:
                if w not in mind.assemblies:
                    continue
                i_ext.zero_()
                i_ext[mind.assemblies[w]] += 0.35
                for _ in range(speed_steps):
                    apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
                    i_syn = graph.propagate_spikes(lif.spikes)
                    sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                    spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
                    mind.step(dt_ms, spk, i_ext, apply_anti_parrot=False)
                    rstdp.dopamine = rstdp.cfg.da_baseline + 0.80
                    rstdp.step(graph, spk)
                    sim_time_ms += dt_ms
            mind.reinforce_sentence(rstdp, sample.words, reward=1.0)
            rstdp.dopamine = rstdp.cfg.da_baseline
            risks.append(gaba.seizure_risk)

        # Evaluate 12 consecutive generated sentences across contexts for coherence & lexical diversity
        mind.reset_traces()
        for c in mind.spoken_refractory:
            mind.spoken_refractory[c] = 0.0

        eval_contexts = [
            ("greeting", "HOLA", None),
            ("visual", None, "IMAGEN"),
            ("curiosity", None, None),
            ("question", "TU", None),
            ("greeting", "OYE", None),
            ("visual", None, "LUZ"),
            ("curiosity", None, None),
            ("question", "SI", None),
            ("greeting", "BUENO", None),
            ("visual", None, "MUNDO"),
            ("curiosity", None, None),
            ("question", "NO", None),
        ]
        gen_sentences: List[List[str]] = []
        coherent_hits = 0
        all_tokens: List[str] = []
        for ctx, hc, vc in eval_contexts:
            sent = mind.compose_synfire_sentence(heard_concept=hc, visual_concept=vc, context=ctx)
            gen_sentences.append(sent)
            if _sentence_is_coherent(sent):
                coherent_hits += 1
            for w in sent:
                all_tokens.append(w)
                if w in mind.spoken_refractory:
                    mind.spoken_refractory[w] = min(2.0, mind.spoken_refractory[w] + 1.2)
            # Mild refractory decay between turns
            for w in mind.spoken_refractory:
                mind.spoken_refractory[w] *= 0.86

        coherence = coherent_hits / len(eval_contexts)
        diversity = len(set(all_tokens)) / max(1, len(all_tokens))
        mean_risk = float(np.mean(risks)) if risks else 0.0
        print(
            f"[Sentences | Epoch {epoch:2d}] Coherence={coherence:.1%} | "
            f"LexicalDiversity={diversity:.1%} ({len(set(all_tokens))}/{len(all_tokens)}) | "
            f"MeanRisk={mean_risk:.2%} | Syn={graph.num_synapses:,}"
        )
        if coherence >= 0.90 and diversity > 0.85 and mean_risk < 0.15:
            print(f"[Sentences] CONVERGED at Epoch {epoch}!")
            break

    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_sentences_v9.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)

    # Export 6 distinct full sentences to exports/sentences_demo.wav
    demo_sentences = gen_sentences[:6] if len(gen_sentences) >= 6 else [list(s.words) for s in curriculum[:6]]
    pause = np.zeros(int(16000 * 0.35), dtype=np.float32)
    wav_parts: List[np.ndarray] = []
    print("\n=== GENERATED DEMO SENTENCES ===")
    for i, sent in enumerate(demo_sentences, 1):
        print(f"  {i}. \"{' '.join(sent)}\"")
        wav_parts.append(vocal_tract.synthesize_sentence_utterance(sent, f0_base_hz=172.0, dt_ms=block_dt_ms))
        wav_parts.append(pause)

    demo_path = pathlib.Path("exports/sentences_demo.wav")
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    full_wav = np.concatenate(wav_parts)
    wavfile.write(demo_path, 16000, (np.clip(full_wav, -1.0, 1.0) * 32767.0).astype(np.int16))

    mean_risk = float(np.mean(risks)) if risks else 0.0
    print(
        f"\n=== SYNFIRE SENTENCE SUMMARY ===\n"
        f"  Coherence={coherence:.1%} | LexicalDiversity={diversity:.1%} | "
        f"MeanRisk={mean_risk:.2%} | FinalSynapses={graph.num_synapses:,} | "
        f"Checkpoint={ckpt_out} | DemoWAV={demo_path}"
    )
    return {
        "coherence": coherence,
        "lexical_diversity": diversity,
        "mean_risk": mean_risk,
        "final_synapses": float(graph.num_synapses),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Spanish Synfire Sentence Trainer")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_semantic_v8.safetensors"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_sentences_v9.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--speed-steps", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--auto-sentence-curriculum", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096)
    parser.add_argument("--cortex-neurons", type=int, default=4096)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_sentence_training(parse_args())
