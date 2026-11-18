"""Audio-Visual Word & Vowel-Shape Association Trainer (`train_audiovisual.py`).

Purely neuromorphic cross-modal binding (ZERO OCR, ZERO DNNs):
- Phase 1 (Cross-Modal Binding): Simultaneously feeds high-contrast 64x64 visual
  flashcards (`A, E, I, O, U, MA, PA, HOLA, SI, NO`) into `RetinaTransducer` and
  their spoken phonetic audio into `CochleaTransducer`, reinforcing matching vocal
  imitation via 3-Factor R-STDP (+DA).
- Phase 2 (Visual-Only Reading Recall Test): Presents ONLY the visual flashcard
  (ZERO audio) and measures `vocal_motor` activation and predicted vowel recall.
"""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from core.imitation_drive import compute_cochleagram_similarity
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    apply_lateral_motor_wta,
    boost_cortico_motor_coupling,
    build_unified_brain,
)
from data.download_connectome import load_or_build_connectome
from main import (
    expand_checkpoint_with_vision,
    load_encrypted_checkpoint,
    save_encrypted_checkpoint,
)
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer, render_flashcard
from sensory_motor.vocal_tract import CARDINAL_VOWELS, VocalTractSynthesizer

# (Word, target_vowel_label, F0, F1_start, F1_end, F2_start, F2_end, dur_s)
AV_CURRICULUM: List[Tuple[str, str, float, float, float, float, float, float]] = [
    ("A", "a", 135.0, 760.0, 760.0, 1180.0, 1180.0, 0.36),
    ("E", "e", 145.0, 480.0, 480.0, 1950.0, 1950.0, 0.36),
    ("I", "i", 155.0, 290.0, 290.0, 2320.0, 2320.0, 0.36),
    ("O", "o", 140.0, 500.0, 500.0, 880.0, 880.0, 0.36),
    ("U", "u", 130.0, 310.0, 310.0, 780.0, 780.0, 0.36),
    ("MA", "a", 140.0, 250.0, 760.0, 950.0, 1180.0, 0.38),
    ("PA", "a", 145.0, 300.0, 760.0, 1000.0, 1180.0, 0.38),
    ("HOLA", "a", 142.0, 500.0, 760.0, 880.0, 1180.0, 0.42),
    ("SI", "i", 152.0, 290.0, 290.0, 2200.0, 2320.0, 0.36),
    ("NO", "o", 136.0, 260.0, 500.0, 900.0, 880.0, 0.36),
]


def synthesize_word_audio(
    f0: float, f1a: float, f1b: float, f2a: float, f2b: float, dur_s: float, sr: int = 16000
) -> np.ndarray:
    n = int(sr * dur_s)
    u = np.linspace(0.0, 1.0, n)
    f1 = f1a + (f1b - f1a) * u
    f2 = f2a + (f2b - f2a) * u
    env = np.sin(np.pi * u) ** 0.35
    ph1 = np.cumsum(2.0 * np.pi * f1 / sr)
    ph2 = np.cumsum(2.0 * np.pi * f2 / sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = env * (0.40 * np.sin(2.0 * np.pi * f0 * t) + 0.35 * np.sin(ph1) + 0.25 * np.sin(ph2))
    return sig.astype(np.float32)


def run_audiovisual_training(args: argparse.Namespace) -> Dict[str, float]:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dt_ms = 1.0
    speed_steps = max(1, int(args.speed_steps))
    block_dt_ms = dt_ms * speed_steps
    samples_per_block = max(16, int(round(16000 * block_dt_ms / 1000.0)))

    load_path = (
        args.init_checkpoint
        if (args.init_checkpoint is not None and args.init_checkpoint.exists())
        else args.checkpoint
    )
    if load_path is not None and load_path.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            load_path, device=device, passphrase=args.passphrase, dt_ms=dt_ms
        )
        if graph.regions.optic_lobe.stop == graph.regions.optic_lobe.start:
            graph, lif, rstdp = expand_checkpoint_with_vision(graph, lif, rstdp)
        boost_cortico_motor_coupling(graph, gain=1.45)
        print(f"[AV-Trainer] Loaded & expanded {load_path} -> {graph.num_neurons:,} neurons, {graph.num_synapses:,} synapses")
    else:
        bundle = load_or_build_connectome(
            output_path=args.connectome, num_neurons=args.fly_neurons, force_synthetic=args.synthetic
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
        rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms))
        sim_time_ms = 0.0

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor, dt_ms=block_dt_ms, use_speaker=False
    )

    # Precompute target openness/frontness per vowel for motor-babbling efference during pairing
    vowel_targets = {v[0]: (v[4], v[5]) for v in CARDINAL_VOWELS}
    rng = np.random.default_rng(2026)

    # Pre-render phonetic audio (0.20s dense blocks for fast multi-epoch throughput)
    base_items = [
        (word, target_v, synthesize_word_audio(f0, f1a, f1b, f2a, f2b, min(dur, 0.22)))
        for (word, target_v, f0, f1a, f1b, f2a, f2b, dur) in AV_CURRICULUM
    ]

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    rolling_sim = 0.25
    total_pruned = 0
    risks: List[float] = []
    motor_s = graph.regions.vocal_motor.start
    pool_sz = (graph.regions.vocal_motor.stop - motor_s) // 6

    def _inject_vowel_efference(target_v: str, strength: float = 0.24) -> None:
        """Guide antagonist motor pools toward heard vowel posture during cross-modal pairing."""
        openness, frontness = vowel_targets[target_v]
        # Pool 2: [s..mid] = open, [mid..e] = close
        p2_s, p2_m, p2_e = motor_s + 2 * pool_sz, motor_s + 2 * pool_sz + pool_sz // 2, motor_s + 3 * pool_sz
        # Pool 3: [s..mid] = front, [mid..e] = back
        p3_s, p3_m, p3_e = motor_s + 3 * pool_sz, motor_s + 3 * pool_sz + pool_sz // 2, motor_s + 4 * pool_sz
        i_ext[p2_s:p2_m] += strength * openness
        i_ext[p2_m:p2_e] += strength * (1.0 - openness)
        i_ext[p3_s:p3_m] += strength * frontness
        i_ext[p3_m:p3_e] += strength * (1.0 - frontness)

    def step_snn() -> torch.Tensor:
        nonlocal sim_time_ms
        apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
        i_syn = graph.propagate_spikes(lif.spikes)
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        sp = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
        rstdp.step(graph, sp)
        risks.append(gaba.seizure_risk)
        sim_time_ms += dt_ms
        return sp

    def run_visual_recall_probe(word: str, target_v: str, reinforce: bool = False) -> Tuple[str, float]:
        card_clean = render_flashcard(word, size=64, augment=False)
        silent_audio = np.zeros(samples_per_block, dtype=np.float32)
        predicted_vowels: List[str] = []
        for _ in range(36):  # 36 * 4ms = 144ms visual-only presentation & recall
            i_ext.zero_()
            i_ext[graph.regions.vocal_motor] += 0.14
            retina.step(i_ext, external_frame=card_clean)
            cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=silent_audio)
            for _ in range(speed_steps):
                step_snn()
            _, vst = vocal_tract.step(
                lif.spikes, dt_ms=block_dt_ms, cpg_spikes=lif.spikes[graph.regions.drosophila_core]
            )
            if vst.vowel_label != "-":
                predicted_vowels.append(vst.vowel_label)
        motor_hz = float(lif.rate_hz[graph.regions.vocal_motor].mean().item())
        top_v = max(set(predicted_vowels), key=predicted_vowels.count) if predicted_vowels else "-"
        if reinforce:
            if top_v == target_v:
                rstdp.inject_reward(+0.90)
            elif top_v != "-":
                rstdp.inject_reward(-0.55)
            rstdp.step(graph, lif.spikes)
        return top_v, motor_hz

    # --- PHASE 1: Cross-Modal Audio-Visual Binding + Interleaved Visual-Only Recall ---
    for epoch in range(1, args.epochs + 1):
        for idx, (word, target_v, audio_wav) in enumerate(base_items, start=1):
            t0 = time.perf_counter()
            card_img = render_flashcard(word, size=64, augment=True, rng=rng)
            num_blocks = max(1, audio_wav.size // samples_per_block)
            c_tgt_frames = []
            c_self_frames = []

            # Simultaneous [Augmented Visual Card + Spoken Audio + Target Articulatory Binding]
            for b in range(num_blocks):
                s = b * samples_per_block
                blk = audio_wav[s : s + samples_per_block]
                i_ext.zero_()
                bands, a_sal = cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=blk)
                _, v_sal = retina.step(i_ext, external_frame=card_img)
                _inject_vowel_efference(target_v, strength=0.30)
                rstdp.boost_acetylcholine(a_sal + v_sal)
                c_tgt_frames.append(bands)
                for _ in range(speed_steps):
                    step_snn()

            # Vocal attempt while visual card remains present
            for b in range(num_blocks):
                i_ext.zero_()
                i_ext[graph.regions.vocal_motor] += 0.16
                retina.step(i_ext, external_frame=card_img)
                for _ in range(speed_steps):
                    step_snn()

                v_audio, v_state = vocal_tract.step(
                    lif.spikes, dt_ms=block_dt_ms, cpg_spikes=lif.spikes[graph.regions.drosophila_core]
                )
                i_ext.zero_()
                self_bands, _ = cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=v_audio)
                c_self_frames.append(self_bands)

                if v_state.voicing >= 0.08:
                    rstdp.inject_reward(+0.22 if v_state.vowel_label == target_v else -0.04)

            sim = compute_cochleagram_similarity(
                np.asarray(c_tgt_frames, dtype=np.float32),
                np.asarray(c_self_frames, dtype=np.float32),
            )
            adv = sim - rolling_sim
            if adv >= 0.0:
                rstdp.inject_reward(min(1.0, 0.25 + 2.5 * adv))
            rstdp.step(graph, lif.spikes)
            rolling_sim = 0.90 * rolling_sim + 0.10 * sim

            if (idx % 10) == 0:
                pruned, new_elig = graph.prune_weak_synapses(
                    min_weight=0.012, eligibility=rstdp.eligibility
                )
                if new_elig is not None:
                    rstdp.eligibility = new_elig
                rstdp.rebuild_edge_masks(graph)
                total_pruned += pruned

        # Interleaved Visual-Only Recall Reinforcement every 3 epochs
        if epoch % 3 == 0 or epoch == args.epochs:
            hits = 0
            for word, target_v, _ in base_items:
                top_v, _ = run_visual_recall_probe(word, target_v, reinforce=True)
                if top_v == target_v:
                    hits += 1
            print(
                f"[Epoch {epoch:2d}/{args.epochs} | Visual-Only Recall Reinf] "
                f"Acc={hits}/{len(base_items)} ({hits/len(base_items):.0%}) | "
                f"Sim={rolling_sim*100:.1f}% | Risk={gaba.seizure_risk:.1%} | Syn={graph.num_synapses:,}"
            )
        elif epoch == 1 or epoch % 5 == 0:
            print(
                f"[Epoch {epoch:2d}/{args.epochs}] Sim={rolling_sim*100:.1f}% | "
                f"Risk={gaba.seizure_risk:.1%} | Syn={graph.num_synapses:,}"
            )

    # --- PHASE 2: Final Per-Word Visual-Only Reading Recall Table (ZERO Audio Input) ---
    recall_hits = 0
    recall_motor_rates: List[float] = []
    print("\n=== VISUAL-ONLY READING RECALL TABLE (ZERO AUDIO) ===")
    print(f"{'Card':<6} | {'Target':<6} | {'Pronounced':<10} | {'Match':<5} | {'Motor Hz':>8}")
    print("-" * 48)
    for word, target_v, _ in base_items:
        top_v, m_hz = run_visual_recall_probe(word, target_v, reinforce=False)
        recall_motor_rates.append(m_hz)
        ok = top_v == target_v
        if ok:
            recall_hits += 1
        print(f"{word:<6} | /{target_v}/    | /{top_v}/        | {'YES' if ok else 'no':<5} | {m_hz:8.1f}")

    recall_acc = recall_hits / max(1, len(base_items))
    mean_risk = float(np.mean(risks)) if risks else 0.0

    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_av_v5.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)
    print(
        f"[AV-Summary] Saved {ckpt_out} | MeanRisk={mean_risk:.2%} | "
        f"FinalSynapses={graph.num_synapses:,} (Pruned={total_pruned:,}) | "
        f"VisualRecallAcc={recall_acc:.1%} | AvgVisualMotorHz={np.mean(recall_motor_rates):.2f}Hz"
    )
    return {
        "mean_risk": mean_risk,
        "final_synapses": float(graph.num_synapses),
        "visual_recall_acc": recall_acc,
        "avg_visual_motor_hz": float(np.mean(recall_motor_rates)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audio-Visual Word & Vowel Association SNN Trainer")
    parser.add_argument("--auto-av-curriculum", action="store_true", help="Run built-in A/E/I/O/U/MA/PA/HOLA/SI/NO curriculum")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--speed-steps", type=int, default=4, help="Physics substeps per block")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096)
    parser.add_argument("--cortex-neurons", type=int, default=4096)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_vocal_v4.safetensors"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_av_v5.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_audiovisual_training(parse_args())
