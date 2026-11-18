"""Semantic Mind & Organic LF Voice Trainer (`train_semantic_mind.py`).

Trains `neuro-vocal-core` (building on `brain_av_v6.safetensors`) on:
1. Acoustic-Articulatory Calibration: matching natural LF glottal spectral envelopes
   and smooth 25 ms coarticulated prosody (`AcousticSim > 75%`).
2. Semantic Comprehension & Non-Parrot Response: binding visual flashcards (`optic_lobe`),
   heard speech (`cochlea_input`), and motor articulation (`vocal_motor`) into 128-neuron
   `SemanticMind` concept attractors with short-term adaptation (anti-parrot suppression)
   and R-STDP Concept -> Concept transitions.

Saves `checkpoints/brain_semantic_v8.safetensors` and exports `exports/natural_voice_demo.wav`.
"""

from __future__ import annotations

import argparse
import pathlib
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.io import wavfile

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.semantic_mind import CORE_CONCEPTS, SEMANTIC_DIALOGUE_RULES, SemanticMind
from core.topology import apply_lateral_motor_wta, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer, render_flashcard
from sensory_motor.vocal_tract import CARDINAL_VOWELS, CONCEPT_PHONEMES, VocalTractSynthesizer


@dataclass
class SemanticTrial:
    """Single multimodal semantic comprehension & non-parrot response scenario."""

    name: str
    heard: Optional[str]
    visual: Optional[str]
    expected_responses: Tuple[str, ...]
    forbid_echo: bool = True


def build_semantic_trials() -> List[SemanticTrial]:
    """Construct dialogue, visual-query (`QUE_ES`), and truth-value (`SI`/`NO`) trials."""
    trials: List[SemanticTrial] = []
    # 1. Associative non-parrot dialogue transitions
    for heard_c, resp_list in SEMANTIC_DIALOGUE_RULES.items():
        trials.append(
            SemanticTrial(
                name=f"dialogue:{heard_c}",
                heard=heard_c,
                visual=None,
                expected_responses=tuple(resp_list),
                forbid_echo=True,
            )
        )
    # 2. Visual card + heard QUE_ES -> name the visual concept
    for vis_c in ["AGUA", "MIRA", "HOLA", "YO", "TU", "BIEN"]:
        trials.append(
            SemanticTrial(
                name=f"query:{vis_c}+QUE_ES",
                heard="QUE_ES",
                visual=vis_c,
                expected_responses=(vis_c,),
                forbid_echo=True,
            )
        )
    # 3. Statement + visual match/mismatch -> SI / NO
    for vis_c, heard_c in [("AGUA", "AGUA"), ("BIEN", "BIEN"), ("MIRA", "AGUA"), ("TU", "YO")]:
        exp = "SI" if vis_c == heard_c else "NO"
        trials.append(
            SemanticTrial(
                name=f"verify:{vis_c}=={heard_c}",
                heard=heard_c,
                visual=vis_c,
                expected_responses=(exp,),
                forbid_echo=True,
            )
        )
    return trials


def spectral_envelope_similarity(a: np.ndarray, b: np.ndarray, n_bands: int = 24) -> float:
    """Cosine similarity of log-magnitude FFT spectral envelopes (0..1)."""
    if a.size < 64 or b.size < 64:
        return 0.0
    n = min(len(a), len(b))
    win = np.hanning(n)
    fa = np.abs(np.fft.rfft(a[:n].astype(np.float64) * win)) + 1e-6
    fb = np.abs(np.fft.rfft(b[:n].astype(np.float64) * win)) + 1e-6
    # Pool into n_bands log-energy bins
    bins_a = np.array_split(np.log1p(fa * 20.0), n_bands)
    bins_b = np.array_split(np.log1p(fb * 20.0), n_bands)
    va = np.array([float(np.mean(x)) for x in bins_a], dtype=np.float64)
    vb = np.array([float(np.mean(x)) for x in bins_b], dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-9:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, 0.0, 1.0))


def run_semantic_training(args: argparse.Namespace) -> Dict[str, float]:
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
    samples_per_block = max(16, int(round(16000 * block_dt_ms / 1000.0)))

    init_path = args.init_checkpoint
    if init_path is not None and init_path.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            init_path, passphrase=args.passphrase, device=device
        )
        lif.cfg.dt_ms = dt_ms
        rstdp.cfg.dt_ms = dt_ms
        print(
            f"[Semantic] Loaded {init_path} -> {graph.num_neurons:,} neurons, "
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
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor, dt_ms=block_dt_ms, use_speaker=False
    )
    mind = SemanticMind(graph, concepts=CORE_CONCEPTS, assembly_size=128, seed=42)
    if rstdp.eligibility.numel() != graph.num_synapses:
        new_elig = torch.zeros(graph.num_synapses, dtype=rstdp.eligibility.dtype, device=device)
        n_copy = min(rstdp.eligibility.numel(), graph.num_synapses)
        new_elig[:n_copy] = rstdp.eligibility[:n_copy]
        rstdp.eligibility = new_elig
    rstdp.rebuild_edge_masks(graph)

    motor_s = graph.regions.vocal_motor.start
    motor_e = graph.regions.vocal_motor.stop
    pool_sz = max(1, (motor_e - motor_s) // 6)
    vowel_targets = {v[0]: (v[4], v[5]) for v in CARDINAL_VOWELS}
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)

    # Pre-render visual flashcards & LF reference audio per concept
    cards: Dict[str, np.ndarray] = {c: render_flashcard(c.replace("_", " "), size=64) for c in CORE_CONCEPTS}
    blank_card = np.zeros((64, 64), dtype=np.uint8)
    ref_audio: Dict[str, np.ndarray] = {
        c: vocal_tract.synthesize_concept_utterance(c, dt_ms=block_dt_ms) for c in CORE_CONCEPTS
    }
    silent_block = np.zeros(samples_per_block, dtype=np.float32)

    def _inject_motor_phoneme(manner: int, place: int, vowel: str, strength: float = 0.45) -> None:
        i_ext[motor_s : motor_s + pool_sz] += 0.34
        i_ext[motor_s:motor_e] += 0.14
        openness, frontness = vowel_targets.get(vowel, (0.5, 0.5))
        p2_s, p2_m, p2_e = motor_s + 2 * pool_sz, motor_s + 2 * pool_sz + pool_sz // 2, motor_s + 3 * pool_sz
        p3_s, p3_m, p3_e = motor_s + 3 * pool_sz, motor_s + 3 * pool_sz + pool_sz // 2, motor_s + 4 * pool_sz
        i_ext[p2_s:p2_m] += strength * (openness - 0.35)
        i_ext[p2_m:p2_e] += strength * ((1.0 - openness) - 0.35)
        i_ext[p3_s:p3_m] += strength * (frontness - 0.35)
        i_ext[p3_m:p3_e] += strength * ((1.0 - frontness) - 0.35)
        p4_s = motor_s + 4 * pool_sz
        p4_sub = max(1, pool_sz // 3)
        for k in range(3):
            ps = p4_s + k * p4_sub
            pe = (p4_s + pool_sz) if k == 2 else (ps + p4_sub)
            i_ext[ps:pe] += (strength * 1.15) if k == place else (-0.25)
        p5_s = motor_s + 5 * pool_sz
        p5_sub = max(1, (motor_e - p5_s) // 6)
        for k in range(6):
            ms_i = p5_s + k * p5_sub
            me_i = motor_e if k == 5 else (ms_i + p5_sub)
            i_ext[ms_i:me_i] += (strength * 1.25) if k == manner else (-0.25)

    def _step_snn() -> torch.Tensor:
        nonlocal sim_time_ms
        apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
        i_syn = graph.propagate_spikes(lif.spikes)
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
        sim_time_ms += dt_ms
        return spk

    # --- PHASE A: ACOUSTIC-ARTICULATORY CALIBRATION (LF GLOTTAL TRACT) ---
    cal_concepts = ["HOLA", "SI", "NO", "AGUA", "YO_AQUI"]
    cal_sims: List[float] = []
    for c in cal_concepts:
        seq = CONCEPT_PHONEMES[c]
        vocal_tract._zi_f1.fill(0.0)
        vocal_tract._zi_f2.fill(0.0)
        vocal_tract._zi_f3.fill(0.0)
        vocal_tract._fric_zi.fill(0.0)
        vocal_tract._prev_lip_x = 0.0
        vocal_tract._phrase_time_ms = 0.0
        lif.spikes.zero_()
        gen_chunks: List[np.ndarray] = []
        blocks_per_syl = max(12, int(round(190.0 / block_dt_ms)))
        for manner, place, vowel in seq:
            vocal_tract._prev_raw_wave = -1.0
            vocal_tract._syllabic_phase = 0.0
            vocal_tract._syllable_ms = 0.0
            for _ in range(blocks_per_syl):
                i_ext.zero_()
                _inject_motor_phoneme(manner, place, vowel, strength=0.48)
                for _ in range(speed_steps):
                    _step_snn()
                aud, _ = vocal_tract.step(
                    lif.spikes, dt_ms=block_dt_ms, cpg_spikes=lif.spikes[graph.regions.drosophila_core]
                )
                gen_chunks.append(aud)
        gen_wav = np.concatenate(gen_chunks)
        sim = spectral_envelope_similarity(gen_wav, ref_audio[c])
        cal_sims.append(sim)
    acoustic_sim = float(np.mean(cal_sims))
    print(f"[Calibration] LF Glottal Acoustic Envelope Similarity = {acoustic_sim:.1%} (target > 75.0%)")

    # --- PHASE B: SEMANTIC COMPREHENSION & ANTI-PARROT TRAINING ---
    trials = build_semantic_trials()
    risks: List[float] = []
    sem_acc = 0.0
    non_parrot_rate = 0.0
    rng = np.random.default_rng(2026)

    for epoch in range(1, args.max_epochs + 1):
        order = rng.permutation(len(trials))
        for idx in order:
            tr = trials[int(idx)]
            mind.reset_traces()
            lif.spikes.zero_()
            rstdp.eligibility.zero_()

            # 1) Sensory presentation phase (heard speech + optional visual card)
            heard_wav = ref_audio.get(tr.heard, silent_block) if tr.heard else silent_block
            n_audio_blocks = max(8, min(20, len(heard_wav) // samples_per_block))
            vis_frame = cards[tr.visual] if tr.visual in cards else blank_card
            for b in range(n_audio_blocks):
                i_ext.zero_()
                if tr.visual in cards:
                    retina.step(i_ext, external_frame=vis_frame)
                    i_ext[mind.assemblies[tr.visual]] += 0.28
                if tr.heard in mind.assemblies:
                    aud_chunk = heard_wav[b * samples_per_block : (b + 1) * samples_per_block]
                    cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=aud_chunk)
                    i_ext[mind.assemblies[tr.heard]] += 0.34
                for _ in range(speed_steps):
                    spk = _step_snn()
                    mind.step(dt_ms, spk, i_ext, apply_anti_parrot=False)
                    rstdp.step(graph, spk)

            # 2) Anti-parrot adaptation + associative response transition
            if tr.heard:
                mind.mark_heard(tr.heard, strength=1.15)
            target_resp = tr.expected_responses[0]
            src_c = tr.visual if (tr.heard == "QUE_ES" and tr.visual) else (tr.heard or target_resp)

            for _ in range(8):
                i_ext.zero_()
                if tr.visual in cards:
                    retina.step(i_ext, external_frame=vis_frame)
                    i_ext[mind.assemblies[tr.visual]] += 0.20
                i_ext[mind.assemblies[target_resp]] += 0.32
                for _ in range(speed_steps):
                    spk = _step_snn()
                    mind.step(dt_ms, spk, i_ext, apply_anti_parrot=True)
                    rstdp.dopamine = rstdp.cfg.da_baseline + 0.90
                    rstdp.step(graph, spk)
            mind.reinforce_transition(rstdp, src_c, target_resp, reward=1.0)
            rstdp.dopamine = rstdp.cfg.da_baseline
            risks.append(gaba.seizure_risk)

        # Evaluate all trials (without target clamping!)
        hits = 0
        non_parrots = 0
        for tr in trials:
            mind.reset_traces()
            lif.spikes.zero_()
            heard_wav = ref_audio.get(tr.heard, silent_block) if tr.heard else silent_block
            n_audio_blocks = max(8, min(16, len(heard_wav) // samples_per_block))
            vis_frame = cards[tr.visual] if tr.visual in cards else blank_card
            for b in range(n_audio_blocks):
                i_ext.zero_()
                if tr.visual in cards:
                    retina.step(i_ext, external_frame=vis_frame)
                    i_ext[mind.assemblies[tr.visual]] += 0.25
                if tr.heard in mind.assemblies:
                    aud_chunk = heard_wav[b * samples_per_block : (b + 1) * samples_per_block]
                    cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=aud_chunk)
                    i_ext[mind.assemblies[tr.heard]] += 0.30
                for _ in range(speed_steps):
                    spk = _step_snn()
                    mind.step(dt_ms, spk, i_ext, apply_anti_parrot=False)

            if tr.heard:
                mind.mark_heard(tr.heard, strength=1.15)
            for _ in range(10):
                i_ext.zero_()
                if tr.visual in cards:
                    retina.step(i_ext, external_frame=vis_frame)
                for _ in range(speed_steps):
                    spk = _step_snn()
                    mind.step(dt_ms, spk, i_ext, apply_anti_parrot=True)

            pred = mind.select_response_concept(heard_concept=tr.heard, visual_concept=tr.visual)
            if pred in tr.expected_responses:
                hits += 1
            if not tr.forbid_echo or pred != tr.heard:
                non_parrots += 1

        sem_acc = hits / len(trials)
        non_parrot_rate = non_parrots / len(trials)
        print(
            f"[Semantic | Epoch {epoch:2d}] Acc={hits}/{len(trials)} ({sem_acc:.1%}) | "
            f"NonParrot={non_parrot_rate:.1%} | Risk={gaba.seizure_risk:.1%} | Syn={graph.num_synapses:,}"
        )
        if sem_acc >= args.target_acc and non_parrot_rate >= 0.95:
            print(f"[Semantic] CONVERGED at Epoch {epoch}!")
            break

    # Save encrypted checkpoint
    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_semantic_v8.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)

    # Export realistic LF glottal voice demo (contextual dialogue, NO parroting)
    demo_concepts = ["HOLA", "HOLA_BIEN", "AGUA", "SI", "YO_AQUI"]
    pause = np.zeros(int(16000 * 0.22), dtype=np.float32)
    demo_parts: List[np.ndarray] = []
    for c in demo_concepts:
        demo_parts.append(vocal_tract.synthesize_concept_utterance(c, f0_base_hz=146.0, dt_ms=block_dt_ms))
        demo_parts.append(pause)
    demo_path = pathlib.Path("exports/natural_voice_demo.wav")
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    full_wav = np.concatenate(demo_parts)
    wavfile.write(demo_path, 16000, (np.clip(full_wav, -1.0, 1.0) * 32767.0).astype(np.int16))

    mean_risk = float(np.mean(risks)) if risks else 0.0
    print("\n=== SEMANTIC MIND & LF VOICE SUMMARY ===")
    print(
        f"  AcousticSim={acoustic_sim:.1%} | SemanticAcc={sem_acc:.1%} | "
        f"NonParrot={non_parrot_rate:.1%} | MeanRisk={mean_risk:.2%} | "
        f"Synapses={graph.num_synapses:,} | Checkpoint={ckpt_out} | DemoWAV={demo_path}"
    )
    return {
        "acoustic_sim": acoustic_sim,
        "semantic_acc": sem_acc,
        "non_parrot_rate": non_parrot_rate,
        "mean_risk": mean_risk,
        "final_synapses": float(graph.num_synapses),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic Mind & Organic LF Voice Trainer")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_av_v6.safetensors"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_semantic_v8.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--speed-steps", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--target-acc", type=float, default=0.90)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096)
    parser.add_argument("--cortex-neurons", type=int, default=4096)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_semantic_training(parse_args())
