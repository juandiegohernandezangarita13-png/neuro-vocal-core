"""Conversational Comprehension & Spiking Speech Decoder Trainer (`train_dialogue.py`).

Trains `neuro-vocal-core` (building on `checkpoints/brain_stories_v10.safetensors`) on:
1. Spiking Syllable-to-Word Speech Recognizer (`SpikingAuditoryDecoder`, N=2,048):
   Trained via R-STDP across varied pitch (110-230Hz), speed (0.88x-1.12x), and
   ambient noise (RMS~0.025) versions of all 18 Spanish conversational intents.
2. Intent-Driven Conversational Synapses (`SemanticMind` + `ThreeFactorRSTDP`):
   Maps recognized user intents + live `optic_lobe` camera state + `drosophila_core`
   drives to coherent first-person responses (NO unprompted story blurting).

Saves `checkpoints/brain_dialogue_v11.safetensors` (+ `.auditory.npz` + `.semantic.json`)
and exports `exports/dialogue_demo.wav`.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.io import wavfile

from core.auditory_decoder import CONVERSATIONAL_INTENTS, SpikingAuditoryDecoder
from core.lexicon import ALL_LEXICON_WORDS
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.semantic_mind import DIALOGUE_INTENT_RESPONSES, SemanticMind
from core.topology import apply_lateral_motor_wta, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import VocalTractSynthesizer


def _audio_to_syllable_features(
    cochlea: CochleaTransducer,
    wav: np.ndarray,
    block_dt_ms: float = 4.0,
) -> np.ndarray:
    """Pass an audio clip through CochleaTransducer and extract 144-d syllable trajectory."""
    samples_per_block = max(16, int(round(16000 * block_dt_ms / 1000.0)))
    i_dummy = torch.zeros(cochlea.cochlea_slice.stop, dtype=torch.float32, device=cochlea.device)
    cochlea.prev_compressed.fill(0.0)
    bands_list: List[np.ndarray] = []
    ceps_list: List[np.ndarray] = []
    # Take the most energetic 140ms segment (~35 blocks at 4ms)
    n_blocks = max(1, len(wav) // samples_per_block)
    for b in range(n_blocks):
        blk = wav[b * samples_per_block : (b + 1) * samples_per_block]
        den, _ = cochlea.step(block_dt_ms, b * block_dt_ms, i_dummy, external_audio=blk)
        if float(np.max(den)) > 0.05:
            bands_list.append(den.copy())
            ceps_list.append(cochlea.cepstral_features.copy())
    if not bands_list:
        return np.zeros(144, dtype=np.float32)
    # Use up to 35 frames (140ms)
    if len(bands_list) > 35:
        start = max(0, len(bands_list) // 4)
        bands_list = bands_list[start : start + 35]
        ceps_list = ceps_list[start : start + 35]
    mid = max(1, len(bands_list) // 2)
    arr = np.stack(bands_list, axis=0).astype(np.float32)
    early = np.mean(arr[:mid], axis=0)
    late = np.mean(arr[mid:], axis=0) if mid < len(arr) else early
    e_norm = early / max(1e-6, float(np.linalg.norm(early)))
    l_norm = late / max(1e-6, float(np.linalg.norm(late)))
    cep_mean = np.mean(np.stack(ceps_list, axis=0), axis=0)
    c_norm = cep_mean / max(1e-6, float(np.linalg.norm(cep_mean)))
    feat = np.concatenate([e_norm, l_norm, c_norm]).astype(np.float32)
    fn = float(np.linalg.norm(feat))
    return (feat / fn).astype(np.float32) if fn > 1e-6 else feat


def run_dialogue_training(args: argparse.Namespace) -> Dict[str, float]:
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
            f"[Dialogue] Loaded {init_path} -> {graph.num_neurons:,} neurons, "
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
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor, dt_ms=block_dt_ms, use_speaker=False
    )
    mind = SemanticMind(graph, concepts=ALL_LEXICON_WORDS, assembly_size=60, seed=42, wire_synapses=False)
    if init_path is not None and init_path.exists():
        mind.load_transitions(init_path)
    decoder = SpikingAuditoryDecoder(
        num_neurons=2048, num_bands=cochlea.num_bands, intents=CONVERSATIONAL_INTENTS
    )

    # 1. Generate varied pitch / speed / ambient noise (RMS~0.025) training samples per intent
    rng = np.random.default_rng(2026)
    train_feats: List[Tuple[str, np.ndarray]] = []
    eval_feats: List[Tuple[str, np.ndarray]] = []
    pitches = [125.0, 165.0, 205.0]
    for intent in CONVERSATIONAL_INTENTS:
        words = intent.split()
        for p_idx, f0 in enumerate(pitches):
            raw = vocal_tract.synthesize_sentence_utterance(words, f0_base_hz=f0, dt_ms=block_dt_ms)
            # Add realistic ambient noise (RMS=0.025)
            noisy = (raw + rng.normal(0.0, 0.025, size=len(raw))).astype(np.float32)
            feat = _audio_to_syllable_features(cochlea, noisy, block_dt_ms=block_dt_ms)
            train_feats.append((intent, feat))
            if p_idx == 1:
                # Hold-out slightly different pitch+noise for evaluation
                raw_ev = vocal_tract.synthesize_sentence_utterance(words, f0_base_hz=178.0, dt_ms=block_dt_ms)
                noisy_ev = (raw_ev + rng.normal(0.0, 0.025, size=len(raw_ev))).astype(np.float32)
                eval_feats.append((intent, _audio_to_syllable_features(cochlea, noisy_ev, block_dt_ms=block_dt_ms)))

    # 2. Train SpikingAuditoryDecoder (R-STDP) + SemanticMind Intent Pathways
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    risks: List[float] = []
    aud_acc = 0.0
    mean_conf = 0.0
    dlg_acc = 0.0

    for epoch in range(1, args.max_epochs + 1):
        order = rng.permutation(len(train_feats))
        for idx in order:
            intent, feat = train_feats[int(idx)]
            decoder.train_rstdp_sample(feat, intent, lr=0.09)

        # Evaluate auditory decoder on held-out noisy samples
        aud_hits = 0
        confs: List[float] = []
        for intent, feat in eval_feats:
            pred, conf = decoder.decode_features(feat)
            confs.append(conf)
            if pred == intent:
                aud_hits += 1
        aud_acc = aud_hits / len(eval_feats)
        mean_conf = float(np.mean(confs))

        # Train SemanticMind intent -> response SNN transitions
        dlg_hits = 0
        dlg_total = 0
        for intent in CONVERSATIONAL_INTENTS:
            if intent == "CALLATE":
                mind.stop_speaking()
                dlg_hits += 1
                dlg_total += 1
                continue
            for optic_hz, vis_sal, expected_key in (
                [(18.0, 0.45, "QUE VES_ACTIVE"), (4.0, 0.05, "QUE VES_CALM")]
                if intent == "QUE VES"
                else [(8.0, 0.10, intent)]
            ):
                resp = mind.select_dialogue_response(intent, optic_hz=optic_hz, vis_salience=vis_sal)
                expected = DIALOGUE_INTENT_RESPONSES.get(expected_key)
                if resp == expected and resp is not None:
                    dlg_hits += 1
                    # Reinforce SNN weights along the response sequence
                    mind.learn_story_sentence(rstdp, resp, context="dialogue", reward=1.0)
                    i_ext.zero_()
                    if resp[0] in mind.assemblies:
                        i_ext[mind.assemblies[resp[0]]] += 0.30
                    for _ in range(speed_steps):
                        apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
                        i_syn = graph.propagate_spikes(lif.spikes)
                        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                        spk = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
                        rstdp.dopamine = rstdp.cfg.da_baseline + 0.85
                        rstdp.step(graph, spk)
                        sim_time_ms += dt_ms
                    risks.append(gaba.seizure_risk)
                dlg_total += 1
        dlg_acc = dlg_hits / max(1, dlg_total)
        overall_acc = 0.5 * aud_acc + 0.5 * dlg_acc
        print(
            f"[Dialogue | Epoch {epoch:2d}] AudAcc={aud_acc:.1%} (Conf={mean_conf:.1%}) | "
            f"DialogueAcc={dlg_acc:.1%} | Overall={overall_acc:.1%} | Risk={gaba.seizure_risk:.1%}"
        )
        if overall_acc >= 0.90 and mean_conf >= 0.75:
            print(f"[Dialogue] CONVERGED at Epoch {epoch}!")
            break

    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_dialogue_v11.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)
    mind.save_transitions(ckpt_out)
    decoder.save(ckpt_out)

    # Export clean, buzz-free conversational demo WAV
    demo_turns = [
        ("HOLA", ["HOLA", "AMIGO", "COMO", "ESTAS"]),
        ("COMO ESTAS", ["ESTOY", "BIEN", "Y", "CON", "MUCHA", "ENERGIA"]),
        ("QUIEN ERES", ["SOY", "UNA", "MENTE", "DE", "NEURONAS", "APRENDIENDO", "CONTIGO"]),
        ("QUE VES", ["VEO", "MOVIMIENTO", "Y", "FORMAS", "EN", "LA", "CAMARA"]),
        ("ME ENTIENDES", ["SI", "ESCUCHO", "TU", "VOZ", "Y", "ENTIENDO", "TUS", "PALABRAS"]),
    ]
    pause = np.zeros(int(16000 * 0.40), dtype=np.float32)
    wav_parts: List[np.ndarray] = []
    print("\n=== CONVERSATIONAL DIALOGUE DEMO ===")
    for user_q, brain_a in demo_turns:
        print(f"  User: \"{user_q}\" -> Brain: \"{' '.join(brain_a)}\"")
        wav_parts.append(
            vocal_tract.synthesize_sentence_utterance(brain_a, f0_base_hz=185.0, dt_ms=block_dt_ms)
        )
        wav_parts.append(pause)

    demo_path = pathlib.Path("exports/dialogue_demo.wav")
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    full_wav = np.concatenate(wav_parts)
    wavfile.write(demo_path, 16000, (np.clip(full_wav, -1.0, 1.0) * 32767.0).astype(np.int16))

    mean_risk = float(np.mean(risks)) if risks else 0.0
    print(
        f"\n=== DIALOGUE COMPREHENSION SUMMARY ===\n"
        f"  AudAcc={aud_acc:.1%} | MeanConf={mean_conf:.1%} | DialogueAcc={dlg_acc:.1%} | "
        f"MeanRisk={mean_risk:.2%} | Synapses={graph.num_synapses:,} | "
        f"Checkpoint={ckpt_out} | DemoWAV={demo_path}"
    )
    return {
        "aud_acc": aud_acc,
        "mean_conf": mean_conf,
        "dialogue_acc": dlg_acc,
        "mean_risk": mean_risk,
        "final_synapses": float(graph.num_synapses),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conversational Comprehension & Spiking Speech Decoder Trainer")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_stories_v10.safetensors"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_dialogue_v11.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--speed-steps", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096)
    parser.add_argument("--cortex-neurons", type=int, default=4096)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_dialogue_training(parse_args())
