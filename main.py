"""Main continuous biological clock loop for the Homogeneous Neuromorphic Brain.

Runs a real-time 1.0 ms (configurable) continuous SNN simulation unifying:
- FlyWire Drosophila melanogaster core connectome
- Gammatone Cochlea (80 Hz - 8000 Hz)
- Auditory/Vocal Cortical Reverberation Reservoir
- Physical Formant Vocal Tract Synthesizer
- Global GABAergic Safety Circuit & 3-Factor R-STDP Plasticity
- Encrypted `safetensors` state checkpointing & interactive reward/punishment triggers
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys
import time
from typing import Dict, Optional, Tuple

import torch
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

from core.auditory_decoder import CONVERSATIONAL_INTENTS, SpikingAuditoryDecoder
from core.imitation_drive import EchoLaliaReflex
from core.lexicon import ALL_LEXICON_WORDS
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.semantic_mind import SemanticMind
from core.topology import (
    RegionSlices,
    UnifiedBrainGraph,
    apply_lateral_motor_wta,
    build_unified_brain,
    expand_graph_with_vision,
)
from data.download_connectome import load_or_build_connectome
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer
from sensory_motor.vocal_tract import VocalTractSynthesizer
from telemetry.brain_monitor import BrainMonitor, TelemetrySnapshot

if os.name == "nt":
    import msvcrt


def _derive_fernet_key(passphrase: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100_000,
    )
    return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))


def save_encrypted_checkpoint(
    path: pathlib.Path,
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    sim_time_ms: float,
    passphrase: str,
) -> pathlib.Path:
    """Serialize unified SNN state via safetensors and encrypt with PBKDF2 + Fernet."""
    tensors: Dict[str, torch.Tensor] = {
        "positions": graph.positions.detach().cpu(),
        "is_inhibitory": graph.is_inhibitory.detach().cpu().to(torch.uint8),
        "pre_idx": graph.pre_idx.detach().cpu(),
        "post_idx": graph.post_idx.detach().cpu(),
        "weights": graph.weights.detach().cpu(),
        "is_plastic": graph.is_plastic.detach().cpu().to(torch.uint8),
        "v": lif.v.detach().cpu(),
        "i_syn": lif.i_syn.detach().cpu(),
        "refrac_ms": lif.refrac_ms.detach().cpu(),
        "theta_adapt": lif.theta_adapt.detach().cpu(),
        "rate_hz": lif.rate_hz.detach().cpu(),
        "x_pre": rstdp.x_pre.detach().cpu(),
        "x_post": rstdp.x_post.detach().cpu(),
        "eligibility": rstdp.eligibility.detach().cpu(),
        "scalars": torch.tensor(
            [sim_time_ms, rstdp.dopamine, rstdp.acetylcholine],
            dtype=torch.float64,
        ),
    }
    metadata = {
        "regions": json.dumps(
            {k: [v.start, v.stop] for k, v in graph.regions.as_dict().items()}
        ),
        "num_neurons": str(graph.num_neurons),
    }

    raw_bytes = safetensors_save(tensors, metadata=metadata)
    salt = os.urandom(16)
    token = Fernet(_derive_fernet_key(passphrase, salt)).encrypt(raw_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(salt + token)
    return path


def load_encrypted_checkpoint(
    path: pathlib.Path,
    device: torch.device,
    passphrase: str,
    dt_ms: float = 1.0,
) -> Tuple[UnifiedBrainGraph, UnifiedLIFPopulation, ThreeFactorRSTDP, float]:
    """Decrypt and restore unified SNN state from an encrypted safetensors file."""
    blob = path.read_bytes()
    if len(blob) < 17:
        raise ValueError(f"Corrupted encrypted checkpoint: {path}")
    salt, token = blob[:16], blob[16:]
    raw_bytes = Fernet(_derive_fernet_key(passphrase, salt)).decrypt(token)
    tensors = safetensors_load(raw_bytes)

    # Parse exact region slices from safetensors JSON header
    header_len = int.from_bytes(raw_bytes[:8], "little")
    header_json = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
    meta_regions = json.loads(header_json["__metadata__"]["regions"])
    n_total = int(tensors["v"].numel())
    regions = RegionSlices(
        drosophila_core=slice(*meta_regions["drosophila_core"]),
        cochlea_input=slice(*meta_regions["cochlea_input"]),
        auditory_vocal_cortex=slice(*meta_regions["auditory_vocal_cortex"]),
        vocal_motor=slice(*meta_regions["vocal_motor"]),
        gaba_safety=slice(*meta_regions["gaba_safety"]),
        optic_lobe=slice(*meta_regions.get("optic_lobe", [0, 0])),
        multimodal_association=slice(*meta_regions.get("multimodal_association", [0, 0])),
    )

    graph = UnifiedBrainGraph(
        num_neurons=n_total,
        regions=regions,
        positions=tensors["positions"],
        is_inhibitory=tensors["is_inhibitory"].bool(),
        pre_idx=tensors["pre_idx"],
        post_idx=tensors["post_idx"],
        weights=tensors["weights"],
        is_plastic=tensors["is_plastic"].bool(),
        device=device,
    )

    lif = UnifiedLIFPopulation(n_total, device=device, config=LIFConfig(dt_ms=dt_ms))
    lif.v.copy_(tensors["v"].to(device))
    lif.i_syn.copy_(tensors["i_syn"].to(device))
    lif.refrac_ms.copy_(tensors["refrac_ms"].to(device))
    lif.theta_adapt.copy_(tensors["theta_adapt"].to(device))
    lif.rate_hz.copy_(tensors["rate_hz"].to(device))

    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms))
    rstdp.x_pre.copy_(tensors["x_pre"].to(device))
    rstdp.x_post.copy_(tensors["x_post"].to(device))
    rstdp.eligibility.copy_(tensors["eligibility"].to(device))

    scalars = tensors["scalars"].tolist()
    sim_time_ms = float(scalars[0])
    rstdp.dopamine = float(scalars[1])
    rstdp.acetylcholine = float(scalars[2])
    return graph, lif, rstdp, sim_time_ms


def expand_checkpoint_with_vision(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    num_optic: int = 4096,
    num_multimodal: int = 4096,
) -> Tuple[UnifiedBrainGraph, UnifiedLIFPopulation, ThreeFactorRSTDP]:
    """Expand a 5-region checkpoint (v1-v4) with optic_lobe + multimodal_association."""
    if graph.regions.optic_lobe.stop > graph.regions.optic_lobe.start:
        return graph, lif, rstdp

    n_old = graph.num_neurons
    new_graph = expand_graph_with_vision(graph, num_optic=num_optic, num_multimodal=num_multimodal)
    new_lif = UnifiedLIFPopulation(new_graph.num_neurons, device=new_graph.device, config=lif.cfg)
    new_lif.v[:n_old].copy_(lif.v)
    new_lif.i_syn[:n_old].copy_(lif.i_syn)
    new_lif.refrac_ms[:n_old].copy_(lif.refrac_ms)
    new_lif.theta_adapt[:n_old].copy_(lif.theta_adapt)
    new_lif.rate_hz[:n_old].copy_(lif.rate_hz)

    new_rstdp = ThreeFactorRSTDP(new_graph, config=rstdp.cfg)
    new_rstdp.x_pre[:n_old].copy_(rstdp.x_pre)
    new_rstdp.x_post[:n_old].copy_(rstdp.x_post)
    new_rstdp.dopamine = rstdp.dopamine
    new_rstdp.acetylcholine = rstdp.acetylcholine
    return new_graph, new_lif, new_rstdp


def _poll_key_nonblocking() -> Optional[str]:
    if os.name == "nt":
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            return ch.lower()
        return None
    import select

    if sys.stdin.isatty():
        rlist, _, _ = select.select([sys.stdin], [], [], 0)
        if rlist:
            return sys.stdin.read(1).lower()
    return None


def run_simulation(args: argparse.Namespace) -> None:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dt_ms = float(args.dt)
    substeps = max(1, int(args.substeps))
    step_dt = dt_ms / substeps

    if args.checkpoint is not None and args.checkpoint.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            args.checkpoint, device=device, passphrase=args.passphrase, dt_ms=step_dt
        )
        if not args.no_vision and graph.regions.optic_lobe.stop == graph.regions.optic_lobe.start:
            graph, lif, rstdp = expand_checkpoint_with_vision(graph, lif, rstdp)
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
            num_optic=0 if args.no_vision else 4096,
            num_multimodal=0 if args.no_vision else 4096,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=step_dt))
        rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=step_dt))
        sim_time_ms = 0.0

    gaba_safety = GABASafetyCircuit(
        graph.regions.gaba_safety, config=GABAConfig(dt_ms=step_dt)
    )
    cochlea = CochleaTransducer(
        graph.regions.cochlea_input,
        device=device,
        use_mic=not args.headless,
        mic_gain=args.mic_gain,
        mic_device=args.mic_device,
    )
    retina = RetinaTransducer(
        graph.regions.optic_lobe,
        device=device,
        camera_device=args.camera_device,
        use_camera=not (args.headless or args.no_camera or args.no_vision),
    )
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor,
        dt_ms=dt_ms,
        use_speaker=not args.headless,
    )
    echo_lalia = EchoLaliaReflex(graph.regions.vocal_motor, dt_ms=dt_ms)
    semantic_mind = SemanticMind(
        graph, concepts=ALL_LEXICON_WORDS, assembly_size=60, wire_synapses=False
    )
    auditory_decoder = SpikingAuditoryDecoder(
        num_neurons=2048, num_bands=cochlea.num_bands, intents=CONVERSATIONAL_INTENTS
    )
    if args.checkpoint is not None:
        semantic_mind.load_transitions(args.checkpoint)
        auditory_decoder.load(args.checkpoint)
    monitor = BrainMonitor(interactive=not args.headless)

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    status_msg = (
        f"Running on {device.type.upper()} | dt={dt_ms:.2f}ms | "
        f"Mic: {cochlea.mic_device_name} | Cam: {retina.camera_name}"
    )
    teach_timer_ms = 0.0
    word_teach_timer_ms = 0.0
    taught_concept_buf: str | None = None
    last_queued_utterance: str | None = None

    monitor.start()
    wall_start = time.perf_counter()
    last_ui_wall = wall_start
    last_sim_ui = sim_time_ms
    max_sim_ms = sim_time_ms + args.duration * 1000.0 if args.duration is not None else None

    try:
        while max_sim_ms is None or sim_time_ms < max_sim_ms:
            tick_wall_start = time.perf_counter()
            i_ext.zero_()

            # 1. Auditory Cochlea + Neuromorphic Retina -> Tonotopic & Retinotopic currents
            band_energies, salience = cochlea.step(dt_ms, sim_time_ms, i_ext)
            _, vis_salience = retina.step(i_ext)
            rstdp.boost_acetylcholine(salience + vis_salience * 0.8)
            sem_state = semantic_mind.step(dt_ms, lif.spikes, i_ext, apply_anti_parrot=True)
            rates = semantic_mind.concept_rates
            top_c = max(rates, key=lambda k: rates[k]) if rates else "-"
            cochlea_hz = float(lif.rate_hz[graph.regions.cochlea_input].mean().item())
            optic_hz = float(lif.rate_hz[graph.regions.optic_lobe].mean().item())
            decoded_phrase, heard_conf = auditory_decoder.step(
                dt_ms=dt_ms,
                denoised_bands=cochlea.last_band_energy,
                cepstral=cochlea.cepstral_features,
                cochlea_hz=cochlea_hz,
                mic_rms=cochlea.last_mic_rms,
            )
            heard_c = decoded_phrase
            if heard_c == "-" and vis_salience > 0.25 and top_c != "-":
                heard_c = top_c
                heard_conf = max(heard_conf, 0.68)
            if (cochlea_hz > 18.0 or salience > 0.35) and heard_c != "-":
                semantic_mind.mark_heard(heard_c, strength=0.35)
                if heard_c in semantic_mind.assemblies:
                    i_ext[semantic_mind.assemblies[heard_c]] += 0.28
            active_thought = sem_state.active_concept or heard_c

            if word_teach_timer_ms > 0.0:
                word_teach_timer_ms = max(0.0, word_teach_timer_ms - dt_ms)
                rstdp.boost_acetylcholine(0.9)
                if cochlea_hz > 18.0 and heard_c != "-":
                    if taught_concept_buf is None:
                        taught_concept_buf = heard_c
                        semantic_mind.teach_concept_from_audio(
                            taught_concept_buf, cochlea.normalized_spectrum, rstdp
                        )
                    elif heard_c != taught_concept_buf:
                        semantic_mind.teach_concept_from_audio(
                            taught_concept_buf,
                            cochlea.normalized_spectrum,
                            rstdp,
                            response_concept=heard_c,
                        )
                        status_msg = f"Learned [{taught_concept_buf}] -> [{heard_c}] via R-STDP!"
                if word_teach_timer_ms == 0.0:
                    taught_concept_buf = None

            active_gesture, gesture_elapsed_ms = semantic_mind.step_utterance(
                dt_ms=dt_ms,
                i_ext=i_ext,
                cochlea_hz=cochlea_hz,
                vis_salience=vis_salience,
                heard_concept=heard_c if heard_c != "-" else None,
                visual_concept=top_c if vis_salience > 0.25 else None,
                decoded_intent=decoded_phrase if decoded_phrase != "-" else None,
                optic_hz=optic_hz,
                spontaneous_stories=args.spontaneous_stories,
                mic_rms=cochlea.last_mic_rms,
            )
            speaking_concept = semantic_mind.active_utterance_concept or "-"

            if word_teach_timer_ms > 0.0:
                status_msg = (
                    f"TEACH WORD [t]: Speak word + response ({word_teach_timer_ms/1000:.1f}s) "
                    f"buf={taught_concept_buf or '-'}"
                )
            elif teach_timer_ms > 0.0:
                teach_timer_ms = max(0.0, teach_timer_ms - dt_ms)
                rstdp.boost_acetylcholine(0.8)
                status_msg = "TEACHING MODE [v]: Hold card + speak + press [+] for Dopamine!"
            elif active_gesture is not None:
                status_msg = (
                    f"Stage {semantic_mind.developmental_stage}/4 ({semantic_mind.developmental_stage_name}) | "
                    f"Speaking: \"{speaking_concept}\""
                )
            else:
                status_msg = (
                    f"Stage {semantic_mind.developmental_stage}/4 ({semantic_mind.developmental_stage_name}) | "
                    f"Listening (silent at rest)..."
                )

            # 2. Sub-stepped Unified LIF + Lateral Motor WTA + GABA Safety + R-STDP
            for _ in range(substeps):
                apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
                i_syn_in = graph.propagate_spikes(lif.spikes)
                gaba_shunt = gaba_safety.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                spikes = lif.step(
                    i_syn_input=i_syn_in,
                    i_ext=i_ext,
                    gaba_shunt=gaba_shunt,
                    ach_gain=rstdp.acetylcholine,
                )
                rstdp.step(graph, spikes)
                sim_time_ms += step_dt

            # 3. Pre-buffer full continuous utterance on onset (zero RTF underrun/popcorn clicks)
            if speaking_concept != "-" and speaking_concept != last_queued_utterance:
                utter_wav = vocal_tract.synthesize_sentence_utterance(
                    speaking_concept.split(), f0_base_hz=185.0, dt_ms=4.0
                )
                vocal_tract.enqueue_audio(utter_wav)
                last_queued_utterance = speaking_concept
            elif speaking_concept == "-":
                if decoded_phrase == "CALLATE":
                    vocal_tract.clear_speaker_queue()
                last_queued_utterance = None

            _, vocal_state = vocal_tract.step(
                lif.spikes,
                dt_ms=dt_ms,
                cpg_spikes=lif.spikes[graph.regions.drosophila_core],
                idle_silence=(active_gesture is None),
                target_gesture=active_gesture,
                gesture_elapsed_ms=gesture_elapsed_ms,
                enqueue_speaker=False,
            )

            # 4. Interactive keyboard controls
            key = _poll_key_nonblocking()
            hotkey_intents = {
                "1": "HOLA",
                "2": "COMO ESTAS",
                "3": "QUIEN ERES",
                "4": "QUE VES",
                "5": "ME ENTIENDES",
            }
            if key in hotkey_intents:
                intent_k = hotkey_intents[key]
                resp_words = semantic_mind.select_dialogue_response(
                    intent_k, optic_hz=optic_hz, vis_salience=vis_salience
                )
                if resp_words:
                    semantic_mind.start_sentence(resp_words)
                    auditory_decoder.decoded_phrase = intent_k
                    auditory_decoder.confidence = 1.0
                    auditory_decoder._hold_ms = 1200.0
                    status_msg = f"Test [{key}] \"{intent_k}\" -> Speaking: \"{' '.join(resp_words)}\""
            elif key == "b":
                # Stage 1 canonical babbling + auditory self-listening
                saved_stage = semantic_mind.developmental_stage
                semantic_mind.developmental_stage = 1
                babble_words = semantic_mind.generate_developmental_response()
                semantic_mind.developmental_stage = saved_stage
                semantic_mind.start_sentence(babble_words)
                status_msg = f"Babbling: \"{' '.join(babble_words)}\""
            elif key in ("+", "=", "r"):
                rstdp.inject_reward(+0.85)
                new_st = semantic_mind.advance_development(2.5)
                status_msg = f"Dopamine BURST (+0.85)! Stage {new_st}/4 ({semantic_mind.developmental_stage_name})"
            elif key in ("-", "_", "p"):
                rstdp.inject_reward(-0.85)
                status_msg = "Dopamine DIP (-0.85) injected!"
            elif key == "t":
                word_teach_timer_ms = 2500.0
                taught_concept_buf = None
                rstdp.inject_reward(+0.55)
                status_msg = "TEACH WORD [t]: Speak word + follow-up response (2.5s)!"
            elif key == "v":
                teach_timer_ms = 2000.0
                rstdp.inject_reward(+0.45)
                status_msg = "Visual-Auditory Teaching Window (2.0s)!"
            elif key == "x":
                pruned, new_elig = graph.prune_weak_synapses(
                    min_weight=1e-2, eligibility=rstdp.eligibility
                )
                if new_elig is not None:
                    rstdp.eligibility = new_elig
                rstdp.rebuild_edge_masks(graph)
                status_msg = f"Pruned {pruned} weak synapses."
            elif key == "s":
                ckpt_path = args.checkpoint or pathlib.Path("checkpoints/brain_state.safetensors.enc")
                save_encrypted_checkpoint(
                    ckpt_path, graph, lif, rstdp, sim_time_ms, args.passphrase
                )
                status_msg = f"Saved encrypted checkpoint -> {ckpt_path}"
            elif key == "q":
                status_msg = "Shutdown requested by user."
                break

            # 5. Telemetry refresh (~12 Hz)
            now = time.perf_counter()
            if now - last_ui_wall >= 0.085:
                wall_dt = max(1e-6, now - last_ui_wall)
                sim_dt = sim_time_ms - last_sim_ui
                rtf = (sim_dt / 1000.0) / wall_dt

                region_rates = {
                    name: float(lif.rate_hz[sl].mean().item())
                    for name, sl in graph.regions.as_dict().items()
                }
                monitor.update(
                    TelemetrySnapshot(
                        sim_time_ms=sim_time_ms,
                        real_time_factor=rtf,
                        num_neurons=graph.num_neurons,
                        num_synapses=graph.num_synapses,
                        region_rates_hz=region_rates,
                        dopamine=rstdp.dopamine,
                        acetylcholine=rstdp.acetylcholine,
                        gaba_shunt=gaba_safety.gaba_shunt,
                        seizure_risk=gaba_safety.seizure_risk,
                        band_energies=band_energies,
                        vocal_voicing=vocal_state.voicing,
                        vocal_f0=vocal_state.f0_hz,
                        vocal_f1=vocal_state.f1_hz,
                        vocal_f2=vocal_state.f2_hz,
                        vocal_f3=vocal_state.f3_hz,
                        vocal_vowel=vocal_state.vowel_label,
                        mic_device_name=cochlea.mic_device_name,
                        mic_rms=cochlea.last_mic_rms,
                        camera_name=retina.camera_name,
                        retina_preview=retina.get_ascii_preview(16, 8),
                        heard_concept=heard_c,
                        heard_confidence=heard_conf,
                        active_thought=active_thought,
                        speaking_concept=speaking_concept,
                        status_msg=status_msg,
                    )
                )
                last_ui_wall = now
                last_sim_ui = sim_time_ms

            # 6. Real-time biological clock pacing (unless --fast)
            if not args.fast:
                elapsed_ms = (time.perf_counter() - tick_wall_start) * 1000.0
                remaining_s = (dt_ms - elapsed_ms) / 1000.0
                if remaining_s > 0.0:
                    time.sleep(remaining_s)
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
        cochlea.close()
        retina.close()
        vocal_tract.close()
        if args.save_on_exit:
            ckpt_path = args.checkpoint or pathlib.Path("checkpoints/brain_state.safetensors.enc")
            save_encrypted_checkpoint(
                ckpt_path, graph, lif, rstdp, sim_time_ms, args.passphrase
            )
            semantic_mind.save_transitions(ckpt_path)
            auditory_decoder.save(ckpt_path)
            print(f"[Checkpoint] Encrypted state saved to {ckpt_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Homogeneous Neuromorphic Brain (Drosophila + Auditory/Vocal)")
    parser.add_argument("--dt", type=float, default=2.0, help="Biological clock step in ms (default: 2.0 for 1.0x CPU RTF)")
    parser.add_argument("--substeps", type=int, default=1, help="Physics substeps per dt")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096, help="Drosophila core neuron count")
    parser.add_argument("--cortex-neurons", type=int, default=4096, help="Auditory/vocal cortex neuron count")
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic Drosophila connectome")
    parser.add_argument("--headless", action="store_true", help="Disable microphone/speaker & Rich TUI")
    parser.add_argument("--mic-gain", type=float, default=25.0, help="Microphone input gain multiplier (default: 25.0)")
    parser.add_argument("--mic-device", type=str, default=None, help="Microphone device index or name substring")
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit")
    parser.add_argument("--camera-device", type=int, default=0, help="OpenCV camera device index (default: 0)")
    parser.add_argument("--no-camera", action="store_true", help="Disable physical webcam capture")
    parser.add_argument("--no-vision", action="store_true", help="Disable optic_lobe/multimodal expansion")
    parser.add_argument("--fast", action="store_true", help="Run as fast as possible (no real-time sleep)")
    parser.add_argument("--duration", type=float, default=None, help="Run for N simulated seconds and exit")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None, help="Encrypted safetensors checkpoint path")
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key", help="Encryption passphrase")
    parser.add_argument("--save-on-exit", action="store_true", help="Save encrypted checkpoint on exit")
    parser.add_argument("--spontaneous-stories", action="store_true", help="Enable unprompted story narration (off by default)")
    parser.add_argument("--no-spontaneous-stories", action="store_true", help="Disable unprompted story narration (default)")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.list_devices:
        devs = CochleaTransducer.list_input_devices()
        print("Available Audio Input Devices:")
        for d in devs:
            print(
                f"  [{d['index']:2d}] {d['name']} | {d['hostapi']} | "
                f"{d['channels']} ch @ {d['default_samplerate']} Hz"
            )
    else:
        run_simulation(cli_args)
