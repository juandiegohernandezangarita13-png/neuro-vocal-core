"""Tests for organic LF glottal vocal tract and SemanticMind non-parrot dialogue."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.semantic_mind import CORE_CONCEPTS, SemanticMind
from core.topology import build_unified_brain
from data.download_connectome import load_or_build_connectome
from sensory_motor.vocal_tract import VocalTractSynthesizer


def test_lf_glottal_vocal_tract_and_coarticulated_utterance() -> None:
    vt = VocalTractSynthesizer(slice(0, 192), sample_rate=16000, dt_ms=4.0, use_speaker=False)
    pulse = vt._lf_glottal_pulse(320, f0_hz=145.0, glottal_tension=0.55)
    assert pulse.shape == (320,)
    assert np.all(np.isfinite(pulse))
    assert float(np.std(pulse)) > 1e-3

    wav = vt.synthesize_concept_utterance("HOLA_BIEN", f0_base_hz=148.0, dt_ms=4.0)
    assert wav.ndim == 1
    assert wav.size > 1000
    assert np.all(np.isfinite(wav))
    assert float(np.max(np.abs(wav))) > 0.05
    # Verify continuous articulatory state updated
    assert 0.0 <= vt.state.tongue_height <= 1.0
    assert 0.0 <= vt.state.lip_rounding <= 1.0
    assert 0.0 <= vt.state.glottal_tension <= 1.0


def test_semantic_mind_attractors_and_anti_parrot_suppression(tmp_path: pathlib.Path) -> None:
    bundle = load_or_build_connectome(tmp_path / "fly.pt", num_neurons=256, force_synthetic=True)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=256,
        num_motor=192,
        num_gaba_safety=64,
        num_optic=512,
        num_multimodal=2048,
        device=torch.device("cpu"),
    )
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))
    mind = SemanticMind(graph, concepts=CORE_CONCEPTS, assembly_size=128, seed=42)

    assert set(mind.assemblies.keys()) == set(CORE_CONCEPTS)
    for sl in mind.assemblies.values():
        assert sl.stop - sl.start == 128

    # Reinforce HOLA -> HOLA_BIEN and mark HOLA as just heard
    w_after = mind.reinforce_transition(rstdp, "HOLA", "HOLA_BIEN", reward=1.0)
    assert w_after > 0.0

    mind.mark_heard("HOLA", strength=1.2)
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32)
    spikes = torch.zeros(graph.num_neurons, dtype=torch.float32)
    spikes[mind.assemblies["HOLA"]] = 1.0
    mind.step(dt_ms=4.0, spikes=spikes, i_ext=i_ext, apply_anti_parrot=True)

    # Anti-parrot inhibition must hyperpolarize HOLA assembly and never echo HOLA
    assert float(i_ext[mind.assemblies["HOLA"]].mean().item()) < -0.1
    resp = mind.select_response_concept(heard_concept="HOLA", visual_concept=None)
    assert resp != "HOLA"

    # Visual card + QUE_ES names the visual concept; match/mismatch gives SI/NO
    assert mind.select_response_concept(heard_concept="QUE_ES", visual_concept="AGUA") == "AGUA"
    assert mind.select_response_concept(heard_concept="AGUA", visual_concept="AGUA") == "SI"
    assert mind.select_response_concept(heard_concept="NO", visual_concept="AGUA") == "NO"


def test_expanded_lexicon_and_synfire_sentence_generation() -> None:
    from core.lexicon import ALL_LEXICON_WORDS, build_auto_sentence_curriculum, word_to_gestures

    assert len(ALL_LEXICON_WORDS) >= 64
    curriculum = build_auto_sentence_curriculum()
    assert len(curriculum) >= 120

    gestures = word_to_gestures("PALABRAS", phrase_final=True)
    assert len(gestures) >= 3
    vt = VocalTractSynthesizer(slice(0, 192), sample_rate=16000, dt_ms=4.0, use_speaker=False)
    wav = vt.synthesize_sentence_utterance(["HOLA", "YO", "ESTOY", "BIEN", "CONTIGO"], dt_ms=4.0)
    assert wav.size > 4000 and np.all(np.isfinite(wav)) and float(np.max(np.abs(wav))) > 0.2


def test_2nd_order_story_transitions_and_3s_cooldown(tmp_path: pathlib.Path) -> None:
    bundle = load_or_build_connectome(tmp_path / "fly.pt", num_neurons=256, force_synthetic=True)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=256,
        num_motor=192,
        num_gaba_safety=64,
        num_optic=512,
        num_multimodal=4096,
        device=torch.device("cpu"),
    )
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0))
    mind = SemanticMind(graph, concepts=["HABIA", "UNA", "VEZ", "UN", "ZORRO"], assembly_size=64, wire_synapses=False)

    mind.learn_story_sentence(rstdp, ["HABIA", "UNA", "VEZ", "UN", "ZORRO"], context="story")
    assert mind.predict_next_word("HABIA", "UNA", context="story") == "VEZ"
    assert mind.predict_next_word("UNA", "VEZ", context="story") == "UN"

    # Simulate utterance completion -> 3000ms cooldown applied to spoken words
    mind.start_sentence(["HABIA", "UNA"])
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32)
    while mind.is_speaking:
        mind.step_utterance(dt_ms=50.0, i_ext=i_ext)
    assert not mind.is_speaking
    assert mind.active_utterance_concept is None
    assert mind._word_cooldown_ms.get("HABIA", 0.0) >= 2900.0


def test_spiking_auditory_decoder_and_dialogue_intents() -> None:
    from core.auditory_decoder import CONVERSATIONAL_INTENTS, SpikingAuditoryDecoder

    dec = SpikingAuditoryDecoder(num_neurons=2048, num_bands=64, intents=CONVERSATIONAL_INTENTS)
    rng = np.random.default_rng(7)
    feats = {
        intent: rng.uniform(0.0, 1.0, size=144).astype(np.float32)
        for intent in CONVERSATIONAL_INTENTS[:5]
    }
    for k, v in feats.items():
        feats[k] = v / float(np.linalg.norm(v))
    for _ in range(12):
        for intent, feat in feats.items():
            dec.train_rstdp_sample(feat, intent, lr=0.10)
    pred, conf = dec.decode_features(feats["HOLA"])
    assert pred == "HOLA" and conf > 0.75

    # Verify dialogue intent mapping (active vs calm camera)
    bundle = load_or_build_connectome(pathlib.Path("data/flywire_drosophila.pt"), num_neurons=256, force_synthetic=True)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=256,
        num_motor=192,
        num_gaba_safety=64,
        num_optic=512,
        num_multimodal=2048,
        device=torch.device("cpu"),
    )
    mind = SemanticMind(graph, concepts=["HOLA", "SI", "NO"], assembly_size=64, wire_synapses=False)
    assert mind.select_dialogue_response("QUE VES", optic_hz=18.0) == ["VEO", "MOVIMIENTO", "Y", "FORMAS", "EN", "LA", "CAMARA"]
    assert mind.select_dialogue_response("QUE VES", optic_hz=2.0, vis_salience=0.05) == ["TODO", "ESTA", "TRANQUILO", "EN", "LA", "CAMARA"]
    assert mind.select_dialogue_response("CALLATE") is None


def test_human_developmental_speech_stages(tmp_path: pathlib.Path) -> None:
    bundle = load_or_build_connectome(tmp_path / "fly.pt", num_neurons=256, force_synthetic=True)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=256,
        num_motor=192,
        num_gaba_safety=64,
        num_optic=512,
        num_multimodal=4096,
        device=torch.device("cpu"),
    )
    mind = SemanticMind(graph, concepts=["HOLA", "SI", "NO", "AGUA", "LUZ"], assembly_size=64, wire_synapses=False)
    assert mind.developmental_stage == 1 and mind.developmental_stage_name == "BABBLING"
    assert len(mind.generate_developmental_response()) == 2  # e.g. ["MA", "MA"]

    mind.advance_development(10.0)
    assert mind.developmental_stage == 2 and mind.developmental_stage_name == "IMITATION"
    assert len(mind.generate_developmental_response("HOLA")) == 1

    mind.advance_development(10.0)
    assert mind.developmental_stage == 3 and mind.developmental_stage_name == "TELEGRAPHIC"
    assert len(mind.generate_developmental_response("HOLA")) == 2

    mind.advance_development(12.0)
    assert mind.developmental_stage == 4 and mind.developmental_stage_name == "CONVERSATIONAL"
    assert mind.generate_developmental_response("HOLA") == ["HOLA", "AMIGO", "COMO", "ESTAS"]
