"""Tests for pure-SNN visual reading and 28-pool character-by-character writing."""

from __future__ import annotations

import pathlib

import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain
from data.download_connectome import load_or_build_connectome
from sensory_motor.motor_keyboard import (
    CHAR_VOCAB,
    MotorKeyboard,
    ReadWriteSynfireCortex,
    text_to_char_indices,
)
from sensory_motor.retina import RetinaTransducer
from train_read_write import _read_pixels_through_snn, type_response_through_snn


def test_motor_keyboard_28_pools_and_char_wta(tmp_path: pathlib.Path) -> None:
    assert len(CHAR_VOCAB) == 28
    seq = text_to_char_indices("HOLA")
    assert len(seq) == 5  # H, O, L, A, <END>

    bundle = load_or_build_connectome(tmp_path / "fly.pt", num_neurons=256, force_synthetic=True)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=256,
        num_motor=224,
        num_gaba_safety=64,
        num_optic=512,
        num_multimodal=1024,
        device=torch.device("cpu"),
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=2.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
    kb = MotorKeyboard(graph.regions.vocal_motor, dt_ms=4.0, char_step_ms=40.0)
    rw = ReadWriteSynfireCortex(multi_size=1024, concepts=["HOLA", "HOLA AMIGO"])
    rw.train_association("HOLA", "HOLA AMIGO")
    rw.train_character_chain("HOLA AMIGO", "HOLA AMIGO")

    typed, risk = type_response_through_snn(graph, lif, gaba, kb, rw, "HOLA AMIGO")
    assert typed == "HOLA AMIGO"
    assert risk < 0.15


def test_visual_pixel_reading_and_qa_typing(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(42)
    bundle = load_or_build_connectome(tmp_path / "fly.pt", num_neurons=256, force_synthetic=True)
    graph = build_unified_brain(
        connectome_bundle=bundle,
        num_cochlea=64,
        num_cortex=256,
        num_motor=224,
        num_gaba_safety=64,
        num_optic=4096,
        num_multimodal=2048,
        device=torch.device("cpu"),
    )
    lif = UnifiedLIFPopulation(graph.num_neurons, device=torch.device("cpu"), config=LIFConfig(dt_ms=2.0))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
    retina = RetinaTransducer(graph.regions.optic_lobe, device=torch.device("cpu"), use_camera=False)
    kb = MotorKeyboard(graph.regions.vocal_motor, dt_ms=4.0, char_step_ms=40.0)

    rw = ReadWriteSynfireCortex(multi_size=2048, concepts=["HOLA", "COMO ESTAS", "HOLA AMIGO", "ESTOY BIEN"])
    cached = {}
    for p in ("HOLA", "COMO ESTAS"):
        m_spk, o_hz, _ = _read_pixels_through_snn(graph, lif, gaba, retina, p)
        assert o_hz > 1.0
        cached[p] = m_spk
    for _ in range(6):
        for p, m_spk in cached.items():
            rw.train_visual_concept(m_spk, p, lr=0.15)
    rw.train_association("HOLA", "HOLA AMIGO")
    rw.train_character_chain("HOLA AMIGO", "HOLA AMIGO")

    m_spk, _, _ = _read_pixels_through_snn(graph, lif, gaba, retina, "HOLA")
    pred_c, conf = rw.decode_visual_concept(m_spk)
    assert pred_c == "HOLA" and conf > 0.60
    reply_c = rw.predict_reply_concept(pred_c)
    assert reply_c == "HOLA AMIGO"
    lif.rate_hz.zero_()
    gaba_type = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=2.0))
    typed, _ = type_response_through_snn(graph, lif, gaba_type, kb, rw, reply_c)
    assert typed == "HOLA AMIGO"
