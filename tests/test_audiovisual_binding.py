"""Tests for neuromorphic retina transduction and audio-visual R-STDP binding."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import build_unified_brain, expand_graph_with_vision
from data.download_connectome import generate_drosophila_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer, render_flashcard
from train_audiovisual import synthesize_word_audio


def test_retina_contrast_selectivity_blank_vs_letter() -> None:
    device = torch.device("cpu")
    retina = RetinaTransducer(slice(0, 1024), device=device, fovea_size=64, use_camera=False)
    lif = UnifiedLIFPopulation(1024, device=device, config=LIFConfig(dt_ms=1.0, noise_std=0.0))
    lif.rate_hz.zero_()

    # Blank white wall -> < 3 Hz
    blank = np.ones((64, 64), dtype=np.float32)
    i_ext = torch.zeros(1024, device=device)
    blank_spikes = 0
    for _ in range(150):
        i_ext.zero_()
        retina.step(i_ext, external_frame=blank)
        sp = lif.step(torch.zeros(1024, device=device), i_ext=i_ext)
        blank_spikes += int(sp.sum().item())
    blank_hz = blank_spikes / (1024 * 0.150)

    # High-contrast flashcard 'A' -> 10-35 Hz (stronger than blank)
    card_a = render_flashcard("A", size=64)
    lif_a = UnifiedLIFPopulation(1024, device=device, config=LIFConfig(dt_ms=1.0, noise_std=0.0))
    lif_a.rate_hz.zero_()
    card_spikes = 0
    for _ in range(150):
        i_ext.zero_()
        retina.step(i_ext, external_frame=card_a)
        sp = lif_a.step(torch.zeros(1024, device=device), i_ext=i_ext)
        card_spikes += int(sp.sum().item())
    card_hz = card_spikes / (1024 * 0.150)

    assert blank_hz < 3.0, f"Blank wall rate too high: {blank_hz:.2f}Hz"
    assert card_hz > blank_hz + 5.0, f"Card 'A' rate ({card_hz:.2f}Hz) should exceed blank ({blank_hz:.2f}Hz)"


def test_audiovisual_binding_and_7region_checkpoint(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(7)
    np.random.seed(7)
    device = torch.device("cpu")

    bundle = generate_drosophila_connectome(num_neurons=128, avg_degree=8, seed=7)
    base = build_unified_brain(
        bundle, num_cochlea=32, num_cortex=128, num_motor=32, num_gaba_safety=16, device=device, seed=7
    )
    graph = expand_graph_with_vision(base, num_optic=256, num_multimodal=128, seed=7)
    assert graph.num_neurons == 128 + 32 + 128 + 32 + 16 + 256 + 128

    lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0))
    rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=1.0, learning_rate=0.03))
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=1.0))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)

    # Track optic->multimodal & multimodal->motor weights
    o_s, o_e = graph.regions.optic_lobe.start, graph.regions.optic_lobe.stop
    m_s, m_e = graph.regions.multimodal_association.start, graph.regions.multimodal_association.stop
    v_s, v_e = graph.regions.vocal_motor.start, graph.regions.vocal_motor.stop
    av_mask = ((graph.pre_idx >= o_s) & (graph.pre_idx < o_e) & (graph.post_idx >= m_s) & (graph.post_idx < m_e)) | (
        (graph.pre_idx >= m_s) & (graph.pre_idx < m_e) & (graph.post_idx >= v_s) & (graph.post_idx < v_e)
    )
    w_before = graph.weights[av_mask].clone()

    card_a = render_flashcard("A", size=64)
    audio_a = synthesize_word_audio(135.0, 760.0, 760.0, 1180.0, 1180.0, 0.12)
    i_ext = torch.zeros(graph.num_neurons, device=device)

    # Pair visual 'A' + audio '/a/' with positive Dopamine (60 steps)
    for b in range(60):
        blk = audio_a[(b * 16) % (audio_a.size - 16) : ((b * 16) % (audio_a.size - 16)) + 16]
        i_ext.zero_()
        cochlea.step(1.0, float(b), i_ext, external_audio=blk)
        retina.step(i_ext, external_frame=card_a)
        i_ext[graph.regions.vocal_motor] += 0.25
        rstdp.inject_reward(+0.35)
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        sp = lif.step(graph.propagate_spikes(lif.spikes), i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
        rstdp.step(graph, sp)

    w_after = graph.weights[av_mask]
    assert not torch.allclose(w_before, w_after), "Audio-visual R-STDP should modify optic/multimodal/motor weights"

    # Visual-only probe: flashcard 'A' should drive higher vocal_motor rate than blank frame
    def probe_motor_rate(frame: np.ndarray) -> float:
        l_probe = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=1.0, noise_std=0.0))
        l_probe.rate_hz.zero_()
        motor_spikes = 0
        for _ in range(80):
            i_ext.zero_()
            retina.step(i_ext, external_frame=frame)
            sp = l_probe.step(graph.propagate_spikes(l_probe.spikes), i_ext=i_ext)
            motor_spikes += int(sp[graph.regions.vocal_motor].sum().item())
        return motor_spikes / (32 * 0.080)

    motor_blank = probe_motor_rate(np.ones((64, 64), dtype=np.float32))
    motor_card = probe_motor_rate(card_a)
    assert motor_card >= motor_blank

    # Encrypted 7-region checkpoint roundtrip
    ckpt = tmp_path / "av_v5.safetensors"
    save_encrypted_checkpoint(ckpt, graph, lif, rstdp, 50.0, passphrase="av-test-key")
    g2, l2, r2, t2 = load_encrypted_checkpoint(ckpt, device=device, passphrase="av-test-key")
    assert g2.num_neurons == graph.num_neurons
    assert g2.regions.optic_lobe == graph.regions.optic_lobe
    assert g2.regions.multimodal_association == graph.regions.multimodal_association
    assert torch.allclose(g2.weights, graph.weights)
