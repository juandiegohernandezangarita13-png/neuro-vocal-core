"""Electrophysiological circuit testbench & synaptic connectome tracer (`neuro_lab.py`).

Tests and consolidates every grafted human-like auditory/speech neural circuit
on the Drosophila SNN connectome stage-by-stage with ZERO canned text templates:
- Stage 1: Ear (`cochlea_input`) -> `auditory_cortex_a1` -> `wernicke_area`
  (propagation latency, A1 tonotopic selectivity, emergent Wernicke attractors)
- Stage 2: `wernicke_area` <-> `arcuate_fasciculus` <-> `broca_area`
  (cross-tract potentiation ΔW > 0, top potentiated synapse IDs, efference copy)
- Stage 3: `broca_area` -> `motor_cortex_m1` -> Physical LF `vocal_tract`
  (silent at rest/inhibited, dynamic acoustic output purely from motor spikes)
- Connectome Persistence: writes active tracts, weight deltas, and top potentiated
  neuron IDs directly into `checkpoints/brain_anatomical_v1.safetensors`.
"""

from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import ANATOMICAL_TRACTS, UnifiedBrainGraph, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, read_checkpoint_metadata, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import VocalTractSynthesizer


def make_pure_tone(
    freq_hz: float,
    duration_s: float,
    sample_rate: int = 16000,
    amp: float = 0.55,
) -> np.ndarray:
    n = max(16, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float64) / sample_rate
    ramp = min(n // 8, int(0.008 * sample_rate))
    env = np.ones(n, dtype=np.float64)
    if ramp > 0:
        env[:ramp] = np.linspace(0.0, 1.0, ramp)
        env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    sig = amp * env * np.sin(2.0 * np.pi * float(freq_hz) * t)
    return sig.astype(np.float32)


def make_complex_formant_sound(
    f0_hz: float,
    f1_hz: float,
    f2_hz: float,
    f3_hz: float,
    duration_s: float,
    sample_rate: int = 16000,
    ramp_ms: float = 25.0,
) -> np.ndarray:
    """Synthesize a pure acoustic formant harmonic signal via digital bandpass resonators."""
    n = max(16, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float64) / sample_rate
    src = np.zeros(n, dtype=np.float64)
    for k in range(1, 16):
        if k * f0_hz >= 0.45 * sample_rate:
            break
        src += (1.0 / (k ** 1.1)) * np.sin(2.0 * np.pi * k * f0_hz * t)

    def _bp(freq: float, bw: float) -> Tuple[np.ndarray, np.ndarray]:
        r = np.exp(-np.pi * bw / sample_rate)
        th = 2.0 * np.pi * freq / sample_rate
        g = 1.0 - r
        return np.array([g, 0.0, -g * r]), np.array([1.0, -2.0 * r * np.cos(th), r * r])

    b1, a1 = _bp(f1_hz, 65.0)
    b2, a2 = _bp(f2_hz, 95.0)
    b3, a3 = _bp(f3_hz, 130.0)
    out = signal.lfilter(b1, a1, src) + 0.9 * signal.lfilter(b2, a2, src) + 0.6 * signal.lfilter(b3, a3, src)
    ramp = min(n // 3, int((ramp_ms / 1000.0) * sample_rate))
    env = np.ones(n, dtype=np.float64)
    if ramp > 0:
        env[:ramp] = np.linspace(0.0, 1.0, ramp)
        env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    out *= env
    peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
    if peak > 1e-6:
        out = out * (0.55 / peak)
    return out.astype(np.float32)


def load_speech_segment(
    wav_path: pathlib.Path,
    duration_s: float = 0.24,
    sample_rate: int = 16000,
) -> Optional[np.ndarray]:
    """Load highest-energy voiced segment from a WAV file (pure acoustic waveform)."""
    if not wav_path.exists():
        return None
    try:
        sr, data = wavfile.read(wav_path)
    except Exception:
        return None
    if data.ndim > 1:
        data = data.mean(axis=1)
    arr = data.astype(np.float32)
    if np.issubdtype(data.dtype, np.integer):
        arr /= float(np.iinfo(data.dtype).max)
    if sr != sample_rate and arr.size > 0:
        n_out = max(1, int(round(arr.size * sample_rate / sr)))
        arr = np.interp(
            np.linspace(0, arr.size - 1, num=n_out, dtype=np.float32),
            np.arange(arr.size, dtype=np.float32),
            arr,
        ).astype(np.float32)
    n_seg = int(round(duration_s * sample_rate))
    if arr.size <= n_seg:
        return arr
    # Pick loudest speech window
    win = max(1, n_seg // 4)
    best_s = 0
    best_e = -1.0
    for s in range(0, arr.size - n_seg, win):
        e = float(np.sqrt(np.mean(arr[s : s + n_seg] ** 2)))
        if e > best_e:
            best_e = e
            best_s = s
    seg = arr[best_s : best_s + n_seg].copy()
    ramp = min(seg.size // 4, int(0.025 * sample_rate))
    if ramp > 0:
        seg[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        seg[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
    peak = float(np.max(np.abs(seg)))
    if peak > 1e-6:
        seg = (seg * (0.55 / peak)).astype(np.float32)
    return seg


def _make_rust_backend(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    gaba: GABASafetyCircuit,
    use_rust: bool = True,
) -> Optional[RustSNNBackend]:
    if use_rust and RUST_AVAILABLE and graph.device.type == "cpu":
        return RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba)
    return None


def _reset_transient_dynamics(
    lif: UnifiedLIFPopulation,
    gaba: GABASafetyCircuit,
    cochlea: Optional[CochleaTransducer] = None,
    vocal: Optional[VocalTractSynthesizer] = None,
    desync_v: bool = False,
    rust_backend: Optional[RustSNNBackend] = None,
) -> None:
    """Clear membrane/filter transients between probes while keeping all synaptic weights."""
    if desync_v:
        lif.v.uniform_(-0.22, 0.08)
    else:
        lif.v.fill_(lif.cfg.v_rest)
    lif.i_syn.zero_()
    lif.refrac_ms.zero_()
    lif.spikes.zero_()
    gaba.gaba_shunt = 0.0
    gaba.seizure_risk = 0.0
    if rust_backend is not None:
        rust_backend.sync_transient_to_rust()
    if cochlea is not None:
        cochlea.filterbank.states.fill(0.0)
        cochlea.prev_compressed.fill(0.0)
        cochlea.last_band_energy.fill(0.0)
    if vocal is not None:
        vocal.reset_state()


def _step_1ms(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    gaba: GABASafetyCircuit,
    i_ext: torch.Tensor,
    rust_backend: Optional[RustSNNBackend] = None,
) -> torch.Tensor:
    if rust_backend is not None:
        rust_backend.step_substeps(1, i_ext, apply_plasticity=True)
        return lif.spikes
    i_syn = graph.propagate_spikes(lif.spikes)
    shunt = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
    sp = lif.step(
        i_syn_input=i_syn,
        i_ext=i_ext,
        gaba_shunt=shunt,
        ach_gain=rstdp.acetylcholine,
    )
    rstdp.step(graph, sp)
    return sp


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


@dataclass
class Stage1Result:
    cochlea_latency_ms: int
    a1_latency_ms: int
    wernicke_latency_ms: int
    peak_col_low: int
    peak_col_high: int
    low_selectivity: float
    high_selectivity: float
    tone_cosine_sim: float
    wernicke_within_sim: float
    wernicke_between_sim: float
    wernicke_reverb_spikes: int
    live_mic_rates_hz: Optional[Dict[str, float]] = None
    tract_stats: Dict[str, Dict[str, object]] = field(default_factory=dict)
    max_seizure_risk: float = 0.0
    passed: bool = False


@dataclass
class Stage2Result:
    wernicke_latency_ms: int
    arcuate_latency_ms: int
    broca_latency_ms: int
    wernicke_rate_hz: float
    arcuate_rate_hz: float
    broca_rate_hz: float
    efference_rate_hz: float
    tract_stats: Dict[str, Dict[str, object]] = field(default_factory=dict)
    max_seizure_risk: float = 0.0
    passed: bool = False


@dataclass
class Stage3Result:
    silent_m1_hz: float
    silent_rms: float
    silent_max_voicing: float
    active_m1_hz: float
    broca_stage_rates_hz: List[float]
    vocal_rms: float
    vocal_max_voicing: float
    f0_min_hz: float
    f0_max_hz: float
    f1_std_hz: float
    f2_std_hz: float
    f3_std_hz: float
    post_silence_voicing: float
    tract_stats: Dict[str, Dict[str, object]] = field(default_factory=dict)
    max_seizure_risk: float = 0.0
    passed: bool = False


@torch.no_grad()
def run_stage1_auditory_pathway(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    gaba: GABASafetyCircuit,
    cochlea: CochleaTransducer,
    live_mic: bool = False,
    use_rust: bool = True,
) -> Stage1Result:
    """Stage 1 Electrophysiology: Ear -> A1 -> Wernicke latency, tonotopy & attractors."""
    device = graph.device
    rust_backend = _make_rust_backend(graph, lif, rstdp, gaba, use_rust=use_rust)
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    sr = cochlea.sample_rate
    blk_samps = int(round(sr * 0.001))  # 1 ms = 16 samples
    max_risk = 0.0

    # --- 1A. Causal Propagation Latency (Cochlea -> A1 -> Wernicke) ---
    _reset_transient_dynamics(lif, gaba, cochlea, rust_backend=rust_backend)
    saved_noise = lif.cfg.noise_std
    lif.cfg.noise_std = 0.0
    if rust_backend is not None:
        rust_backend.engine.set_noise_std(0.0)
    stim_onset = make_complex_formant_sound(140.0, 750.0, 1200.0, 2500.0, 0.06, sample_rate=sr, ramp_ms=10.0)

    coch_lat, a1_lat, wern_lat = -1, -1, -1
    min_sp = 2 if (graph.regions.auditory_cortex_a1.stop - graph.regions.auditory_cortex_a1.start) <= 256 else 3
    for t_ms in range(60):
        blk = stim_onset[t_ms * blk_samps : (t_ms + 1) * blk_samps]
        i_ext.zero_()
        _, sal = cochlea.step(1.0, float(t_ms), i_ext, external_audio=blk)
        if rust_backend is not None:
            rust_backend.boost_acetylcholine(sal)
        else:
            rstdp.boost_acetylcholine(sal)
        sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
        max_risk = max(max_risk, gaba.seizure_risk)
        if coch_lat < 0 and int(sp[graph.regions.cochlea_input].sum().item()) >= 1:
            coch_lat = t_ms
        if a1_lat < 0 and int(sp[graph.regions.auditory_cortex_a1].sum().item()) >= min_sp:
            a1_lat = t_ms
        if wern_lat < 0 and int(sp[graph.regions.wernicke_area].sum().item()) >= min_sp:
            wern_lat = t_ms

    # --- 1B. A1 Tonotopic Selectivity (440 Hz vs 2400 Hz) ---
    a1_s = graph.regions.auditory_cortex_a1.start
    a1_e = graph.regions.auditory_cortex_a1.stop
    n_a1_exc = max(64, int(round((a1_e - a1_s) * 0.80)))
    n_a1_exc = min(n_a1_exc, a1_e - a1_s)

    def _probe_a1_columns(freq_hz: float) -> np.ndarray:
        _reset_transient_dynamics(lif, gaba, cochlea, rust_backend=rust_backend)
        tone = make_pure_tone(freq_hz, 0.08, sample_rate=sr)
        col_edges = np.linspace(0, n_a1_exc, 65, dtype=int)
        counts = np.zeros(64, dtype=np.float32)
        for t_ms in range(80):
            blk = tone[t_ms * blk_samps : (t_ms + 1) * blk_samps]
            i_ext.zero_()
            cochlea.step(1.0, float(t_ms), i_ext, external_audio=blk)
            sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
            a1_sp = sp[a1_s : a1_s + n_a1_exc].detach().cpu().numpy()
            for c in range(64):
                counts[c] += float(a1_sp[col_edges[c] : col_edges[c + 1]].sum())
        return counts

    prof_low = _probe_a1_columns(440.0)
    prof_high = _probe_a1_columns(2400.0)
    lif.cfg.noise_std = saved_noise
    if rust_backend is not None:
        rust_backend.engine.set_noise_std(saved_noise)

    peak_col_low = int(np.argmax(prof_low))
    peak_col_high = int(np.argmax(prof_high))

    def _selectivity(prof: np.ndarray, peak_c: int) -> float:
        mask = np.abs(np.arange(len(prof)) - peak_c) > 4
        other_mean = float(np.mean(prof[mask])) if mask.any() else 0.0
        local_peak = float(np.max(prof[max(0, peak_c - 1) : min(len(prof), peak_c + 2)]))
        return local_peak / max(0.05, other_mean)

    low_sel = _selectivity(prof_low, peak_col_low)
    high_sel = _selectivity(prof_high, peak_col_high)
    tone_cos = _cosine(prof_low, prof_high)

    # --- 1C. Emergent Wernicke Attractors & Synaptic Consolidation ---
    if rust_backend is not None:
        rust_backend.sync_to_python()
    w_before = graph.snapshot_weights()
    s1 = make_complex_formant_sound(135.0, 760.0, 1180.0, 2550.0, 0.10, sample_rate=sr)
    s2 = make_complex_formant_sound(195.0, 310.0, 2320.0, 3050.0, 0.10, sample_rate=sr)

    w_s, w_e = graph.regions.wernicke_area.start, graph.regions.wernicke_area.stop
    n_w_exc = min(w_e - w_s, max(8, int(round((w_e - w_s) * 0.80))))
    reverb_spikes = 0

    for ep in range(6):
        for sound in (s1, s2):
            _reset_transient_dynamics(lif, gaba, cochlea, rust_backend=rust_backend)
            for t_ms in range(100):
                blk = sound[t_ms * blk_samps : (t_ms + 1) * blk_samps]
                i_ext.zero_()
                _, sal = cochlea.step(1.0, float(t_ms), i_ext, external_audio=blk)
                if rust_backend is not None:
                    rust_backend.boost_acetylcholine(0.20 + 0.4 * sal)
                    if t_ms in (50, 95):
                        rust_backend.inject_reward(+0.22)
                else:
                    rstdp.boost_acetylcholine(0.20 + 0.4 * sal)
                    if t_ms in (50, 95):
                        rstdp.inject_reward(+0.22)
                sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
                max_risk = max(max_risk, gaba.seizure_risk)
            # 30ms silent post-stimulus reverberation
            for t_post in range(30):
                i_ext.zero_()
                if t_post == 15:
                    if rust_backend is not None:
                        rust_backend.inject_reward(+0.18)
                    else:
                        rstdp.inject_reward(+0.18)
                sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
                max_risk = max(max_risk, gaba.seizure_risk)
                if ep == 5:
                    reverb_spikes += int(sp[w_s : w_s + n_w_exc].sum().item())

    # Probe emergent Wernicke attractor discriminability & repeatability
    def _probe_wernicke(sound: np.ndarray) -> np.ndarray:
        _reset_transient_dynamics(lif, gaba, cochlea, rust_backend=rust_backend)
        saved_n = lif.cfg.noise_std
        lif.cfg.noise_std = 0.01
        if rust_backend is not None:
            rust_backend.engine.set_noise_std(0.01)
        acc = np.zeros(n_w_exc, dtype=np.float32)
        for t_ms in range(70):
            blk = sound[t_ms * blk_samps : (t_ms + 1) * blk_samps]
            i_ext.zero_()
            cochlea.step(1.0, float(t_ms), i_ext, external_audio=blk)
            sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
            acc += sp[w_s : w_s + n_w_exc].detach().cpu().numpy().astype(np.float32)
        lif.cfg.noise_std = saved_n
        if rust_backend is not None:
            rust_backend.engine.set_noise_std(saved_n)
        return acc

    w1a = _probe_wernicke(s1)
    w1b = _probe_wernicke(s1)
    w2a = _probe_wernicke(s2)
    w2b = _probe_wernicke(s2)

    within_sim = 0.5 * (_cosine(w1a, w1b) + _cosine(w2a, w2b))
    between_sim = 0.5 * (_cosine(w1a, w2a) + _cosine(w1b, w2b))
    if rust_backend is not None:
        rust_backend.sync_to_python()
    tract_stats = graph.measure_tract_plasticity(w_before, top_k=8)

    live_rates = None
    if live_mic and cochlea.mic_active:
        _reset_transient_dynamics(lif, gaba, cochlea, rust_backend=rust_backend)
        for t_ms in range(1000):
            i_ext.zero_()
            _, sal = cochlea.step(1.0, float(t_ms), i_ext)
            if rust_backend is not None:
                rust_backend.boost_acetylcholine(sal)
            else:
                rstdp.boost_acetylcholine(sal)
            _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
        if rust_backend is not None:
            rust_backend.sync_to_python()
        live_rates = {
            "cochlea_hz": float(lif.rate_hz[graph.regions.cochlea_input].mean().item()),
            "a1_hz": float(lif.rate_hz[graph.regions.auditory_cortex_a1].mean().item()),
            "wernicke_hz": float(lif.rate_hz[graph.regions.wernicke_area].mean().item()),
        }

    a1_w_dw = float(tract_stats.get("a1_to_wernicke", {}).get("sum_positive_dw", 0.0))
    w_rec_dw = float(tract_stats.get("wernicke_recurrent", {}).get("sum_positive_dw", 0.0))

    passed = (
        0 <= coch_lat < a1_lat <= wern_lat < 50
        and peak_col_low < peak_col_high
        and low_sel > 2.0
        and high_sel > 2.0
        and tone_cos < 0.40
        and within_sim > between_sim + 0.08
        and within_sim > 0.50
        and a1_w_dw > 0.0
        and w_rec_dw > 0.0
        and max_risk < 0.15
    )

    return Stage1Result(
        cochlea_latency_ms=coch_lat,
        a1_latency_ms=a1_lat,
        wernicke_latency_ms=wern_lat,
        peak_col_low=peak_col_low,
        peak_col_high=peak_col_high,
        low_selectivity=low_sel,
        high_selectivity=high_sel,
        tone_cosine_sim=tone_cos,
        wernicke_within_sim=within_sim,
        wernicke_between_sim=between_sim,
        wernicke_reverb_spikes=reverb_spikes,
        live_mic_rates_hz=live_rates,
        tract_stats=tract_stats,
        max_seizure_risk=max_risk,
        passed=passed,
    )


@torch.no_grad()
def run_stage2_arcuate_pathway(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    gaba: GABASafetyCircuit,
    cochlea: CochleaTransducer,
    use_rust: bool = True,
) -> Stage2Result:
    """Stage 2 Electrophysiology: Wernicke -> Arcuate Fasciculus -> Broca coupling & LTP."""
    device = graph.device
    rust_backend = _make_rust_backend(graph, lif, rstdp, gaba, use_rust=use_rust)
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    sr = cochlea.sample_rate
    blk_samps = int(round(sr * 0.001))
    max_risk = 0.0

    # 2A. Causal cross-tract onset latency (Wernicke -> Arcuate fwd -> Broca)
    _reset_transient_dynamics(lif, gaba, cochlea, rust_backend=rust_backend)
    saved_noise = lif.cfg.noise_std
    lif.cfg.noise_std = 0.0
    if rust_backend is not None:
        rust_backend.engine.set_noise_std(0.0)
    stim = make_complex_formant_sound(145.0, 720.0, 1250.0, 2550.0, 0.09, sample_rate=sr, ramp_ms=25.0)

    w_lat, arc_lat, br_lat = -1, -1, -1
    arc_fwd = graph.regions.arcuate_forward
    for t_ms in range(90):
        blk = stim[t_ms * blk_samps : (t_ms + 1) * blk_samps]
        i_ext.zero_()
        _, sal = cochlea.step(1.0, float(t_ms), i_ext, external_audio=blk)
        if rust_backend is not None:
            rust_backend.boost_acetylcholine(0.20 + 0.4 * sal)
        else:
            rstdp.boost_acetylcholine(0.20 + 0.4 * sal)
        sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
        max_risk = max(max_risk, gaba.seizure_risk)
        if w_lat < 0 and int(sp[graph.regions.wernicke_area].sum().item()) >= 2:
            w_lat = t_ms
        if arc_lat < 0 and int(sp[arc_fwd].sum().item()) >= 1:
            arc_lat = t_ms
        if br_lat < 0 and int(sp[graph.regions.broca_area].sum().item()) >= 1:
            br_lat = t_ms
    lif.cfg.noise_std = saved_noise
    if rust_backend is not None:
        rust_backend.engine.set_noise_std(saved_noise)
        rust_backend.sync_to_python()

    # 2B. Auditory-Motor Mirroring Consolidation via Three-Factor R-STDP
    w_before = graph.snapshot_weights()
    s1 = make_complex_formant_sound(135.0, 760.0, 1180.0, 2550.0, 0.12, sample_rate=sr)
    s2 = make_complex_formant_sound(195.0, 310.0, 2320.0, 3050.0, 0.12, sample_rate=sr)
    speech_clip = load_speech_segment(pathlib.Path("media/phonetic_vowels_es.wav"), duration_s=0.12, sample_rate=sr)
    stim_list = [s1, s2] + ([speech_clip] if speech_clip is not None else [s1])

    w_sp_total = 0
    arc_sp_total = 0
    broca_sp_total = 0
    eff_sp_total = 0
    total_ms = 0

    fly_s, fly_e = graph.regions.drosophila_core.start, graph.regions.drosophila_core.stop
    # Higher-order Drosophila neuropils (Mushroom Bodies, Central Complex, SEZ) = last 34%
    dros_higher = slice(fly_s + int(0.66 * (fly_e - fly_s)), fly_e)
    dros_het = torch.empty(dros_higher.stop - dros_higher.start, device=device).uniform_(0.5, 1.2)

    for trial in range(8):
        sound = stim_list[trial % len(stim_list)]
        _reset_transient_dynamics(lif, gaba, cochlea, desync_v=True, rust_backend=rust_backend)
        w_tr, a_tr, b_tr = 0, 0, 0
        for t_ms in range(120):
            blk = sound[t_ms * blk_samps : (t_ms + 1) * blk_samps]
            i_ext.zero_()
            _, sal = cochlea.step(1.0, float(t_ms), i_ext, external_audio=blk)
            i_ext[dros_higher] += 0.028 * min(1.0, (t_ms + 1) / 15.0) * dros_het
            if rust_backend is not None:
                rust_backend.boost_acetylcholine(0.20 + 0.4 * sal)
            else:
                rstdp.boost_acetylcholine(0.20 + 0.4 * sal)
            sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
            max_risk = max(max_risk, gaba.seizure_risk)

            wc = int(sp[graph.regions.wernicke_area].sum().item())
            ac = int(sp[graph.regions.arcuate_fasciculus].sum().item())
            bc = int(sp[graph.regions.broca_area].sum().item())
            ec = int(sp[graph.regions.arcuate_efference].sum().item())
            w_tr += wc
            a_tr += ac
            b_tr += bc
            w_sp_total += wc
            arc_sp_total += ac
            broca_sp_total += bc
            eff_sp_total += ec
            total_ms += 1

            # Phasic Drosophila dopamine pulse when Wernicke-Arcuate-Broca co-activate
            if t_ms in (60, 115) and w_tr > 0 and a_tr > 0 and b_tr > 0:
                if rust_backend is not None:
                    rust_backend.inject_reward(+0.30)
                else:
                    rstdp.inject_reward(+0.30)

    if rust_backend is not None:
        rust_backend.sync_to_python()
    tract_stats = graph.measure_tract_plasticity(w_before, top_k=10)
    sec = total_ms / 1000.0
    n_w = max(1, graph.regions.wernicke_area.stop - graph.regions.wernicke_area.start)
    n_arc = max(1, graph.regions.arcuate_fasciculus.stop - graph.regions.arcuate_fasciculus.start)
    n_br = max(1, graph.regions.broca_area.stop - graph.regions.broca_area.start)
    n_eff = max(1, graph.regions.arcuate_efference.stop - graph.regions.arcuate_efference.start)

    w_to_arc = tract_stats.get("wernicke_to_arcuate", {})
    arc_to_br = tract_stats.get("arcuate_to_broca", {})
    br_to_arc = tract_stats.get("broca_to_arcuate", {})
    arc_to_w = tract_stats.get("arcuate_to_wernicke", {})

    passed = (
        0 <= w_lat <= arc_lat <= br_lat < 80
        and float(w_to_arc.get("sum_positive_dw", 0.0)) > 0.0
        and int(w_to_arc.get("potentiated_count", 0)) > 0
        and float(arc_to_br.get("sum_positive_dw", 0.0)) > 0.0
        and int(arc_to_br.get("potentiated_count", 0)) > 0
        and (float(br_to_arc.get("sum_positive_dw", 0.0)) > 0.0 or float(arc_to_w.get("sum_positive_dw", 0.0)) > 0.0)
        and max_risk < 0.15
    )

    return Stage2Result(
        wernicke_latency_ms=w_lat,
        arcuate_latency_ms=arc_lat,
        broca_latency_ms=br_lat,
        wernicke_rate_hz=w_sp_total / (n_w * sec),
        arcuate_rate_hz=arc_sp_total / (n_arc * sec),
        broca_rate_hz=broca_sp_total / (n_br * sec),
        efference_rate_hz=eff_sp_total / (n_eff * sec),
        tract_stats=tract_stats,
        max_seizure_risk=max_risk,
        passed=passed,
    )


@torch.no_grad()
def run_stage3_motor_vocalization(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    gaba: GABASafetyCircuit,
    vocal_tract: VocalTractSynthesizer,
    export_wav: Optional[pathlib.Path] = None,
    use_rust: bool = True,
) -> Stage3Result:
    """Stage 3 Electrophysiology: Broca -> M1 -> Physical LF Vocal Tract & silence gating."""
    device = graph.device
    rust_backend = _make_rust_backend(graph, lif, rstdp, gaba, use_rust=use_rust)
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    m1_slice = graph.regions.motor_cortex_m1
    n_m1 = max(1, m1_slice.stop - m1_slice.start)

    # 3A. Unstimulated & Inhibited Silence Check
    _reset_transient_dynamics(lif, gaba, vocal=vocal_tract, rust_backend=rust_backend)
    silent_audio: List[np.ndarray] = []
    silent_m1_spikes = 0
    silent_max_v = 0.0

    for t_ms in range(160):
        i_ext.zero_()
        if t_ms >= 100:
            # Explicit GABAergic inhibition test
            i_ext[graph.regions.broca_area] = -0.5
            i_ext[m1_slice] = -0.5
        sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
        silent_m1_spikes += int(sp[m1_slice].sum().item())
        aud, st = vocal_tract.step(sp, dt_ms=1.0, enqueue_speaker=False)
        silent_audio.append(aud)
        silent_max_v = max(silent_max_v, st.voicing)

    silent_cat = np.concatenate(silent_audio)
    silent_rms = float(np.sqrt(np.mean(silent_cat * silent_cat))) if silent_cat.size > 0 else 0.0
    silent_m1_hz = silent_m1_spikes / (n_m1 * 0.160)

    # 3B. Broca Motor Sequence -> M1 -> Vocal Tract (zero direct i_ext on M1!)
    _reset_transient_dynamics(lif, gaba, vocal=vocal_tract, desync_v=True, rust_backend=rust_backend)
    if rust_backend is not None:
        rust_backend.sync_to_python()
    w_before = graph.snapshot_weights()
    broca_stages = graph.get_broca_stage_slices(8)
    stage_spikes = np.zeros(8, dtype=np.float64)

    active_audio: List[np.ndarray] = []
    active_m1_spikes = 0
    max_risk = 0.0
    max_voicing = 0.0
    f0_vals: List[float] = []
    f1_vals: List[float] = []
    f2_vals: List[float] = []
    f3_vals: List[float] = []
    post_voicings: List[float] = []

    fly_s, fly_e = graph.regions.drosophila_core.start, graph.regions.drosophila_core.stop
    dros_higher = slice(fly_s + int(0.66 * (fly_e - fly_s)), fly_e)
    dros_het = torch.empty(dros_higher.stop - dros_higher.start, device=device).uniform_(0.6, 1.3)
    broca_het = torch.empty(
        graph.regions.broca_area.stop - graph.regions.broca_area.start, device=device
    ).uniform_(0.6, 1.3)

    for t_ms in range(420):
        i_ext.zero_()
        if t_ms < 280:
            # Smooth-ramped, heterogeneous cognitive drive prevents step-function synchrony
            ramp = min(1.0, (t_ms + 1) / 30.0)
            i_ext[dros_higher] += 0.075 * ramp * dros_het
            i_ext[graph.regions.broca_area] += 0.095 * ramp * broca_het
            if t_ms < 50:
                i_ext[broca_stages[0]] += 0.24 * ramp
        sp = _step_1ms(graph, lif, rstdp, gaba, i_ext, rust_backend=rust_backend)
        max_risk = max(max_risk, gaba.seizure_risk)

        aud, st = vocal_tract.step(
            sp,
            dt_ms=1.0,
            cpg_spikes=sp[graph.regions.drosophila_core],
            enqueue_speaker=False,
        )
        active_audio.append(aud)

        if t_ms < 280:
            active_m1_spikes += int(sp[m1_slice].sum().item())
            for k, st_sl in enumerate(broca_stages):
                stage_spikes[k] += float(sp[st_sl].sum().item())
            max_voicing = max(max_voicing, st.voicing)
            if t_ms >= 40 and st.voicing >= 0.08:
                f0_vals.append(st.f0_hz)
                f1_vals.append(st.f1_hz)
                f2_vals.append(st.f2_hz)
                f3_vals.append(st.f3_hz)
                if t_ms in (80, 140, 200, 260):
                    if rust_backend is not None:
                        rust_backend.inject_reward(+0.30)
                    else:
                        rstdp.inject_reward(+0.30)
        elif t_ms >= 380:
            post_voicings.append(st.voicing)

    active_m1_hz = active_m1_spikes / (n_m1 * 0.280)
    broca_stage_rates_hz = [
        float(stage_spikes[k] / (max(1, broca_stages[k].stop - broca_stages[k].start) * 0.280))
        for k in range(8)
    ]

    active_cat = np.concatenate(active_audio[:280])
    vocal_rms = float(np.sqrt(np.mean(active_cat * active_cat))) if active_cat.size > 0 else 0.0
    f0_min = float(min(f0_vals)) if f0_vals else 150.0
    f0_max = float(max(f0_vals)) if f0_vals else 150.0
    f1_std = float(np.std(f1_vals)) if len(f1_vals) > 2 else 0.0
    f2_std = float(np.std(f2_vals)) if len(f2_vals) > 2 else 0.0
    f3_std = float(np.std(f3_vals)) if len(f3_vals) > 2 else 0.0
    post_silence_voicing = float(np.mean(post_voicings)) if post_voicings else 0.0

    if rust_backend is not None:
        rust_backend.sync_to_python()
    tract_stats = graph.measure_tract_plasticity(w_before, top_k=10)
    b_to_m1 = tract_stats.get("broca_to_m1", {})

    if export_wav is not None:
        export_wav.parent.mkdir(parents=True, exist_ok=True)
        full_wav = np.concatenate(active_audio)
        peak = float(np.max(np.abs(full_wav))) if full_wav.size > 0 else 0.0
        if peak > 1e-6:
            full_wav = full_wav * (0.707 / peak)
        wavfile.write(export_wav, vocal_tract.sample_rate, (full_wav * 32767.0).astype(np.int16))

    passed = (
        silent_m1_hz < 5.0
        and silent_rms == 0.0
        and silent_max_v == 0.0
        and active_m1_hz > 15.0
        and vocal_rms > 0.03
        and max_voicing > 0.20
        and (f1_std > 5.0 or f2_std > 15.0)
        and float(b_to_m1.get("sum_positive_dw", 0.0)) > 0.0
        and int(b_to_m1.get("potentiated_count", 0)) > 0
        and max_risk < 0.15
    )

    return Stage3Result(
        silent_m1_hz=silent_m1_hz,
        silent_rms=silent_rms,
        silent_max_voicing=silent_max_v,
        active_m1_hz=active_m1_hz,
        broca_stage_rates_hz=broca_stage_rates_hz,
        vocal_rms=vocal_rms,
        vocal_max_voicing=max_voicing,
        f0_min_hz=f0_min,
        f0_max_hz=f0_max,
        f1_std_hz=f1_std,
        f2_std_hz=f2_std,
        f3_std_hz=f3_std,
        post_silence_voicing=post_silence_voicing,
        tract_stats=tract_stats,
        max_seizure_risk=max_risk,
        passed=passed,
    )


def _print_tract_trace(title: str, tract_stats: Dict[str, Dict[str, object]], focus_tracts: Tuple[str, ...]) -> None:
    print(f"  {title}:")
    for t_name in focus_tracts:
        info = tract_stats.get(t_name)
        if not info:
            continue
        print(
            f"    - {t_name:<22s} | syn={info['num_synapses']:6d} | "
            f"+LTP={info['potentiated_count']:4d} | -LTD={info['depressed_count']:4d} | "
            f"sum(+ΔW)={info['sum_positive_dw']:+.4f} | max(ΔW)={info['max_dw']:+.5f}"
        )
        top_syns = info.get("top_synapses", [])[:3]
        for s in top_syns:
            print(
                f"        synapse pre={s['pre']:5d} -> post={s['post']:5d} | "
                f"w: {s['w_before']:+.4f} -> {s['w_after']:+.4f} (ΔW={s['dw']:+.5f})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Neurophysiology & Synaptic Connectome Testbench")
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_anatomical_v1.safetensors"),
        help="Encrypted anatomical checkpoint output path",
    )
    parser.add_argument("--resume", action="store_true", help="Load existing checkpoint instead of rebuilding fresh")
    parser.add_argument("--fly-neurons", type=int, default=2048, help="Drosophila core neuron count")
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic Drosophila connectome")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3], help="Stages to run (1 2 3)")
    parser.add_argument("--live-mic", action="store_true", help="Also run 1.0s live microphone stimulation in Stage 1")
    parser.add_argument("--export-wav", type=pathlib.Path, default=None, help="Export Stage 3 vocalization WAV")
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--no-rust", action="store_true", help="Disable neuro_rust_core and run PyTorch")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    torch.manual_seed(42)
    np.random.seed(42)

    dt_ms = 1.0
    if args.resume and args.checkpoint.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            args.checkpoint, device=device, passphrase=args.passphrase, dt_ms=dt_ms
        )
        print(f"[NeuroLab] Resumed checkpoint: {args.checkpoint} ({graph.num_neurons:,} neurons)")
    else:
        bundle = load_or_build_connectome(
            output_path=args.connectome,
            num_neurons=args.fly_neurons,
            force_synthetic=args.synthetic,
        )
        graph = build_unified_brain(
            connectome_bundle=bundle,
            num_cochlea=256,
            num_a1=1024,
            num_wernicke=1536,
            num_arcuate=512,
            num_broca=1024,
            num_motor=192,
            num_gaba_safety=128,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
        rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms, learning_rate=0.0009))
        sim_time_ms = 0.0

    initial_weights = graph.snapshot_weights()
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=args.live_mic)
    vocal_tract = VocalTractSynthesizer(graph.regions.motor_cortex_m1, dt_ms=dt_ms, use_speaker=False)

    print("=" * 78)
    print(f"NEURO-VOCAL CONNECTOME LAB | Neurons={graph.num_neurons:,} | Synapses={graph.num_synapses:,} | Device={device}")
    for r_name, r_sl in graph.regions.as_dict().items():
        print(f"  Region {r_name:<20s}: [{r_sl.start:5d}, {r_sl.stop:5d}) ({r_sl.stop - r_sl.start:4d} neurons)")
    print("=" * 78)

    stage_summaries: Dict[str, object] = {}
    all_ok = True

    try:
        use_rust = not args.no_rust
        if 1 in args.stages:
            st1 = run_stage1_auditory_pathway(
                graph, lif, rstdp, gaba, cochlea, live_mic=args.live_mic, use_rust=use_rust
            )
            status = "PASS" if st1.passed else "FAIL"
            all_ok = all_ok and st1.passed
            print(f"\n[STAGE 1: Ear -> A1 -> Wernicke] => {status}")
            print(
                f"  Latency: Cochlea={st1.cochlea_latency_ms}ms -> A1={st1.a1_latency_ms}ms -> "
                f"Wernicke={st1.wernicke_latency_ms}ms | SeizureRisk={st1.max_seizure_risk:.1%}"
            )
            print(
                f"  A1 Tonotopy: 440Hz_col={st1.peak_col_low} (sel={st1.low_selectivity:.2f}x) | "
                f"2400Hz_col={st1.peak_col_high} (sel={st1.high_selectivity:.2f}x) | "
                f"inter-tone cos={st1.tone_cosine_sim:.3f}"
            )
            print(
                f"  Wernicke Attractors: within_sim={st1.wernicke_within_sim:.3f} vs "
                f"between_sim={st1.wernicke_between_sim:.3f} | reverb_spikes={st1.wernicke_reverb_spikes}"
            )
            if st1.live_mic_rates_hz is not None:
                print(f"  Live Mic Pass: {st1.live_mic_rates_hz}")
            _print_tract_trace(
                "Synaptic Trace (Stage 1)",
                st1.tract_stats,
                ("cochlea_to_a1", "a1_to_wernicke", "wernicke_recurrent"),
            )
            stage_summaries["stage1"] = {
                "passed": st1.passed,
                "latencies_ms": [st1.cochlea_latency_ms, st1.a1_latency_ms, st1.wernicke_latency_ms],
                "tonotopy_cols": [st1.peak_col_low, st1.peak_col_high],
                "within_sim": round(st1.wernicke_within_sim, 4),
                "between_sim": round(st1.wernicke_between_sim, 4),
            }

        if 2 in args.stages:
            st2 = run_stage2_arcuate_pathway(graph, lif, rstdp, gaba, cochlea, use_rust=use_rust)
            status = "PASS" if st2.passed else "FAIL"
            all_ok = all_ok and st2.passed
            print(f"\n[STAGE 2: Wernicke <-> Arcuate Fasciculus <-> Broca] => {status}")
            print(
                f"  Latency: Wernicke={st2.wernicke_latency_ms}ms -> Arcuate_fwd={st2.arcuate_latency_ms}ms -> "
                f"Broca={st2.broca_latency_ms}ms | SeizureRisk={st2.max_seizure_risk:.1%}"
            )
            print(
                f"  Mirroring Rates: Wernicke={st2.wernicke_rate_hz:.1f}Hz | Arcuate={st2.arcuate_rate_hz:.1f}Hz | "
                f"Broca={st2.broca_rate_hz:.1f}Hz | Efference={st2.efference_rate_hz:.1f}Hz"
            )
            _print_tract_trace(
                "Synaptic Trace (Stage 2)",
                st2.tract_stats,
                ("wernicke_to_arcuate", "arcuate_to_broca", "broca_to_arcuate", "arcuate_to_wernicke"),
            )
            stage_summaries["stage2"] = {
                "passed": st2.passed,
                "latencies_ms": [st2.wernicke_latency_ms, st2.arcuate_latency_ms, st2.broca_latency_ms],
                "rates_hz": {
                    "wernicke": round(st2.wernicke_rate_hz, 2),
                    "arcuate": round(st2.arcuate_rate_hz, 2),
                    "broca": round(st2.broca_rate_hz, 2),
                    "efference": round(st2.efference_rate_hz, 2),
                },
            }

        if 3 in args.stages:
            st3 = run_stage3_motor_vocalization(
                graph, lif, rstdp, gaba, vocal_tract, export_wav=args.export_wav, use_rust=use_rust
            )
            status = "PASS" if st3.passed else "FAIL"
            all_ok = all_ok and st3.passed
            print(f"\n[STAGE 3: Broca -> M1 -> Physical Vocal Tract] => {status}")
            print(
                f"  Rest/Inhibited Silence: M1={st3.silent_m1_hz:.2f}Hz | RMS={st3.silent_rms:.6f} | "
                f"MaxVoicing={st3.silent_max_voicing:.4f}"
            )
            print(
                f"  Active Vocalization:    M1={st3.active_m1_hz:.2f}Hz | RMS={st3.vocal_rms:.4f} | "
                f"MaxVoicing={st3.vocal_max_voicing:.3f} | PostSilenceVoicing={st3.post_silence_voicing:.3f} | "
                f"SeizureRisk={st3.max_seizure_risk:.1%}"
            )
            print(
                f"  Formant Dynamics: F0=[{st3.f0_min_hz:.1f}..{st3.f0_max_hz:.1f}]Hz | "
                f"std(F1)={st3.f1_std_hz:.1f}Hz | std(F2)={st3.f2_std_hz:.1f}Hz | std(F3)={st3.f3_std_hz:.1f}Hz"
            )
            print(f"  Broca 8-Stage Rates (Hz): {[round(x, 1) for x in st3.broca_stage_rates_hz]}")
            _print_tract_trace(
                "Synaptic Trace (Stage 3)",
                st3.tract_stats,
                ("broca_recurrent", "broca_to_m1"),
            )
            stage_summaries["stage3"] = {
                "passed": st3.passed,
                "silent_m1_hz": round(st3.silent_m1_hz, 3),
                "silent_rms": round(st3.silent_rms, 6),
                "active_m1_hz": round(st3.active_m1_hz, 2),
                "vocal_rms": round(st3.vocal_rms, 4),
                "f1_std_hz": round(st3.f1_std_hz, 2),
                "f2_std_hz": round(st3.f2_std_hz, 2),
            }

        # Consolidate global synaptic connectome trace across all anatomical tracts
        full_trace = graph.measure_tract_plasticity(initial_weights, top_k=8)
        active_tracts = [
            name
            for name, _, _ in ANATOMICAL_TRACTS
            if name in full_trace and int(full_trace[name]["potentiated_count"]) > 0
        ]
        weight_deltas = {
            name: {
                "potentiated": int(info["potentiated_count"]),
                "sum_positive_dw": round(float(info["sum_positive_dw"]), 5),
                "mean_dw": round(float(info["mean_dw"]), 6),
                "max_dw": round(float(info["max_dw"]), 5),
            }
            for name, info in full_trace.items()
        }
        top_neurons = {
            name: {
                "pre_ids": info["top_pre_neurons"],
                "post_ids": info["top_post_neurons"],
            }
            for name, info in full_trace.items()
            if int(info["potentiated_count"]) > 0
        }

        connectome_trace = {
            "active_tracts": active_tracts,
            "weight_deltas": weight_deltas,
            "top_potentiated_neuron_ids": top_neurons,
            "stage_summaries": stage_summaries,
        }
        graph.connectome_trace = connectome_trace
        graph.baseline_weights = initial_weights

        save_encrypted_checkpoint(
            args.checkpoint,
            graph,
            lif,
            rstdp,
            sim_time_ms,
            args.passphrase,
            baseline_weights=initial_weights,
            connectome_trace=connectome_trace,
        )
        verified_meta = read_checkpoint_metadata(args.checkpoint, args.passphrase)

        print("\n" + "=" * 78)
        print(f"[PERSISTED CONNECTOME] -> {args.checkpoint}")
        print(f"  Active Consolidated Tracts ({len(verified_meta['connectome_trace']['active_tracts'])}): "
              f"{verified_meta['connectome_trace']['active_tracts']}")
        print(f"  Overall Status: {'ALL STAGES PASSED' if all_ok else 'SOME CHECKS FAILED'}")
        print("=" * 78)
    finally:
        cochlea.close()
        vocal_tract.close()


if __name__ == "__main__":
    main()
