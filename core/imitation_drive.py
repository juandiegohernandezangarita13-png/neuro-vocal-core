"""Self-supervised mirror-neuron imitation loop (Listen -> Vocal Attempt -> +DA).

Purely biological two-phase micro-cycle per speech phrase without external text
labels or human keystrokes:
1. Listen & Imprint Phase: feeds speech audio through CochleaTransducer into the
   unified SNN, recording C_target(t) and priming the cortical reservoir.
2. Vocal Attempt & Intrinsic Dopamine Phase: lets vocal_motor + VocalTractSynthesizer
   produce a matching-duration vocal response, feeds it back through CochleaTransducer
   to capture C_self(t), computes spectral/formant + envelope similarity, and injects
   automatic Dopamine (+DA / -DA) into ThreeFactorRSTDP.
3. Periodic Structural Pruning: consolidates learned pathways every N chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.fftpack import dct

from core.physics import UnifiedLIFPopulation
from core.plasticity import ThreeFactorRSTDP
from core.safety_gaba import GABASafetyCircuit
from core.topology import UnifiedBrainGraph
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import VocalState, VocalTractSynthesizer


@dataclass
class ImitationMetrics:
    """Telemetry produced after each Listen -> Vocal Attempt micro-cycle."""

    chunk_index: int
    similarity: float
    rolling_baseline: float
    advantage: float
    dopamine_delta: float
    pruned_synapses: int
    vocal_state: VocalState
    sim_ms_elapsed: float
    target_bands_mean: np.ndarray
    self_bands_mean: np.ndarray


def compute_cochleagram_similarity(
    c_target: np.ndarray,
    c_self: np.ndarray,
) -> float:
    """Compute spectral/formant cosine + syllable onset timing + F1/F2 trajectory similarity."""
    if c_target.size == 0 or c_self.size == 0:
        return 0.0

    # 1. Time-averaged spectral/formant profile cosine similarity
    spec_t = np.mean(c_target, axis=0)
    spec_s = np.mean(c_self, axis=0)
    norm_t = float(np.linalg.norm(spec_t))
    norm_s = float(np.linalg.norm(spec_s))
    if norm_t < 1e-6 or norm_s < 1e-6:
        spectral_cos = 0.0
    else:
        spectral_cos = float(np.clip(np.dot(spec_t, spec_s) / (norm_t * norm_s), 0.0, 1.0))

    # 2. Syllable onset timing correlation
    env_t = np.mean(c_target, axis=1)
    env_s = np.mean(c_self, axis=1)
    if env_t.size > 3:
        onset_t = np.maximum(0.0, np.diff(env_t))
        onset_s = np.maximum(0.0, np.diff(env_s))
        if np.std(onset_t) > 1e-5 and np.std(onset_s) > 1e-5:
            corr = float(np.corrcoef(onset_t, onset_s)[0, 1])
            onset_sim = float(np.clip(0.5 * (corr + 1.0), 0.0, 1.0))
        else:
            e_t, e_s = float(np.mean(env_t)), float(np.mean(env_s))
            onset_sim = float(1.0 - min(1.0, abs(e_t - e_s) / max(1e-4, e_t + e_s)))
    else:
        onset_sim = 0.5

    # 3. F1/F2 formant trajectory match (bands 8..44 roughly span 250Hz..2500Hz)
    f_slice = slice(8, min(44, c_target.shape[1]))
    f_t = c_target[:, f_slice]
    f_s = c_self[:, f_slice]
    bands_idx = np.arange(f_t.shape[1], dtype=np.float32)
    cent_t = np.sum(f_t * bands_idx[None, :], axis=1) / np.maximum(1e-5, np.sum(f_t, axis=1))
    cent_s = np.sum(f_s * bands_idx[None, :], axis=1) / np.maximum(1e-5, np.sum(f_s, axis=1))
    traj_diff = float(np.mean(np.abs(cent_t - cent_s))) / max(1.0, float(f_t.shape[1]))
    traj_sim = float(np.clip(1.0 - 2.0 * traj_diff, 0.0, 1.0))

    return float(np.clip(0.50 * spectral_cos + 0.25 * onset_sim + 0.25 * traj_sim, 0.0, 1.0))


def extract_cochleagram_mfcc(
    cochleagram: np.ndarray,
    n_mfcc: int = 13,
    delta_radius: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract dynamic MFCC (C1..C12), temporal ΔMFCC derivatives, and log-energy contour."""
    c = np.asarray(cochleagram, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[1] < 2:
        k = max(1, int(n_mfcc) - 1)
        t = c.shape[0] if c.ndim == 2 else 0
        return (
            np.zeros((t, k), dtype=np.float32),
            np.zeros((t, k), dtype=np.float32),
            np.zeros((t,), dtype=np.float32),
        )

    log_c = np.log1p(np.maximum(0.0, c) * 20.0)
    cep = dct(log_c, type=2, axis=1, norm="ortho")
    k_end = min(int(n_mfcc), cep.shape[1])
    log_energy = cep[:, 0]
    mfcc = cep[:, 1:k_end]

    T = mfcc.shape[0]
    if T <= 1 or delta_radius < 1:
        dmfcc = np.zeros_like(mfcc)
    else:
        r = min(int(delta_radius), max(1, T - 1))
        padded = np.pad(mfcc, ((r, r), (0, 0)), mode="edge")
        denom = 2.0 * float(sum(n * n for n in range(1, r + 1)))
        acc = np.zeros_like(mfcc)
        for n in range(1, r + 1):
            acc += float(n) * (padded[r + n : r + n + T] - padded[r - n : r - n + T])
        dmfcc = acc / max(1.0, denom)

    return (
        mfcc.astype(np.float32),
        dmfcc.astype(np.float32),
        log_energy.astype(np.float32),
    )


def compute_frame_mfcc(bands: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
    """Extract instantaneous C1..C12 MFCC vector from a single 64-band ERB frame."""
    log_b = np.log1p(np.maximum(0.0, np.asarray(bands, dtype=np.float64)) * 20.0)
    if log_b.size < 2:
        return np.zeros(max(1, int(n_mfcc) - 1), dtype=np.float32)
    cep = dct(log_b, type=2, norm="ortho")
    return cep[1 : min(int(n_mfcc), cep.shape[0])].astype(np.float32)


def compute_mfcc_delta_similarity(
    c_target: np.ndarray,
    c_self: np.ndarray,
    n_mfcc: int = 13,
) -> Tuple[float, Dict[str, float]]:
    """Anti-reward-hacking acoustic similarity: frame-aligned MFCC + ΔMFCC + temporal variance penalty."""
    empty_details = {
        "mfcc_sim": 0.0,
        "delta_sim": 0.0,
        "env_sim": 0.0,
        "var_penalty": 0.0,
        "mfcc_std_ratio": 0.0,
        "flux_ratio": 0.0,
    }
    if c_target.size == 0 or c_self.size == 0:
        return 0.0, empty_details

    ct = np.asarray(c_target, dtype=np.float32)
    cs = np.asarray(c_self, dtype=np.float32)
    if float(np.linalg.norm(cs)) < 1e-6:
        return 0.0, empty_details

    if cs.shape[0] != ct.shape[0]:
        t_src = np.linspace(0.0, 1.0, cs.shape[0], dtype=np.float64)
        t_dst = np.linspace(0.0, 1.0, ct.shape[0], dtype=np.float64)
        aligned = np.empty((ct.shape[0], cs.shape[1]), dtype=np.float32)
        for ch in range(cs.shape[1]):
            aligned[:, ch] = np.interp(t_dst, t_src, cs[:, ch]).astype(np.float32)
        cs = aligned

    mfcc_t, dmfcc_t, env_t = extract_cochleagram_mfcc(ct, n_mfcc=n_mfcc)
    mfcc_s, dmfcc_s, env_s = extract_cochleagram_mfcc(cs, n_mfcc=n_mfcc)
    if mfcc_t.shape[0] == 0 or mfcc_s.shape[0] == 0:
        return 0.0, empty_details

    # Frame weighting: emphasize active speech frames while still checking closures
    e_min = float(np.min(env_t))
    e_span = max(1e-5, float(np.max(env_t)) - e_min)
    act_t = np.clip((env_t - e_min) / e_span, 0.0, 1.0)
    w_t = 0.25 + 0.75 * act_t

    # 1. Frame-aligned MFCC similarity (zero time averaging!)
    nt = np.linalg.norm(mfcc_t, axis=1)
    ns = np.linalg.norm(mfcc_s, axis=1)
    dots = np.sum(mfcc_t * mfcc_s, axis=1)
    cos_f = np.where((nt > 1e-6) & (ns > 1e-6), np.clip(dots / np.maximum(1e-8, nt * ns), 0.0, 1.0), 0.0)
    mean_nt = max(1e-4, float(np.mean(nt)))
    l2_diff = np.linalg.norm(mfcc_t - mfcc_s, axis=1)
    l2_f = np.exp(-0.75 * l2_diff / mean_nt)
    mfcc_sim = float(np.sum(w_t * (0.55 * cos_f + 0.45 * l2_f)) / max(1e-6, float(np.sum(w_t))))

    # 2. Temporal trajectory ΔMFCC similarity
    dn_t = float(np.linalg.norm(dmfcc_t))
    dn_s = float(np.linalg.norm(dmfcc_s))
    if dn_t < 1e-6 or dn_s < 1e-6:
        delta_sim = 0.0
    else:
        delta_cos = float(np.clip(np.sum(dmfcc_t * dmfcc_s) / (dn_t * dn_s + 1e-8), 0.0, 1.0))
        delta_l2 = float(np.exp(-0.85 * float(np.linalg.norm(dmfcc_t - dmfcc_s)) / (dn_t + 1e-8)))
        delta_gate = float(min(1.0, dn_s / (0.50 * dn_t + 1e-8)))
        delta_sim = float(np.clip(0.65 * delta_cos + 0.35 * delta_l2 * delta_gate, 0.0, 1.0))

    # 3. Syllabic log-energy envelope correlation
    std_et = float(np.std(env_t))
    std_es = float(np.std(env_s))
    if env_t.size > 2 and std_et > 1e-5 and std_es > 1e-5:
        corr = float(np.corrcoef(env_t, env_s)[0, 1])
        env_sim = float(np.clip(corr, 0.0, 1.0)) if np.isfinite(corr) else 0.0
    else:
        env_sim = 0.0

    # 4. Explicit low-temporal-variance penalty (destroys flat hums/drones) + over-flux noise guard
    std_t = float(np.mean(np.std(mfcc_t, axis=0)))
    std_s = float(np.mean(np.std(mfcc_s, axis=0)))
    flux_t = float(np.sqrt(np.mean(dmfcc_t * dmfcc_t)))
    flux_s = float(np.sqrt(np.mean(dmfcc_s * dmfcc_s)))

    std_ratio = float(min(1.0, std_s / max(1e-5, 0.75 * std_t))) if std_t > 1e-5 else 1.0
    flux_ratio = float(min(1.0, flux_s / max(1e-5, 0.65 * flux_t))) if flux_t > 1e-5 else 1.0
    over_flux_pen = 1.0 if (flux_t <= 1e-5 or flux_s <= 2.2 * flux_t) else max(0.30, (2.2 * flux_t) / flux_s)
    var_penalty = float((std_ratio ** 0.85) * (flux_ratio ** 0.60) * over_flux_pen)

    total = float(np.clip((0.40 * mfcc_sim + 0.40 * delta_sim + 0.20 * env_sim) * var_penalty, 0.0, 1.0))
    return total, {
        "mfcc_sim": mfcc_sim,
        "delta_sim": delta_sim,
        "env_sim": env_sim,
        "var_penalty": var_penalty,
        "mfcc_std_ratio": float(std_s / max(1e-5, std_t)),
        "flux_ratio": float(flux_s / max(1e-5, flux_t)),
    }


class ImitationDrive:
    """Autonomous self-supervised mirror-neuron imitation engine."""

    def __init__(
        self,
        graph: UnifiedBrainGraph,
        lif: UnifiedLIFPopulation,
        rstdp: ThreeFactorRSTDP,
        gaba: GABASafetyCircuit,
        cochlea: CochleaTransducer,
        vocal_tract: VocalTractSynthesizer,
        dt_ms: float = 1.0,
        speed_steps: int = 4,
        prune_every: int = 25,
        prune_min_weight: float = 0.015,
    ) -> None:
        self.graph = graph
        self.lif = lif
        self.rstdp = rstdp
        self.gaba = gaba
        self.cochlea = cochlea
        self.vocal_tract = vocal_tract
        self.dt_ms = float(dt_ms)
        self.speed_steps = max(1, int(speed_steps))
        self.prune_every = max(1, int(prune_every))
        self.prune_min_weight = float(prune_min_weight)

        self.i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
        self.rolling_baseline: float = 0.15
        self.chunk_count: int = 0
        self.sim_time_ms: float = 0.0

    def _step_snn(self) -> torch.Tensor:
        i_syn_in = self.graph.propagate_spikes(self.lif.spikes)
        gaba_shunt = self.gaba.compute_feedback(self.lif.spikes, self.lif.rate_hz, self.i_ext)
        spikes = self.lif.step(
            i_syn_input=i_syn_in,
            i_ext=self.i_ext,
            gaba_shunt=gaba_shunt,
            ach_gain=self.rstdp.acetylcholine,
        )
        self.rstdp.step(self.graph, spikes)
        self.sim_time_ms += self.dt_ms
        return spikes

    @torch.no_grad()
    def run_cycle(
        self,
        target_samples: np.ndarray,
        sample_rate: int = 16000,
        preview_audio: bool = False,
    ) -> ImitationMetrics:
        """Execute one Listen & Imprint -> Vocal Attempt & +DA micro-cycle."""
        self.chunk_count += 1
        block_dt_ms = self.dt_ms * self.speed_steps
        samples_per_block = max(16, int(round(sample_rate * block_dt_ms / 1000.0)))
        num_blocks = max(1, target_samples.size // samples_per_block)

        c_target_frames = []
        c_self_frames = []
        voicing_vals = []
        start_sim_ms = self.sim_time_ms

        # Ensure vocal tract speaker preview matches toggle
        self.vocal_tract.speaker_active = bool(preview_audio and self.vocal_tract._stream is not None)

        # --- PHASE 1: Listen & Imprint ---
        for b in range(num_blocks):
            s = b * samples_per_block
            blk = target_samples[s : s + samples_per_block]
            self.i_ext.zero_()
            bands, salience = self.cochlea.step(
                block_dt_ms, self.sim_time_ms, self.i_ext, external_audio=blk
            )
            self.rstdp.boost_acetylcholine(salience)
            c_target_frames.append(bands)

            for _ in range(self.speed_steps):
                self._step_snn()

        c_target = np.asarray(c_target_frames, dtype=np.float32)

        # --- PHASE 2: Vocal Attempt & Online Acoustic Self-Feedback ---
        last_vocal_state = self.vocal_tract.state
        da_accum = 0.0
        block_spikes = torch.zeros(self.graph.num_neurons, dtype=torch.float32, device=self.graph.device)
        for b in range(num_blocks):
            self.i_ext.zero_()
            self.i_ext[self.graph.regions.broca_area] += 0.22
            self.i_ext[self.graph.regions.motor_cortex_m1] += 0.28
            block_spikes.zero_()
            for _ in range(self.speed_steps):
                block_spikes.add_(self._step_snn().to(dtype=torch.float32))

            vocal_audio, last_vocal_state = self.vocal_tract.step(
                block_spikes,
                dt_ms=block_dt_ms,
                cpg_spikes=block_spikes[self.graph.regions.drosophila_core],
            )
            voicing_vals.append(last_vocal_state.voicing)

            self.i_ext.zero_()
            self_bands, _ = self.cochlea.step(
                block_dt_ms, self.sim_time_ms, self.i_ext, external_audio=vocal_audio
            )
            c_self_frames.append(self_bands)

            # Instantaneous spectral cosine similarity for online 3rd-factor Dopamine
            tgt_b = c_target_frames[b]
            nt = float(np.linalg.norm(tgt_b))
            ns = float(np.linalg.norm(self_bands))
            frame_sim = float(np.dot(tgt_b, self_bands) / (nt * ns)) if (nt > 1e-6 and ns > 1e-6) else 0.0

            if last_vocal_state.voicing >= 0.05:
                if frame_sim >= self.rolling_baseline:
                    step_da = min(0.25, 0.9 * (frame_sim - self.rolling_baseline) + 0.02)
                elif frame_sim < 0.20:
                    step_da = -0.03
                else:
                    step_da = 0.0
            else:
                # Inter-syllable pause: neutral (do not punish natural syllabic gaps)
                step_da = 0.0
            self.rstdp.inject_reward(step_da)
            da_accum += step_da

        c_self = np.asarray(c_self_frames, dtype=np.float32)

        # --- PHASE 3: Chunk-Level Consolidation & Baseline Update ---
        similarity = compute_cochleagram_similarity(c_target, c_self)
        mean_voicing = float(np.mean(voicing_vals)) if voicing_vals else 0.0
        advantage = similarity - self.rolling_baseline

        if mean_voicing < 0.025:
            da_delta = -0.20
        elif advantage >= 0.0:
            da_delta = float(min(1.0, 0.20 + 3.0 * advantage))
        elif advantage < -0.08:
            da_delta = float(max(-0.20, 1.0 * advantage))
        else:
            da_delta = 0.0

        self.rstdp.inject_reward(da_delta)
        self.rstdp.step(self.graph, self.lif.spikes)

        self.rolling_baseline = 0.94 * self.rolling_baseline + 0.06 * similarity

        # --- PHASE 4: Periodic Structural Pruning ---
        pruned = 0
        if self.chunk_count % self.prune_every == 0:
            pruned, new_elig = self.graph.prune_weak_synapses(
                min_weight=self.prune_min_weight, eligibility=self.rstdp.eligibility
            )
            if new_elig is not None:
                self.rstdp.eligibility = new_elig
            self.rstdp.rebuild_edge_masks(self.graph)

        return ImitationMetrics(
            chunk_index=self.chunk_count,
            similarity=similarity,
            rolling_baseline=self.rolling_baseline,
            advantage=advantage,
            dopamine_delta=da_delta,
            pruned_synapses=pruned,
            vocal_state=last_vocal_state,
            sim_ms_elapsed=self.sim_time_ms - start_sim_ms,
            target_bands_mean=np.mean(c_target, axis=0),
            self_bands_mean=np.mean(c_self, axis=0),
        )
