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
from typing import Optional

import numpy as np
import torch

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


class EchoLaliaReflex:
    """Detects post-utterance silence after speech and triggers cortical-motor echo release."""

    def __init__(self, motor_slice: slice, dt_ms: float = 1.0) -> None:
        self.motor_slice = motor_slice
        self.dt_ms = float(dt_ms)
        self.alpha_fast = float(np.exp(-dt_ms / 35.0))
        self.fast_energy: float = 0.0
        self.primed: bool = False
        self.echo_timer_ms: float = 0.0

    @torch.no_grad()
    def step(self, band_energies: np.ndarray, i_ext: torch.Tensor) -> bool:
        """Update speech envelope state and inject motor readiness / echo-lalia drive."""
        energy = float(np.mean(band_energies)) if band_energies.size > 0 else 0.0
        self.fast_energy = self.fast_energy * self.alpha_fast + energy * (1.0 - self.alpha_fast)

        # Baseline tonic motor readiness (keeps motor pool in 12-30 Hz active regime)
        i_ext[self.motor_slice] += 0.14

        if self.fast_energy > 0.085:
            self.primed = True
        elif self.primed and self.fast_energy < 0.045:
            # User just finished speaking -> trigger immediate 320 ms Echo-Lalia release
            self.primed = False
            self.echo_timer_ms = 320.0

        if self.echo_timer_ms > 0.0:
            self.echo_timer_ms = max(0.0, self.echo_timer_ms - self.dt_ms)
            i_ext[self.motor_slice] += 0.34
            return True
        return False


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
        for b in range(num_blocks):
            self.i_ext.zero_()
            self.i_ext[self.graph.regions.vocal_motor] += 0.16
            for _ in range(self.speed_steps):
                self._step_snn()

            vocal_audio, last_vocal_state = self.vocal_tract.step(
                self.lif.spikes,
                dt_ms=block_dt_ms,
                cpg_spikes=self.lif.spikes[self.graph.regions.drosophila_core],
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
