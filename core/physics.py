"""Unified Leaky Integrate-and-Fire (LIF) neuron physics, refractory periods, and homeostasis.

Every neuron in the unified SNN graph (Drosophila core, Cochlea, Auditory/Vocal Cortex,
Vocal Motor, and GABA Safety) is governed by the exact same LIF differential equations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional

import torch


@dataclass
class LIFConfig:
    """Biophysical parameters for unified LIF neurons."""

    dt_ms: float = 1.0
    tau_m_ms: float = 20.0
    tau_syn_ms: float = 5.0
    tau_ref_ms: float = 2.0
    v_rest: float = 0.0
    v_reset: float = 0.0
    v_thresh_base: float = 1.0
    # Homeostatic intrinsic plasticity
    tau_rate_ms: float = 400.0
    target_rate_hz: float = 12.0
    homeo_lr: float = 0.015
    theta_min: float = -0.75
    theta_max: float = 3.5
    # Spontaneous miniature synaptic noise (in threshold units)
    noise_std: float = 0.035


class UnifiedLIFPopulation:
    """State and update step for all N_total neurons in the unified brain."""

    def __init__(
        self,
        num_neurons: int,
        device: torch.device,
        config: Optional[LIFConfig] = None,
    ) -> None:
        self.num_neurons = int(num_neurons)
        self.device = device
        self.cfg = config or LIFConfig()

        self.v = torch.full((self.num_neurons,), self.cfg.v_rest, dtype=torch.float32, device=device)
        self.i_syn = torch.zeros(self.num_neurons, dtype=torch.float32, device=device)
        self.refrac_ms = torch.zeros(self.num_neurons, dtype=torch.float32, device=device)
        self.theta_adapt = torch.zeros(self.num_neurons, dtype=torch.float32, device=device)
        self.rate_hz = torch.full(
            (self.num_neurons,), self.cfg.target_rate_hz, dtype=torch.float32, device=device
        )
        self.spikes = torch.zeros(self.num_neurons, dtype=torch.bool, device=device)

        # Optional soft k-Winner-Take-All (k-WTA) lateral inhibition over a target region (e.g. Broca)
        self.kwta_indices = torch.empty(0, dtype=torch.long, device=device)
        self.kwta_trace = torch.empty(0, dtype=torch.float32, device=device)
        self.kwta_k_frac: float = 0.20
        self.kwta_window_ms: float = 20.0
        self.kwta_inhib_gain: float = 0.85
        self.kwta_num_groups: int = 1
        self.noise_std_vec = torch.full(
            (self.num_neurons,), max(0.0, float(self.cfg.noise_std)), dtype=torch.float32, device=device
        )

        self._update_decay_constants()

    @torch.no_grad()
    def set_region_noise_std(self, indices: Iterable[int] | torch.Tensor, noise_std: float) -> None:
        """Override stochastic current noise standard deviation for a subset of neurons."""
        if isinstance(indices, torch.Tensor):
            idx_t = indices.detach().to(device=self.device, dtype=torch.long).reshape(-1)
        else:
            idx_t = torch.tensor(list(indices), dtype=torch.long, device=self.device)
        if idx_t.numel() > 0:
            idx_t = idx_t[(idx_t >= 0) & (idx_t < self.num_neurons)]
            if idx_t.numel() > 0:
                self.noise_std_vec[idx_t] = float(max(0.0, noise_std))

    @torch.no_grad()
    def configure_region_kwta(
        self,
        indices: Iterable[int] | torch.Tensor,
        k_frac: float = 0.20,
        window_ms: float = 20.0,
        inhib_gain: float = 0.85,
        num_groups: int = 1,
    ) -> None:
        """Enable soft k-WTA lateral inhibition over `indices` (keeps top `k_frac` active per window)."""
        if isinstance(indices, torch.Tensor):
            idx_t = indices.detach().to(device=self.device, dtype=torch.long).reshape(-1)
        else:
            idx_t = torch.tensor(list(indices), dtype=torch.long, device=self.device)
        if idx_t.numel() > 0:
            idx_t = idx_t[(idx_t >= 0) & (idx_t < self.num_neurons)]
            idx_t = torch.unique(idx_t, sorted=True)
        self.kwta_indices = idx_t
        self.kwta_trace = torch.zeros(idx_t.numel(), dtype=torch.float32, device=self.device)
        self.kwta_k_frac = float(max(0.02, min(1.0, k_frac)))
        self.kwta_window_ms = float(max(1.0, window_ms))
        self.kwta_inhib_gain = float(max(0.0, inhib_gain))
        self.kwta_num_groups = int(max(1, num_groups))

    @torch.no_grad()
    def reset_kwta_trace(self) -> None:
        if self.kwta_trace.numel() > 0:
            self.kwta_trace.zero_()

    def _update_decay_constants(self) -> None:
        dt = self.cfg.dt_ms
        self.alpha_m = float(torch.exp(torch.tensor(-dt / self.cfg.tau_m_ms)))
        self.alpha_syn = float(torch.exp(torch.tensor(-dt / self.cfg.tau_syn_ms)))
        self.alpha_rate = float(torch.exp(torch.tensor(-dt / self.cfg.tau_rate_ms)))

    @torch.no_grad()
    def step(
        self,
        i_syn_input: torch.Tensor,
        i_ext: Optional[torch.Tensor] = None,
        gaba_shunt: float = 0.0,
        ach_gain: float = 1.0,
    ) -> torch.Tensor:
        """Advance all neurons by dt_ms and return boolean spike vector [N_total]."""
        dt = self.cfg.dt_ms

        # Exponentially decaying synaptic current
        self.i_syn.mul_(self.alpha_syn).add_(i_syn_input)

        # Divisive GABA_A shunting inhibition on recurrent synaptic drive
        shunt_div = 1.0 + max(0.0, gaba_shunt)
        total_current = (self.i_syn * ach_gain) / shunt_div
        if i_ext is not None:
            total_current = total_current + i_ext

        if float(self.noise_std_vec.max().item()) > 0.0:
            total_current = total_current + torch.randn_like(self.v) * self.noise_std_vec

        # Effective membrane decay accelerated by global GABAergic shunting conductance
        effective_alpha = self.alpha_m / (1.0 + max(0.0, gaba_shunt))

        # Update refractory timers
        active_mask = self.refrac_ms <= 0.0
        self.refrac_ms.sub_(dt).clamp_(min=0.0)

        # LIF membrane integration for non-refractory neurons
        v_next = self.cfg.v_rest + (self.v - self.cfg.v_rest) * effective_alpha + total_current
        v_cand = torch.where(active_mask, v_next, torch.full_like(self.v, self.cfg.v_reset))

        # Soft k-Winner-Take-All (top-k% over ~20ms sliding window; optionally per-stage groups)
        if self.kwta_indices.numel() > 1 and self.kwta_inhib_gain > 0.0:
            idx = self.kwta_indices
            alpha_kwta = math.exp(-dt / max(1.0, self.kwta_window_ms))
            v_slice = v_cand[idx]
            self.kwta_trace.mul_(alpha_kwta).add_(v_slice.clamp(min=0.0), alpha=1.0 - alpha_kwta)
            score = v_slice + 0.5 * self.kwta_trace
            m = int(idx.numel())
            if self.kwta_num_groups > 1:
                g = min(self.kwta_num_groups, m)
                base = m // g
                rem = m % g
                r_slice = self.rate_hz[idx]
                v_out = v_slice.clone()
                start = 0
                for gi in range(g):
                    len_g = base + (1 if gi < rem else 0)
                    end = start + len_g
                    if len_g > 1:
                        k = max(1, min(len_g, int(round(self.kwta_k_frac * len_g))))
                        sc_g = score[start:end]
                        thresh_k = torch.topk(sc_g, k, largest=True, sorted=True).values[-1]
                        stage_rate = float(r_slice[start:end].mean().item())
                        target_stage_hz = 25.0 * self.kwta_k_frac
                        excess_hz = max(0.0, stage_rate - target_stage_hz)
                        v_g = v_slice[start:end] - (0.09 * excess_hz)
                        loser_g = sc_g < thresh_k
                        if loser_g.any():
                            deficit = (thresh_k - sc_g).clamp(min=0.0)
                            v_g = torch.where(
                                loser_g,
                                (v_g - self.kwta_inhib_gain * (5.0 + 3.0 * deficit)).clamp(min=-0.25),
                                v_g,
                            )
                        v_out[start:end] = v_g
                    start = end
                v_cand[idx] = v_out
            else:
                k = max(1, min(m, int(round(self.kwta_k_frac * m))))
                thresh_k = torch.topk(score, k, largest=True, sorted=True).values[-1]
                loser_mask = score < thresh_k
                if loser_mask.any():
                    deficit = (thresh_k - score).clamp(min=0.0)
                    v_cand[idx] = torch.where(
                        loser_mask,
                        v_slice - self.kwta_inhib_gain * (0.35 + deficit),
                        v_slice,
                    )

        # Threshold crossing & spike generation
        thresh_eff = self.cfg.v_thresh_base + self.theta_adapt
        spikes = active_mask & (v_cand >= thresh_eff)

        # Reset & clamp refractory period on spiking neurons
        self.v = torch.where(spikes, torch.full_like(self.v, self.cfg.v_reset), v_cand)
        self.refrac_ms = torch.where(
            spikes, torch.full_like(self.refrac_ms, self.cfg.tau_ref_ms), self.refrac_ms
        )
        if self.kwta_indices.numel() > 1:
            sp_slice = spikes[self.kwta_indices].to(dtype=torch.float32)
            self.kwta_trace.add_(sp_slice, alpha=0.35).clamp_(max=4.0)

        # Homeostatic firing-rate estimation & intrinsic threshold adaptation
        inst_hz = spikes.to(dtype=torch.float32) * (1000.0 / dt)
        self.rate_hz.mul_(self.alpha_rate).add_(inst_hz, alpha=1.0 - self.alpha_rate)

        rate_err = (self.rate_hz - self.cfg.target_rate_hz) * (dt / 1000.0)
        self.theta_adapt.add_(rate_err * self.cfg.homeo_lr).clamp_(
            min=self.cfg.theta_min, max=self.cfg.theta_max
        )

        self.spikes = spikes
        return spikes

    @torch.no_grad()
    def relax_region_adaptation(
        self,
        region_slice: slice,
        scale: float = 0.5,
        max_theta: float = 0.15,
    ) -> None:
        """Partially relax homeostatic theta_adapt in a region (e.g. M1 turn-taking gate)."""
        s = max(0, int(region_slice.start))
        e = min(self.num_neurons, int(region_slice.stop))
        if e <= s:
            return
        self.theta_adapt[s:e].mul_(float(scale)).clamp_(
            min=self.cfg.theta_min, max=float(max_theta)
        )
