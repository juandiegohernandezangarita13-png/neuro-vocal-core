"""Unified Leaky Integrate-and-Fire (LIF) neuron physics, refractory periods, and homeostasis.

Every neuron in the unified SNN graph (Drosophila core, Cochlea, Auditory/Vocal Cortex,
Vocal Motor, and GABA Safety) is governed by the exact same LIF differential equations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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

        self._update_decay_constants()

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

        if self.cfg.noise_std > 0.0:
            total_current = total_current + torch.randn_like(self.v) * self.cfg.noise_std

        # Effective membrane decay accelerated by global GABAergic shunting conductance
        effective_alpha = self.alpha_m / (1.0 + max(0.0, gaba_shunt))

        # Update refractory timers
        active_mask = self.refrac_ms <= 0.0
        self.refrac_ms.sub_(dt).clamp_(min=0.0)

        # LIF membrane integration for non-refractory neurons
        v_next = self.cfg.v_rest + (self.v - self.cfg.v_rest) * effective_alpha + total_current
        self.v = torch.where(active_mask, v_next, torch.full_like(self.v, self.cfg.v_reset))

        # Threshold crossing & spike generation
        thresh_eff = self.cfg.v_thresh_base + self.theta_adapt
        spikes = active_mask & (self.v >= thresh_eff)

        # Reset & clamp refractory period on spiking neurons
        self.v = torch.where(spikes, torch.full_like(self.v, self.cfg.v_reset), self.v)
        self.refrac_ms = torch.where(
            spikes, torch.full_like(self.refrac_ms, self.cfg.tau_ref_ms), self.refrac_ms
        )

        # Homeostatic firing-rate estimation & intrinsic threshold adaptation
        inst_hz = spikes.to(dtype=torch.float32) * (1000.0 / dt)
        self.rate_hz.mul_(self.alpha_rate).add_(inst_hz, alpha=1.0 - self.alpha_rate)

        rate_err = (self.rate_hz - self.cfg.target_rate_hz) * (dt / 1000.0)
        self.theta_adapt.add_(rate_err * self.cfg.homeo_lr).clamp_(
            min=self.cfg.theta_min, max=self.cfg.theta_max
        )

        self.spikes = spikes
        return spikes
