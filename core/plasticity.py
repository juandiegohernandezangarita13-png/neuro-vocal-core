"""3-Factor Reward-Modulated Spike-Timing-Dependent Plasticity (R-STDP).

Combines:
1. Pre- and post-synaptic STDP spike traces (tau_plus, tau_minus)
2. Synaptic eligibility traces (tau_elig) for temporal credit assignment
3. Global neuromodulators: Dopamine (reward/punishment) and Acetylcholine (arousal/attention)
4. Strict Dale's Law sign preservation & weight bounds
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from core.topology import UnifiedBrainGraph


@dataclass
class RSTDPConfig:
    """Parameters for 3-factor R-STDP plasticity."""

    dt_ms: float = 1.0
    tau_plus_ms: float = 20.0
    tau_minus_ms: float = 20.0
    tau_elig_ms: float = 400.0
    a_plus: float = 0.012
    a_minus: float = 0.014
    learning_rate: float = 0.006
    w_max: float = 1.4
    # Multiplicative homeostatic synaptic scaling (caps total incoming exc & inhib weight per neuron)
    max_incoming_exc: float = 7.5
    max_incoming_inhib: float = 5.5
    # Neuromodulator dynamics
    da_baseline: float = 0.1
    tau_da_ms: float = 350.0
    ach_baseline: float = 1.0
    tau_ach_ms: float = 250.0
    ach_max: float = 2.0


class ThreeFactorRSTDP:
    """Unified 3-factor R-STDP engine operating over the sparse SNN graph."""

    def __init__(
        self,
        graph: UnifiedBrainGraph,
        config: Optional[RSTDPConfig] = None,
    ) -> None:
        self.cfg = config or RSTDPConfig()
        self.device = graph.device
        n = graph.num_neurons
        e = graph.num_synapses

        self.x_pre = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.x_post = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.eligibility = torch.zeros(e, dtype=torch.float32, device=self.device)

        self.dopamine: float = self.cfg.da_baseline
        self.acetylcholine: float = self.cfg.ach_baseline

        dt = self.cfg.dt_ms
        self.alpha_plus = float(torch.exp(torch.tensor(-dt / self.cfg.tau_plus_ms)))
        self.alpha_minus = float(torch.exp(torch.tensor(-dt / self.cfg.tau_minus_ms)))
        self.alpha_elig = float(torch.exp(torch.tensor(-dt / self.cfg.tau_elig_ms)))
        self.alpha_da = float(torch.exp(torch.tensor(-dt / self.cfg.tau_da_ms)))
        self.alpha_ach = float(torch.exp(torch.tensor(-dt / self.cfg.tau_ach_ms)))

        # Precompute edge-level Dale's law sign mask
        self.edge_is_inhib = graph.is_inhibitory[graph.pre_idx]
        self._pending_spikes = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._step_counter: int = 0
        self._apply_homeostatic_scaling(graph)

    def rebuild_edge_masks(self, graph: UnifiedBrainGraph) -> None:
        """Refresh cached edge masks after synaptic pruning."""
        self.edge_is_inhib = graph.is_inhibitory[graph.pre_idx]

    @torch.no_grad()
    def _apply_homeostatic_scaling(self, graph: UnifiedBrainGraph) -> None:
        """Multiplicatively normalize incoming excitatory & inhibitory weights per neuron."""
        exc_mask = ~self.edge_is_inhib
        if exc_mask.any():
            post_exc = graph.post_idx[exc_mask]
            w_exc = graph.weights[exc_mask].clamp(min=0.0)
            incoming_sum = torch.zeros(graph.num_neurons, dtype=torch.float32, device=self.device)
            incoming_sum.scatter_add_(0, post_exc, w_exc)

            over_cap = incoming_sum > self.cfg.max_incoming_exc
            if over_cap.any():
                scale = torch.ones_like(incoming_sum)
                scale[over_cap] = self.cfg.max_incoming_exc / incoming_sum[over_cap].clamp(min=1e-6)
                graph.weights[exc_mask] = w_exc * scale[post_exc]

        inhib_mask = self.edge_is_inhib
        if inhib_mask.any():
            post_inh = graph.post_idx[inhib_mask]
            w_inh_abs = graph.weights[inhib_mask].abs()
            inh_sum = torch.zeros(graph.num_neurons, dtype=torch.float32, device=self.device)
            inh_sum.scatter_add_(0, post_inh, w_inh_abs)

            over_inh = inh_sum > self.cfg.max_incoming_inhib
            if over_inh.any():
                scale_i = torch.ones_like(inh_sum)
                scale_i[over_inh] = self.cfg.max_incoming_inhib / inh_sum[over_inh].clamp(min=1e-6)
                graph.weights[inhib_mask] = -(w_inh_abs * scale_i[post_inh])

        graph.sync_csr()

    def inject_reward(self, delta: float) -> None:
        """Apply a phasic dopamine burst (+) or dip (-)."""
        self.dopamine = float(max(-1.5, min(2.5, self.dopamine + delta)))

    def boost_acetylcholine(self, sensory_salience: float) -> None:
        """Modulate attention/arousal gain based on sensory salience."""
        target = min(self.cfg.ach_max, self.cfg.ach_baseline + sensory_salience)
        if target > self.acetylcholine:
            self.acetylcholine = 0.85 * self.acetylcholine + 0.15 * target

    @torch.no_grad()
    def step(self, graph: UnifiedBrainGraph, spikes: torch.Tensor) -> None:
        """Update STDP traces, eligibility, and apply dopamine-gated weight changes."""
        self._step_counter += 1
        self._pending_spikes |= spikes
        da_signal = self.dopamine - self.cfg.da_baseline

        # Amortize full-edge gather every 2 ticks when dopamine is at baseline for 1.0x CPU RTF
        if (self._step_counter % 2 != 0) and abs(da_signal) <= 1e-4:
            self.dopamine = (
                self.cfg.da_baseline + (self.dopamine - self.cfg.da_baseline) * self.alpha_da
            )
            self.acetylcholine = (
                self.cfg.ach_baseline + (self.acetylcholine - self.cfg.ach_baseline) * self.alpha_ach
            )
            return

        active_spikes = self._pending_spikes
        # 1. Decay traces (2-step decay when amortized)
        self.x_pre.mul_(self.alpha_plus * self.alpha_plus)
        self.x_post.mul_(self.alpha_minus * self.alpha_minus)
        self.eligibility.mul_(self.alpha_elig * self.alpha_elig)

        # 2. Update eligibility on edges with pre/post spikes
        if active_spikes.any():
            post_fired = active_spikes[graph.post_idx] & graph.is_plastic
            if post_fired.any():
                pre_for_post = graph.pre_idx[post_fired]
                self.eligibility[post_fired] += self.cfg.a_plus * self.x_pre[pre_for_post]

            pre_fired = active_spikes[graph.pre_idx] & graph.is_plastic
            if pre_fired.any():
                post_for_pre = graph.post_idx[pre_fired]
                self.eligibility[pre_fired] -= self.cfg.a_minus * self.x_post[post_for_pre]

            self.eligibility.clamp_(-1.0, 1.0)

            # Increment spike traces after computing STDP delta
            spikes_f = active_spikes.to(dtype=torch.float32)
            self.x_pre.add_(spikes_f)
            self.x_post.add_(spikes_f)

        self._pending_spikes.zero_()

        # 3. Third-factor dopamine-modulated weight update
        if abs(da_signal) > 1e-4:
            plastic = graph.is_plastic
            dw = (
                self.cfg.learning_rate
                * da_signal
                * self.acetylcholine
                * self.eligibility[plastic]
            )
            # Excitatory: +dw; Inhibitory: -dw (strengthens inhibition on positive reward)
            signed_dw = torch.where(self.edge_is_inhib[plastic], -dw, dw)
            w_plastic = graph.weights[plastic] + signed_dw

            # Enforce Dale's Law & bounds
            inhib_p = self.edge_is_inhib[plastic]
            w_plastic = torch.where(
                inhib_p,
                w_plastic.clamp(-self.cfg.w_max, 0.0),
                w_plastic.clamp(0.0, self.cfg.w_max),
            )
            graph.weights[plastic] = w_plastic
            self._apply_homeostatic_scaling(graph)
            graph.sync_csr()

        # 4. Decay neuromodulators toward baseline
        self.dopamine = (
            self.cfg.da_baseline + (self.dopamine - self.cfg.da_baseline) * self.alpha_da
        )
        self.acetylcholine = (
            self.cfg.ach_baseline + (self.acetylcholine - self.cfg.ach_baseline) * self.alpha_ach
        )
