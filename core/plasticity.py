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


def _clip_weight_by_dale(
    w_new: torch.Tensor, is_inhib: torch.Tensor, w_max: float
) -> torch.Tensor:
    return torch.where(is_inhib, w_new.clamp(-w_max, 0.0), w_new.clamp(0.0, w_max))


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
    amortize_steps: int = 1


class ThreeFactorRSTDP:
    """Unified 3-factor R-STDP engine operating over the sparse SNN graph."""

    def __init__(
        self,
        graph: UnifiedBrainGraph,
        config: Optional[RSTDPConfig] = None,
        apply_initial_scaling: bool = True,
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

        # Precompute edge-level Dale's law sign mask and per-synapse LTD / LR / floor scaling
        self.edge_is_inhib = graph.is_inhibitory[graph.pre_idx]
        self.ltd_scale = torch.ones(e, dtype=torch.float32, device=self.device)
        self.lr_scale = torch.ones(e, dtype=torch.float32, device=self.device)
        self.min_weight_floor = torch.zeros(e, dtype=torch.float32, device=self.device)
        self._pending_spikes = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._step_counter: int = 0
        if apply_initial_scaling:
            self._apply_homeostatic_scaling(graph)

    def _resize_edge_scale(
        self,
        scale_t: torch.Tensor,
        target_edges: int,
        keep_mask: Optional[torch.Tensor],
        fill_value: float = 1.0,
    ) -> torch.Tensor:
        if scale_t.numel() == target_edges:
            return scale_t
        if keep_mask is not None and keep_mask.numel() == scale_t.numel():
            return scale_t[keep_mask].clone()
        if target_edges > scale_t.numel():
            extra = torch.full(
                (target_edges - scale_t.numel(),),
                float(fill_value),
                dtype=torch.float32,
                device=self.device,
            )
            return torch.cat([scale_t, extra], dim=0)
        return torch.full(
            (target_edges,), float(fill_value), dtype=torch.float32, device=self.device
        )

    def rebuild_edge_masks(self, graph: UnifiedBrainGraph) -> None:
        """Refresh cached edge masks after synaptic pruning or neurogenesis."""
        self.edge_is_inhib = graph.is_inhibitory[graph.pre_idx]
        keep_mask = getattr(graph, "_last_prune_keep_mask", None)
        self.ltd_scale = self._resize_edge_scale(
            self.ltd_scale, graph.num_synapses, keep_mask, fill_value=1.0
        )
        self.lr_scale = self._resize_edge_scale(
            self.lr_scale, graph.num_synapses, keep_mask, fill_value=1.0
        )
        self.min_weight_floor = self._resize_edge_scale(
            self.min_weight_floor, graph.num_synapses, keep_mask, fill_value=0.0
        )
        if keep_mask is not None:
            graph._last_prune_keep_mask = None

    @torch.no_grad()
    def set_motor_weight_floor(self, graph: UnifiedBrainGraph, min_exc_weight: float = 0.04) -> int:
        """Enforce a positive minimum weight floor on excitatory Broca -> M1 synapses."""
        floor_val = max(0.0, float(min_exc_weight))
        self.min_weight_floor.zero_()
        mask = graph.broca_to_m1_exc_mask()
        if floor_val > 0.0 and mask.any():
            self.min_weight_floor[mask] = floor_val
            graph.weights[mask] = graph.weights[mask].clamp(min=floor_val)
            graph.sync_csr()
            return int(mask.sum().item())
        return 0

    @torch.no_grad()
    def apply_tract_motor_reward(
        self,
        graph: UnifiedBrainGraph,
        tract_exc_mask: torch.Tensor,
        pre_activity: torch.Tensor,
        da_motor: float = 0.15,
        effective_steps: float = 12.0,
    ) -> int:
        """Apply positive motor activation reinforcement exclusively to excitatory synapses in `tract_exc_mask`."""
        mask = (
            tract_exc_mask.to(device=self.device, dtype=torch.bool)
            & graph.is_plastic
            & (~self.edge_is_inhib)
        )
        if not mask.any() or da_motor <= 0.0:
            return 0
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        pre_act = pre_activity.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]].clamp(0.0, 1.0)
        eff_elig = torch.maximum(self.eligibility[idxs].clamp(min=0.0), pre_act)
        active = eff_elig > 1e-5
        if not active.any():
            return 0
        act_idx = idxs[active]
        dw = (
            self.cfg.learning_rate
            * self.lr_scale[act_idx]
            * float(da_motor)
            * self.acetylcholine
            * eff_elig[active]
            * float(effective_steps)
        )
        w_new = (graph.weights[act_idx] + dw).clamp(max=self.cfg.w_max)
        w_new = torch.maximum(w_new, self.min_weight_floor[act_idx])
        graph.weights[act_idx] = w_new
        self._apply_homeostatic_scaling(graph)
        graph.sync_csr()
        return int(act_idx.numel())

    @torch.no_grad()
    def apply_audiovisual_hebbian(
        self,
        graph: UnifiedBrainGraph,
        edge_mask: torch.Tensor,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        da_mod: float = 1.0,
        eta: float = 0.025,
    ) -> tuple[int, float]:
        """Update plastic audiovisual association synapses with dopamine modulation under Dale's Law."""
        if abs(float(eta)) <= 1e-12 or abs(float(da_mod)) <= 1e-9:
            return 0, 0.0
        mask = edge_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any():
            return 0, 0.0
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        pa = pre_act.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]]
        qa = post_act.to(device=self.device, dtype=torch.float32)[graph.post_idx[idxs]]
        active = (pa > 1e-6) & (qa > 1e-6)
        if not active.any():
            return 0, 0.0
        act_idx = idxs[active]
        raw_dw = float(eta) * float(da_mod) * pa[active] * qa[active]
        is_inh = self.edge_is_inhib[act_idx]
        w_old = graph.weights[act_idx]
        w_cand = torch.where(is_inh, w_old - raw_dw, w_old + raw_dw)
        w_new = _clip_weight_by_dale(w_cand, is_inh, float(self.cfg.w_max))
        mean_abs_dw = float((w_new - w_old).abs().mean().item())
        graph.weights[act_idx] = w_new
        graph.sync_csr()
        return int(act_idx.numel()), mean_abs_dw

    @torch.no_grad()
    def apply_motor_pool_vector_reward(
        self,
        graph: UnifiedBrainGraph,
        tract_mask: torch.Tensor,
        pool_rewards: torch.Tensor,
        pre_activity: torch.Tensor,
        motor_start: int,
        motor_stop: int,
        effective_steps: float = 4.0,
        fric_locus_reward: float = 0.0,
    ) -> int:
        """Apply 6-channel vector dopamine per M1 pool (and push-pull halves) on Broca -> M1."""
        mask = tract_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any():
            return 0
        m_start = int(motor_start)
        m_stop = int(motor_stop)
        num_motor = max(1, m_stop - m_start)
        pool_size = max(1, num_motor // 6)

        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        post = graph.post_idx[idxs]
        in_motor = (post >= m_start) & (post < m_stop)
        if not in_motor.any():
            return 0
        idxs = idxs[in_motor]
        post = post[in_motor]

        pr_vec = pool_rewards.to(device=self.device, dtype=torch.float32).view(-1)
        if pr_vec.numel() != 6:
            raise ValueError(f"Expected 6 pool rewards, got {pr_vec.numel()}")
        pre_act = pre_activity.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]].clamp(0.0, 1.0)

        rel = post - m_start
        p_idx = torch.clamp(rel // pool_size, 0, 5)
        p_start = p_idx * pool_size
        p_end = torch.where(p_idx == 5, torch.full_like(p_idx, num_motor), torch.clamp((p_idx + 1) * pool_size, max=num_motor))
        p_mid = (p_start + p_end) // 2

        da_e = pr_vec[p_idx].clone()
        # Pool 1 (F0): second half is high-pitch agonist
        m1_mask = p_idx == 1
        da_e = torch.where(m1_mask & (rel < p_mid), -da_e, da_e)
        # Pools 2, 3, 4 (F1 open/close, F2 front/back, F3 spread/round): first half is agonist
        pp_first_mask = (p_idx == 2) | (p_idx == 3) | (p_idx == 4)
        da_e = torch.where(pp_first_mask & (rel >= p_mid), -da_e, da_e)
        # Pool 5 (Frication): common intensity + optional spectral locus push-pull
        if abs(float(fric_locus_reward)) > 1e-6:
            m5_mask = p_idx == 5
            flr = torch.where(rel >= p_mid, float(fric_locus_reward), -float(fric_locus_reward))
            da_e = torch.where(m5_mask, da_e + flr, da_e)

        active = (pre_act > 1e-4) & (da_e.abs() > 1e-5)
        if not active.any():
            return 0
        act_idx = idxs[active]
        dw = (
            self.cfg.learning_rate
            * self.lr_scale[act_idx]
            * da_e[active]
            * self.acetylcholine
            * pre_act[active]
            * float(effective_steps)
        )
        is_inh = self.edge_is_inhib[act_idx]
        shrink = ((~is_inh) & (dw < 0.0)) | (is_inh & (dw > 0.0))
        dw = torch.where(shrink, dw * self.ltd_scale[act_idx], dw)

        w_new = graph.weights[act_idx] + dw
        w_exc = torch.maximum(w_new.clamp(0.0, self.cfg.w_max), self.min_weight_floor[act_idx])
        w_inh = w_new.clamp(-self.cfg.w_max, 0.0)
        graph.weights[act_idx] = torch.where(is_inh, w_inh, w_exc)

        self._apply_homeostatic_scaling(graph)
        graph.sync_csr()
        return int(act_idx.numel())

    @torch.no_grad()
    def apply_audiovisual_hebbian(
        self,
        graph: UnifiedBrainGraph,
        edge_mask: torch.Tensor,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        da_mod: float = 1.0,
        eta: float = 0.025,
    ) -> tuple[int, float]:
        """Update plastic audiovisual association synapses with dopamine modulation under Dale's Law."""
        if abs(float(eta)) <= 1e-12 or abs(float(da_mod)) <= 1e-9:
            return 0, 0.0
        mask = edge_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any():
            return 0, 0.0
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        pa = pre_act.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]]
        qa = post_act.to(device=self.device, dtype=torch.float32)[graph.post_idx[idxs]]
        active = (pa > 1e-6) & (qa > 1e-6)
        if not active.any():
            return 0, 0.0
        act_idx = idxs[active]
        raw_dw = float(eta) * float(da_mod) * pa[active] * qa[active]
        is_inh = self.edge_is_inhib[act_idx]
        w_old = graph.weights[act_idx]
        w_cand = torch.where(is_inh, w_old - raw_dw, w_old + raw_dw)
        w_new = _clip_weight_by_dale(w_cand, is_inh, float(self.cfg.w_max))
        mean_abs_dw = float((w_new - w_old).abs().mean().item())
        graph.weights[act_idx] = w_new
        graph.sync_csr()
        return int(act_idx.numel()), mean_abs_dw

    @torch.no_grad()
    def apply_eprop_motor_delta(
        self,
        graph: UnifiedBrainGraph,
        tract_mask: torch.Tensor,
        target_rates_12: torch.Tensor,
        actual_rates_12: torch.Tensor,
        pre_elig: torch.Tensor,
        motor_start: int,
        motor_stop: int,
        eta: float,
    ) -> int:
        """Apply frame-by-frame e-prop / Delta rule on Broca -> M1 projected into Dale's Law."""
        mask = tract_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any() or abs(float(eta)) <= 1e-12:
            return 0
        m_start = int(motor_start)
        m_stop = int(motor_stop)
        num_motor = max(1, m_stop - m_start)
        pool_size = max(1, num_motor // 6)

        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        post = graph.post_idx[idxs]
        in_motor = (post >= m_start) & (post < m_stop)
        if not in_motor.any():
            return 0
        idxs = idxs[in_motor]
        post = post[in_motor]

        tgt_vec = target_rates_12.to(device=self.device, dtype=torch.float32).view(-1)
        act_vec = actual_rates_12.to(device=self.device, dtype=torch.float32).view(-1)
        if tgt_vec.numel() != 12 or act_vec.numel() != 12:
            raise ValueError(f"Expected 12 subpool rates, got {tgt_vec.numel()} and {act_vec.numel()}")
        err_12 = tgt_vec - act_vec

        pre_e = pre_elig.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]]
        rel = post - m_start
        p_idx = torch.clamp(rel // pool_size, 0, 5)
        p_start = p_idx * pool_size
        p_end = torch.where(
            p_idx == 5,
            torch.full_like(p_idx, num_motor),
            torch.clamp((p_idx + 1) * pool_size, max=num_motor),
        )
        p_mid = (p_start + p_end) // 2
        sub_idx = p_idx * 2 + (rel >= p_mid).to(dtype=torch.long)

        err_e = err_12[sub_idx]
        active = (pre_e > 1e-6) & (err_e.abs() > 1e-6)
        if not active.any():
            return 0
        act_idx = idxs[active]
        dw = float(eta) * err_e[active] * pre_e[active]

        is_inh = self.edge_is_inhib[act_idx]
        w_new = graph.weights[act_idx] + dw
        w_exc = w_new.clamp(0.0, self.cfg.w_max)
        w_inh = w_new.clamp(-self.cfg.w_max, 0.0)
        graph.weights[act_idx] = torch.where(is_inh, w_inh, w_exc)

        graph.sync_csr()
        return int(act_idx.numel())

    @torch.no_grad()
    def apply_audiovisual_hebbian(
        self,
        graph: UnifiedBrainGraph,
        edge_mask: torch.Tensor,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        da_mod: float = 1.0,
        eta: float = 0.025,
    ) -> tuple[int, float]:
        """Update plastic audiovisual association synapses with dopamine modulation under Dale's Law."""
        if abs(float(eta)) <= 1e-12 or abs(float(da_mod)) <= 1e-9:
            return 0, 0.0
        mask = edge_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any():
            return 0, 0.0
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        pa = pre_act.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]]
        qa = post_act.to(device=self.device, dtype=torch.float32)[graph.post_idx[idxs]]
        active = (pa > 1e-6) & (qa > 1e-6)
        if not active.any():
            return 0, 0.0
        act_idx = idxs[active]
        raw_dw = float(eta) * float(da_mod) * pa[active] * qa[active]
        is_inh = self.edge_is_inhib[act_idx]
        w_old = graph.weights[act_idx]
        w_cand = torch.where(is_inh, w_old - raw_dw, w_old + raw_dw)
        w_new = _clip_weight_by_dale(w_cand, is_inh, float(self.cfg.w_max))
        mean_abs_dw = float((w_new - w_old).abs().mean().item())
        graph.weights[act_idx] = w_new
        graph.sync_csr()
        return int(act_idx.numel()), mean_abs_dw

    @torch.no_grad()
    def apply_eprop_pool_delta(
        self,
        graph: UnifiedBrainGraph,
        tract_mask: torch.Tensor,
        post_pool_ids: torch.Tensor,
        target_rates: torch.Tensor,
        actual_rates: torch.Tensor,
        pre_elig: torch.Tensor,
        eta: float,
    ) -> int:
        """Apply generalized pool-level e-prop / Delta rule projected strictly into Dale's Law."""
        mask = tract_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any() or abs(float(eta)) <= 1e-12:
            return 0
        pid_vec = post_pool_ids.to(device=self.device, dtype=torch.long).view(-1)
        tgt_vec = target_rates.to(device=self.device, dtype=torch.float32).view(-1)
        act_vec = actual_rates.to(device=self.device, dtype=torch.float32).view(-1)
        if tgt_vec.numel() != act_vec.numel() or tgt_vec.numel() == 0:
            raise ValueError(f"Mismatched pool rate sizes: {tgt_vec.numel()} vs {act_vec.numel()}")
        err_p = tgt_vec - act_vec
        n_pools = int(err_p.numel())

        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        pids = pid_vec[graph.post_idx[idxs]]
        valid_pool = (pids >= 0) & (pids < n_pools)
        if not valid_pool.any():
            return 0
        idxs = idxs[valid_pool]
        pids = pids[valid_pool]

        pre_e = pre_elig.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]]
        err_e = err_p[pids]
        active = (pre_e > 1e-6) & (err_e.abs() > 1e-6)
        if not active.any():
            return 0
        act_idx = idxs[active]
        dw = float(eta) * err_e[active] * pre_e[active]
        is_inh = self.edge_is_inhib[act_idx]
        w_new = graph.weights[act_idx] + dw
        w_exc = w_new.clamp(0.0, self.cfg.w_max)
        w_inh = w_new.clamp(-self.cfg.w_max, 0.0)
        graph.weights[act_idx] = torch.where(is_inh, w_inh, w_exc)

        graph.sync_csr()
        return int(act_idx.numel())

    @torch.no_grad()
    def apply_audiovisual_hebbian(
        self,
        graph: UnifiedBrainGraph,
        edge_mask: torch.Tensor,
        pre_act: torch.Tensor,
        post_act: torch.Tensor,
        da_mod: float = 1.0,
        eta: float = 0.025,
    ) -> tuple[int, float]:
        """Update plastic audiovisual association synapses with dopamine modulation under Dale's Law."""
        if abs(float(eta)) <= 1e-12 or abs(float(da_mod)) <= 1e-9:
            return 0, 0.0
        mask = edge_mask.to(device=self.device, dtype=torch.bool) & graph.is_plastic
        if not mask.any():
            return 0, 0.0
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        pa = pre_act.to(device=self.device, dtype=torch.float32)[graph.pre_idx[idxs]]
        qa = post_act.to(device=self.device, dtype=torch.float32)[graph.post_idx[idxs]]
        active = (pa > 1e-6) & (qa > 1e-6)
        if not active.any():
            return 0, 0.0
        act_idx = idxs[active]
        raw_dw = float(eta) * float(da_mod) * pa[active] * qa[active]
        is_inh = self.edge_is_inhib[act_idx]
        w_old = graph.weights[act_idx]
        w_cand = torch.where(is_inh, w_old - raw_dw, w_old + raw_dw)
        w_new = _clip_weight_by_dale(w_cand, is_inh, float(self.cfg.w_max))
        mean_abs_dw = float((w_new - w_old).abs().mean().item())
        graph.weights[act_idx] = w_new
        graph.sync_csr()
        return int(act_idx.numel()), mean_abs_dw

    @torch.no_grad()
    def decay_young_lr_scale(self, step_delta: float) -> float:
        """Gradually decay elevated young-synapse lr_scale (>1.0) back down to 1.0."""
        if step_delta > 0.0:
            young = self.lr_scale > 1.0
            if young.any():
                self.lr_scale[young] = (self.lr_scale[young] - float(step_delta)).clamp(min=1.0)
        return float(self.lr_scale.max().item()) if self.lr_scale.numel() > 0 else 1.0

    @torch.no_grad()
    def protect_active_synapses_ltd(
        self,
        graph: UnifiedBrainGraph,
        elig_thresh: float = 1e-4,
        scale: float = 0.5,
    ) -> int:
        """Reduce future LTD magnitude on plastic synapses participating in high-reward trials."""
        mask = graph.is_plastic & (self.eligibility.abs() > float(elig_thresh))
        count = int(mask.sum().item())
        if count > 0:
            self.ltd_scale[mask] = torch.minimum(
                self.ltd_scale[mask],
                torch.tensor(float(scale), dtype=torch.float32, device=self.device),
            )
        return count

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
            if hasattr(self, "min_weight_floor") and self.min_weight_floor.numel() == graph.num_synapses:
                graph.weights[exc_mask] = torch.maximum(
                    graph.weights[exc_mask], self.min_weight_floor[exc_mask]
                )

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
        k = max(1, int(self.cfg.amortize_steps))

        # Optionally amortize full-edge gather every k ticks when dopamine is at baseline
        if k > 1 and (self._step_counter % k != 0) and abs(da_signal) <= 1e-4:
            self.dopamine = (
                self.cfg.da_baseline + (self.dopamine - self.cfg.da_baseline) * self.alpha_da
            )
            self.acetylcholine = (
                self.cfg.ach_baseline + (self.acetylcholine - self.cfg.ach_baseline) * self.alpha_ach
            )
            return

        active_spikes = self._pending_spikes
        # 1. Decay traces (k-step decay when amortized, exact 1-step when amortize_steps == 1)
        self.x_pre.mul_(self.alpha_plus ** k)
        self.x_post.mul_(self.alpha_minus ** k)
        self.eligibility.mul_(self.alpha_elig ** k)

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
                * self.lr_scale[plastic]
                * da_signal
                * self.acetylcholine
                * self.eligibility[plastic]
            )
            dw = torch.where(dw < 0.0, dw * self.ltd_scale[plastic], dw)
            # Excitatory: +dw; Inhibitory: -dw (strengthens inhibition on positive reward)
            signed_dw = torch.where(self.edge_is_inhib[plastic], -dw, dw)
            w_plastic = graph.weights[plastic] + signed_dw

            # Enforce Dale's Law, bounds, and minimum excitatory motor weight floor
            inhib_p = self.edge_is_inhib[plastic]
            exc_clamped = torch.maximum(
                w_plastic.clamp(0.0, self.cfg.w_max),
                self.min_weight_floor[plastic],
            )
            w_plastic = torch.where(
                inhib_p,
                w_plastic.clamp(-self.cfg.w_max, 0.0),
                exc_clamped,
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
