"""Native Rust (PyO3 + Rayon) SNN accelerator with transparent Python fallback."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from core.physics import UnifiedLIFPopulation
from core.plasticity import ThreeFactorRSTDP
from core.safety_gaba import GABASafetyCircuit
from core.topology import UnifiedBrainGraph

try:
    import neuro_rust_core

    RUST_AVAILABLE: bool = hasattr(neuro_rust_core, "RustSNNEngine")
except ImportError:
    neuro_rust_core = None  # type: ignore[assignment]
    RUST_AVAILABLE = False


class RustSNNBackend:
    """High-speed CPU backend delegating LIF, GABA, sparse propagation & R-STDP to Rust."""

    def __init__(
        self,
        graph: UnifiedBrainGraph,
        lif: UnifiedLIFPopulation,
        rstdp: ThreeFactorRSTDP,
        gaba: GABASafetyCircuit,
        seed: Optional[int] = None,
    ) -> None:
        if not RUST_AVAILABLE or neuro_rust_core is None:
            raise RuntimeError("neuro_rust_core no está compilado o disponible en el entorno.")
        if graph.device.type != "cpu":
            raise ValueError("RustSNNBackend opera en dispositivos CPU.")

        self.graph = graph
        self.lif = lif
        self.rstdp = rstdp
        self.gaba = gaba
        self._seed = int(seed if seed is not None else torch.randint(1, 1 << 62, (1,)).item())
        self.engine = self._build_engine()

    def _build_engine(self):
        assert neuro_rust_core is not None
        g = self.graph
        lif = self.lif
        r = self.rstdp
        gb = self.gaba
        engine = neuro_rust_core.RustSNNEngine(
            g.num_neurons,
            np.ascontiguousarray(g.pre_idx.detach().cpu().numpy(), dtype=np.int64),
            np.ascontiguousarray(g.post_idx.detach().cpu().numpy(), dtype=np.int64),
            np.ascontiguousarray(g.weights.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(g.is_plastic.detach().cpu().numpy(), dtype=np.bool_),
            np.ascontiguousarray(g.is_inhibitory.detach().cpu().numpy(), dtype=np.bool_),
            np.ascontiguousarray(lif.v.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(lif.i_syn.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(lif.refrac_ms.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(lif.theta_adapt.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(lif.rate_hz.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(lif.spikes.detach().cpu().numpy(), dtype=np.bool_),
            float(lif.cfg.dt_ms),
            float(lif.cfg.tau_m_ms),
            float(lif.cfg.tau_syn_ms),
            float(lif.cfg.tau_ref_ms),
            float(lif.cfg.v_rest),
            float(lif.cfg.v_reset),
            float(lif.cfg.v_thresh_base),
            float(lif.cfg.tau_rate_ms),
            float(lif.cfg.target_rate_hz),
            float(lif.cfg.homeo_lr),
            float(lif.cfg.theta_min),
            float(lif.cfg.theta_max),
            float(lif.cfg.noise_std),
            int(gb.gaba_slice.start),
            int(gb.gaba_slice.stop),
            float(gb.cfg.safe_rate_hz),
            float(gb.cfg.burst_damp_hz),
            float(gb.cfg.max_spike_fraction),
            float(gb.cfg.drive_gain),
            float(gb.cfg.shunt_gain),
            float(gb.cfg.tau_attack_ms),
            float(gb.cfg.tau_release_ms),
            float(gb.cfg.max_shunt),
            float(gb.gaba_shunt),
            float(gb.global_rate_hz),
            float(gb.seizure_risk),
            float(gb.gaba_pool_rate_hz),
            np.ascontiguousarray(r.x_pre.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(r.x_post.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(r.eligibility.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(r._pending_spikes.detach().cpu().numpy(), dtype=np.bool_),
            float(r.cfg.tau_plus_ms),
            float(r.cfg.tau_minus_ms),
            float(r.cfg.tau_elig_ms),
            float(r.cfg.a_plus),
            float(r.cfg.a_minus),
            float(r.cfg.learning_rate),
            float(r.cfg.w_max),
            float(r.cfg.max_incoming_exc),
            float(r.cfg.max_incoming_inhib),
            float(r.cfg.da_baseline),
            float(r.cfg.tau_da_ms),
            float(r.cfg.ach_baseline),
            float(r.cfg.tau_ach_ms),
            float(r.cfg.ach_max),
            int(r.cfg.amortize_steps),
            float(r.dopamine),
            float(r.acetylcholine),
            int(r._step_counter),
            int(self._seed),
        )
        engine.set_ltd_scale(np.ascontiguousarray(r.ltd_scale.detach().cpu().numpy(), dtype=np.float32))
        engine.set_lr_scale(np.ascontiguousarray(r.lr_scale.detach().cpu().numpy(), dtype=np.float32))
        engine.set_min_weight_floor(
            np.ascontiguousarray(r.min_weight_floor.detach().cpu().numpy(), dtype=np.float32)
        )
        if getattr(lif, "kwta_indices", None) is not None and lif.kwta_indices.numel() > 0:
            engine.configure_region_kwta(
                np.ascontiguousarray(lif.kwta_indices.detach().cpu().numpy(), dtype=np.int64),
                float(lif.kwta_k_frac),
                float(lif.kwta_window_ms),
                float(lif.kwta_inhib_gain),
                int(getattr(lif, "kwta_num_groups", 1)),
            )
        if getattr(lif, "noise_std_vec", None) is not None and lif.noise_std_vec.numel() == self.graph.num_neurons:
            diff_mask = (lif.noise_std_vec - float(lif.cfg.noise_std)).abs() > 1e-6
            if bool(diff_mask.any().item()):
                for val in torch.unique(lif.noise_std_vec[diff_mask]).tolist():
                    sub_idx = torch.nonzero(
                        diff_mask & ((lif.noise_std_vec - float(val)).abs() <= 1e-6),
                        as_tuple=False,
                    ).squeeze(1)
                    if sub_idx.numel() > 0:
                        engine.set_region_noise_std(
                            np.ascontiguousarray(sub_idx.detach().cpu().numpy(), dtype=np.int64),
                            float(val),
                        )
        return engine

    @torch.no_grad()
    def step_substeps(
        self,
        num_substeps: int,
        i_ext: torch.Tensor,
        apply_plasticity: bool = True,
    ) -> Tuple[torch.Tensor, float, float, float]:
        """Run `num_substeps` native 1-2ms ticks and return accumulated spike counts."""
        if i_ext.device.type == "cpu" and i_ext.dtype == torch.float32 and i_ext.is_contiguous():
            i_ext_np = i_ext.detach().numpy()
        else:
            i_ext_np = np.ascontiguousarray(i_ext.detach().cpu().numpy(), dtype=np.float32)
        counts_np, last_sp_np, shunt, risk, sim_delta_ms = self.engine.step_substeps(
            int(num_substeps), i_ext_np, bool(apply_plasticity)
        )
        self.gaba.gaba_shunt = float(shunt)
        self.gaba.seizure_risk = float(risk)
        self.rstdp.dopamine = float(self.engine.get_dopamine())
        self.rstdp.acetylcholine = float(self.engine.get_acetylcholine())
        self.lif.spikes.copy_(torch.from_numpy(last_sp_np))
        return torch.from_numpy(counts_np), float(shunt), float(risk), float(sim_delta_ms)

    def set_lazy_plasticity(self, da_window: int = 16, elig_prune: float = 1e-4) -> None:
        if hasattr(self.engine, "set_lazy_plasticity"):
            self.engine.set_lazy_plasticity(int(max(1, da_window)), float(max(0.0, elig_prune)))

    def sync_lazy_state(self) -> None:
        if hasattr(self.engine, "sync_lazy_state"):
            self.engine.sync_lazy_state()

    def inject_reward(self, delta: float) -> None:
        self.engine.inject_reward(float(delta))
        self.rstdp.dopamine = float(self.engine.get_dopamine())

    def boost_acetylcholine(self, sensory_salience: float) -> None:
        self.engine.boost_acetylcholine(float(sensory_salience))
        self.rstdp.acetylcholine = float(self.engine.get_acetylcholine())

    def rstdp_step_only(self) -> None:
        self.engine.rstdp_step_now()
        self.rstdp.dopamine = float(self.engine.get_dopamine())
        self.rstdp.acetylcholine = float(self.engine.get_acetylcholine())

    def set_learning_rate(self, lr: float) -> None:
        self.rstdp.cfg.learning_rate = float(lr)
        self.engine.set_learning_rate(float(lr))

    def protect_active_synapses_ltd(self, elig_thresh: float = 1e-4, scale: float = 0.5) -> int:
        return int(self.engine.protect_active_synapses_ltd(float(elig_thresh), float(scale)))

    def decay_young_lr_scale(self, step_delta: float) -> float:
        max_scale = float(self.engine.decay_young_lr_scale(float(step_delta)))
        self.rstdp.decay_young_lr_scale(float(step_delta))
        return max_scale

    def set_motor_weight_floor(self, min_exc_weight: float = 0.04) -> int:
        count = self.rstdp.set_motor_weight_floor(self.graph, float(min_exc_weight))
        self.engine.set_min_weight_floor(
            np.ascontiguousarray(self.rstdp.min_weight_floor.detach().cpu().numpy(), dtype=np.float32)
        )
        return count

    def apply_tract_motor_reward(
        self,
        tract_exc_mask: torch.Tensor,
        pre_activity: torch.Tensor,
        da_motor: float = 0.15,
        effective_steps: float = 12.0,
    ) -> int:
        mask_np = np.ascontiguousarray(tract_exc_mask.detach().cpu().numpy(), dtype=np.bool_)
        pre_np = np.ascontiguousarray(pre_activity.detach().cpu().numpy(), dtype=np.float32)
        return int(
            self.engine.apply_tract_motor_reward(
                mask_np, pre_np, float(da_motor), float(effective_steps)
            )
        )

    def apply_motor_pool_vector_reward(
        self,
        tract_mask: torch.Tensor,
        pool_rewards: torch.Tensor | np.ndarray,
        pre_activity: torch.Tensor,
        motor_start: int,
        motor_stop: int,
        effective_steps: float = 4.0,
        fric_locus_reward: float = 0.0,
    ) -> int:
        mask_np = np.ascontiguousarray(tract_mask.detach().cpu().numpy(), dtype=np.bool_)
        if isinstance(pool_rewards, torch.Tensor):
            pr_np = np.ascontiguousarray(pool_rewards.detach().cpu().numpy(), dtype=np.float32)
        else:
            pr_np = np.ascontiguousarray(pool_rewards, dtype=np.float32)
        pre_np = np.ascontiguousarray(pre_activity.detach().cpu().numpy(), dtype=np.float32)
        return int(
            self.engine.apply_motor_pool_vector_reward(
                mask_np,
                pr_np,
                pre_np,
                int(motor_start),
                int(motor_stop),
                float(effective_steps),
                float(fric_locus_reward),
            )
        )

    def apply_eprop_motor_delta(
        self,
        tract_mask: torch.Tensor,
        target_rates_12: torch.Tensor | np.ndarray,
        actual_rates_12: torch.Tensor | np.ndarray,
        pre_elig: torch.Tensor | np.ndarray,
        motor_start: int,
        motor_stop: int,
        eta: float,
    ) -> int:
        if isinstance(tract_mask, torch.Tensor):
            mask_np = np.ascontiguousarray(tract_mask.detach().cpu().numpy(), dtype=bool)
        else:
            mask_np = np.ascontiguousarray(tract_mask, dtype=bool)
        if isinstance(target_rates_12, torch.Tensor):
            tgt_np = np.ascontiguousarray(target_rates_12.detach().cpu().numpy(), dtype=np.float32)
        else:
            tgt_np = np.ascontiguousarray(target_rates_12, dtype=np.float32)
        if isinstance(actual_rates_12, torch.Tensor):
            act_np = np.ascontiguousarray(actual_rates_12.detach().cpu().numpy(), dtype=np.float32)
        else:
            act_np = np.ascontiguousarray(actual_rates_12, dtype=np.float32)
        if isinstance(pre_elig, torch.Tensor):
            pre_np = np.ascontiguousarray(pre_elig.detach().cpu().numpy(), dtype=np.float32)
        else:
            pre_np = np.ascontiguousarray(pre_elig, dtype=np.float32)
        return int(
            self.engine.apply_eprop_motor_delta(
                mask_np,
                tgt_np,
                act_np,
                pre_np,
                int(motor_start),
                int(motor_stop),
                float(eta),
            )
        )

    def isolate_motor_inputs(
        self,
        motor_start: int,
        motor_stop: int,
        allowed_pre_mask: torch.Tensor | np.ndarray,
    ) -> int:
        if isinstance(allowed_pre_mask, torch.Tensor):
            mask_np = np.ascontiguousarray(allowed_pre_mask.detach().cpu().numpy(), dtype=bool)
        else:
            mask_np = np.ascontiguousarray(allowed_pre_mask, dtype=bool)
        return int(self.engine.isolate_motor_inputs(int(motor_start), int(motor_stop), mask_np))

    def apply_eprop_pool_delta(
        self,
        tract_mask: torch.Tensor | np.ndarray,
        post_pool_ids: torch.Tensor | np.ndarray,
        target_rates: torch.Tensor | np.ndarray,
        actual_rates: torch.Tensor | np.ndarray,
        pre_elig: torch.Tensor | np.ndarray,
        eta: float,
    ) -> int:
        mask_np = (
            np.ascontiguousarray(tract_mask.detach().cpu().numpy(), dtype=bool)
            if isinstance(tract_mask, torch.Tensor)
            else np.ascontiguousarray(tract_mask, dtype=bool)
        )
        pid_np = (
            np.ascontiguousarray(post_pool_ids.detach().cpu().numpy(), dtype=np.int32)
            if isinstance(post_pool_ids, torch.Tensor)
            else np.ascontiguousarray(post_pool_ids, dtype=np.int32)
        )
        tgt_np = (
            np.ascontiguousarray(target_rates.detach().cpu().numpy(), dtype=np.float32)
            if isinstance(target_rates, torch.Tensor)
            else np.ascontiguousarray(target_rates, dtype=np.float32)
        )
        act_np = (
            np.ascontiguousarray(actual_rates.detach().cpu().numpy(), dtype=np.float32)
            if isinstance(actual_rates, torch.Tensor)
            else np.ascontiguousarray(actual_rates, dtype=np.float32)
        )
        pre_np = (
            np.ascontiguousarray(pre_elig.detach().cpu().numpy(), dtype=np.float32)
            if isinstance(pre_elig, torch.Tensor)
            else np.ascontiguousarray(pre_elig, dtype=np.float32)
        )
        return int(
            self.engine.apply_eprop_pool_delta(
                mask_np, pid_np, tgt_np, act_np, pre_np, float(eta)
            )
        )

    def apply_audiovisual_hebbian(
        self,
        edge_mask: torch.Tensor | np.ndarray,
        pre_act: torch.Tensor | np.ndarray,
        post_act: torch.Tensor | np.ndarray,
        da_mod: float = 1.0,
        eta: float = 0.025,
    ) -> tuple[int, float]:
        mask_np = (
            np.ascontiguousarray(edge_mask.detach().cpu().numpy(), dtype=bool)
            if isinstance(edge_mask, torch.Tensor)
            else np.ascontiguousarray(edge_mask, dtype=bool)
        )
        pre_np = (
            np.ascontiguousarray(pre_act.detach().cpu().numpy(), dtype=np.float32)
            if isinstance(pre_act, torch.Tensor)
            else np.ascontiguousarray(pre_act, dtype=np.float32)
        )
        post_np = (
            np.ascontiguousarray(post_act.detach().cpu().numpy(), dtype=np.float32)
            if isinstance(post_act, torch.Tensor)
            else np.ascontiguousarray(post_act, dtype=np.float32)
        )
        cnt, mean_dw = self.engine.apply_audiovisual_hebbian(
            mask_np, pre_np, post_np, float(da_mod), float(eta)
        )
        return int(cnt), float(mean_dw)

    def get_capacity_info(self) -> tuple[int, int]:
        n, e = self.engine.get_capacity_info()
        return int(n), int(e)

    def relax_region_adaptation(
        self,
        region_slice: slice,
        scale: float = 0.5,
        max_theta: float = 0.15,
    ) -> None:
        s = max(0, int(region_slice.start))
        e = min(self.graph.num_neurons, int(region_slice.stop))
        self.engine.relax_region_adaptation(s, e, float(scale), float(max_theta))
        self.lif.relax_region_adaptation(region_slice, scale=float(scale), max_theta=float(max_theta))

    def configure_region_kwta(
        self,
        indices: torch.Tensor | list[int],
        k_frac: float = 0.20,
        window_ms: float = 20.0,
        inhib_gain: float = 0.85,
        num_groups: int = 1,
    ) -> None:
        self.lif.configure_region_kwta(
            indices,
            k_frac=float(k_frac),
            window_ms=float(window_ms),
            inhib_gain=float(inhib_gain),
            num_groups=int(num_groups),
        )
        idx_np = np.ascontiguousarray(self.lif.kwta_indices.detach().cpu().numpy(), dtype=np.int64)
        self.engine.configure_region_kwta(
            idx_np,
            float(self.lif.kwta_k_frac),
            float(self.lif.kwta_window_ms),
            float(self.lif.kwta_inhib_gain),
            int(self.lif.kwta_num_groups),
        )

    def set_region_noise_std(self, indices: torch.Tensor | list[int], noise_std: float) -> None:
        self.lif.set_region_noise_std(indices, float(noise_std))
        if isinstance(indices, torch.Tensor):
            idx_np = np.ascontiguousarray(indices.detach().cpu().numpy(), dtype=np.int64)
        else:
            idx_np = np.ascontiguousarray(list(indices), dtype=np.int64)
        if idx_np.size > 0:
            self.engine.set_region_noise_std(idx_np, float(noise_std))

    @torch.no_grad()
    def sync_telemetry_to_python(self) -> None:
        """Fast copy of rate_hz and weights for live UI / ΔW displays."""
        self.lif.rate_hz.copy_(torch.from_numpy(self.engine.get_rate_hz()))
        self.graph.weights.copy_(torch.from_numpy(self.engine.get_weights()))

    @torch.no_grad()
    def sync_to_python(self) -> None:
        """Export full neuron, synapse, eligibility and neuromodulator state to PyTorch."""
        st = self.engine.export_state()
        self.graph.weights.copy_(torch.from_numpy(st["weights"]))
        self.graph.sync_csr()

        self.lif.v.copy_(torch.from_numpy(st["v"]))
        self.lif.i_syn.copy_(torch.from_numpy(st["i_syn"]))
        self.lif.refrac_ms.copy_(torch.from_numpy(st["refrac_ms"]))
        self.lif.theta_adapt.copy_(torch.from_numpy(st["theta_adapt"]))
        self.lif.rate_hz.copy_(torch.from_numpy(st["rate_hz"]))
        self.lif.spikes.copy_(torch.from_numpy(st["spikes"]))

        self.rstdp.x_pre.copy_(torch.from_numpy(st["x_pre"]))
        self.rstdp.x_post.copy_(torch.from_numpy(st["x_post"]))
        self.rstdp.eligibility.copy_(torch.from_numpy(st["eligibility"]))
        ltd_t = torch.from_numpy(st["ltd_scale"])
        if self.rstdp.ltd_scale.numel() != ltd_t.numel():
            self.rstdp.ltd_scale = ltd_t.to(device=self.rstdp.device, dtype=torch.float32).clone()
        else:
            self.rstdp.ltd_scale.copy_(ltd_t)
        lr_t = torch.from_numpy(st["lr_scale"])
        if self.rstdp.lr_scale.numel() != lr_t.numel():
            self.rstdp.lr_scale = lr_t.to(device=self.rstdp.device, dtype=torch.float32).clone()
        else:
            self.rstdp.lr_scale.copy_(lr_t)
        fl_t = torch.from_numpy(st["min_weight_floor"])
        if self.rstdp.min_weight_floor.numel() != fl_t.numel():
            self.rstdp.min_weight_floor = fl_t.to(device=self.rstdp.device, dtype=torch.float32).clone()
        else:
            self.rstdp.min_weight_floor.copy_(fl_t)
        self.rstdp._pending_spikes.copy_(torch.from_numpy(st["pending_spikes"]))
        self.rstdp.dopamine = float(st["dopamine"])
        self.rstdp.acetylcholine = float(st["acetylcholine"])
        self.rstdp._step_counter = int(st["step_counter"])

        self.gaba.gaba_shunt = float(st["gaba_shunt"])
        self.gaba.seizure_risk = float(st["seizure_risk"])
        self.gaba.global_rate_hz = float(st["global_rate_hz"])
        self.gaba.gaba_pool_rate_hz = float(st["gaba_pool_rate_hz"])

    @torch.no_grad()
    def sync_transient_to_rust(
        self,
        include_rate_and_theta: bool = False,
        reset_kwta: bool = True,
    ) -> None:
        """Push cleared membrane/GABA (and optionally rate/theta/k-WTA) transients without rebuilding graphs."""
        rate_np = (
            np.ascontiguousarray(self.lif.rate_hz.detach().cpu().numpy(), dtype=np.float32)
            if include_rate_and_theta
            else None
        )
        theta_np = (
            np.ascontiguousarray(self.lif.theta_adapt.detach().cpu().numpy(), dtype=np.float32)
            if include_rate_and_theta
            else None
        )
        self.engine.set_transient_state(
            np.ascontiguousarray(self.lif.v.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.lif.i_syn.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.lif.refrac_ms.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.lif.spikes.detach().cpu().numpy(), dtype=np.bool_),
            float(self.gaba.gaba_shunt),
            float(self.gaba.seizure_risk),
            rate_hz=rate_np,
            theta_adapt=theta_np,
            reset_kwta=bool(reset_kwta),
        )

    def sync_from_python(self) -> None:
        """Rebuild Rust CSR/CSC engine after structural changes (pruning or neurogenesis)."""
        self.engine = self._build_engine()
