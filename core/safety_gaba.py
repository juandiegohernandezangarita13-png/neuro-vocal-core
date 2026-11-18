"""Global GABAergic inhibitory safety circuit.

Prevents computational epilepsy / runaway synchrony in the unified SNN by:
1. Driving the dedicated `gaba_safety` LIF interneuron pool inside the unified graph
   proportional to excess excitatory population activity.
2. Providing a smooth global GABA_A shunting conductance derived from `gaba_safety`
   output and instantaneous spike-fraction monitoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GABAConfig:
    """Parameters for global GABAergic homeostatic & divisive shunting inhibition."""

    dt_ms: float = 1.0
    safe_rate_hz: float = 18.0
    burst_damp_hz: float = 35.0
    max_spike_fraction: float = 0.06
    drive_gain: float = 0.08
    shunt_gain: float = 1.2
    tau_attack_ms: float = 4.0
    tau_release_ms: float = 40.0
    max_shunt: float = 6.0


class GABASafetyCircuit:
    """Monitors unified SNN firing rates and regulates divisive GABAergic inhibition."""

    def __init__(self, gaba_slice: slice, config: GABAConfig | None = None) -> None:
        self.gaba_slice = gaba_slice
        self.cfg = config or GABAConfig()
        self.alpha_attack = float(torch.exp(torch.tensor(-self.cfg.dt_ms / self.cfg.tau_attack_ms)))
        self.alpha_release = float(torch.exp(torch.tensor(-self.cfg.dt_ms / self.cfg.tau_release_ms)))

        self.gaba_shunt: float = 0.0
        self.global_rate_hz: float = 0.0
        self.seizure_risk: float = 0.0
        self.gaba_pool_rate_hz: float = 0.0

    @torch.no_grad()
    def compute_feedback(
        self,
        spikes: torch.Tensor,
        rate_hz: torch.Tensor,
        i_ext: torch.Tensor,
    ) -> float:
        """Update GABAergic state and inject stabilizing drive into `gaba_safety` pool."""
        n_total = spikes.numel()
        gaba_count = self.gaba_slice.stop - self.gaba_slice.start
        non_gaba_count = max(1, n_total - gaba_count)

        total_spikes = float(spikes.sum().item())
        gaba_spikes = float(spikes[self.gaba_slice].sum().item())
        exc_spikes = max(0.0, total_spikes - gaba_spikes)

        inst_frac = exc_spikes / non_gaba_count
        self.global_rate_hz = float(rate_hz.mean().item())
        self.gaba_pool_rate_hz = float(rate_hz[self.gaba_slice].mean().item())

        excess_hz = max(0.0, self.global_rate_hz - self.cfg.safe_rate_hz)
        burst_hz = max(0.0, self.global_rate_hz - self.cfg.burst_damp_hz)
        burst_excess = max(0.0, inst_frac - self.cfg.max_spike_fraction)

        # Drive the unified graph's GABAergic safety interneurons
        gaba_drive = excess_hz * self.cfg.drive_gain + burst_excess * 6.0
        if gaba_drive > 0.0:
            i_ext[self.gaba_slice] += gaba_drive

        # Fast divisive shunting inhibition (fast attack on >35Hz bursts, slower release for syllabic gaps)
        target_shunt = (
            (self.gaba_pool_rate_hz / 60.0) * self.cfg.shunt_gain
            + burst_hz * 0.12
            + burst_excess * 14.0
        )
        alpha = self.alpha_attack if target_shunt > self.gaba_shunt else self.alpha_release
        self.gaba_shunt = min(
            self.cfg.max_shunt,
            self.gaba_shunt * alpha + target_shunt * (1.0 - alpha),
        )

        # Calibrated [0, 1] seizure risk: < 15% in healthy 5-25 Hz regime
        self.seizure_risk = float(
            min(1.0, max(burst_hz / 80.0, burst_excess / 0.15))
        )
        return self.gaba_shunt
