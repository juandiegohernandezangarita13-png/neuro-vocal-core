"""Unified 3D neuroanatomical SNN graph builder and synaptic tract tracer.

Combines the FlyWire Drosophila melanogaster connectome with explicit,
biologically grounded auditory & speech neural circuits inside ONE unified
sparse SNN graph [0, N_total) governed by identical LIF physics, Dale's Law,
GABAergic safety gating, and 3-Factor R-STDP plasticity:

1. `drosophila_core`: Central complex & Mushroom Bodies (drives, novelty, +DA gating)
2. `cochlea_input` -> `auditory_cortex_a1`: Tonotopic spectral/temporal decomposition
3. `wernicke_area`: Temporal sequence integration & emergent auditory attractors
4. `arcuate_fasciculus`: Bidirectional tract (`wernicke_area` <-> `broca_area`)
5. `broca_area`: Hierarchical motor sequence generator
6. `motor_cortex_m1`: Continuous neuromuscular pools driving the physical vocal tract
7. `gaba_safety`: Global divisive/inhibitory seizure-safety interneurons
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from core.physics import UnifiedLIFPopulation
    from core.plasticity import ThreeFactorRSTDP


REGION_DISPLAY_NAMES: Dict[str, str] = {
    "drosophila_core": "Prefrontal (Der)",
    "cochlea_input": "Cóclea Estéreo",
    "auditory_cortex_a1": "A1 / Oliva Sup.",
    "wernicke_area": "Wernicke",
    "arcuate_fasciculus": "Arcuate",
    "broca_area": "Broca",
    "motor_cortex_m1": "M1",
    "gaba_safety": "GABA",
    "optic_lobe": "Optic",
    "multimodal_association": "Multimodal",
}

ANATOMICAL_TRACTS: Tuple[Tuple[str, str, str], ...] = (
    ("cochlea_to_a1", "cochlea_input", "auditory_cortex_a1"),
    ("a1_to_wernicke", "auditory_cortex_a1", "wernicke_area"),
    ("wernicke_recurrent", "wernicke_area", "wernicke_area"),
    ("drosophila_to_wernicke", "drosophila_core", "wernicke_area"),
    ("wernicke_to_drosophila", "wernicke_area", "drosophila_core"),
    ("wernicke_to_arcuate", "wernicke_area", "arcuate_fasciculus"),
    ("arcuate_to_broca", "arcuate_fasciculus", "broca_area"),
    ("broca_to_arcuate", "broca_area", "arcuate_fasciculus"),
    ("arcuate_to_wernicke", "arcuate_fasciculus", "wernicke_area"),
    ("drosophila_to_broca", "drosophila_core", "broca_area"),
    ("broca_to_drosophila", "broca_area", "drosophila_core"),
    ("broca_recurrent", "broca_area", "broca_area"),
    ("broca_to_m1", "broca_area", "motor_cortex_m1"),
    ("optic_to_wernicke", "optic_lobe", "wernicke_area"),
    ("optic_to_multimodal", "optic_lobe", "multimodal_association"),
    ("multimodal_to_drosophila", "multimodal_association", "drosophila_core"),
    ("drosophila_to_multimodal", "drosophila_core", "multimodal_association"),
    ("optic_to_drosophila", "optic_lobe", "drosophila_core"),
)


@dataclass(frozen=True)
class RegionSlices:
    """Contiguous neuron index ranges for each anatomical population."""

    drosophila_core: slice
    cochlea_input: slice
    auditory_cortex_a1: slice
    wernicke_area: slice
    arcuate_fasciculus: slice
    broca_area: slice
    motor_cortex_m1: slice
    gaba_safety: slice
    optic_lobe: slice = field(default_factory=lambda: slice(0, 0))
    multimodal_association: slice = field(default_factory=lambda: slice(0, 0))

    @property
    def vocal_motor(self) -> slice:
        """Alias for M1 vocal tract motor neuron pool."""
        return self.motor_cortex_m1

    @property
    def arcuate_forward(self) -> slice:
        """Feedforward Wernicke -> Broca axonal bundle inside arcuate_fasciculus."""
        mid = self.arcuate_fasciculus.start + (
            self.arcuate_fasciculus.stop - self.arcuate_fasciculus.start
        ) // 2
        return slice(self.arcuate_fasciculus.start, mid)

    @property
    def arcuate_efference(self) -> slice:
        """Efference-copy Broca -> Wernicke axonal bundle inside arcuate_fasciculus."""
        mid = self.arcuate_fasciculus.start + (
            self.arcuate_fasciculus.stop - self.arcuate_fasciculus.start
        ) // 2
        return slice(mid, self.arcuate_fasciculus.stop)

    @property
    def cochlea_left(self) -> slice:
        """Left ear inner-hair-cell / spiral ganglion population (first half of cochlea_input)."""
        s, e = int(self.cochlea_input.start), int(self.cochlea_input.stop)
        if e <= s + 1:
            return self.cochlea_input
        return slice(s, s + (e - s) // 2)

    @property
    def cochlea_right(self) -> slice:
        """Right ear inner-hair-cell / spiral ganglion population (second half of cochlea_input)."""
        s, e = int(self.cochlea_input.start), int(self.cochlea_input.stop)
        if e <= s + 1:
            return self.cochlea_input
        return slice(s + (e - s) // 2, e)

    @property
    def superior_olive(self) -> slice:
        """Superior Olivary Complex / ILD-ITD binaural localization sub-pool at A1 entry."""
        s, e = int(self.auditory_cortex_a1.start), int(self.auditory_cortex_a1.stop)
        if e <= s:
            return slice(0, 0)
        return slice(s, min(e, s + 128))

    @property
    def auditory_converge(self) -> slice:
        """Central auditory convergence nucleus (Inferior Colliculus / Superior Olive) at A1 entry."""
        s, e = int(self.auditory_cortex_a1.start), int(self.auditory_cortex_a1.stop)
        if e <= s:
            return slice(0, 0)
        return slice(s, min(e, s + 256))

    @property
    def retina_left(self) -> slice:
        """Left eye anterior retinal population ([0% .. 22%] of optic_lobe)."""
        s, e = int(self.optic_lobe.start), int(self.optic_lobe.stop)
        cnt = e - s
        if cnt < 10:
            return self.optic_lobe
        return slice(s, s + int(round(0.22 * cnt)))

    @property
    def retina_left_fovea(self) -> slice:
        """Left eye central high-resolution fovea (first 50% of retina_left)."""
        sl = self.retina_left
        if sl.stop <= sl.start + 1:
            return sl
        return slice(sl.start, sl.start + (sl.stop - sl.start) // 2)

    @property
    def retina_left_periphery(self) -> slice:
        """Left eye wide-field peripheral rods (second 50% of retina_left)."""
        sl = self.retina_left
        if sl.stop <= sl.start + 1:
            return sl
        return slice(sl.start + (sl.stop - sl.start) // 2, sl.stop)

    @property
    def retina_right(self) -> slice:
        """Right eye anterior retinal population ([22% .. 44%] of optic_lobe)."""
        s, e = int(self.optic_lobe.start), int(self.optic_lobe.stop)
        cnt = e - s
        if cnt < 10:
            return self.optic_lobe
        return slice(s + int(round(0.22 * cnt)), s + int(round(0.44 * cnt)))

    @property
    def retina_right_fovea(self) -> slice:
        """Right eye central high-resolution fovea (first 50% of retina_right)."""
        sl = self.retina_right
        if sl.stop <= sl.start + 1:
            return sl
        return slice(sl.start, sl.start + (sl.stop - sl.start) // 2)

    @property
    def retina_right_periphery(self) -> slice:
        """Right eye wide-field peripheral rods (second 50% of retina_right)."""
        sl = self.retina_right
        if sl.stop <= sl.start + 1:
            return sl
        return slice(sl.start + (sl.stop - sl.start) // 2, sl.stop)

    @property
    def lgn_thalamus(self) -> slice:
        """Lateral Geniculate Nucleus thalamic relay ([44% .. 56%] of optic_lobe)."""
        s, e = int(self.optic_lobe.start), int(self.optic_lobe.stop)
        cnt = e - s
        if cnt < 10:
            return slice(0, 0)
        return slice(s + int(round(0.44 * cnt)), s + int(round(0.56 * cnt)))

    @property
    def lgn_left(self) -> slice:
        sl = self.lgn_thalamus
        if sl.stop <= sl.start + 1:
            return sl
        return slice(sl.start, sl.start + (sl.stop - sl.start) // 2)

    @property
    def lgn_right(self) -> slice:
        sl = self.lgn_thalamus
        if sl.stop <= sl.start + 1:
            return sl
        return slice(sl.start + (sl.stop - sl.start) // 2, sl.stop)

    @property
    def visual_v1(self) -> slice:
        """Posterior occipital visual cortex V1 ([56% .. 100%] of optic_lobe)."""
        s, e = int(self.optic_lobe.start), int(self.optic_lobe.stop)
        cnt = e - s
        if cnt < 10:
            return self.optic_lobe
        return slice(s + int(round(0.56 * cnt)), e)

    @property
    def visual_v1_left(self) -> slice:
        """Left hemisphere occipital visual cortex V1."""
        v1 = self.visual_v1
        s, e = int(v1.start), int(v1.stop)
        if e <= s + 1:
            return v1
        return slice(s, s + (e - s) // 2)

    @property
    def visual_v1_right(self) -> slice:
        """Right hemisphere occipital visual cortex V1."""
        v1 = self.visual_v1
        s, e = int(v1.start), int(v1.stop)
        if e <= s + 1:
            return v1
        return slice(s + (e - s) // 2, e)

    @property
    def parietal_spatial(self) -> slice:
        """Dorsal parietal spatial attention sub-pool (first third of multimodal_association)."""
        s, e = int(self.multimodal_association.start), int(self.multimodal_association.stop)
        if e <= s + 2:
            return self.multimodal_association
        return slice(s, s + (e - s) // 3)

    @property
    def prefrontal_right(self) -> slice:
        """Right-hemisphere prefrontal / prosodic / attention control executive pool."""
        return self.drosophila_core

    def as_dict(self) -> Dict[str, slice]:
        d = {
            "drosophila_core": self.drosophila_core,
            "cochlea_input": self.cochlea_input,
            "auditory_cortex_a1": self.auditory_cortex_a1,
            "wernicke_area": self.wernicke_area,
            "arcuate_fasciculus": self.arcuate_fasciculus,
            "broca_area": self.broca_area,
            "motor_cortex_m1": self.motor_cortex_m1,
            "gaba_safety": self.gaba_safety,
        }
        if self.optic_lobe.stop > self.optic_lobe.start:
            d["optic_lobe"] = self.optic_lobe
        if self.multimodal_association.stop > self.multimodal_association.start:
            d["multimodal_association"] = self.multimodal_association
        return d


class UnifiedBrainGraph:
    """Single unified sparse CSR/COO SNN graph across all anatomical regions."""

    def __init__(
        self,
        num_neurons: int,
        regions: RegionSlices,
        positions: torch.Tensor,
        is_inhibitory: torch.Tensor,
        pre_idx: torch.Tensor,
        post_idx: torch.Tensor,
        weights: torch.Tensor,
        is_plastic: torch.Tensor,
        device: torch.device,
    ) -> None:
        self.num_neurons = int(num_neurons)
        self.regions = regions
        self.device = device
        self.connectome_trace: Dict[str, object] = {}
        self.baseline_weights: Optional[torch.Tensor] = None
        self._last_prune_keep_mask: Optional[torch.Tensor] = None

        self.positions = positions.to(device=device, dtype=torch.float32)
        self.is_inhibitory = is_inhibitory.to(device=device, dtype=torch.bool)

        # Sort and deduplicate edges by (post_idx, pre_idx) for 1:1 CSR alignment
        pre_idx = pre_idx.to(device=device, dtype=torch.int64)
        post_idx = post_idx.to(device=device, dtype=torch.int64)
        weights = weights.to(device=device, dtype=torch.float32)
        is_plastic = is_plastic.to(device=device, dtype=torch.bool)

        flat_key = post_idx * self.num_neurons + pre_idx
        sort_order = torch.argsort(flat_key)
        pre_idx = pre_idx[sort_order]
        post_idx = post_idx[sort_order]
        weights = weights[sort_order]
        is_plastic = is_plastic[sort_order]
        flat_key = flat_key[sort_order]

        if flat_key.numel() > 1:
            unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
            unique_mask[1:] = flat_key[1:] != flat_key[:-1]
            pre_idx = pre_idx[unique_mask]
            post_idx = post_idx[unique_mask]
            weights = weights[unique_mask]
            is_plastic = is_plastic[unique_mask]

        self.pre_idx = pre_idx
        self.post_idx = post_idx
        self.weights = weights
        self.is_plastic = is_plastic
        self.W_csr = self._build_csr()

    @property
    def num_synapses(self) -> int:
        return int(self.weights.numel())

    def _build_csr(self) -> torch.Tensor:
        counts = torch.bincount(self.post_idx, minlength=self.num_neurons)
        crow = torch.zeros(self.num_neurons + 1, dtype=torch.int64, device=self.device)
        crow[1:] = torch.cumsum(counts, dim=0)
        return torch.sparse_csr_tensor(
            crow,
            self.pre_idx,
            self.weights.clone(),
            size=(self.num_neurons, self.num_neurons),
            device=self.device,
        )

    def sync_csr(self) -> None:
        """Update CSR matrix values in-place from self.weights after R-STDP."""
        self.W_csr.values().copy_(self.weights)

    def propagate_spikes(self, spikes: torch.Tensor) -> torch.Tensor:
        """Compute post-synaptic current vector I_syn = W_csr @ spikes."""
        return torch.mv(self.W_csr, spikes.to(dtype=torch.float32))

    def snapshot_weights(self) -> torch.Tensor:
        """Return a detached copy of current synaptic weights for ΔW tracing."""
        return self.weights.detach().clone()

    def get_broca_stage_slices(self, num_stages: int = 8) -> List[slice]:
        """Partition the excitatory core of broca_area into sequential slices."""
        b_s = self.regions.broca_area.start
        b_e = self.regions.broca_area.stop
        exc_end = b_s + int(max(num_stages, round((b_e - b_s) * 0.80)))
        exc_end = min(b_e, exc_end)
        n_exc = max(1, exc_end - b_s)
        edges = np.linspace(b_s, b_s + n_exc, num_stages + 1, dtype=int)
        return [slice(int(edges[k]), int(edges[k + 1])) for k in range(num_stages)]

    def tract_edge_mask(self, pre_region: str, post_region: str) -> torch.Tensor:
        """Boolean edge mask selecting synapses connecting pre_region -> post_region."""
        r_dict = self.regions.as_dict()
        if pre_region not in r_dict or post_region not in r_dict:
            return torch.zeros(self.num_synapses, dtype=torch.bool, device=self.device)
        p_sl = r_dict[pre_region]
        q_sl = r_dict[post_region]
        return (
            (self.pre_idx >= p_sl.start)
            & (self.pre_idx < p_sl.stop)
            & (self.post_idx >= q_sl.start)
            & (self.post_idx < q_sl.stop)
        )

    def region_incoming_mask(self, region_name: str) -> torch.Tensor:
        """Boolean edge mask selecting plastic synapses terminating inside region_name."""
        r_dict = self.regions.as_dict()
        if region_name not in r_dict:
            return torch.zeros(self.num_synapses, dtype=torch.bool, device=self.device)
        q_sl = r_dict[region_name]
        return (
            self.is_plastic
            & (self.post_idx >= q_sl.start)
            & (self.post_idx < q_sl.stop)
        )

    @torch.no_grad()
    def measure_tract_plasticity(
        self,
        baseline_weights: torch.Tensor,
        top_k: int = 8,
    ) -> Dict[str, Dict[str, object]]:
        """Measure synaptic weight deltas and top potentiated neurons per anatomical tract."""
        if baseline_weights.numel() != self.num_synapses:
            return {}
        base = baseline_weights.to(device=self.device, dtype=torch.float32)
        dw_mag = self.weights.abs() - base.abs()
        out: Dict[str, Dict[str, object]] = {}

        for tract_name, pre_reg, post_reg in ANATOMICAL_TRACTS:
            mask = self.tract_edge_mask(pre_reg, post_reg) & self.is_plastic
            count = int(mask.sum().item())
            if count == 0:
                continue

            idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
            t_dw = dw_mag[idxs]
            t_w_now = self.weights[idxs]
            t_w_before = base[idxs]
            t_pre = self.pre_idx[idxs]
            t_post = self.post_idx[idxs]

            pos_mask = t_dw > 1e-5
            neg_mask = t_dw < -1e-5
            k_sel = min(top_k, count)
            top_vals, top_loc = torch.topk(t_dw, k=k_sel, largest=True, sorted=True)

            top_synapses: List[Dict[str, object]] = []
            top_pre_ids: List[int] = []
            top_post_ids: List[int] = []
            for r in range(k_sel):
                li = int(top_loc[r].item())
                u = int(t_pre[li].item())
                v = int(t_post[li].item())
                top_pre_ids.append(u)
                top_post_ids.append(v)
                top_synapses.append(
                    {
                        "pre": u,
                        "post": v,
                        "w_before": float(t_w_before[li].item()),
                        "w_after": float(t_w_now[li].item()),
                        "dw": float(top_vals[r].item()),
                    }
                )

            out[tract_name] = {
                "pre_region": pre_reg,
                "post_region": post_reg,
                "num_synapses": count,
                "mean_weight": float(t_w_now.abs().mean().item()),
                "mean_dw": float(t_dw.mean().item()),
                "sum_positive_dw": float(t_dw[pos_mask].sum().item()) if pos_mask.any() else 0.0,
                "potentiated_count": int(pos_mask.sum().item()),
                "depressed_count": int(neg_mask.sum().item()),
                "max_dw": float(top_vals[0].item()) if k_sel > 0 else 0.0,
                "top_synapses": top_synapses,
                "top_pre_neurons": sorted(set(top_pre_ids)),
                "top_post_neurons": sorted(set(top_post_ids)),
            }
        return out

    @torch.no_grad()
    def measure_region_dw(self, baseline_weights: torch.Tensor) -> Dict[str, float]:
        """Compute mean magnitude weight change (ΔW) across incoming plastic synapses per region."""
        if baseline_weights.numel() != self.num_synapses:
            return {name: 0.0 for name in self.regions.as_dict()}
        base = baseline_weights.to(device=self.device, dtype=torch.float32)
        dw_mag = self.weights.abs() - base.abs()
        deltas: Dict[str, float] = {}
        for name in self.regions.as_dict():
            mask = self.region_incoming_mask(name)
            if mask.any():
                deltas[name] = float(dw_mag[mask].mean().item())
            else:
                deltas[name] = 0.0
        return deltas

    def broca_to_m1_mask(self) -> torch.Tensor:
        """Boolean edge mask covering all Broca -> M1 synapses, including neurogenesis tracts."""
        mask = self.tract_edge_mask("broca_area", "motor_cortex_m1")
        m1 = self.regions.motor_cortex_m1
        events = (
            self.connectome_trace.get("neurogenesis_events", [])
            if isinstance(self.connectome_trace, dict)
            else []
        )
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                rng = ev.get("broca_slice")
                if isinstance(rng, (list, tuple)) and len(rng) == 2:
                    s, e = max(0, int(rng[0])), min(self.num_neurons, int(rng[1]))
                    if e > s:
                        mask = mask | (
                            (self.pre_idx >= s)
                            & (self.pre_idx < e)
                            & (self.post_idx >= m1.start)
                            & (self.post_idx < m1.stop)
                        )
        return mask

    def broca_to_m1_exc_mask(self) -> torch.Tensor:
        """Boolean edge mask covering excitatory Broca -> M1 synapses (including neurogenesis)."""
        return self.broca_to_m1_mask() & (~self.is_inhibitory[self.pre_idx])

    @torch.no_grad()
    def enforce_motor_weight_floor(self, min_exc_weight: float = 0.04) -> int:
        """Clamp excitatory Broca -> M1 weights to at least `min_exc_weight`."""
        mask = self.broca_to_m1_exc_mask()
        below = mask & (self.weights < float(min_exc_weight))
        count = int(below.sum().item())
        if count > 0:
            self.weights[below] = float(min_exc_weight)
            self.sync_csr()
        return count

    def prune_weak_synapses(
        self,
        min_weight: float = 1e-3,
        eligibility: Optional[torch.Tensor] = None,
        protected_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        """Remove near-zero plastic synapses (except protected ones) and rebuild CSR structure."""
        keep_mask = (~self.is_plastic) | (self.weights.abs() >= min_weight)
        if protected_mask is not None and protected_mask.numel() == self.num_synapses:
            keep_mask = keep_mask | protected_mask.to(device=self.device, dtype=torch.bool)
        pruned_count = int((~keep_mask).sum().item())
        if pruned_count == 0:
            self._last_prune_keep_mask = None
            return 0, eligibility

        self._last_prune_keep_mask = keep_mask
        self.pre_idx = self.pre_idx[keep_mask]
        self.post_idx = self.post_idx[keep_mask]
        self.weights = self.weights[keep_mask]
        self.is_plastic = self.is_plastic[keep_mask]
        if eligibility is not None:
            eligibility = eligibility[keep_mask]
        if self.baseline_weights is not None and self.baseline_weights.numel() == keep_mask.numel():
            self.baseline_weights = self.baseline_weights[keep_mask]

        self.W_csr = self._build_csr()
        return pruned_count, eligibility

    @torch.no_grad()
    def measure_associative_saturation(
        self,
        w_max: float = 1.4,
        consolidation_thresh: float = 0.10,
    ) -> Tuple[float, int, int]:
        """Measure fraction of plastic associative synapses near saturation or consolidation."""
        assoc_mask = torch.zeros(self.num_neurons, dtype=torch.bool, device=self.device)
        for sl in (self.regions.wernicke_area, self.regions.broca_area):
            if sl.stop > sl.start:
                assoc_mask[sl.start : min(self.num_neurons, sl.stop)] = True

        events = (
            self.connectome_trace.get("neurogenesis_events", [])
            if isinstance(self.connectome_trace, dict)
            else []
        )
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                for key in ("wernicke_slice", "broca_slice"):
                    rng = ev.get(key)
                    if isinstance(rng, (list, tuple)) and len(rng) == 2:
                        s, e = max(0, int(rng[0])), min(self.num_neurons, int(rng[1]))
                        if e > s:
                            assoc_mask[s:e] = True

        assoc_plastic = self.is_plastic & assoc_mask[self.post_idx]
        total = int(assoc_plastic.sum().item())
        if total == 0:
            return 0.0, 0, 0

        base = (
            self.baseline_weights.to(device=self.device, dtype=torch.float32)
            if (self.baseline_weights is not None and self.baseline_weights.numel() == self.num_synapses)
            else self.weights
        )
        sat_mask = assoc_plastic & (
            (self.weights.abs() >= 0.80 * float(w_max))
            | ((self.weights - base).abs() > float(consolidation_thresh))
        )
        sat_count = int(sat_mask.sum().item())
        return sat_count / float(total), sat_count, total

    @torch.no_grad()
    def trigger_neurogenesis(
        self,
        lif: UnifiedLIFPopulation,
        rstdp: ThreeFactorRSTDP,
        new_wernicke: int = 128,
        new_arcuate: int = 32,
        new_broca: int = 96,
        density: float = 0.05,
        freeze_top_k: int = 12_000,
        young_lr_scale: float = 2.0,
        max_dynamic_neurons: int = 2048,
    ) -> Dict[str, object]:
        """Selectively freeze top-k consolidated associative synapses and grow young neurons + tracts."""
        if self.baseline_weights is None or self.baseline_weights.numel() != self.num_synapses:
            self.baseline_weights = self.snapshot_weights()
        else:
            self.baseline_weights = self.baseline_weights.to(device=self.device, dtype=torch.float32)

        assoc_mask = torch.zeros(self.num_neurons, dtype=torch.bool, device=self.device)
        for sl in (
            self.regions.wernicke_area,
            self.regions.arcuate_fasciculus,
            self.regions.broca_area,
        ):
            if sl.stop > sl.start:
                assoc_mask[sl.start : min(self.num_neurons, sl.stop)] = True
        ng_events = (
            self.connectome_trace.get("neurogenesis_events", [])
            if isinstance(self.connectome_trace, dict)
            else []
        )
        used_dyn = 0
        if isinstance(ng_events, list):
            for ev in ng_events:
                if not isinstance(ev, dict):
                    continue
                used_dyn += max(0, int(ev.get("neurons_added", 0)))
                for key in ("wernicke_slice", "arcuate_slice", "broca_slice"):
                    rng = ev.get(key)
                    if isinstance(rng, (list, tuple)) and len(rng) == 2:
                        s, e = max(0, int(rng[0])), min(self.num_neurons, int(rng[1]))
                        if e > s:
                            assoc_mask[s:e] = True

        dw_abs = (self.weights - self.baseline_weights).abs()
        assoc_edge = assoc_mask[self.pre_idx] | assoc_mask[self.post_idx]
        cand_mask = self.is_plastic & assoc_edge & (dw_abs > 0.10)
        cand_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(1)
        k_freeze = min(max(0, int(freeze_top_k)), int(cand_idx.numel()))
        if k_freeze > 0:
            if int(cand_idx.numel()) > k_freeze:
                _, top_loc = torch.topk(dw_abs[cand_idx], k=k_freeze, largest=True, sorted=False)
                freeze_idx = cand_idx[top_loc]
            else:
                freeze_idx = cand_idx
            self.is_plastic[freeze_idx] = False
            frozen_count = int(freeze_idx.numel())
        else:
            frozen_count = 0

        old_n = self.num_neurons
        rem_budget = max(0, int(max_dynamic_neurons) - used_dyn)
        nw = max(0, int(new_wernicke))
        na = max(0, int(new_arcuate))
        nb = max(0, int(new_broca))
        if (nw + na + nb) > rem_budget:
            if rem_budget <= 0:
                nw, na, nb = 0, 0, 0
            else:
                sc = float(rem_budget) / float(nw + na + nb)
                nw = int(math.floor(nw * sc))
                na = int(math.floor(na * sc))
                nb = max(0, rem_budget - nw - na)
        w_s, w_e = old_n, old_n + nw
        a_s, a_e = w_e, w_e + na
        b_s, b_e = a_e, a_e + nb
        n_added = nw + na + nb
        if n_added == 0:
            return {
                "neurons_added": 0,
                "synapses_added": 0,
                "frozen_synapses": frozen_count,
                "total_neurons": self.num_neurons,
                "total_synapses": self.num_synapses,
                "wernicke_slice": [w_s, w_e],
                "arcuate_slice": [a_s, a_e],
                "broca_slice": [b_s, b_e],
            }

        new_n = old_n + n_added
        pos_chunks: List[torch.Tensor] = [self.positions]
        inh_chunks: List[torch.Tensor] = [self.is_inhibitory]
        for count, ref_sl in (
            (nw, self.regions.wernicke_area),
            (na, self.regions.arcuate_fasciculus),
            (nb, self.regions.broca_area),
        ):
            if count <= 0:
                continue
            n_exc = int(round(count * 0.80))
            sub_inh = torch.zeros(count, dtype=torch.bool, device=self.device)
            if n_exc < count:
                sub_inh[n_exc:] = True
            inh_chunks.append(sub_inh)

            if ref_sl.stop > ref_sl.start:
                ref_pos = self.positions[ref_sl.start : ref_sl.stop]
                centroid = ref_pos.mean(dim=0, keepdim=True)
                spread = ref_pos.std(dim=0, unbiased=False).clamp(min=15.0)
            else:
                centroid = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
                spread = torch.full((3,), 15.0, dtype=torch.float32, device=self.device)
            sub_pos = centroid + torch.randn((count, 3), dtype=torch.float32, device=self.device) * spread
            pos_chunks.append(sub_pos)

        self.positions = torch.cat(pos_chunks, dim=0)
        self.is_inhibitory = torch.cat(inh_chunks, dim=0)
        self.num_neurons = new_n

        # Expand LIF neuron population tensors safely
        lif.num_neurons = new_n
        lif.v = torch.cat(
            [lif.v, torch.full((n_added,), lif.cfg.v_rest, dtype=torch.float32, device=self.device)],
            dim=0,
        )
        lif.i_syn = torch.cat(
            [lif.i_syn, torch.zeros(n_added, dtype=torch.float32, device=self.device)],
            dim=0,
        )
        lif.refrac_ms = torch.cat(
            [lif.refrac_ms, torch.zeros(n_added, dtype=torch.float32, device=self.device)],
            dim=0,
        )
        lif.theta_adapt = torch.cat(
            [lif.theta_adapt, torch.zeros(n_added, dtype=torch.float32, device=self.device)],
            dim=0,
        )
        lif.rate_hz = torch.cat(
            [
                lif.rate_hz,
                torch.full((n_added,), lif.cfg.target_rate_hz, dtype=torch.float32, device=self.device),
            ],
            dim=0,
        )
        lif.spikes = torch.cat(
            [lif.spikes, torch.zeros(n_added, dtype=torch.bool, device=self.device)],
            dim=0,
        )
        if getattr(lif, "noise_std_vec", None) is not None:
            lif.noise_std_vec = torch.cat(
                [
                    lif.noise_std_vec,
                    torch.full(
                        (n_added,),
                        max(0.0, float(lif.cfg.noise_std)),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                ],
                dim=0,
            )

        # Expand 3-Factor R-STDP neuron-indexed buffers
        rstdp.x_pre = torch.cat(
            [rstdp.x_pre, torch.zeros(n_added, dtype=torch.float32, device=self.device)],
            dim=0,
        )
        rstdp.x_post = torch.cat(
            [rstdp.x_post, torch.zeros(n_added, dtype=torch.float32, device=self.device)],
            dim=0,
        )
        rstdp._pending_spikes = torch.cat(
            [rstdp._pending_spikes, torch.zeros(n_added, dtype=torch.bool, device=self.device)],
            dim=0,
        )

        # Generate sparse plastic connections: A1 -> new_wernicke <-> new_arcuate <-> new_broca -> M1
        # plus excitatory working-memory recurrence inside new_broca
        p_conn = float(max(0.0, min(1.0, density)))
        w_sl = slice(w_s, w_e)
        a_sl = slice(a_s, a_e)
        b_sl = slice(b_s, b_e)
        b_exc_sl = slice(b_s, b_s + int(round(nb * 0.80)))
        projections = (
            (self.regions.auditory_cortex_a1, w_sl),
            (w_sl, a_sl),
            (a_sl, w_sl),
            (a_sl, b_sl),
            (b_sl, a_sl),
            (b_exc_sl, b_exc_sl),
            (b_sl, self.regions.motor_cortex_m1),
        )
        new_pre_parts: List[torch.Tensor] = []
        new_post_parts: List[torch.Tensor] = []
        for pre_sl, post_sl in projections:
            n_pre = pre_sl.stop - pre_sl.start
            n_post = post_sl.stop - post_sl.start
            if n_pre <= 0 or n_post <= 0 or p_conn <= 0.0:
                continue
            conn_mask = torch.rand((n_pre, n_post), device=self.device) < p_conn
            if pre_sl == post_sl:
                conn_mask.fill_diagonal_(False)
                if not conn_mask.any() and n_pre > 1:
                    conn_mask[0, 1] = True
            elif not conn_mask.any():
                r_idx = torch.randint(0, n_pre, (1,), device=self.device)
                c_idx = torch.randint(0, n_post, (1,), device=self.device)
                conn_mask[r_idx, c_idx] = True
            pairs = torch.nonzero(conn_mask, as_tuple=False)
            new_pre_parts.append(pairs[:, 0].to(torch.int64) + pre_sl.start)
            new_post_parts.append(pairs[:, 1].to(torch.int64) + post_sl.start)

        if new_pre_parts:
            new_pre = torch.cat(new_pre_parts, dim=0)
            new_post = torch.cat(new_post_parts, dim=0)
            mags = 0.04 + 0.08 * torch.rand(new_pre.numel(), dtype=torch.float32, device=self.device)
            new_weights = torch.where(self.is_inhibitory[new_pre], -mags, mags)
            new_plastic = torch.ones(new_pre.numel(), dtype=torch.bool, device=self.device)
        else:
            new_pre = torch.empty(0, dtype=torch.int64, device=self.device)
            new_post = torch.empty(0, dtype=torch.int64, device=self.device)
            new_weights = torch.empty(0, dtype=torch.float32, device=self.device)
            new_plastic = torch.empty(0, dtype=torch.bool, device=self.device)

        prev_synapses = self.num_synapses
        if rstdp.eligibility.numel() == prev_synapses:
            old_elig = rstdp.eligibility.to(device=self.device, dtype=torch.float32)
        else:
            old_elig = torch.zeros(prev_synapses, dtype=torch.float32, device=self.device)
        old_ltd = (
            rstdp.ltd_scale.to(device=self.device, dtype=torch.float32)
            if getattr(rstdp, "ltd_scale", None) is not None and rstdp.ltd_scale.numel() == prev_synapses
            else torch.ones(prev_synapses, dtype=torch.float32, device=self.device)
        )
        old_lr = (
            rstdp.lr_scale.to(device=self.device, dtype=torch.float32)
            if getattr(rstdp, "lr_scale", None) is not None and rstdp.lr_scale.numel() == prev_synapses
            else torch.ones(prev_synapses, dtype=torch.float32, device=self.device)
        )
        old_floor = (
            rstdp.min_weight_floor.to(device=self.device, dtype=torch.float32)
            if getattr(rstdp, "min_weight_floor", None) is not None
            and rstdp.min_weight_floor.numel() == prev_synapses
            else torch.zeros(prev_synapses, dtype=torch.float32, device=self.device)
        )

        pre_all = torch.cat([self.pre_idx, new_pre], dim=0)
        post_all = torch.cat([self.post_idx, new_post], dim=0)
        w_all = torch.cat([self.weights, new_weights], dim=0)
        base_all = torch.cat([self.baseline_weights, new_weights.clone()], dim=0)
        plastic_all = torch.cat([self.is_plastic, new_plastic], dim=0)
        elig_all = torch.cat(
            [old_elig, torch.zeros(new_pre.numel(), dtype=torch.float32, device=self.device)],
            dim=0,
        )
        ltd_all = torch.cat(
            [old_ltd, torch.ones(new_pre.numel(), dtype=torch.float32, device=self.device)],
            dim=0,
        )
        lr_all = torch.cat(
            [
                old_lr,
                torch.full(
                    (new_pre.numel(),),
                    float(young_lr_scale),
                    dtype=torch.float32,
                    device=self.device,
                ),
            ],
            dim=0,
        )
        floor_all = torch.cat(
            [old_floor, torch.zeros(new_pre.numel(), dtype=torch.float32, device=self.device)],
            dim=0,
        )

        flat_key = post_all * self.num_neurons + pre_all
        sort_order = torch.argsort(flat_key)
        pre_all = pre_all[sort_order]
        post_all = post_all[sort_order]
        w_all = w_all[sort_order]
        base_all = base_all[sort_order]
        plastic_all = plastic_all[sort_order]
        elig_all = elig_all[sort_order]
        ltd_all = ltd_all[sort_order]
        lr_all = lr_all[sort_order]
        floor_all = floor_all[sort_order]
        flat_key = flat_key[sort_order]

        if flat_key.numel() > 1:
            unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
            unique_mask[1:] = flat_key[1:] != flat_key[:-1]
            pre_all = pre_all[unique_mask]
            post_all = post_all[unique_mask]
            w_all = w_all[unique_mask]
            base_all = base_all[unique_mask]
            plastic_all = plastic_all[unique_mask]
            elig_all = elig_all[unique_mask]
            ltd_all = ltd_all[unique_mask]
            lr_all = lr_all[unique_mask]
            floor_all = floor_all[unique_mask]

        self.pre_idx = pre_all
        self.post_idx = post_all
        self.weights = w_all
        self.baseline_weights = base_all
        self.is_plastic = plastic_all
        rstdp.eligibility = elig_all
        rstdp.ltd_scale = ltd_all
        rstdp.lr_scale = lr_all
        rstdp.min_weight_floor = floor_all
        self._last_prune_keep_mask = None

        synapses_added = self.num_synapses - prev_synapses
        self.W_csr = self._build_csr()
        rstdp.rebuild_edge_masks(self)
        active_floor = float(old_floor.max().item()) if old_floor.numel() > 0 else 0.0
        if active_floor > 0.0:
            bm_exc = self.broca_to_m1_exc_mask()
            if bm_exc.any():
                rstdp.min_weight_floor[bm_exc] = torch.maximum(
                    rstdp.min_weight_floor[bm_exc],
                    torch.tensor(active_floor, dtype=torch.float32, device=self.device),
                )
                self.weights[bm_exc] = self.weights[bm_exc].clamp(min=active_floor)
        rstdp._apply_homeostatic_scaling(self)

        event: Dict[str, object] = {
            "neurons_added": int(n_added),
            "synapses_added": int(synapses_added),
            "frozen_synapses": int(frozen_count),
            "total_neurons": int(self.num_neurons),
            "total_synapses": int(self.num_synapses),
            "wernicke_slice": [int(w_s), int(w_e)],
            "arcuate_slice": [int(a_s), int(a_e)],
            "broca_slice": [int(b_s), int(b_e)],
        }
        if not isinstance(self.connectome_trace, dict):
            self.connectome_trace = {}
        events = self.connectome_trace.get("neurogenesis_events")
        if not isinstance(events, list):
            events = []
        events.append(event)
        self.connectome_trace["neurogenesis_events"] = events
        return event


def _connect_spatial_pools(
    rng: np.random.Generator,
    pre_start: int,
    pre_pos: np.ndarray,
    post_start: int,
    post_pos: np.ndarray,
    pre_inhib: np.ndarray,
    fan_out: int,
    sigma_um: float,
    weight_scale: float,
    allow_self: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D distance-weighted sparse connections between two neuron pools."""
    n_pre = len(pre_pos)
    n_post = len(post_pos)
    if n_pre == 0 or n_post == 0 or fan_out <= 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    k = min(fan_out, n_post)
    cand_size = min(n_post, max(k * 8, 64))

    pre_chunks = []
    post_chunks = []
    for i in range(n_pre):
        cands = (
            rng.choice(n_post, size=cand_size, replace=False)
            if cand_size < n_post
            else np.arange(n_post)
        )
        if not allow_self and pre_start == post_start:
            cands = cands[cands != i]
        if len(cands) == 0:
            continue

        diffs = post_pos[cands] - pre_pos[i]
        dist2 = np.sum(diffs * diffs, axis=1)
        probs = np.exp(-dist2 / (2.0 * sigma_um * sigma_um)) + 1e-6
        probs /= probs.sum()

        chosen = rng.choice(cands, size=min(k, len(cands)), replace=False, p=probs)
        pre_chunks.append(np.full(len(chosen), pre_start + i, dtype=np.int64))
        post_chunks.append(post_start + chosen.astype(np.int64))

    if not pre_chunks:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    pre_arr = np.concatenate(pre_chunks)
    post_arr = np.concatenate(post_chunks)
    mag = rng.uniform(0.55, 1.25, size=len(pre_arr)).astype(np.float32) * weight_scale
    inhib_mask = pre_inhib[pre_arr - pre_start]
    w_arr = np.where(inhib_mask, -mag * 1.4, mag).astype(np.float32)
    return pre_arr, post_arr, w_arr


def _connect_uniform_pools(
    rng: np.random.Generator,
    pre_ids: np.ndarray,
    post_ids: np.ndarray,
    pre_inhib_global: np.ndarray,
    fan_out: int,
    weight_scale: float,
    allow_self: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate uniform random sparse projections from explicit pre_ids -> post_ids."""
    if len(pre_ids) == 0 or len(post_ids) == 0 or fan_out <= 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    pre_chunks = []
    post_chunks = []
    for u in pre_ids:
        pool = post_ids if allow_self else post_ids[post_ids != u]
        if len(pool) == 0:
            continue
        k = min(fan_out, len(pool))
        chosen = rng.choice(pool, size=k, replace=False)
        pre_chunks.append(np.full(k, int(u), dtype=np.int64))
        post_chunks.append(chosen.astype(np.int64))

    if not pre_chunks:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    pre_arr = np.concatenate(pre_chunks)
    post_arr = np.concatenate(post_chunks)
    mag = rng.uniform(0.60, 1.20, size=len(pre_arr)).astype(np.float32) * weight_scale
    w_arr = np.where(pre_inhib_global[pre_arr], -mag * 1.4, mag).astype(np.float32)
    return pre_arr, post_arr, w_arr


def build_unified_brain(
    connectome_bundle: Dict[str, object],
    num_cochlea: int = 256,
    num_a1: int = 1024,
    num_wernicke: int = 1536,
    num_arcuate: int = 512,
    num_broca: int = 1024,
    num_motor: int = 192,
    num_gaba_safety: int = 128,
    num_optic: int = 0,
    num_multimodal: int = 0,
    scale_preset: Optional[str] = None,
    device: Optional[torch.device] = None,
    seed: int = 1337,
) -> UnifiedBrainGraph:
    """Assemble the unified anatomical SNN graph on top of the Drosophila connectome."""
    if scale_preset == "v7_22k":
        num_cochlea = 64
        num_a1 = 512
        num_wernicke = 1024
        num_arcuate = 512
        num_broca = 1024
        num_motor = 224
        num_gaba_safety = 256
        num_optic = 8192
        num_multimodal = 9216

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(seed)

    fly_edge_index = connectome_bundle["edge_index"].numpy()
    fly_weights = connectome_bundle["edge_weight"].numpy()
    fly_pos = connectome_bundle["positions"].numpy()
    fly_inhib = connectome_bundle["is_inhibitory"].numpy()
    n_fly = int(fly_pos.shape[0])

    # Define contiguous anatomical region slices
    s_fly = slice(0, n_fly)
    s_cochlea = slice(n_fly, n_fly + num_cochlea)
    s_a1 = slice(s_cochlea.stop, s_cochlea.stop + num_a1)
    s_wernicke = slice(s_a1.stop, s_a1.stop + num_wernicke)
    s_arcuate = slice(s_wernicke.stop, s_wernicke.stop + num_arcuate)
    s_broca = slice(s_arcuate.stop, s_arcuate.stop + num_broca)
    s_motor = slice(s_broca.stop, s_broca.stop + num_motor)
    s_gaba = slice(s_motor.stop, s_motor.stop + num_gaba_safety)
    cur_end = s_gaba.stop
    if num_optic > 0:
        s_optic = slice(cur_end, cur_end + num_optic)
        cur_end = s_optic.stop
    else:
        s_optic = slice(0, 0)
    if num_multimodal > 0:
        s_multimodal = slice(cur_end, cur_end + num_multimodal)
        cur_end = s_multimodal.stop
    else:
        s_multimodal = slice(0, 0)
    n_total = cur_end

    regions = RegionSlices(
        drosophila_core=s_fly,
        cochlea_input=s_cochlea,
        auditory_cortex_a1=s_a1,
        wernicke_area=s_wernicke,
        arcuate_fasciculus=s_arcuate,
        broca_area=s_broca,
        motor_cortex_m1=s_motor,
        gaba_safety=s_gaba,
        optic_lobe=s_optic,
        multimodal_association=s_multimodal,
    )

    # 3D Spatial Layout (micrometers) with monotonic tonotopic axis in Cochlea/A1
    positions = np.zeros((n_total, 3), dtype=np.float32)
    positions[s_fly] = fly_pos

    positions[s_cochlea, 0] = np.linspace(-160.0, 160.0, num_cochlea, dtype=np.float32)
    positions[s_cochlea, 1] = 140.0
    positions[s_cochlea, 2] = -40.0

    # A1: 64 tonotopic columns (80% excitatory, 20% local inhibitory)
    n_a1_exc = max(64, int(round(num_a1 * 0.80)))
    if n_a1_exc >= num_a1:
        n_a1_exc = max(1, num_a1 - 1)
    n_a1_inh = num_a1 - n_a1_exc
    a1_exc_slice = slice(s_a1.start, s_a1.start + n_a1_exc)
    a1_inh_slice = slice(s_a1.start + n_a1_exc, s_a1.stop)

    positions[a1_exc_slice, 0] = np.linspace(-160.0, 160.0, n_a1_exc, dtype=np.float32)
    positions[a1_exc_slice, 1] = 200.0 + rng.normal(0.0, 6.0, size=n_a1_exc).astype(np.float32)
    positions[a1_exc_slice, 2] = rng.normal(0.0, 8.0, size=n_a1_exc).astype(np.float32)
    if n_a1_inh > 0:
        positions[a1_inh_slice, 0] = np.linspace(-160.0, 160.0, n_a1_inh, dtype=np.float32)
        positions[a1_inh_slice, 1] = 200.0
        positions[a1_inh_slice, 2] = rng.normal(0.0, 6.0, size=n_a1_inh).astype(np.float32)

    # Wernicke area: auditory-phonetic attractor sheet
    n_w_exc = max(8, int(round(num_wernicke * 0.80)))
    if n_w_exc >= num_wernicke:
        n_w_exc = max(1, num_wernicke - 1)
    n_w_inh = num_wernicke - n_w_exc
    w_exc_slice = slice(s_wernicke.start, s_wernicke.start + n_w_exc)
    w_inh_slice = slice(s_wernicke.start + n_w_exc, s_wernicke.stop)

    positions[w_exc_slice, 0] = (
        np.linspace(-160.0, 160.0, n_w_exc, dtype=np.float32)
        + rng.normal(0.0, 12.0, size=n_w_exc).astype(np.float32)
    )
    positions[w_exc_slice, 1] = 260.0 + rng.normal(0.0, 22.0, size=n_w_exc).astype(np.float32)
    positions[w_exc_slice, 2] = 40.0 + rng.normal(0.0, 20.0, size=n_w_exc).astype(np.float32)
    if n_w_inh > 0:
        positions[w_inh_slice, 0] = np.linspace(-160.0, 160.0, n_w_inh, dtype=np.float32)
        positions[w_inh_slice, 1] = 260.0 + rng.normal(0.0, 18.0, size=n_w_inh).astype(np.float32)
        positions[w_inh_slice, 2] = 40.0 + rng.normal(0.0, 18.0, size=n_w_inh).astype(np.float32)

    # Arcuate fasciculus: forward (Wernicke -> Broca) & efference (Broca -> Wernicke)
    s_arc_fwd = regions.arcuate_forward
    s_arc_bwd = regions.arcuate_efference
    n_arc_fwd = s_arc_fwd.stop - s_arc_fwd.start
    n_arc_bwd = s_arc_bwd.stop - s_arc_bwd.start
    if n_arc_fwd > 0:
        positions[s_arc_fwd, 0] = np.linspace(-150.0, 150.0, n_arc_fwd, dtype=np.float32)
        positions[s_arc_fwd, 1] = 310.0
        positions[s_arc_fwd, 2] = 60.0
    if n_arc_bwd > 0:
        positions[s_arc_bwd, 0] = np.linspace(-150.0, 150.0, n_arc_bwd, dtype=np.float32)
        positions[s_arc_bwd, 1] = 310.0
        positions[s_arc_bwd, 2] = 20.0

    # Broca area: 8 sequential excitatory motor stages + local inhibitory timing controllers
    n_broca_exc = max(8, int(round(num_broca * 0.80)))
    if n_broca_exc >= num_broca:
        n_broca_exc = max(1, num_broca - 1)
    n_broca_inh = num_broca - n_broca_exc
    broca_exc_slice = slice(s_broca.start, s_broca.start + n_broca_exc)
    broca_inh_slice = slice(s_broca.start + n_broca_exc, s_broca.stop)

    positions[broca_exc_slice, 0] = np.linspace(-150.0, 150.0, n_broca_exc, dtype=np.float32)
    positions[broca_exc_slice, 1] = 360.0 + rng.normal(0.0, 12.0, size=n_broca_exc).astype(np.float32)
    positions[broca_exc_slice, 2] = 40.0 + rng.normal(0.0, 12.0, size=n_broca_exc).astype(np.float32)
    if n_broca_inh > 0:
        positions[broca_inh_slice, 0] = np.linspace(-150.0, 150.0, n_broca_inh, dtype=np.float32)
        positions[broca_inh_slice, 1] = 360.0
        positions[broca_inh_slice, 2] = 40.0

    # Motor cortex M1: 6 functional vocal tract pools
    positions[s_motor, 0] = np.linspace(-140.0, 140.0, num_motor, dtype=np.float32)
    positions[s_motor, 1] = 420.0 + rng.normal(0.0, 8.0, size=num_motor).astype(np.float32)
    positions[s_motor, 2] = -20.0 + rng.normal(0.0, 8.0, size=num_motor).astype(np.float32)

    # GABA safety interneurons distributed across volume
    positions[s_gaba, 0] = rng.normal(0.0, 150.0, size=num_gaba_safety).astype(np.float32)
    positions[s_gaba, 1] = rng.uniform(0.0, 400.0, size=num_gaba_safety).astype(np.float32)
    positions[s_gaba, 2] = rng.normal(10.0, 50.0, size=num_gaba_safety).astype(np.float32)

    if num_optic > 0:
        side = max(1, int(np.ceil(np.sqrt(num_optic))))
        gx, gy = np.meshgrid(
            np.linspace(-180.0, 180.0, side, dtype=np.float32),
            np.linspace(-180.0, 180.0, side, dtype=np.float32),
        )
        coords = np.stack(
            [gx.ravel(), np.full(gx.size, -220.0, dtype=np.float32), gy.ravel()],
            axis=1,
        )
        positions[s_optic] = coords[:num_optic]
    if num_multimodal > 0:
        positions[s_multimodal, 0] = rng.normal(0.0, 120.0, size=num_multimodal).astype(np.float32)
        positions[s_multimodal, 1] = rng.uniform(40.0, 220.0, size=num_multimodal).astype(np.float32)
        positions[s_multimodal, 2] = rng.normal(60.0, 60.0, size=num_multimodal).astype(np.float32)

    # Dale's Law E/I assignment
    is_inhib = np.zeros(n_total, dtype=bool)
    is_inhib[s_fly] = fly_inhib
    is_inhib[s_cochlea] = False
    is_inhib[a1_exc_slice] = False
    if n_a1_inh > 0:
        is_inhib[a1_inh_slice] = True
    is_inhib[w_exc_slice] = False
    if n_w_inh > 0:
        is_inhib[w_inh_slice] = True
    is_inhib[s_arcuate] = False
    is_inhib[broca_exc_slice] = False
    if n_broca_inh > 0:
        is_inhib[broca_inh_slice] = True
    is_inhib[s_motor] = False
    is_inhib[s_gaba] = True
    if num_optic > 0:
        is_inhib[s_optic] = False
    if num_multimodal > 0:
        n_mm_exc = max(1, int(round(num_multimodal * 0.90)))
        is_inhib[s_multimodal.start : s_multimodal.start + n_mm_exc] = False
        if n_mm_exc < num_multimodal:
            is_inhib[s_multimodal.start + n_mm_exc : s_multimodal.stop] = True

    pre_list = [fly_edge_index[0].astype(np.int64)]
    post_list = [fly_edge_index[1].astype(np.int64)]
    w_list = [fly_weights.astype(np.float32)]
    plastic_list = [np.ones(len(fly_weights), dtype=bool)]

    def add_spatial(
        p_slice: slice,
        q_slice: slice,
        target_in_deg: int,
        sigma_um: float,
        weight_scale: float,
        plastic: bool,
        allow_self: bool = False,
    ) -> None:
        n_p = p_slice.stop - p_slice.start
        n_q = q_slice.stop - q_slice.start
        if n_p <= 0 or n_q <= 0:
            return
        fan_out = max(1, min(n_q, int(round(target_in_deg * n_q / n_p))))
        pr, po, ww = _connect_spatial_pools(
            rng=rng,
            pre_start=p_slice.start,
            pre_pos=positions[p_slice],
            post_start=q_slice.start,
            post_pos=positions[q_slice],
            pre_inhib=is_inhib[p_slice],
            fan_out=fan_out,
            sigma_um=sigma_um,
            weight_scale=weight_scale,
            allow_self=allow_self,
        )
        if len(ww) > 0:
            pre_list.append(pr)
            post_list.append(po)
            w_list.append(ww)
            plastic_list.append(np.full(len(ww), plastic, dtype=bool))

    def add_uniform(
        pre_ids: np.ndarray,
        post_ids: np.ndarray,
        fan_out: int,
        weight_scale: float,
        plastic: bool,
        allow_self: bool = False,
    ) -> None:
        pr, po, ww = _connect_uniform_pools(
            rng=rng,
            pre_ids=pre_ids,
            post_ids=post_ids,
            pre_inhib_global=is_inhib,
            fan_out=fan_out,
            weight_scale=weight_scale,
            allow_self=allow_self,
        )
        if len(ww) > 0:
            pre_list.append(pr)
            post_list.append(po)
            w_list.append(ww)
            plastic_list.append(np.full(len(ww), plastic, dtype=bool))

    # 1. Cochlea -> A1 strict tonotopic columnar wiring (64 ERB bands -> 64 A1 columns)
    coch_bands = np.floor(np.arange(num_cochlea, dtype=np.float32) * 64.0 / max(1, num_cochlea))
    a1_cols = np.floor(np.arange(n_a1_exc, dtype=np.float32) * 64.0 / max(1, n_a1_exc))
    fan_c_a1 = max(4, min(n_a1_exc, int(round(6.0 * n_a1_exc / max(1, num_cochlea)))))
    c_pre_chunks = []
    c_post_chunks = []
    for i in range(num_cochlea):
        dist_col = np.abs(a1_cols - coch_bands[i])
        probs = np.exp(-(dist_col / 0.85) ** 2) + 1e-7
        probs /= probs.sum()
        chosen = rng.choice(n_a1_exc, size=fan_c_a1, replace=False, p=probs)
        c_pre_chunks.append(np.full(fan_c_a1, s_cochlea.start + i, dtype=np.int64))
        c_post_chunks.append(a1_exc_slice.start + chosen.astype(np.int64))
    c_pre_arr = np.concatenate(c_pre_chunks)
    c_post_arr = np.concatenate(c_post_chunks)
    c_w_arr = rng.uniform(0.32, 0.48, size=len(c_pre_arr)).astype(np.float32)
    pre_list.append(c_pre_arr)
    post_list.append(c_post_arr)
    w_list.append(c_w_arr)
    plastic_list.append(np.ones(len(c_w_arr), dtype=bool))

    # 2. A1 local columnar reverberation & Mexican-hat lateral inhibition
    add_spatial(a1_exc_slice, a1_exc_slice, target_in_deg=4, sigma_um=14.0, weight_scale=0.12, plastic=True)
    if n_a1_inh > 0:
        add_spatial(a1_exc_slice, a1_inh_slice, target_in_deg=4, sigma_um=14.0, weight_scale=0.32, plastic=False)
        # Flanking lateral inhibition onto neighboring columns (1 <= |c_post - c_pre| <= 5)
        a1_inh_cols = np.floor(np.arange(n_a1_inh, dtype=np.float32) * 64.0 / max(1, n_a1_inh))
        inh_pre_c = []
        inh_post_c = []
        fan_inh = min(n_a1_exc, max(8, int(round(10.0 * n_a1_exc / n_a1_inh))))
        for j in range(n_a1_inh):
            dc = np.abs(a1_cols - a1_inh_cols[j])
            flank = np.where((dc >= 1.0) & (dc <= 5.0))[0]
            if len(flank) == 0:
                flank = np.arange(n_a1_exc)
            chosen = rng.choice(flank, size=min(fan_inh, len(flank)), replace=False)
            inh_pre_c.append(np.full(len(chosen), a1_inh_slice.start + j, dtype=np.int64))
            inh_post_c.append(a1_exc_slice.start + chosen.astype(np.int64))
        pre_inh_arr = np.concatenate(inh_pre_c)
        post_inh_arr = np.concatenate(inh_post_c)
        w_inh_arr = -rng.uniform(0.32, 0.56, size=len(pre_inh_arr)).astype(np.float32)
        pre_list.append(pre_inh_arr)
        post_list.append(post_inh_arr)
        w_list.append(w_inh_arr)
        plastic_list.append(np.zeros(len(w_inh_arr), dtype=bool))

    # 3. A1 -> Wernicke Area (topographic + cross-band integrative afferents)
    add_spatial(a1_exc_slice, w_exc_slice, target_in_deg=7, sigma_um=55.0, weight_scale=0.23, plastic=True)
    add_spatial(a1_exc_slice, w_exc_slice, target_in_deg=2, sigma_um=190.0, weight_scale=0.14, plastic=True)

    # 4. Wernicke local reverberation + WTA lateral inhibition
    add_spatial(w_exc_slice, w_exc_slice, target_in_deg=6, sigma_um=42.0, weight_scale=0.13, plastic=True)
    if n_w_inh > 0:
        add_spatial(w_exc_slice, w_inh_slice, target_in_deg=8, sigma_um=60.0, weight_scale=0.34, plastic=False)
        add_spatial(w_inh_slice, w_exc_slice, target_in_deg=12, sigma_um=125.0, weight_scale=0.40, plastic=False)

    # 5. Drosophila Core <-> Wernicke Area (associative drive & memory gating)
    add_spatial(s_fly, w_exc_slice, target_in_deg=3, sigma_um=280.0, weight_scale=0.13, plastic=True)
    add_spatial(w_exc_slice, s_fly, target_in_deg=3, sigma_um=280.0, weight_scale=0.12, plastic=True)

    if num_optic > 0:
        add_spatial(s_optic, w_exc_slice, target_in_deg=4, sigma_um=240.0, weight_scale=0.22, plastic=True)
        add_spatial(s_optic, s_fly, target_in_deg=2, sigma_um=280.0, weight_scale=0.16, plastic=True)

    # 6. Arcuate Fasciculus bidirectional tract (Wernicke <-> Arcuate <-> Broca)
    add_spatial(w_exc_slice, s_arc_fwd, target_in_deg=9, sigma_um=55.0, weight_scale=0.22, plastic=True)
    add_spatial(s_arc_fwd, broca_exc_slice, target_in_deg=8, sigma_um=115.0, weight_scale=0.19, plastic=True)
    add_spatial(broca_exc_slice, s_arc_bwd, target_in_deg=7, sigma_um=65.0, weight_scale=0.17, plastic=True)
    add_spatial(s_arc_bwd, w_exc_slice, target_in_deg=3, sigma_um=75.0, weight_scale=0.14, plastic=True)

    # 7. Broca Area hierarchical sequential generator (8 stages S_0 .. S_7 + I_0 .. I_7)
    num_stages = 8
    exc_edges = np.linspace(broca_exc_slice.start, broca_exc_slice.stop, num_stages + 1, dtype=int)
    inh_edges = np.linspace(broca_inh_slice.start, broca_inh_slice.stop, num_stages + 1, dtype=int)
    broca_stage_ids = [np.arange(int(exc_edges[k]), int(exc_edges[k + 1]), dtype=np.int64) for k in range(num_stages)]
    broca_inh_ids = [np.arange(int(inh_edges[k]), int(inh_edges[k + 1]), dtype=np.int64) for k in range(num_stages)]

    for k in range(num_stages):
        sk = broca_stage_ids[k]
        sk_next = broca_stage_ids[(k + 1) % num_stages]
        ik = broca_inh_ids[k]
        # Within-stage excitation
        add_uniform(sk, sk, fan_out=min(4, max(1, len(sk) - 1)), weight_scale=0.12, plastic=True)
        # Sequential stage transition S_k -> S_{k+1} (damped wrap S_7 -> S_0 so sequence returns to rest)
        next_fan = 6 if k < (num_stages - 1) else 4
        next_w = 0.23 if k < (num_stages - 1) else 0.11
        add_uniform(sk, sk_next, fan_out=min(next_fan, len(sk_next)), weight_scale=next_w, plastic=True, allow_self=True)
        if len(ik) > 0:
            # Stage -> local interneuron
            add_uniform(sk, ik, fan_out=min(4, len(ik)), weight_scale=0.20, plastic=False, allow_self=True)
            # Balanced delayed self-termination + gentle lateral stage competition
            add_uniform(ik, sk, fan_out=min(8, len(sk)), weight_scale=0.19, plastic=False, allow_self=True)
            other_stages = np.concatenate([
                broca_stage_ids[m]
                for m in range(num_stages)
                if m not in (k, (k + 1) % num_stages)
            ])
            if len(other_stages) > 0:
                add_uniform(ik, other_stages, fan_out=min(8, len(other_stages)), weight_scale=0.15, plastic=False, allow_self=True)

    # Drosophila Core <-> Broca bidirectional cognitive gating
    add_spatial(s_fly, broca_exc_slice, target_in_deg=3, sigma_um=280.0, weight_scale=0.14, plastic=True)
    add_spatial(broca_exc_slice, s_fly, target_in_deg=3, sigma_um=280.0, weight_scale=0.12, plastic=True)

    # 8. Broca -> M1 Motor Cortex (continuous articulatory sweep preferences across 8 Broca stages)
    p_sz = max(6, num_motor // 6)
    def _m1_slice(p_idx: int, half: Optional[int] = None) -> np.ndarray:
        s = s_motor.start + p_idx * p_sz
        e = s_motor.stop if p_idx == 5 else min(s_motor.stop, s + p_sz)
        if half is None:
            return np.arange(s, e, dtype=np.int64)
        mid = (s + e) // 2
        return np.arange(s, mid, dtype=np.int64) if half == 0 else np.arange(mid, e, dtype=np.int64)

    m1_voicing = _m1_slice(0)
    m1_f0_lo, m1_f0_hi = _m1_slice(1, 0), _m1_slice(1, 1)
    m1_f1_open, m1_f1_close = _m1_slice(2, 0), _m1_slice(2, 1)
    m1_f2_front, m1_f2_back = _m1_slice(3, 0), _m1_slice(3, 1)
    m1_f3_spread, m1_f3_round = _m1_slice(4, 0), _m1_slice(4, 1)
    m1_asp = _m1_slice(5)

    stage_m1_targets = [
        np.concatenate([m1_voicing, m1_f0_hi, m1_f1_open, m1_f2_back, m1_f3_spread]),
        np.concatenate([m1_voicing, m1_f0_hi, m1_f1_open, m1_f2_front, m1_f3_spread]),
        np.concatenate([m1_voicing, m1_f0_lo, m1_f1_close, m1_f2_front, m1_f3_spread]),
        np.concatenate([m1_asp, m1_f0_lo, m1_f1_close, m1_f2_front, m1_f3_round]),
        np.concatenate([m1_voicing, m1_f0_hi, m1_f1_open, m1_f2_front, m1_f3_round]),
        np.concatenate([m1_voicing, m1_f0_lo, m1_f1_close, m1_f2_back, m1_f3_round]),
        np.concatenate([m1_voicing, m1_f0_hi, m1_f1_open, m1_f2_back, m1_f3_spread]),
        np.concatenate([m1_asp, m1_f0_lo, m1_f1_close, m1_f2_back, m1_f3_round]),
    ]
    for k in range(num_stages):
        sk = broca_stage_ids[k]
        tgt_m1 = stage_m1_targets[k]
        fan_m1 = max(3, min(len(tgt_m1), int(round(14.0 * num_motor / max(1, n_broca_exc)))))
        add_uniform(sk, tgt_m1, fan_out=fan_m1, weight_scale=0.36, plastic=True, allow_self=True)

    # 9. Global GABAergic Safety Circuit (fixed homeostatic E/I loop across all regions)
    add_spatial(s_fly, s_gaba, target_in_deg=4, sigma_um=320.0, weight_scale=0.18, plastic=False)
    add_spatial(a1_exc_slice, s_gaba, target_in_deg=5, sigma_um=320.0, weight_scale=0.22, plastic=False)
    add_spatial(w_exc_slice, s_gaba, target_in_deg=6, sigma_um=320.0, weight_scale=0.20, plastic=False)
    add_spatial(broca_exc_slice, s_gaba, target_in_deg=6, sigma_um=320.0, weight_scale=0.22, plastic=False)

    add_spatial(s_gaba, s_fly, target_in_deg=4, sigma_um=380.0, weight_scale=0.30, plastic=False)
    add_spatial(s_gaba, a1_exc_slice, target_in_deg=4, sigma_um=380.0, weight_scale=0.28, plastic=False)
    add_spatial(s_gaba, w_exc_slice, target_in_deg=4, sigma_um=380.0, weight_scale=0.28, plastic=False)
    add_spatial(s_gaba, s_arcuate, target_in_deg=4, sigma_um=380.0, weight_scale=0.30, plastic=False)
    add_spatial(s_gaba, broca_exc_slice, target_in_deg=5, sigma_um=380.0, weight_scale=0.32, plastic=False)
    add_spatial(s_gaba, s_motor, target_in_deg=4, sigma_um=380.0, weight_scale=0.26, plastic=False)

    # 10. Optional Optic <-> Multimodal <-> Drosophila <-> Wernicke audiovisual wiring
    if num_optic > 0:
        opt_ids = np.arange(s_optic.start, s_optic.stop, dtype=np.int64)
        add_uniform(opt_ids, np.arange(s_fly.start, s_fly.stop, dtype=np.int64), fan_out=2, weight_scale=0.04, plastic=True)
        add_uniform(opt_ids, np.arange(w_exc_slice.start, w_exc_slice.stop, dtype=np.int64), fan_out=2, weight_scale=0.04, plastic=True)
        if num_multimodal > 0:
            mm_ids = np.arange(s_multimodal.start, s_multimodal.stop, dtype=np.int64)
            add_uniform(opt_ids, mm_ids, fan_out=4, weight_scale=0.045, plastic=True)
            add_uniform(mm_ids, np.arange(s_fly.start, s_fly.stop, dtype=np.int64), fan_out=3, weight_scale=0.04, plastic=True)
            add_uniform(mm_ids, np.arange(w_exc_slice.start, w_exc_slice.stop, dtype=np.int64), fan_out=3, weight_scale=0.04, plastic=True)
    elif num_multimodal > 0:
        mm_ids = np.arange(s_multimodal.start, s_multimodal.stop, dtype=np.int64)
        add_uniform(mm_ids, np.arange(s_fly.start, s_fly.stop, dtype=np.int64), fan_out=3, weight_scale=0.04, plastic=True)

    all_pre = torch.from_numpy(np.concatenate(pre_list))
    all_post = torch.from_numpy(np.concatenate(post_list))
    all_w = torch.from_numpy(np.concatenate(w_list))
    all_plastic = torch.from_numpy(np.concatenate(plastic_list))

    return UnifiedBrainGraph(
        num_neurons=n_total,
        regions=regions,
        positions=torch.from_numpy(positions),
        is_inhibitory=torch.from_numpy(is_inhib),
        pre_idx=all_pre,
        post_idx=all_post,
        weights=all_w,
        is_plastic=all_plastic,
        device=device,
    )


@torch.no_grad()
def boost_cortico_motor_coupling(
    graph: UnifiedBrainGraph,
    gain: float = 1.60,
    max_incoming_exc: float = 7.5,
) -> int:
    """Strengthen excitatory Broca -> M1 synapses within homeostatic bounds."""
    bm_mask = graph.tract_edge_mask("broca_area", "motor_cortex_m1") & (graph.weights > 0.0)
    count = int(bm_mask.sum().item())
    if count == 0:
        return 0

    graph.weights[bm_mask] = (graph.weights[bm_mask] * gain).clamp(max=1.4)

    m_s, m_e = graph.regions.motor_cortex_m1.start, graph.regions.motor_cortex_m1.stop
    exc_motor = (graph.post_idx >= m_s) & (graph.post_idx < m_e) & (graph.weights > 0.0)
    post_m = graph.post_idx[exc_motor]
    w_m = graph.weights[exc_motor]
    incoming = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
    incoming.scatter_add_(0, post_m, w_m)
    over = incoming > max_incoming_exc
    if over.any():
        scale = torch.ones_like(incoming)
        scale[over] = max_incoming_exc / incoming[over].clamp(min=1e-6)
        graph.weights[exc_motor] = w_m * scale[post_m]

    graph.sync_csr()
    return count


@torch.no_grad()
def boost_broca_working_memory(
    graph: UnifiedBrainGraph,
    rstdp: Optional[ThreeFactorRSTDP] = None,
    gain: float = 1.90,
    add_recurrent_density: float = 0.055,
    w_init: float = 0.23,
    max_incoming_exc: float = 7.5,
    seed: int = 77,
) -> Dict[str, int]:
    """Strengthen Broca excitatory recurrence and add sparse working-memory loops."""
    broca_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    b_s, b_e = graph.regions.broca_area.start, graph.regions.broca_area.stop
    if b_e > b_s:
        broca_mask[b_s : min(graph.num_neurons, b_e)] = True
    events = (
        graph.connectome_trace.get("neurogenesis_events", [])
        if isinstance(graph.connectome_trace, dict)
        else []
    )
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            rng = ev.get("broca_slice")
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                s, e = max(0, int(rng[0])), min(graph.num_neurons, int(rng[1]))
                if e > s:
                    broca_mask[s:e] = True

    b_rec_exc = (
        broca_mask[graph.pre_idx]
        & broca_mask[graph.post_idx]
        & (~graph.is_inhibitory[graph.pre_idx])
    )
    boosted_exc = int(b_rec_exc.sum().item())
    if boosted_exc > 0 and float(gain) != 1.0:
        w_cap = float(rstdp.cfg.w_max) if rstdp is not None else 1.4
        graph.weights[b_rec_exc] = (graph.weights[b_rec_exc] * float(gain)).clamp(max=w_cap)

    b_exc_ids = torch.nonzero(broca_mask & (~graph.is_inhibitory), as_tuple=False).squeeze(1)
    nb = int(b_exc_ids.numel())
    added_synapses = 0
    if nb > 1 and float(add_recurrent_density) > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        conn_mask = torch.rand((nb, nb), generator=gen) < float(add_recurrent_density)
        conn_mask.fill_diagonal_(False)
        ij = torch.nonzero(conn_mask, as_tuple=False)
        if ij.numel() > 0:
            new_pre = b_exc_ids[ij[:, 0].to(device=graph.device)]
            new_post = b_exc_ids[ij[:, 1].to(device=graph.device)]
            jitter = (0.85 + 0.30 * torch.rand(new_pre.numel(), generator=gen)).to(
                device=graph.device, dtype=torch.float32
            )
            new_w = (float(w_init) * jitter).clamp(min=0.01, max=1.4)
            new_plastic = torch.ones(new_pre.numel(), dtype=torch.bool, device=graph.device)

            prev_e = graph.num_synapses
            base_old = (
                graph.baseline_weights.to(device=graph.device, dtype=torch.float32)
                if (
                    graph.baseline_weights is not None
                    and graph.baseline_weights.numel() == prev_e
                )
                else graph.snapshot_weights()
            )
            pre_all = torch.cat([graph.pre_idx, new_pre], dim=0)
            post_all = torch.cat([graph.post_idx, new_post], dim=0)
            w_all = torch.cat([graph.weights, new_w], dim=0)
            base_all = torch.cat([base_old, new_w.clone()], dim=0)
            pl_all = torch.cat([graph.is_plastic, new_plastic], dim=0)

            flat_key = post_all * graph.num_neurons + pre_all
            sort_order = torch.argsort(flat_key, stable=True)
            flat_key = flat_key[sort_order]
            unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
            if flat_key.numel() > 1:
                unique_mask[1:] = flat_key[1:] != flat_key[:-1]

            graph.pre_idx = pre_all[sort_order][unique_mask]
            graph.post_idx = post_all[sort_order][unique_mask]
            graph.weights = w_all[sort_order][unique_mask]
            graph.baseline_weights = base_all[sort_order][unique_mask]
            graph.is_plastic = pl_all[sort_order][unique_mask]
            graph._last_prune_keep_mask = None
            graph.W_csr = graph._build_csr()
            added_synapses = graph.num_synapses - prev_e

            if rstdp is not None:
                n_new = int(new_pre.numel())
                old_elig = (
                    rstdp.eligibility.to(device=graph.device, dtype=torch.float32)
                    if rstdp.eligibility.numel() == prev_e
                    else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
                )
                old_ltd = (
                    rstdp.ltd_scale.to(device=graph.device, dtype=torch.float32)
                    if getattr(rstdp, "ltd_scale", None) is not None
                    and rstdp.ltd_scale.numel() == prev_e
                    else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
                )
                old_lr = (
                    rstdp.lr_scale.to(device=graph.device, dtype=torch.float32)
                    if getattr(rstdp, "lr_scale", None) is not None
                    and rstdp.lr_scale.numel() == prev_e
                    else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
                )
                old_fl = (
                    rstdp.min_weight_floor.to(device=graph.device, dtype=torch.float32)
                    if getattr(rstdp, "min_weight_floor", None) is not None
                    and rstdp.min_weight_floor.numel() == prev_e
                    else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
                )
                z_new = torch.zeros(n_new, dtype=torch.float32, device=graph.device)
                o_new = torch.ones(n_new, dtype=torch.float32, device=graph.device)
                rstdp.eligibility = torch.cat([old_elig, z_new], dim=0)[sort_order][unique_mask]
                rstdp.ltd_scale = torch.cat([old_ltd, o_new], dim=0)[sort_order][unique_mask]
                rstdp.lr_scale = torch.cat([old_lr, o_new], dim=0)[sort_order][unique_mask]
                rstdp.min_weight_floor = torch.cat([old_fl, z_new], dim=0)[sort_order][unique_mask]
                rstdp.rebuild_edge_masks(graph)

    if rstdp is not None:
        rstdp._apply_homeostatic_scaling(graph)
    else:
        exc_b = (~graph.is_inhibitory[graph.pre_idx]) & broca_mask[graph.post_idx] & (graph.weights > 0.0)
        if exc_b.any():
            post_b = graph.post_idx[exc_b]
            w_b = graph.weights[exc_b]
            incoming = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
            incoming.scatter_add_(0, post_b, w_b)
            over = incoming > max_incoming_exc
            if over.any():
                scale = torch.ones_like(incoming)
                scale[over] = max_incoming_exc / incoming[over].clamp(min=1e-6)
                graph.weights[exc_b] = w_b * scale[post_b]
    graph.sync_csr()
    return {
        "boosted_exc": boosted_exc,
        "added_synapses": added_synapses,
        "broca_neurons": int(broca_mask.sum().item()),
    }


def _get_all_broca_mask(graph: UnifiedBrainGraph) -> torch.Tensor:
    """Boolean neuron mask covering original `broca_area` plus neurogenesis `broca_slice`s."""
    broca_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    b_s, b_e = graph.regions.broca_area.start, graph.regions.broca_area.stop
    if b_e > b_s:
        broca_mask[b_s : min(graph.num_neurons, b_e)] = True
    events = (
        graph.connectome_trace.get("neurogenesis_events", [])
        if isinstance(graph.connectome_trace, dict)
        else []
    )
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            rng = ev.get("broca_slice")
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                s, e = max(0, int(rng[0])), min(graph.num_neurons, int(rng[1]))
                if e > s:
                    broca_mask[s:e] = True
    return broca_mask


def get_all_broca_exc_indices(graph: UnifiedBrainGraph) -> torch.Tensor:
    """Sorted excitatory neuron indices in Broca (including neurogenesis `broca_slice`s)."""
    mask = _get_all_broca_mask(graph) & (~graph.is_inhibitory)
    return torch.nonzero(mask, as_tuple=False).squeeze(1)


@torch.no_grad()
def configure_broca_synfire_clock(
    graph: UnifiedBrainGraph,
    rstdp: Optional[ThreeFactorRSTDP] = None,
    num_stages: int = 8,
    forward_gain: float = 0.50,
    within_stage_damp: float = 0.85,
    cross_stage_damp: float = 0.30,
    motor_fan_out: int = 36,
    max_incoming_exc: float = 7.5,
    seed: int = 108,
    synfire_gain_scale: float = 1.0,
    wire_topographic_arcuate: bool = False,
    arcuate_topo_fan: int = 6,
    arcuate_topo_weight: float = 1.0,
) -> Dict[str, int]:
    """Wire Broca (including neurogenesis slices) into an 8-stage sequential Synfire Phase-Clock.

    - Attenuates backward/skip cross-stage excitatory recurrence (`cross_stage_damp`) so Broca
      sequences do not collapse into a single static attractor.
    - Adds/strengthens unidirectional forward strand connections `S_k -> S_{k+1}` without
      hyper-activating M1-projecting Broca interneurons (`k-WTA` provides lateral competition).
    - Adds balanced `Broca_exc -> M1` plastic projections covering all 6 M1 vocal pools so
      sparse `k-WTA` stage assemblies drive M1 robustly.
    - Preserves Dale's Law and homeostatic incoming caps strictly.
    """
    num_stages = max(2, int(num_stages))
    broca_mask = _get_all_broca_mask(graph)
    b_exc_ids = torch.nonzero(broca_mask & (~graph.is_inhibitory), as_tuple=False).squeeze(1)
    b_inh_ids = torch.nonzero(broca_mask & graph.is_inhibitory, as_tuple=False).squeeze(1)
    b_exc_np = b_exc_ids.detach().cpu().numpy().astype(np.int64)
    b_inh_np = b_inh_ids.detach().cpu().numpy().astype(np.int64)

    if len(b_exc_np) < num_stages:
        return {
            "num_stages": num_stages,
            "broca_exc": int(len(b_exc_np)),
            "broca_inh": int(len(b_inh_np)),
            "added_synapses": 0,
            "damped_edges": 0,
        }

    exc_stages = [arr.astype(np.int64) for arr in np.array_split(b_exc_np, num_stages)]
    inh_stages = [arr.astype(np.int64) for arr in np.array_split(b_inh_np, num_stages)]

    stage_of_np = np.full(graph.num_neurons, -1, dtype=np.int64)
    for k, arr in enumerate(exc_stages):
        stage_of_np[arr] = k
    for k, arr in enumerate(inh_stages):
        stage_of_np[arr] = k
    stage_of = torch.from_numpy(stage_of_np).to(device=graph.device)

    # 1. Reshape existing Broca -> Broca excitatory edges to favor unidirectional S_k -> S_{k+1} flow
    b_rec_exc = (
        broca_mask[graph.pre_idx]
        & broca_mask[graph.post_idx]
        & (~graph.is_inhibitory[graph.pre_idx])
        & (~graph.is_inhibitory[graph.post_idx])
    )
    damped_edges = 0
    if b_rec_exc.any():
        idx_rec = torch.nonzero(b_rec_exc, as_tuple=False).squeeze(1)
        st_pre = stage_of[graph.pre_idx[idx_rec]]
        st_post = stage_of[graph.post_idx[idx_rec]]

        is_fwd = (st_pre < (num_stages - 1)) & (st_post == (st_pre + 1))
        is_wrap = (st_pre == (num_stages - 1)) & (st_post == 0)
        is_same = st_post == st_pre
        is_other = (~is_fwd) & (~is_wrap) & (~is_same)

        w_rec = graph.weights[idx_rec].clone()
        w_cap = float(rstdp.cfg.w_max) if rstdp is not None else 1.4
        eff_scale = max(0.1, float(synfire_gain_scale))
        if is_fwd.any():
            w_rec[is_fwd] = (w_rec[is_fwd] * 1.15 * eff_scale).clamp(max=w_cap)
        if is_wrap.any():
            w_rec[is_wrap] = (w_rec[is_wrap] * 0.35).clamp(max=0.12)
        if is_same.any():
            w_rec[is_same] = w_rec[is_same] * float(within_stage_damp)
        if is_other.any():
            w_rec[is_other] = w_rec[is_other] * float(cross_stage_damp)
            damped_edges = int(is_other.sum().item())
        graph.weights[idx_rec] = w_rec

    # 2. Add structured forward synfire strands S_k -> S_{k+1} and local inhibitory termination
    rng = np.random.default_rng(int(seed))
    new_pre_chunks: List[np.ndarray] = []
    new_post_chunks: List[np.ndarray] = []
    new_w_chunks: List[np.ndarray] = []
    new_pl_chunks: List[np.ndarray] = []
    eff_forward_gain = float(forward_gain) * max(0.1, float(synfire_gain_scale))

    for k in range(num_stages - 1):
        sk = exc_stages[k]
        sk_next = exc_stages[k + 1]
        if len(sk) > 0 and len(sk_next) > 0:
            fan = min(7, len(sk_next))
            pos_k = np.linspace(0.0, 1.0, len(sk), dtype=np.float64)
            pos_next = np.linspace(0.0, 1.0, len(sk_next), dtype=np.float64)
            p_c = []
            q_c = []
            for i_u, u in enumerate(sk):
                diff = pos_next - pos_k[i_u]
                probs = np.exp(-0.5 * (diff / 0.16) ** 2) + 1e-4
                probs /= probs.sum()
                chosen = rng.choice(sk_next, size=fan, replace=False, p=probs)
                p_c.append(np.full(fan, int(u), dtype=np.int64))
                q_c.append(chosen.astype(np.int64))
            pr = np.concatenate(p_c)
            po = np.concatenate(q_c)
            ww = rng.uniform(0.75 * eff_forward_gain, 1.10 * eff_forward_gain, size=len(pr)).astype(np.float32)
            new_pre_chunks.append(pr)
            new_post_chunks.append(po)
            new_w_chunks.append(ww)
            new_pl_chunks.append(np.ones(len(pr), dtype=bool))

    # 3. Balanced Broca_exc -> M1 plastic motor fan-out across all 6 M1 pools
    m1_s, m1_e = graph.regions.motor_cortex_m1.start, graph.regions.motor_cortex_m1.stop
    n_motor = max(0, m1_e - m1_s)
    if motor_fan_out > 0 and n_motor >= 6 and len(b_exc_np) > 0:
        pool_sz = max(1, n_motor // 6)
        pools = []
        for p in range(6):
            ps = m1_s + p * pool_sz
            pe = m1_e if p == 5 else min(m1_e, ps + pool_sz)
            pools.append(np.arange(ps, pe, dtype=np.int64))
        per_pool = max(1, int(math.ceil(motor_fan_out / 6.0)))
        bm_pre_c: List[np.ndarray] = []
        bm_post_c: List[np.ndarray] = []
        for u in b_exc_np:
            targets = []
            for p_arr in pools:
                k_take = min(per_pool, len(p_arr))
                if k_take > 0:
                    targets.append(rng.choice(p_arr, size=k_take, replace=False))
            if targets:
                t_cat = np.concatenate(targets)
                bm_pre_c.append(np.full(len(t_cat), int(u), dtype=np.int64))
                bm_post_c.append(t_cat.astype(np.int64))
        if bm_pre_c:
            pr_bm = np.concatenate(bm_pre_c)
            po_bm = np.concatenate(bm_post_c)
            ww_bm = rng.uniform(0.10, 0.16, size=len(pr_bm)).astype(np.float32)
            new_pre_chunks.append(pr_bm)
            new_post_chunks.append(po_bm)
            new_w_chunks.append(ww_bm)
            new_pl_chunks.append(np.ones(len(pr_bm), dtype=bool))

    # 3b. Optional sharp topographic Arcuate_exc -> Broca_exc per-stage columns (preserves spatiotemporal word separation)
    if wire_topographic_arcuate:
        arc_s, arc_e = graph.regions.arcuate_fasciculus.start, graph.regions.arcuate_fasciculus.stop
        if arc_e > arc_s:
            ab_old = (
                (graph.pre_idx >= arc_s)
                & (graph.pre_idx < arc_e)
                & (~graph.is_inhibitory[graph.pre_idx])
                & broca_mask[graph.post_idx]
                & (~graph.is_inhibitory[graph.post_idx])
            )
            if ab_old.any():
                graph.weights[ab_old] *= 0.08
            arc_idx = np.arange(arc_s, arc_e, dtype=np.int64)
            arc_exc = arc_idx[~graph.is_inhibitory[arc_s:arc_e].detach().cpu().numpy()]
            n_arc = len(arc_exc)
            if n_arc > 0:
                rng_arc = np.random.default_rng(777)
                eff_topo_fan = max(1, int(arcuate_topo_fan))
                min_span = min(n_arc, max(4, eff_topo_fan + 2))
                ap_c: List[np.ndarray] = []
                aq_c: List[np.ndarray] = []
                aw_c: List[np.ndarray] = []
                eff_topo_w = max(0.05, float(arcuate_topo_weight))
                for sk in exc_stages:
                    n_sk = len(sk)
                    if n_sk == 0:
                        continue
                    half_sk = max(3, int(math.ceil(0.5 * (n_arc / max(1, n_sk)))) + (eff_topo_fan // 2))
                    for i_b, bn in enumerate(sk):
                        c_arc = int(round(((i_b + 0.5) / max(1, n_sk)) * n_arc))
                        lo = max(0, min(n_arc - min_span, c_arc - half_sk))
                        hi = min(n_arc, max(lo + min_span, c_arc + half_sk))
                        pool = arc_exc[lo:hi]
                        fan = min(eff_topo_fan, len(pool))
                        if fan > 0:
                            chosen = rng_arc.choice(pool, size=fan, replace=False)
                            ap_c.append(chosen.astype(np.int64))
                            aq_c.append(np.full(fan, int(bn), dtype=np.int64))
                            aw_c.append(
                                rng_arc.uniform(0.90 * eff_topo_w, 1.10 * eff_topo_w, size=fan).astype(np.float32)
                            )
                if ap_c:
                    pr_ab = np.concatenate(ap_c)
                    po_ab = np.concatenate(aq_c)
                    ww_ab = np.concatenate(aw_c)
                    new_pre_chunks.append(pr_ab)
                    new_post_chunks.append(po_ab)
                    new_w_chunks.append(ww_ab)
                    new_pl_chunks.append(np.zeros(len(pr_ab), dtype=bool))

    added_synapses = 0
    if new_pre_chunks:
        new_pre = torch.from_numpy(np.concatenate(new_pre_chunks)).to(device=graph.device, dtype=torch.long)
        new_post = torch.from_numpy(np.concatenate(new_post_chunks)).to(device=graph.device, dtype=torch.long)
        new_w = torch.from_numpy(np.concatenate(new_w_chunks)).to(device=graph.device, dtype=torch.float32)
        new_pl = torch.from_numpy(np.concatenate(new_pl_chunks)).to(device=graph.device, dtype=torch.bool)

        prev_e = graph.num_synapses
        base_old = (
            graph.baseline_weights.to(device=graph.device, dtype=torch.float32)
            if (graph.baseline_weights is not None and graph.baseline_weights.numel() == prev_e)
            else graph.snapshot_weights()
        )
        pre_all = torch.cat([graph.pre_idx, new_pre], dim=0)
        post_all = torch.cat([graph.post_idx, new_post], dim=0)
        w_all = torch.cat([graph.weights, new_w], dim=0)
        base_all = torch.cat([base_old, new_w.clone()], dim=0)
        pl_all = torch.cat([graph.is_plastic, new_pl], dim=0)

        flat_key = post_all * graph.num_neurons + pre_all
        sort_order = torch.argsort(flat_key, stable=True)
        flat_key = flat_key[sort_order]
        unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
        if flat_key.numel() > 1:
            unique_mask[1:] = flat_key[1:] != flat_key[:-1]

        graph.pre_idx = pre_all[sort_order][unique_mask]
        graph.post_idx = post_all[sort_order][unique_mask]
        graph.weights = w_all[sort_order][unique_mask]
        graph.baseline_weights = base_all[sort_order][unique_mask]
        graph.is_plastic = pl_all[sort_order][unique_mask]
        graph._last_prune_keep_mask = None
        graph.W_csr = graph._build_csr()
        added_synapses = graph.num_synapses - prev_e

        if rstdp is not None:
            n_new = int(new_pre.numel())
            old_elig = (
                rstdp.eligibility.to(device=graph.device, dtype=torch.float32)
                if rstdp.eligibility.numel() == prev_e
                else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
            )
            old_ltd = (
                rstdp.ltd_scale.to(device=graph.device, dtype=torch.float32)
                if getattr(rstdp, "ltd_scale", None) is not None and rstdp.ltd_scale.numel() == prev_e
                else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
            )
            old_lr = (
                rstdp.lr_scale.to(device=graph.device, dtype=torch.float32)
                if getattr(rstdp, "lr_scale", None) is not None and rstdp.lr_scale.numel() == prev_e
                else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
            )
            old_fl = (
                rstdp.min_weight_floor.to(device=graph.device, dtype=torch.float32)
                if getattr(rstdp, "min_weight_floor", None) is not None
                and rstdp.min_weight_floor.numel() == prev_e
                else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
            )
            z_new = torch.zeros(n_new, dtype=torch.float32, device=graph.device)
            o_new = torch.ones(n_new, dtype=torch.float32, device=graph.device)
            rstdp.eligibility = torch.cat([old_elig, z_new], dim=0)[sort_order][unique_mask]
            rstdp.ltd_scale = torch.cat([old_ltd, o_new], dim=0)[sort_order][unique_mask]
            rstdp.lr_scale = torch.cat([old_lr, o_new], dim=0)[sort_order][unique_mask]
            rstdp.min_weight_floor = torch.cat([old_fl, z_new], dim=0)[sort_order][unique_mask]
            rstdp.rebuild_edge_masks(graph)

    if rstdp is not None:
        rstdp._apply_homeostatic_scaling(graph)
    else:
        exc_b = (~graph.is_inhibitory[graph.pre_idx]) & broca_mask[graph.post_idx] & (graph.weights > 0.0)
        if exc_b.any():
            post_b = graph.post_idx[exc_b]
            w_b = graph.weights[exc_b]
            incoming = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
            incoming.scatter_add_(0, post_b, w_b)
            over = incoming > max_incoming_exc
            if over.any():
                scale = torch.ones_like(incoming)
                scale[over] = max_incoming_exc / incoming[over].clamp(min=1e-6)
                graph.weights[exc_b] = w_b * scale[post_b]

    graph.sync_csr()
    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["broca_synfire_clock"] = {
            "num_stages": num_stages,
            "broca_exc": int(len(b_exc_np)),
            "broca_inh": int(len(b_inh_np)),
            "added_synapses": int(added_synapses),
            "synfire_gain_scale": float(max(0.1, float(synfire_gain_scale))),
            "wire_topographic_arcuate": bool(wire_topographic_arcuate),
            "arcuate_topo_fan": int(arcuate_topo_fan),
            "arcuate_topo_weight": float(arcuate_topo_weight),
        }
    return {
        "num_stages": num_stages,
        "broca_exc": int(len(b_exc_np)),
        "broca_inh": int(len(b_inh_np)),
        "added_synapses": int(added_synapses),
        "damped_edges": int(damped_edges),
        "synfire_gain_scale": float(max(0.1, float(synfire_gain_scale))),
    }


@torch.no_grad()
def get_broca_synfire_forward_mask(
    graph: UnifiedBrainGraph,
    num_stages: int = 8,
) -> torch.Tensor:
    """Return boolean edge mask of excitatory Synfire forward connections S_k -> S_{k+1} in Broca."""
    num_stages = max(2, int(num_stages))
    broca_mask = _get_all_broca_mask(graph)
    b_exc_ids = torch.nonzero(broca_mask & (~graph.is_inhibitory), as_tuple=False).squeeze(1)
    b_exc_np = b_exc_ids.detach().cpu().numpy().astype(np.int64)
    if len(b_exc_np) < num_stages:
        return torch.zeros(graph.num_synapses, dtype=torch.bool, device=graph.device)
    exc_stages = [arr.astype(np.int64) for arr in np.array_split(b_exc_np, num_stages)]
    stage_of_np = np.full(graph.num_neurons, -1, dtype=np.int64)
    for k, arr in enumerate(exc_stages):
        stage_of_np[arr] = k
    stage_of = torch.from_numpy(stage_of_np).to(device=graph.device)
    st_pre = stage_of[graph.pre_idx]
    st_post = stage_of[graph.post_idx]
    return (
        (~graph.is_inhibitory[graph.pre_idx])
        & (~graph.is_inhibitory[graph.post_idx])
        & (st_pre >= 0)
        & (st_pre < (num_stages - 1))
        & (st_post == (st_pre + 1))
    )


@torch.no_grad()
def rescale_broca_synfire_gain(
    graph: UnifiedBrainGraph,
    rstdp: Optional[ThreeFactorRSTDP] = None,
    gain_scale: float = 1.45,
    num_stages: int = 8,
) -> float:
    """Idempotently rescale forward Broca Synfire strands S_k -> S_{k+1} to `gain_scale`."""
    num_stages = max(2, int(num_stages))
    target_scale = max(0.1, float(gain_scale))
    trace = graph.connectome_trace if isinstance(graph.connectome_trace, dict) else {}
    syn_meta = trace.get("broca_synfire_clock") if isinstance(trace.get("broca_synfire_clock"), dict) else None
    if syn_meta is None:
        configure_broca_synfire_clock(
            graph,
            rstdp=rstdp,
            num_stages=num_stages,
            synfire_gain_scale=target_scale,
        )
        return target_scale

    prev_scale = max(0.1, float(syn_meta.get("synfire_gain_scale", 1.0)))
    ratio = target_scale / prev_scale
    if abs(ratio - 1.0) > 1e-4:
        broca_mask = _get_all_broca_mask(graph)
        b_exc_ids = torch.nonzero(broca_mask & (~graph.is_inhibitory), as_tuple=False).squeeze(1)
        b_exc_np = b_exc_ids.detach().cpu().numpy().astype(np.int64)
        if len(b_exc_np) >= num_stages:
            exc_stages = [arr.astype(np.int64) for arr in np.array_split(b_exc_np, num_stages)]
            stage_of_np = np.full(graph.num_neurons, -1, dtype=np.int64)
            for k, arr in enumerate(exc_stages):
                stage_of_np[arr] = k
            stage_of = torch.from_numpy(stage_of_np).to(device=graph.device)
            b_rec_exc = (
                broca_mask[graph.pre_idx]
                & broca_mask[graph.post_idx]
                & (~graph.is_inhibitory[graph.pre_idx])
                & (~graph.is_inhibitory[graph.post_idx])
            )
            if b_rec_exc.any():
                idx_rec = torch.nonzero(b_rec_exc, as_tuple=False).squeeze(1)
                st_pre = stage_of[graph.pre_idx[idx_rec]]
                st_post = stage_of[graph.post_idx[idx_rec]]
                is_fwd = (st_pre >= 0) & (st_pre < (num_stages - 1)) & (st_post == (st_pre + 1))
                if is_fwd.any():
                    w_cap = float(rstdp.cfg.w_max) if rstdp is not None else 1.4
                    fwd_idx = idx_rec[is_fwd]
                    graph.weights[fwd_idx] = (graph.weights[fwd_idx] * ratio).clamp(max=w_cap)
                    if rstdp is not None:
                        rstdp._apply_homeostatic_scaling(graph)
                    graph.sync_csr()

    if isinstance(graph.connectome_trace, dict):
        meta = graph.connectome_trace.setdefault("broca_synfire_clock", {})
        if isinstance(meta, dict):
            meta["num_stages"] = num_stages
            meta["synfire_gain_scale"] = target_scale
    return target_scale


@torch.no_grad()
def ensure_dense_broca_to_m1_readout(
    graph: UnifiedBrainGraph,
    rstdp: Optional[Any] = None,
    init_weight: float = 0.015,
    density: float = 1.0,
    seed: int = 77,
) -> Dict[str, int]:
    """Complete Cartesian (or sampled) Broca -> M1 readout edges without altering existing weights."""
    broca_mask = _get_all_broca_mask(graph)
    b_ids = torch.nonzero(broca_mask, as_tuple=False).squeeze(1).to(dtype=torch.long)
    m1_slice = graph.regions.motor_cortex_m1
    m_ids = torch.arange(m1_slice.start, m1_slice.stop, device=graph.device, dtype=torch.long)
    if b_ids.numel() == 0 or m_ids.numel() == 0:
        return {
            "added_synapses": 0,
            "total_broca_to_m1": int(graph.broca_to_m1_mask().sum().item()),
            "broca_neurons": int(b_ids.numel()),
            "m1_neurons": int(m_ids.numel()),
        }

    n_neurons = int(graph.num_neurons)
    pre_grid = b_ids.repeat_interleave(m_ids.numel())
    post_grid = m_ids.repeat(b_ids.numel())
    cand_keys = post_grid * n_neurons + pre_grid
    existing_keys = graph.post_idx.to(dtype=torch.long) * n_neurons + graph.pre_idx.to(dtype=torch.long)
    missing_mask = ~torch.isin(cand_keys, existing_keys)
    if not missing_mask.any():
        return {
            "added_synapses": 0,
            "total_broca_to_m1": int(graph.broca_to_m1_mask().sum().item()),
            "broca_neurons": int(b_ids.numel()),
            "m1_neurons": int(m_ids.numel()),
        }

    new_pre = pre_grid[missing_mask]
    new_post = post_grid[missing_mask]
    eff_density = float(max(0.0, min(1.0, density)))
    if eff_density < 1.0:
        if eff_density <= 0.0:
            return {
                "added_synapses": 0,
                "total_broca_to_m1": int(graph.broca_to_m1_mask().sum().item()),
                "broca_neurons": int(b_ids.numel()),
                "m1_neurons": int(m_ids.numel()),
            }
        rng = np.random.default_rng(int(seed))
        keep_sub = torch.from_numpy(rng.random(int(new_pre.numel())) < eff_density).to(
            device=graph.device, dtype=torch.bool
        )
        if not keep_sub.any():
            return {
                "added_synapses": 0,
                "total_broca_to_m1": int(graph.broca_to_m1_mask().sum().item()),
                "broca_neurons": int(b_ids.numel()),
                "m1_neurons": int(m_ids.numel()),
            }
        new_pre = new_pre[keep_sub]
        new_post = new_post[keep_sub]
    mag = abs(float(init_weight))
    new_w = torch.where(graph.is_inhibitory[new_pre], -mag, mag).to(device=graph.device, dtype=torch.float32)
    new_pl = torch.ones_like(new_pre, dtype=torch.bool)

    prev_e = int(graph.num_synapses)
    base_old = (
        graph.baseline_weights.to(device=graph.device, dtype=torch.float32)
        if (graph.baseline_weights is not None and graph.baseline_weights.numel() == prev_e)
        else graph.snapshot_weights()
    )
    pre_all = torch.cat([graph.pre_idx, new_pre], dim=0)
    post_all = torch.cat([graph.post_idx, new_post], dim=0)
    w_all = torch.cat([graph.weights, new_w], dim=0)
    base_all = torch.cat([base_old, new_w.clone()], dim=0)
    pl_all = torch.cat([graph.is_plastic, new_pl], dim=0)

    flat_key = post_all * n_neurons + pre_all
    sort_order = torch.argsort(flat_key, stable=True)
    flat_key = flat_key[sort_order]
    unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
    if flat_key.numel() > 1:
        unique_mask[1:] = flat_key[1:] != flat_key[:-1]

    graph.pre_idx = pre_all[sort_order][unique_mask]
    graph.post_idx = post_all[sort_order][unique_mask]
    graph.weights = w_all[sort_order][unique_mask]
    graph.baseline_weights = base_all[sort_order][unique_mask]
    graph.is_plastic = pl_all[sort_order][unique_mask]
    graph._last_prune_keep_mask = None
    graph.W_csr = graph._build_csr()
    added_synapses = int(graph.num_synapses - prev_e)

    if rstdp is not None:
        n_new = int(new_pre.numel())
        old_elig = (
            rstdp.eligibility.to(device=graph.device, dtype=torch.float32)
            if rstdp.eligibility.numel() == prev_e
            else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
        )
        old_ltd = (
            rstdp.ltd_scale.to(device=graph.device, dtype=torch.float32)
            if getattr(rstdp, "ltd_scale", None) is not None and rstdp.ltd_scale.numel() == prev_e
            else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
        )
        old_lr = (
            rstdp.lr_scale.to(device=graph.device, dtype=torch.float32)
            if getattr(rstdp, "lr_scale", None) is not None and rstdp.lr_scale.numel() == prev_e
            else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
        )
        old_fl = (
            rstdp.min_weight_floor.to(device=graph.device, dtype=torch.float32)
            if getattr(rstdp, "min_weight_floor", None) is not None
            and rstdp.min_weight_floor.numel() == prev_e
            else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
        )
        z_new = torch.zeros(n_new, dtype=torch.float32, device=graph.device)
        o_new = torch.ones(n_new, dtype=torch.float32, device=graph.device)
        rstdp.eligibility = torch.cat([old_elig, z_new], dim=0)[sort_order][unique_mask]
        rstdp.ltd_scale = torch.cat([old_ltd, o_new], dim=0)[sort_order][unique_mask]
        rstdp.lr_scale = torch.cat([old_lr, o_new], dim=0)[sort_order][unique_mask]
        rstdp.min_weight_floor = torch.cat([old_fl, z_new], dim=0)[sort_order][unique_mask]
        rstdp.rebuild_edge_masks(graph)

    return {
        "added_synapses": added_synapses,
        "total_broca_to_m1": int(graph.broca_to_m1_mask().sum().item()),
        "broca_neurons": int(b_ids.numel()),
        "m1_neurons": int(m_ids.numel()),
    }


def _replace_and_append_graph_edges(
    graph: UnifiedBrainGraph,
    rstdp: Optional[Any],
    keep_mask: torch.Tensor,
    new_pre_chunks: List[np.ndarray],
    new_post_chunks: List[np.ndarray],
    new_w_chunks: List[np.ndarray],
    new_pl_chunks: List[np.ndarray],
) -> int:
    """Filter existing edges by keep_mask and append deduplicated sorted new edges safely."""
    prev_e = int(graph.num_synapses)
    base_old = (
        graph.baseline_weights.to(device=graph.device, dtype=torch.float32)
        if (graph.baseline_weights is not None and graph.baseline_weights.numel() == prev_e)
        else graph.snapshot_weights()
    )
    km = keep_mask.to(device=graph.device, dtype=torch.bool)
    pre_keep = graph.pre_idx[km]
    post_keep = graph.post_idx[km]
    w_keep = graph.weights[km]
    base_keep = base_old[km]
    pl_keep = graph.is_plastic[km]

    if new_pre_chunks:
        new_pre = torch.from_numpy(np.concatenate(new_pre_chunks)).to(device=graph.device, dtype=torch.long)
        new_post = torch.from_numpy(np.concatenate(new_post_chunks)).to(device=graph.device, dtype=torch.long)
        new_w = torch.from_numpy(np.concatenate(new_w_chunks)).to(device=graph.device, dtype=torch.float32)
        new_pl = torch.from_numpy(np.concatenate(new_pl_chunks)).to(device=graph.device, dtype=torch.bool)
        pre_all = torch.cat([pre_keep, new_pre], dim=0)
        post_all = torch.cat([post_keep, new_post], dim=0)
        w_all = torch.cat([w_keep, new_w], dim=0)
        base_all = torch.cat([base_keep, new_w.clone()], dim=0)
        pl_all = torch.cat([pl_keep, new_pl], dim=0)
    else:
        new_pre = torch.empty(0, dtype=torch.long, device=graph.device)
        pre_all, post_all, w_all, base_all, pl_all = pre_keep, post_keep, w_keep, base_keep, pl_keep

    n_neurons = int(graph.num_neurons)
    flat_key = post_all * n_neurons + pre_all
    sort_order = torch.argsort(flat_key, stable=True)
    flat_key = flat_key[sort_order]
    unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
    if flat_key.numel() > 1:
        unique_mask[1:] = flat_key[1:] != flat_key[:-1]

    graph.pre_idx = pre_all[sort_order][unique_mask]
    graph.post_idx = post_all[sort_order][unique_mask]
    graph.weights = w_all[sort_order][unique_mask]
    graph.baseline_weights = base_all[sort_order][unique_mask]
    graph.is_plastic = pl_all[sort_order][unique_mask]
    graph._last_prune_keep_mask = None
    graph.W_csr = graph._build_csr()

    if rstdp is not None:
        old_elig = (
            rstdp.eligibility.to(device=graph.device, dtype=torch.float32)
            if rstdp.eligibility.numel() == prev_e
            else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
        )[km]
        old_ltd = (
            rstdp.ltd_scale.to(device=graph.device, dtype=torch.float32)
            if getattr(rstdp, "ltd_scale", None) is not None and rstdp.ltd_scale.numel() == prev_e
            else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
        )[km]
        old_lr = (
            rstdp.lr_scale.to(device=graph.device, dtype=torch.float32)
            if getattr(rstdp, "lr_scale", None) is not None and rstdp.lr_scale.numel() == prev_e
            else torch.ones(prev_e, dtype=torch.float32, device=graph.device)
        )[km]
        old_fl = (
            rstdp.min_weight_floor.to(device=graph.device, dtype=torch.float32)
            if getattr(rstdp, "min_weight_floor", None) is not None and rstdp.min_weight_floor.numel() == prev_e
            else torch.zeros(prev_e, dtype=torch.float32, device=graph.device)
        )[km]
        n_new = int(new_pre.numel())
        if n_new > 0:
            z_new = torch.zeros(n_new, dtype=torch.float32, device=graph.device)
            o_new = torch.ones(n_new, dtype=torch.float32, device=graph.device)
            el_all = torch.cat([old_elig, z_new], dim=0)
            ltd_all = torch.cat([old_ltd, o_new], dim=0)
            lr_all = torch.cat([old_lr, o_new], dim=0)
            fl_all = torch.cat([old_fl, z_new], dim=0)
        else:
            el_all, ltd_all, lr_all, fl_all = old_elig, old_ltd, old_lr, old_fl
        rstdp.eligibility = el_all[sort_order][unique_mask]
        rstdp.ltd_scale = ltd_all[sort_order][unique_mask]
        rstdp.lr_scale = lr_all[sort_order][unique_mask]
        rstdp.min_weight_floor = fl_all[sort_order][unique_mask]
        rstdp.rebuild_edge_masks(graph)

    return int(graph.num_synapses)


@torch.no_grad()
def isolate_motor_cortex_m1(
    graph: UnifiedBrainGraph,
    rstdp: Optional[Any] = None,
    keep_gaba_safety: bool = True,
) -> Dict[str, int]:
    """Eliminate all direct synapses into motor_cortex_m1 except Broca (+ optional GABA safety)."""
    m1_sl = graph.regions.motor_cortex_m1
    in_m1 = (graph.post_idx >= m1_sl.start) & (graph.post_idx < m1_sl.stop)
    allowed_pre = _get_all_broca_mask(graph)
    if keep_gaba_safety and graph.regions.gaba_safety.stop > graph.regions.gaba_safety.start:
        allowed_pre[graph.regions.gaba_safety] = True
    blocked_mask = in_m1 & (~allowed_pre[graph.pre_idx])
    blocked_cnt = int(blocked_mask.sum().item())
    if blocked_cnt > 0:
        _replace_and_append_graph_edges(graph, rstdp, ~blocked_mask, [], [], [], [])
    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["motor_cortex_isolated"] = True
    in_m1_after = (graph.post_idx >= m1_sl.start) & (graph.post_idx < m1_sl.stop)
    return {
        "blocked_synapses": blocked_cnt,
        "remaining_m1_inputs": int(in_m1_after.sum().item()),
    }


def get_broca_phoneme_columns(graph: UnifiedBrainGraph) -> List[torch.Tensor]:
    """Return the 22 orthogonal excitatory Broca phoneme column index tensors."""
    meta = (
        graph.connectome_trace.get("broca_phoneme_bank", {})
        if isinstance(graph.connectome_trace, dict)
        else {}
    )
    raw_cols = meta.get("exc_columns") if isinstance(meta, dict) else None
    if isinstance(raw_cols, list) and len(raw_cols) > 0:
        return [torch.tensor(c, dtype=torch.long, device=graph.device) for c in raw_cols]
    b_exc = get_all_broca_exc_indices(graph)
    return [arr for arr in torch.tensor_split(b_exc, 22) if arr.numel() > 0]


@torch.no_grad()
def configure_broca_phoneme_columns(
    graph: UnifiedBrainGraph,
    rstdp: Optional[Any] = None,
    phonemes: Optional[List[str]] = None,
    m1_density: float = 1.0,
    init_weight: float = 0.035,
    seed: int = 206,
) -> Dict[str, Any]:
    """Organize Broca into 22 orthogonal phoneme columns with isolated Broca -> M1 readout."""
    iso_info = isolate_motor_cortex_m1(graph, rstdp=rstdp, keep_gaba_safety=True)
    phoneme_list = (
        list(phonemes)
        if phonemes is not None
        else [
            "a", "e", "i", "o", "u",
            "k", "t", "p", "s", "r",
            "d", "n", "l", "m", "b",
            "g", "f", "x", "j", "ch",
            "ñ", "_",
        ]
    )
    n_cols = len(phoneme_list)
    b_mask = _get_all_broca_mask(graph)
    b_exc_np = get_all_broca_exc_indices(graph).detach().cpu().numpy().astype(np.int64)
    b_inh_np = torch.nonzero(b_mask & graph.is_inhibitory, as_tuple=False).squeeze(1).detach().cpu().numpy().astype(np.int64)
    exc_cols = [arr.astype(np.int64) for arr in np.array_split(b_exc_np, n_cols)]
    inh_cols = [arr.astype(np.int64) for arr in np.array_split(b_inh_np, n_cols)]

    m1_sl = graph.regions.motor_cortex_m1
    in_m1 = (graph.post_idx >= m1_sl.start) & (graph.post_idx < m1_sl.stop)
    b_to_m1 = b_mask[graph.pre_idx] & in_m1
    b_to_b = b_mask[graph.pre_idx] & b_mask[graph.post_idx]
    keep_mask = ~(b_to_m1 | b_to_b)

    rng = np.random.default_rng(int(seed))
    pre_chunks: List[np.ndarray] = []
    post_chunks: List[np.ndarray] = []
    w_chunks: List[np.ndarray] = []
    pl_chunks: List[np.ndarray] = []

    for c in range(n_cols):
        ec = exc_cols[c]
        ic = inh_cols[c]
        if len(ec) > 0 and len(ic) > 0:
            p_ei = np.repeat(ec, len(ic))
            q_ei = np.tile(ic, len(ec))
            pre_chunks.append(p_ei)
            post_chunks.append(q_ei)
            w_chunks.append(np.full(len(p_ei), 0.28, dtype=np.float32))
            pl_chunks.append(np.zeros(len(p_ei), dtype=bool))
        if len(ic) > 0:
            others = np.concatenate([exc_cols[k] for k in range(n_cols) if k != c])
            if len(others) > 0:
                p_ie = np.repeat(ic, len(others))
                q_ie = np.tile(others, len(ic))
                pre_chunks.append(p_ie)
                post_chunks.append(q_ie)
                w_chunks.append(np.full(len(p_ie), -0.35, dtype=np.float32))
                pl_chunks.append(np.zeros(len(p_ie), dtype=bool))

    m_all_np = np.arange(m1_sl.start, m1_sl.stop, dtype=np.int64)
    if len(b_exc_np) > 0 and len(m_all_np) > 0:
        pre_g = np.repeat(b_exc_np, len(m_all_np))
        post_g = np.tile(m_all_np, len(b_exc_np))
        eff_d = float(max(0.05, min(1.0, m1_density)))
        if eff_d < 1.0:
            sel = rng.random(len(pre_g)) < eff_d
            pre_g, post_g = pre_g[sel], post_g[sel]
        mag = abs(float(init_weight))
        # Henneman Size Principle: staggered recruitment weights across each of the 12 M1 subpools
        nm = len(m_all_np)
        pool_sz = max(1, nm // 6)
        rel_m = np.arange(nm, dtype=np.int64)
        p_arr = np.clip(rel_m // pool_sz, 0, 5)
        ps = p_arr * pool_sz
        pe = np.where(p_arr == 5, nm, np.minimum((p_arr + 1) * pool_sz, nm))
        pm = (ps + pe) // 2
        sub_m = p_arr * 2 + (rel_m >= pm).astype(np.int64)
        henn = np.ones(nm, dtype=np.float32)
        for s_i in range(12):
            idxs_s = np.nonzero(sub_m == s_i)[0]
            if idxs_s.size > 0:
                henn[idxs_s] = np.linspace(0.25, 1.75, idxs_s.size, dtype=np.float32)
        post_rel = post_g - m1_sl.start
        jitter = rng.uniform(0.85, 1.15, size=len(pre_g)).astype(np.float32)
        w_bm = (mag * henn[post_rel] * jitter).astype(np.float32)
        pre_chunks.append(pre_g)
        post_chunks.append(post_g)
        w_chunks.append(w_bm)
        pl_chunks.append(np.ones(len(pre_g), dtype=bool))

    total_syn = _replace_and_append_graph_edges(
        graph, rstdp, keep_mask, pre_chunks, post_chunks, w_chunks, pl_chunks
    )
    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace.pop("broca_synfire_clock", None)
        graph.connectome_trace["broca_phoneme_bank"] = {
            "phonemes": phoneme_list,
            "num_phonemes": n_cols,
            "exc_columns": [arr.tolist() for arr in exc_cols],
            "inh_columns": [arr.tolist() for arr in inh_cols],
            "m1_density": float(m1_density),
        }
    return {
        "num_phonemes": n_cols,
        "broca_exc": int(len(b_exc_np)),
        "broca_inh": int(len(b_inh_np)),
        "broca_to_m1": int(graph.broca_to_m1_mask().sum().item()),
        "total_synapses": total_syn,
        "blocked_non_broca_m1": iso_info["blocked_synapses"],
    }


@torch.no_grad()
def configure_reasoning_sequencer_bridge(
    graph: UnifiedBrainGraph,
    rstdp: Optional[Any] = None,
    concepts: Optional[List[str]] = None,
    num_q_detectors: int = 12,
    max_seq_len: int = 7,
    seed: int = 306,
) -> Dict[str, Any]:
    """Build 3-level bridge: Wernicke WM -> Drosophila QDet & Concepts -> Arcuate Synfire -> Broca.

    Strictly preserves all existing `broca_to_m1` phoneme bank weights untouched and marks them non-plastic.
    """
    concept_list = list(concepts) if concepts is not None else ["dos", "tres", "cuatro", "cinco", "seis"]
    n_concepts = len(concept_list)
    max_len = max(2, int(max_seq_len))

    # 1. Wernicke 6 echoic cohorts (including neurogenesis wernicke slices)
    w_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    if graph.regions.wernicke_area.stop > graph.regions.wernicke_area.start:
        w_mask[graph.regions.wernicke_area] = True
    if isinstance(graph.connectome_trace, dict):
        for ev in graph.connectome_trace.get("neurogenesis_events", []):
            if isinstance(ev, dict):
                rng_w = ev.get("wernicke_slice")
                if isinstance(rng_w, (list, tuple)) and len(rng_w) == 2:
                    s, e = max(0, int(rng_w[0])), min(graph.num_neurons, int(rng_w[1]))
                    if e > s:
                        w_mask[s:e] = True
    w_all_np = torch.nonzero(w_mask, as_tuple=False).squeeze(1).detach().cpu().numpy().astype(np.int64)
    wern_cohorts = [arr.astype(np.int64) for arr in np.array_split(w_all_np, 6)]

    # 2. Drosophila Core excitatory/inhibitory pools for Question Detectors + Concept Attractors
    dros_sl = graph.regions.drosophila_core
    dros_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    dros_mask[dros_sl] = True
    dros_exc_np = (
        torch.nonzero(dros_mask & (~graph.is_inhibitory), as_tuple=False)
        .squeeze(1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64)
    )
    dros_inh_np = (
        torch.nonzero(dros_mask & graph.is_inhibitory, as_tuple=False)
        .squeeze(1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64)
    )
    n_qdet = max(1, int(num_q_detectors))
    qdet_exc_total = min(len(dros_exc_np) // 2, n_qdet * 10)
    qdet_exc_pools = [arr.astype(np.int64) for arr in np.array_split(dros_exc_np[:qdet_exc_total], n_qdet)]
    qdet_inh_total = min(len(dros_inh_np), n_qdet * 6)
    qdet_inh_pools = (
        [arr.astype(np.int64) for arr in np.array_split(dros_inh_np[:qdet_inh_total], n_qdet)]
        if qdet_inh_total >= n_qdet
        else [np.empty(0, dtype=np.int64) for _ in range(n_qdet)]
    )
    qdet_pools = [
        np.concatenate([e, i]).astype(np.int64) if len(i) > 0 else e
        for e, i in zip(qdet_exc_pools, qdet_inh_pools)
    ]
    rem_exc = dros_exc_np[qdet_exc_total:]
    concept_exc_total = min(len(rem_exc), n_concepts * 20)
    concept_pools = [arr.astype(np.int64) for arr in np.array_split(rem_exc[:concept_exc_total], n_concepts)]

    # 3. Arcuate Fasciculus Synfire chain nodes allocated across exact active phoneme slots
    from sensory_motor.vocal_tract import word_to_phonemes

    arc_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    if graph.regions.arcuate_fasciculus.stop > graph.regions.arcuate_fasciculus.start:
        arc_mask[graph.regions.arcuate_fasciculus] = True
    if isinstance(graph.connectome_trace, dict):
        for ev in graph.connectome_trace.get("neurogenesis_events", []):
            if isinstance(ev, dict):
                rng_a = ev.get("arcuate_slice")
                if isinstance(rng_a, (list, tuple)) and len(rng_a) == 2:
                    s, e = max(0, int(rng_a[0])), min(graph.num_neurons, int(rng_a[1]))
                    if e > s:
                        arc_mask[s:e] = True
    arc_exc_np = (
        torch.nonzero(arc_mask & (~graph.is_inhibitory), as_tuple=False)
        .squeeze(1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64)
    )
    ph_lens = [max(1, min(max_len, len(word_to_phonemes(cw)))) for cw in concept_list]
    raw_chain = [arr.astype(np.int64) for arr in np.array_split(arc_exc_np, max(1, sum(ph_lens)))]
    chain_nodes: List[List[np.ndarray]] = []
    ptr = 0
    for ln in ph_lens:
        chain_nodes.append(raw_chain[ptr : ptr + ln])
        ptr += ln

    b_mask = _get_all_broca_mask(graph)
    b_exc_np = get_all_broca_exc_indices(graph).detach().cpu().numpy().astype(np.int64)
    coch_sl = graph.regions.cochlea_input
    a1_sl = graph.regions.auditory_cortex_a1
    sensory_pre_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    if coch_sl.stop > coch_sl.start:
        sensory_pre_mask[coch_sl] = True
    if a1_sl.stop > a1_sl.start:
        sensory_pre_mask[a1_sl] = True

    # Never drop broca_to_m1! Only rebuild trainable bridge sub-tracts (Sensory->Wern, Wern->Dros, Dros->Dros, Dros->Arc, Arc->Arc, Arc->Broca)
    bm_mask = graph.broca_to_m1_mask()
    rebuilt_region_edges = (
        (sensory_pre_mask[graph.pre_idx] & w_mask[graph.post_idx])
        | (w_mask[graph.pre_idx] & w_mask[graph.post_idx])
        | (dros_mask[graph.pre_idx] & w_mask[graph.post_idx])
        | (arc_mask[graph.pre_idx] & w_mask[graph.post_idx])
        | (b_mask[graph.pre_idx] & w_mask[graph.post_idx])
        | (w_mask[graph.pre_idx] & dros_mask[graph.post_idx])
        | (dros_mask[graph.pre_idx] & dros_mask[graph.post_idx])
        | (dros_mask[graph.pre_idx] & arc_mask[graph.post_idx])
        | (arc_mask[graph.pre_idx] & arc_mask[graph.post_idx])
        | (arc_mask[graph.pre_idx] & b_mask[graph.post_idx])
    )
    keep_mask = bm_mask | (~rebuilt_region_edges)

    pre_chunks: List[np.ndarray] = []
    post_chunks: List[np.ndarray] = []
    w_chunks: List[np.ndarray] = []
    pl_chunks: List[np.ndarray] = []

    # 0. Clean tonotopic Cochlea -> 6 Wernicke temporal cohorts
    n_coch = max(0, coch_sl.stop - coch_sl.start)
    if n_coch > 0:
        coch_ids = np.arange(coch_sl.start, coch_sl.stop, dtype=np.int64)
        for wc in wern_cohorts:
            if len(wc) == 0:
                continue
            ch_idx = coch_ids[(np.arange(len(wc), dtype=np.int64) * n_coch) // max(1, len(wc))]
            pre_chunks.append(ch_idx)
            post_chunks.append(wc)
            w_chunks.append(np.full(len(wc), 0.85, dtype=np.float32))
            pl_chunks.append(np.zeros(len(wc), dtype=bool))

    qdet_all_np = np.concatenate(qdet_pools)
    concept_all_np = np.concatenate(concept_pools)
    chain_all_np = np.concatenate(raw_chain)

    # A. Wernicke -> Drosophila QDet (E+I) trainable plastic bridge
    is_inh_global = graph.is_inhibitory.detach().cpu().numpy()
    p_wd = np.repeat(w_all_np, len(qdet_all_np))
    q_wd = np.tile(qdet_all_np, len(w_all_np))
    w_wd = np.where(is_inh_global[p_wd], -0.01, 0.01).astype(np.float32)
    pre_chunks.append(p_wd)
    post_chunks.append(q_wd)
    w_chunks.append(w_wd)
    pl_chunks.append(np.ones(len(p_wd), dtype=bool))

    # B. Drosophila QDet (E+I) -> Drosophila Concept Attractors (Dale's Law balanced E/I trainable reasoning)
    p_dc = np.repeat(qdet_all_np, len(concept_all_np))
    q_dc = np.tile(concept_all_np, len(qdet_all_np))
    w_dc = np.where(is_inh_global[p_dc], -0.02, 0.02).astype(np.float32)
    pre_chunks.append(p_dc)
    post_chunks.append(q_dc)
    w_chunks.append(w_dc)
    pl_chunks.append(np.ones(len(p_dc), dtype=bool))

    # D. Arcuate active phoneme slots -> Broca_exc trainable readout
    if len(chain_all_np) > 0 and len(b_exc_np) > 0:
        p_cb = np.repeat(chain_all_np, len(b_exc_np))
        q_cb = np.tile(b_exc_np, len(chain_all_np))
        pre_chunks.append(p_cb)
        post_chunks.append(q_cb)
        w_chunks.append(np.full(len(p_cb), 0.02, dtype=np.float32))
        pl_chunks.append(np.ones(len(p_cb), dtype=bool))

    total_syn = _replace_and_append_graph_edges(
        graph, rstdp, keep_mask, pre_chunks, post_chunks, w_chunks, pl_chunks
    )
    # STRICTLY FREEZE broca_to_m1!
    bm_after = graph.broca_to_m1_mask()
    graph.is_plastic[bm_after] = False
    if rstdp is not None:
        rstdp.rebuild_edge_masks(graph)

    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["hierarchical_speech_v6"] = {
            "concepts": concept_list,
            "num_q_detectors": n_qdet,
            "max_seq_len": max_len,
            "phoneme_ms": 100.0,
            "wernicke_cohorts": [arr.tolist() for arr in wern_cohorts],
            "qdet_pools": [arr.tolist() for arr in qdet_pools],
            "concept_pools": [arr.tolist() for arr in concept_pools],
            "chain_nodes": [[n_arr.tolist() for n_arr in row] for row in chain_nodes],
        }
    return {
        "concepts": concept_list,
        "num_q_detectors": n_qdet,
        "max_seq_len": max_len,
        "wernicke_neurons": int(len(w_all_np)),
        "qdet_neurons": int(len(qdet_all_np)),
        "concept_neurons": int(len(concept_all_np)),
        "chain_neurons": int(len(chain_all_np)),
        "broca_to_m1_plastic": int(graph.is_plastic[bm_after].sum().item()),
        "total_synapses": total_syn,
    }


MAX_DYNAMIC_NEUROGENESIS_NEURONS: int = 2048

LOCOMOTION_ACTIONS: Tuple[str, str, str, str] = (
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
)

_DEFAULT_LOCOMOTION_WEIGHTS: List[List[float]] = [
    [0.18, 0.12, 0.0, 0.08, 0.0, -0.15],
    [-0.08, -0.06, 0.0, -0.05, 0.0, 0.14],
    [0.0, 0.0, 0.22, 0.0, 0.14, 0.06],
    [0.0, 0.0, -0.22, 0.0, -0.14, -0.06],
]


def get_locomotion_motor_pools(graph: UnifiedBrainGraph) -> Dict[str, torch.Tensor]:
    """Return 4 disjoint locomotion readout pools from `drosophila_core` excitatory neurons."""
    dros_sl = graph.regions.drosophila_core
    dros_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    if dros_sl.stop > dros_sl.start:
        dros_mask[dros_sl] = True
    exc_idx = torch.nonzero(dros_mask & (~graph.is_inhibitory), as_tuple=False).squeeze(1)
    if exc_idx.numel() < 4:
        all_idx = torch.nonzero(dros_mask, as_tuple=False).squeeze(1)
        if all_idx.numel() == 0:
            empty = torch.zeros(0, dtype=torch.long, device=graph.device)
            return {act: empty for act in LOCOMOTION_ACTIONS}
        chunks = torch.tensor_split(all_idx, 4)
        return {
            act: (c if c.numel() > 0 else all_idx[:1]).to(dtype=torch.long)
            for act, c in zip(LOCOMOTION_ACTIONS, chunks)
        }

    # Keep locomotion completely disjoint from qdet_pools ([:120]) and concept_pools ([120:220])
    if exc_idx.numel() >= 260:
        avail = exc_idx[220:]
        if avail.numel() > 256:
            avail = avail[-256:]
    else:
        avail = exc_idx

    chunks = torch.tensor_split(avail, 4)
    return {
        act: (c if c.numel() > 0 else avail[:1]).to(dtype=torch.long)
        for act, c in zip(LOCOMOTION_ACTIONS, chunks)
    }


def get_m1_locomotion_readout_slices(graph: UnifiedBrainGraph) -> Dict[str, slice]:
    """Read-only M1 quadrants paired with locomotion actions (adds zero synapses to M1)."""
    m1 = graph.regions.motor_cortex_m1
    s, e = int(m1.start), int(m1.stop)
    if e <= s:
        return {act: slice(0, 0) for act in LOCOMOTION_ACTIONS}
    edges = np.linspace(s, e, 5, dtype=int)
    return {
        act: slice(int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1])))
        for i, act in enumerate(LOCOMOTION_ACTIONS)
    }


def configure_spatial_locomotion_circuit(
    graph: UnifiedBrainGraph,
    w_loco: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Register spatial locomotion pools & readout matrix in `connectome_trace` without touching M1 inputs."""
    pools = get_locomotion_motor_pools(graph)
    if w_loco is not None and len(w_loco) == 4 and all(len(r) == 6 for r in w_loco):
        mat = [[round(float(v), 5) for v in row] for row in w_loco]
    else:
        mat = [[round(float(v), 5) for v in row] for row in _DEFAULT_LOCOMOTION_WEIGHTS]
    cfg = {
        "actions": list(LOCOMOTION_ACTIONS),
        "pool_sizes": {k: int(v.numel()) for k, v in pools.items()},
        "w_loco": mat,
    }
    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["spatial_locomotion_v7"] = cfg
    return cfg


def expand_brain_capacity_v7(*args, **kwargs):
    from core.neurogenesis import expand_brain_capacity_v7 as _impl

    return _impl(*args, **kwargs)


def _exc_neurons_in_slice(graph: UnifiedBrainGraph, sl: slice) -> torch.Tensor:
    s = max(0, int(sl.start))
    e = min(int(graph.num_neurons), int(sl.stop))
    if e <= s:
        return torch.zeros(0, dtype=torch.long, device=graph.device)
    m = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    m[s:e] = True
    return torch.nonzero(m & (~graph.is_inhibitory), as_tuple=False).squeeze(1)


def _append_dedup_plastic_synapses(
    graph: UnifiedBrainGraph,
    new_pre: torch.Tensor,
    new_post: torch.Tensor,
    new_w: torch.Tensor,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
    young_lr_scale: float = 1.0,
) -> int:
    """Append plastic excitatory edges sorted/deduped by (post, pre), keeping old edges & rebuilding CSR/RSTDP."""
    added = int(new_pre.numel())
    if added <= 0:
        return 0
    dev = graph.device
    new_pre = new_pre.to(dtype=torch.long, device=dev)
    new_post = new_post.to(dtype=torch.long, device=dev)
    new_w = new_w.to(dtype=torch.float32, device=dev)
    new_pl = torch.ones(added, dtype=torch.bool, device=dev)

    old_syn = int(graph.num_synapses)
    pre_all = torch.cat([graph.pre_idx, new_pre], dim=0)
    post_all = torch.cat([graph.post_idx, new_post], dim=0)
    w_all = torch.cat([graph.weights, new_w], dim=0)
    pl_all = torch.cat([graph.is_plastic, new_pl], dim=0)

    has_base = graph.baseline_weights is not None and int(graph.baseline_weights.numel()) == old_syn
    base_all = torch.cat([graph.baseline_weights.to(device=dev, dtype=torch.float32), new_w.clone()], dim=0) if has_base else None

    has_rstdp = rstdp is not None and int(rstdp.eligibility.numel()) == old_syn
    ltd_all = lr_all = floor_all = elig_all = None
    if has_rstdp:
        elig_all = torch.cat([rstdp.eligibility.to(device=dev, dtype=torch.float32), torch.zeros(added, dtype=torch.float32, device=dev)], dim=0)
        if hasattr(rstdp, "ltd_scale") and int(rstdp.ltd_scale.numel()) == old_syn:
            ltd_all = torch.cat([rstdp.ltd_scale.to(device=dev, dtype=torch.float32), torch.ones(added, dtype=torch.float32, device=dev)], dim=0)
        if hasattr(rstdp, "lr_scale") and int(rstdp.lr_scale.numel()) == old_syn:
            lr_all = torch.cat([rstdp.lr_scale.to(device=dev, dtype=torch.float32), torch.full((added,), float(young_lr_scale), dtype=torch.float32, device=dev)], dim=0)
        if hasattr(rstdp, "min_weight_floor") and int(rstdp.min_weight_floor.numel()) == old_syn:
            floor_all = torch.cat([rstdp.min_weight_floor.to(device=dev, dtype=torch.float32), torch.zeros(added, dtype=torch.float32, device=dev)], dim=0)

    flat_key = post_all * graph.num_neurons + pre_all
    sort_order = torch.argsort(flat_key, stable=True)
    flat_key = flat_key[sort_order]
    if flat_key.numel() > 1:
        unique_mask = torch.ones_like(flat_key, dtype=torch.bool)
        unique_mask[1:] = flat_key[1:] != flat_key[:-1]
        keep_order = sort_order[unique_mask]
    else:
        keep_order = sort_order

    graph.pre_idx = pre_all[keep_order]
    graph.post_idx = post_all[keep_order]
    graph.weights = w_all[keep_order]
    graph.is_plastic = pl_all[keep_order]
    if base_all is not None:
        graph.baseline_weights = base_all[keep_order]
    graph.W_csr = graph._build_csr()

    if has_rstdp and elig_all is not None:
        rstdp.eligibility = elig_all[keep_order]
        if ltd_all is not None:
            rstdp.ltd_scale = ltd_all[keep_order]
        if lr_all is not None:
            rstdp.lr_scale = lr_all[keep_order]
        if floor_all is not None:
            rstdp.min_weight_floor = floor_all[keep_order]
        if hasattr(rstdp, "rebuild_edge_masks"):
            rstdp.rebuild_edge_masks(graph)

    return max(0, int(graph.num_synapses) - old_syn)


def wire_real_corpus_callosum_synapses(
    graph: UnifiedBrainGraph,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
    num_fibers: int = 2048,
    seed: int = 2026,
) -> int:
    """Wire real bidirectional R-STDP commissural synapses between Left & Right hemispheres.

    Left Hemisphere  : wernicke_area, broca_area, auditory_cortex_a1 (phonetic/motor syntax)
    Right Hemisphere : multimodal_association, drosophila_core (prefrontal/prosody), optic_lobe
    """
    if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("bicameral_corpus_callosum_v8"):
        info = graph.connectome_trace.get("bicameral_corpus_callosum_v8")
        if isinstance(info, dict):
            return int(info.get("fibers_added", 0))
        return 0

    r = graph.regions
    left_pools = [p for p in (_exc_neurons_in_slice(graph, r.wernicke_area), _exc_neurons_in_slice(graph, r.broca_area), _exc_neurons_in_slice(graph, r.auditory_cortex_a1)) if p.numel() > 0]
    right_pools = [p for p in (_exc_neurons_in_slice(graph, r.multimodal_association), _exc_neurons_in_slice(graph, r.drosophila_core), _exc_neurons_in_slice(graph, r.optic_lobe)) if p.numel() > 0]
    if not left_pools or not right_pools:
        return 0

    left_all = torch.cat(left_pools)
    right_all = torch.cat(right_pools)
    half = max(64, int(num_fibers) // 2)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Bidirectional commissural tracts: Left <-> Right (kept away from M1 motor isolation)
    l2r_pre = left_all[torch.randint(0, left_all.numel(), (half,), generator=gen)]
    l2r_post = right_all[torch.randint(0, right_all.numel(), (half,), generator=gen)]
    r2l_pre = right_all[torch.randint(0, right_all.numel(), (half,), generator=gen)]
    r2l_post = left_all[torch.randint(0, left_all.numel(), (half,), generator=gen)]

    new_pre = torch.cat([l2r_pre, r2l_pre], dim=0)
    new_post = torch.cat([l2r_post, r2l_post], dim=0)
    new_w = 0.08 + 0.05 * torch.rand(int(new_pre.numel()), generator=gen)
    net_added = _append_dedup_plastic_synapses(graph, new_pre, new_post, new_w, rstdp=rstdp)

    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["bicameral_corpus_callosum_v8"] = {
            "fibers_added": net_added,
            "total_synapses": int(graph.num_synapses),
        }
    return net_added


def wire_optic_chiasm_synapses(
    graph: UnifiedBrainGraph,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
    num_fibers: int = 1024,
    seed: int = 2027,
) -> int:
    """Wire partial-decussation Optic Chiasm synapses from binocular retinae to V1_L / V1_R."""
    if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("optic_chiasm_v8"):
        info = graph.connectome_trace.get("optic_chiasm_v8")
        return int(info.get("fibers_added", 0)) if isinstance(info, dict) else 0

    r = graph.regions
    ret_l = _exc_neurons_in_slice(graph, r.retina_left)
    ret_r = _exc_neurons_in_slice(graph, r.retina_right)
    v1_l = _exc_neurons_in_slice(graph, r.visual_v1_left)
    v1_r = _exc_neurons_in_slice(graph, r.visual_v1_right)
    if ret_l.numel() == 0 or ret_r.numel() == 0 or v1_l.numel() == 0 or v1_r.numel() == 0:
        return 0

    # Temporal halves stay ipsilateral; nasal halves cross the Optic Chiasm contralaterally
    hl = max(1, int(ret_l.numel()) // 2)
    hr = max(1, int(ret_r.numel()) // 2)
    tracts = (
        (ret_l[:hl], v1_l),  # left temporal -> V1 Left
        (ret_l[hl:] if ret_l[hl:].numel() > 0 else ret_l, v1_r),  # left nasal -> V1 Right
        (ret_r[:hr], v1_l),  # right nasal -> V1 Left
        (ret_r[hr:] if ret_r[hr:].numel() > 0 else ret_r, v1_r),  # right temporal -> V1 Right
    )
    quarter = max(16, int(num_fibers) // 4)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    pre_parts: List[torch.Tensor] = []
    post_parts: List[torch.Tensor] = []
    for src, dst in tracts:
        pre_parts.append(src[torch.randint(0, src.numel(), (quarter,), generator=gen)])
        post_parts.append(dst[torch.randint(0, dst.numel(), (quarter,), generator=gen)])

    new_pre = torch.cat(pre_parts, dim=0)
    new_post = torch.cat(post_parts, dim=0)
    new_w = 0.09 + 0.05 * torch.rand(int(new_pre.numel()), generator=gen)
    net_added = _append_dedup_plastic_synapses(graph, new_pre, new_post, new_w, rstdp=rstdp)

    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["optic_chiasm_v8"] = {
            "fibers_added": net_added,
            "total_synapses": int(graph.num_synapses),
        }
    return net_added


def wire_auditory_convergence_synapses(
    graph: UnifiedBrainGraph,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
    num_fibers: int = 512,
    seed: int = 2028,
) -> int:
    """Wire Cochlea L/R -> auditory_converge -> (unified Wernicke + lateralized Attention/Prefrontal)."""
    if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("auditory_converge_v8"):
        info = graph.connectome_trace.get("auditory_converge_v8")
        return int(info.get("fibers_added", 0)) if isinstance(info, dict) else 0

    r = graph.regions
    c_l = _exc_neurons_in_slice(graph, r.cochlea_left)
    c_r = _exc_neurons_in_slice(graph, r.cochlea_right)
    conv = _exc_neurons_in_slice(graph, r.auditory_converge)
    wern = _exc_neurons_in_slice(graph, r.wernicke_area)
    right_attn = [p for p in (_exc_neurons_in_slice(graph, r.prefrontal_right), _exc_neurons_in_slice(graph, r.multimodal_association)) if p.numel() > 0]
    if conv.numel() == 0 or (c_l.numel() == 0 and c_r.numel() == 0):
        return 0

    pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if c_l.numel() > 0:
        pairs.append((c_l, conv))
    if c_r.numel() > 0:
        pairs.append((c_r, conv))
    if wern.numel() > 0:
        pairs.append((conv, wern))
    if right_attn:
        pairs.append((conv, torch.cat(right_attn)))

    per_tract = max(16, int(num_fibers) // max(1, len(pairs)))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    pre_parts: List[torch.Tensor] = []
    post_parts: List[torch.Tensor] = []
    for src, dst in pairs:
        pre_parts.append(src[torch.randint(0, src.numel(), (per_tract,), generator=gen)])
        post_parts.append(dst[torch.randint(0, dst.numel(), (per_tract,), generator=gen)])

    new_pre = torch.cat(pre_parts, dim=0)
    new_post = torch.cat(post_parts, dim=0)
    new_w = 0.09 + 0.05 * torch.rand(int(new_pre.numel()), generator=gen)
    net_added = _append_dedup_plastic_synapses(graph, new_pre, new_post, new_w, rstdp=rstdp)

    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["auditory_converge_v8"] = {
            "fibers_added": net_added,
            "total_synapses": int(graph.num_synapses),
        }
    return net_added


def wire_broca_to_m1_motor_tracts(
    graph: UnifiedBrainGraph,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
    num_fibers: int = 512,
    seed: int = 2029,
) -> int:
    """Ensure direct descending Broca -> M1/vocal_tract motor synapses exist and stay plastic."""
    if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("broca_m1_tracts_v8"):
        info = graph.connectome_trace.get("broca_m1_tracts_v8")
        return int(info.get("fibers_added", 0)) if isinstance(info, dict) else 0

    r = graph.regions
    broca_pools = [_exc_neurons_in_slice(graph, r.broca_area)]
    trace = getattr(graph, "connectome_trace", None)
    ng_events = trace.get("neurogenesis_events", []) if isinstance(trace, dict) else []
    if isinstance(ng_events, list):
        for ev in ng_events:
            if isinstance(ev, dict) and isinstance(ev.get("broca_slice"), (list, tuple)) and len(ev["broca_slice"]) == 2:
                bs, be = int(ev["broca_slice"][0]), int(ev["broca_slice"][1])
                if be > bs:
                    broca_pools.append(_exc_neurons_in_slice(graph, slice(bs, be)))
    broca_all = torch.cat([p for p in broca_pools if p.numel() > 0]) if any(p.numel() > 0 for p in broca_pools) else torch.zeros(0, dtype=torch.long, device=graph.device)
    m1_all = _exc_neurons_in_slice(graph, r.motor_cortex_m1)
    if broca_all.numel() == 0 or m1_all.numel() == 0:
        return 0

    k = max(32, int(num_fibers))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    new_pre = broca_all[torch.randint(0, broca_all.numel(), (k,), generator=gen)]
    new_post = m1_all[torch.randint(0, m1_all.numel(), (k,), generator=gen)]
    new_w = 0.10 + 0.06 * torch.rand(k, generator=gen)
    net_added = _append_dedup_plastic_synapses(graph, new_pre, new_post, new_w, rstdp=rstdp)

    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["broca_m1_tracts_v8"] = {
            "fibers_added": net_added,
            "total_synapses": int(graph.num_synapses),
        }
    return net_added


def wire_full_visual_pathway_synapses(
    graph: UnifiedBrainGraph,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
    num_fibers: int = 1536,
    seed: int = 2030,
) -> int:
    """Wire 4-station visual pathway: Retina (L/R) -> Chiasm -> LGN -> V1 -> (Wernicke + Parietal)."""
    if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("visual_pathway_v9"):
        info = graph.connectome_trace.get("visual_pathway_v9")
        return int(info.get("fibers_added", 0)) if isinstance(info, dict) else 0

    r = graph.regions
    ret_l = _exc_neurons_in_slice(graph, r.retina_left)
    ret_r = _exc_neurons_in_slice(graph, r.retina_right)
    lgn_l = _exc_neurons_in_slice(graph, r.lgn_left)
    lgn_r = _exc_neurons_in_slice(graph, r.lgn_right)
    v1_l = _exc_neurons_in_slice(graph, r.visual_v1_left)
    v1_r = _exc_neurons_in_slice(graph, r.visual_v1_right)
    v1_all = _exc_neurons_in_slice(graph, r.visual_v1)
    wern = _exc_neurons_in_slice(graph, r.wernicke_area)
    parietal = _exc_neurons_in_slice(graph, r.parietal_spatial)
    if ret_l.numel() == 0 or ret_r.numel() == 0 or v1_all.numel() == 0:
        return 0

    dst_l = lgn_l if lgn_l.numel() > 0 else v1_l
    dst_r = lgn_r if lgn_r.numel() > 0 else v1_r
    hl = max(1, int(ret_l.numel()) // 2)
    hr = max(1, int(ret_r.numel()) // 2)

    tracts: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if dst_l.numel() > 0 and dst_r.numel() > 0:
        # Retina -> Optic Chiasm -> LGN (ipsilateral temporal + contralateral nasal crossing)
        tracts.append((ret_l[:hl], dst_l))
        tracts.append((ret_l[hl:] if ret_l[hl:].numel() > 0 else ret_l, dst_r))
        tracts.append((ret_r[:hr], dst_l))
        tracts.append((ret_r[hr:] if ret_r[hr:].numel() > 0 else ret_r, dst_r))
    if lgn_l.numel() > 0 and v1_l.numel() > 0:
        tracts.append((lgn_l, v1_l))
    if lgn_r.numel() > 0 and v1_r.numel() > 0:
        tracts.append((lgn_r, v1_r))
    if wern.numel() > 0:
        tracts.append((v1_all, wern))
    if parietal.numel() > 0:
        tracts.append((v1_all, parietal))
    if not tracts:
        return 0

    per_tract = max(16, int(num_fibers) // len(tracts))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    pre_parts: List[torch.Tensor] = []
    post_parts: List[torch.Tensor] = []
    for src, dst in tracts:
        pre_parts.append(src[torch.randint(0, src.numel(), (per_tract,), generator=gen)])
        post_parts.append(dst[torch.randint(0, dst.numel(), (per_tract,), generator=gen)])

    new_pre = torch.cat(pre_parts, dim=0)
    new_post = torch.cat(post_parts, dim=0)
    new_w = 0.09 + 0.06 * torch.rand(int(new_pre.numel()), generator=gen)
    net_added = _append_dedup_plastic_synapses(graph, new_pre, new_post, new_w, rstdp=rstdp)

    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["visual_pathway_v9"] = {
            "fibers_added": net_added,
            "total_synapses": int(graph.num_synapses),
        }
    return net_added


@torch.no_grad()
def enforce_efferent_motor_cortex_m1(
    graph: UnifiedBrainGraph,
    rstdp: Optional["ThreeFactorRSTDP"] = None,
) -> int:
    """Enforce strictly unidirectional Broca -> M1 -> Boca flow (0 outgoing synapses from M1)."""
    m1_sl = graph.regions.motor_cortex_m1
    if m1_sl.stop <= m1_sl.start:
        return 0
    out_mask = (graph.pre_idx >= int(m1_sl.start)) & (graph.pre_idx < int(m1_sl.stop))
    n_pruned = int(out_mask.sum().item())
    if n_pruned > 0:
        keep_mask = ~out_mask
        old_syn = int(graph.num_synapses)
        graph.pre_idx = graph.pre_idx[keep_mask]
        graph.post_idx = graph.post_idx[keep_mask]
        graph.weights = graph.weights[keep_mask]
        graph.is_plastic = graph.is_plastic[keep_mask]
        if graph.baseline_weights is not None and int(graph.baseline_weights.numel()) == old_syn:
            graph.baseline_weights = graph.baseline_weights[keep_mask]
        graph.W_csr = graph._build_csr()
        if rstdp is not None and int(rstdp.eligibility.numel()) == old_syn:
            rstdp.eligibility = rstdp.eligibility[keep_mask]
            if hasattr(rstdp, "ltd_scale") and int(rstdp.ltd_scale.numel()) == old_syn:
                rstdp.ltd_scale = rstdp.ltd_scale[keep_mask]
            if hasattr(rstdp, "lr_scale") and int(rstdp.lr_scale.numel()) == old_syn:
                rstdp.lr_scale = rstdp.lr_scale[keep_mask]
            if hasattr(rstdp, "min_weight_floor") and int(rstdp.min_weight_floor.numel()) == old_syn:
                rstdp.min_weight_floor = rstdp.min_weight_floor[keep_mask]
            if hasattr(rstdp, "rebuild_edge_masks"):
                rstdp.rebuild_edge_masks(graph)
    if isinstance(graph.connectome_trace, dict):
        graph.connectome_trace["m1_pure_efferent_v9"] = {
            "pruned_outgoing": int(n_pruned),
            "remaining_m1_outgoing": 0,
        }
    return n_pruned


@torch.no_grad()
def grow_cortex_v8(
    graph: UnifiedBrainGraph,
    lif: "UnifiedLIFPopulation",
    rstdp: "ThreeFactorRSTDP",
    add_neurons: int = 2048,
    density: float = 0.025,
    callosum_fibers: int = 512,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Dynamically expand Wernicke, Broca, Multimodal, Auditory Converge & Arcuate while preserving weights."""
    n_add = max(0, int(add_neurons))
    if n_add <= 0:
        return {"neurons_added": 0, "synapses_added": 0, "callosum_added": 0, "total_neurons": int(graph.num_neurons), "total_synapses": int(graph.num_synapses)}

    n_wern = max(1, int(round(n_add * 0.30)))
    n_broca = max(1, int(round(n_add * 0.25)))
    n_multi = max(1, int(round(n_add * 0.25)))
    n_aud = max(1, int(round(n_add * 0.10)))
    n_arc = max(0, n_add - (n_wern + n_broca + n_multi + n_aud))

    old_n = int(graph.num_neurons)
    new_n = old_n + n_add
    dev = graph.device
    seed_val = int(seed) if seed is not None else (3000 + old_n)
    gen = torch.Generator(device="cpu").manual_seed(seed_val)

    r = graph.regions
    allocs = (
        ("wernicke_slice", n_wern, r.wernicke_area),
        ("broca_slice", n_broca, r.broca_area),
        ("multimodal_slice", n_multi, r.multimodal_association),
        ("auditory_converge_slice", n_aud, r.auditory_converge),
        ("arcuate_slice", n_arc, r.arcuate_fasciculus),
    )

    pos_chunks: List[torch.Tensor] = [graph.positions.to(device=dev, dtype=torch.float32)]
    inh_chunks: List[torch.Tensor] = [graph.is_inhibitory.to(device=dev, dtype=torch.bool)]
    slices_out: Dict[str, Tuple[int, int]] = {}
    cur = old_n
    for key, cnt, ref_sl in allocs:
        slices_out[key] = (cur, cur + cnt)
        cur += cnt
        if cnt <= 0:
            continue
        n_exc = int(round(cnt * 0.80))
        sub_inh = torch.zeros(cnt, dtype=torch.bool, device=dev)
        if n_exc < cnt:
            sub_inh[n_exc:] = True
        inh_chunks.append(sub_inh)

        if ref_sl.stop > ref_sl.start:
            ref_pos = graph.positions[ref_sl.start : min(old_n, ref_sl.stop)]
            centroid = ref_pos.mean(dim=0, keepdim=True)
            spread = ref_pos.std(dim=0, unbiased=False).clamp(min=12.0)
        else:
            centroid = torch.zeros((1, 3), dtype=torch.float32, device=dev)
            spread = torch.full((3,), 12.0, dtype=torch.float32, device=dev)
        sub_pos = centroid.to(device=dev) + torch.randn((cnt, 3), dtype=torch.float32, generator=gen).to(device=dev) * spread.to(device=dev)
        pos_chunks.append(sub_pos)

    graph.positions = torch.cat(pos_chunks, dim=0)
    graph.is_inhibitory = torch.cat(inh_chunks, dim=0)
    graph.num_neurons = new_n

    # Expand LIF & R-STDP neuron-indexed state cleanly
    lif.num_neurons = new_n
    lif.v = torch.cat([lif.v, torch.full((n_add,), lif.cfg.v_rest, dtype=torch.float32, device=dev)], dim=0)
    lif.i_syn = torch.cat([lif.i_syn, torch.zeros(n_add, dtype=torch.float32, device=dev)], dim=0)
    lif.refrac_ms = torch.cat([lif.refrac_ms, torch.zeros(n_add, dtype=torch.float32, device=dev)], dim=0)
    lif.theta_adapt = torch.cat([lif.theta_adapt, torch.zeros(n_add, dtype=torch.float32, device=dev)], dim=0)
    lif.rate_hz = torch.cat([lif.rate_hz, torch.full((n_add,), lif.cfg.target_rate_hz, dtype=torch.float32, device=dev)], dim=0)
    lif.spikes = torch.cat([lif.spikes, torch.zeros(n_add, dtype=torch.bool, device=dev)], dim=0)
    if getattr(lif, "noise_std_vec", None) is not None:
        lif.noise_std_vec = torch.cat([lif.noise_std_vec, torch.full((n_add,), max(0.0, float(lif.cfg.noise_std)), dtype=torch.float32, device=dev)], dim=0)

    rstdp.x_pre = torch.cat([rstdp.x_pre, torch.zeros(n_add, dtype=torch.float32, device=dev)], dim=0)
    rstdp.x_post = torch.cat([rstdp.x_post, torch.zeros(n_add, dtype=torch.float32, device=dev)], dim=0)
    rstdp._pending_spikes = torch.cat([rstdp._pending_spikes, torch.zeros(n_add, dtype=torch.bool, device=dev)], dim=0)

    # Wire sparse excitatory links into parent cohorts & bidirectional Corpus Callosum
    w_sl = slice(*slices_out["wernicke_slice"])
    b_sl = slice(*slices_out["broca_slice"])
    m_sl = slice(*slices_out["multimodal_slice"])
    a_sl = slice(*slices_out["auditory_converge_slice"])
    arc_sl = slice(*slices_out["arcuate_slice"])

    tracts: List[Tuple[slice, slice]] = [
        (r.auditory_converge, a_sl),
        (a_sl, r.wernicke_area),
        (a_sl, w_sl),
        (r.wernicke_area, w_sl),
        (w_sl, r.wernicke_area),
        (w_sl, arc_sl),
        (arc_sl, b_sl),
        (r.arcuate_fasciculus, b_sl),
        (b_sl, r.broca_area),
        (r.broca_area, b_sl),
        (r.multimodal_association, m_sl),
        (m_sl, r.prefrontal_right),
        (b_sl, r.motor_cortex_m1),
    ]

    pre_parts: List[torch.Tensor] = []
    post_parts: List[torch.Tensor] = []
    target_per_tract = max(32, int(round(n_add * 1.9)))
    for s_pre, s_post in tracts:
        src = _exc_neurons_in_slice(graph, s_pre)
        dst = _exc_neurons_in_slice(graph, s_post)
        if src.numel() == 0 or dst.numel() == 0:
            continue
        cap_pairs = max(16, (int(src.numel()) * int(dst.numel())) // 2)
        k = min(target_per_tract, cap_pairs)
        pre_parts.append(src[torch.randint(0, src.numel(), (k,), generator=gen)])
        post_parts.append(dst[torch.randint(0, dst.numel(), (k,), generator=gen)])

    # Corpus Callosum commissural bridges linking newly grown Left & Right populations
    left_new = torch.cat([p for p in (_exc_neurons_in_slice(graph, w_sl), _exc_neurons_in_slice(graph, b_sl), _exc_neurons_in_slice(graph, a_sl)) if p.numel() > 0])
    right_all = torch.cat([p for p in (_exc_neurons_in_slice(graph, m_sl), _exc_neurons_in_slice(graph, r.prefrontal_right), _exc_neurons_in_slice(graph, r.multimodal_association)) if p.numel() > 0])
    cc_added = 0
    if left_new.numel() > 0 and right_all.numel() > 0 and callosum_fibers > 0:
        half_cc = max(16, int(callosum_fibers) // 2)
        pre_parts.append(left_new[torch.randint(0, left_new.numel(), (half_cc,), generator=gen)])
        post_parts.append(right_all[torch.randint(0, right_all.numel(), (half_cc,), generator=gen)])
        pre_parts.append(right_all[torch.randint(0, right_all.numel(), (half_cc,), generator=gen)])
        post_parts.append(left_new[torch.randint(0, left_new.numel(), (half_cc,), generator=gen)])
        cc_added = half_cc * 2

    if pre_parts:
        new_pre = torch.cat(pre_parts, dim=0)
        new_post = torch.cat(post_parts, dim=0)
        new_w = 0.08 + 0.05 * torch.rand(int(new_pre.numel()), generator=gen)
        syn_added = _append_dedup_plastic_synapses(graph, new_pre, new_post, new_w, rstdp=rstdp, young_lr_scale=1.5)
    else:
        syn_added = 0

    event: Dict[str, Any] = {
        "neurons_added": int(n_add),
        "synapses_added": int(syn_added),
        "callosum_added": int(cc_added),
        "total_neurons": int(graph.num_neurons),
        "total_synapses": int(graph.num_synapses),
        **{k: [int(v[0]), int(v[1])] for k, v in slices_out.items()},
    }
    if not isinstance(graph.connectome_trace, dict):
        graph.connectome_trace = {}
    events = graph.connectome_trace.get("neurogenesis_events")
    if not isinstance(events, list):
        events = []
    events.append(event)
    graph.connectome_trace["neurogenesis_events"] = events
    return event
