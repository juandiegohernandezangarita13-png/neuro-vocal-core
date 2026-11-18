"""Unified 3D spatial graph builder for the homogeneous neuromorphic brain.

Combines:
1. FlyWire Drosophila melanogaster core connectome
2. Tonotopic cochlear input neurons (80 Hz - 8000 Hz)
3. Expanded auditory/vocal cortical reverberation reservoir
4. Vocal tract motor neuron pools (F0, voicing, F1, F2, F3, aspiration)
5. Global GABAergic inhibitory safety circuit

All populations live inside ONE unified sparse SNN graph [0, N_total)
governed by identical LIF physics and R-STDP plasticity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class RegionSlices:
    """Contiguous neuron index ranges within the unified SNN graph."""

    drosophila_core: slice
    cochlea_input: slice
    auditory_vocal_cortex: slice
    vocal_motor: slice
    gaba_safety: slice
    optic_lobe: slice = slice(0, 0)
    multimodal_association: slice = slice(0, 0)

    def as_dict(self) -> Dict[str, slice]:
        d = {
            "drosophila_core": self.drosophila_core,
            "cochlea_input": self.cochlea_input,
            "auditory_vocal_cortex": self.auditory_vocal_cortex,
            "vocal_motor": self.vocal_motor,
            "gaba_safety": self.gaba_safety,
        }
        if self.optic_lobe.stop > self.optic_lobe.start:
            d["optic_lobe"] = self.optic_lobe
        if self.multimodal_association.stop > self.multimodal_association.start:
            d["multimodal_association"] = self.multimodal_association
        return d


class UnifiedBrainGraph:
    """Single unified sparse CSR/COO SNN graph across all brain regions."""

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

        # Keep unique (post, pre) pairs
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

    def prune_weak_synapses(
        self,
        min_weight: float = 1e-3,
        eligibility: Optional[torch.Tensor] = None,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        """Remove near-zero plastic synapses and rebuild CSR structure."""
        keep_mask = (~self.is_plastic) | (self.weights.abs() >= min_weight)
        pruned_count = int((~keep_mask).sum().item())
        if pruned_count == 0:
            return 0, eligibility

        self.pre_idx = self.pre_idx[keep_mask]
        self.post_idx = self.post_idx[keep_mask]
        self.weights = self.weights[keep_mask]
        self.is_plastic = self.is_plastic[keep_mask]
        if eligibility is not None:
            eligibility = eligibility[keep_mask]

        self.W_csr = self._build_csr()
        return pruned_count, eligibility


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
    # Sample candidate pool for O(N * candidate) scalability instead of O(N^2)
    cand_size = min(n_post, max(k * 6, 64))

    pre_chunks = []
    post_chunks = []
    for i in range(n_pre):
        cands = rng.choice(n_post, size=cand_size, replace=False) if cand_size < n_post else np.arange(n_post)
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

    pre_arr = np.concatenate(pre_chunks)
    post_arr = np.concatenate(post_chunks)
    mag = rng.uniform(0.5, 1.3, size=len(pre_arr)).astype(np.float32) * weight_scale
    inhib_mask = pre_inhib[pre_arr - pre_start]
    w_arr = np.where(inhib_mask, -mag * 1.4, mag).astype(np.float32)
    return pre_arr, post_arr, w_arr


def build_unified_brain(
    connectome_bundle: Dict[str, object],
    num_cochlea: int = 256,
    num_cortex: int = 4096,
    num_motor: int = 192,
    num_gaba_safety: int = 128,
    num_optic: int = 0,
    num_multimodal: int = 0,
    device: Optional[torch.device] = None,
    seed: int = 1337,
) -> UnifiedBrainGraph:
    """Assemble the unified 3D SNN graph from Drosophila core + auditory/vocal/visual regions."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(seed)

    fly_edge_index = connectome_bundle["edge_index"].numpy()
    fly_weights = connectome_bundle["edge_weight"].numpy()
    fly_pos = connectome_bundle["positions"].numpy()
    fly_inhib = connectome_bundle["is_inhibitory"].numpy()
    n_fly = int(fly_pos.shape[0])

    # Define contiguous region slices
    s_fly = slice(0, n_fly)
    s_cochlea = slice(n_fly, n_fly + num_cochlea)
    s_cortex = slice(s_cochlea.stop, s_cochlea.stop + num_cortex)
    s_motor = slice(s_cortex.stop, s_cortex.stop + num_motor)
    s_gaba = slice(s_motor.stop, s_motor.stop + num_gaba_safety)
    s_optic = slice(s_gaba.stop, s_gaba.stop + num_optic)
    s_multi = slice(s_optic.stop, s_optic.stop + num_multimodal)
    n_total = s_multi.stop

    regions = RegionSlices(
        drosophila_core=s_fly,
        cochlea_input=s_cochlea,
        auditory_vocal_cortex=s_cortex,
        vocal_motor=s_motor,
        gaba_safety=s_gaba,
        optic_lobe=s_optic,
        multimodal_association=s_multi,
    )

    # 3D Spatial Layout (micrometers)
    positions = np.zeros((n_total, 3), dtype=np.float32)
    positions[s_fly] = fly_pos

    # Cochlea: tonotopic spiral below/left of cortex
    theta_c = np.linspace(0.0, 4.0 * np.pi, num_cochlea, dtype=np.float32)
    r_c = np.linspace(40.0, 110.0, num_cochlea, dtype=np.float32)
    positions[s_cochlea, 0] = -180.0 + r_c * np.cos(theta_c)
    positions[s_cochlea, 1] = 160.0 + r_c * np.sin(theta_c)
    positions[s_cochlea, 2] = np.linspace(-60.0, 60.0, num_cochlea, dtype=np.float32)

    # Auditory/Vocal Cortex: 3D cortical sheet superior/anterior to Drosophila core
    positions[s_cortex, 0] = rng.normal(0.0, 140.0, size=num_cortex).astype(np.float32)
    positions[s_cortex, 1] = rng.normal(260.0, 75.0, size=num_cortex).astype(np.float32)
    positions[s_cortex, 2] = rng.normal(40.0, 65.0, size=num_cortex).astype(np.float32)

    # Vocal Motor: 6 functional motor pools arranged along motor strip
    positions[s_motor, 0] = np.linspace(-120.0, 120.0, num_motor, dtype=np.float32)
    positions[s_motor, 1] = 360.0 + rng.normal(0.0, 15.0, size=num_motor).astype(np.float32)
    positions[s_motor, 2] = -30.0 + rng.normal(0.0, 15.0, size=num_motor).astype(np.float32)

    # GABA Safety Interneurons: distributed throughout cortical & core volume
    positions[s_gaba, 0] = rng.normal(0.0, 160.0, size=num_gaba_safety).astype(np.float32)
    positions[s_gaba, 1] = rng.uniform(-60.0, 320.0, size=num_gaba_safety).astype(np.float32)
    positions[s_gaba, 2] = rng.normal(0.0, 60.0, size=num_gaba_safety).astype(np.float32)

    if num_optic > 0:
        # 64x64 retinotopic sheet anterior to Drosophila optic lobes
        side = max(1, int(round(np.sqrt(num_optic))))
        gx, gy = np.meshgrid(
            np.linspace(-180.0, 180.0, side, dtype=np.float32),
            np.linspace(-180.0, 180.0, side, dtype=np.float32),
        )
        coords = np.stack([gx.ravel(), np.full(gx.size, -220.0, dtype=np.float32), gy.ravel()], axis=1)
        positions[s_optic] = coords[:num_optic]

    if num_multimodal > 0:
        # Cross-modal convergence zone bridging optic_lobe, mushroom body, cortex, and vocal_motor
        positions[s_multi, 0] = rng.normal(0.0, 130.0, size=num_multimodal).astype(np.float32)
        positions[s_multi, 1] = rng.normal(120.0, 65.0, size=num_multimodal).astype(np.float32)
        positions[s_multi, 2] = rng.normal(85.0, 55.0, size=num_multimodal).astype(np.float32)

    # Dale's Law E/I assignment
    is_inhib = np.zeros(n_total, dtype=bool)
    is_inhib[s_fly] = fly_inhib
    is_inhib[s_cochlea] = False
    is_inhib[s_cortex] = rng.random(num_cortex) < 0.20
    is_inhib[s_motor] = False
    is_inhib[s_gaba] = True
    if num_optic > 0:
        is_inhib[s_optic] = False
    if num_multimodal > 0:
        is_inhib[s_multi] = rng.random(num_multimodal) < 0.18

    pre_list = [fly_edge_index[0].astype(np.int64)]
    post_list = [fly_edge_index[1].astype(np.int64)]
    w_list = [fly_weights.astype(np.float32)]
    plastic_list = [np.ones(len(fly_weights), dtype=bool)]

    def add_projection(
        p_slice: slice,
        q_slice: slice,
        fan_out: int,
        sigma_um: float,
        weight_scale: float,
        plastic: bool,
        allow_self: bool = False,
    ) -> None:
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

    # 1. Cochlea -> Auditory/Vocal Cortex (plastic sensory afferents)
    add_projection(s_cochlea, s_cortex, fan_out=36, sigma_um=150.0, weight_scale=0.65, plastic=True)

    # 2. Cortical Reverberation Reservoir (recurrent 3D spatial reservoir)
    add_projection(s_cortex, s_cortex, fan_out=28, sigma_um=110.0, weight_scale=0.32, plastic=True)

    # 3. Bidirectional coupling: Drosophila Core <-> Auditory/Vocal Cortex
    add_projection(s_fly, s_cortex, fan_out=4, sigma_um=250.0, weight_scale=0.22, plastic=True)
    add_projection(s_cortex, s_fly, fan_out=4, sigma_um=250.0, weight_scale=0.20, plastic=True)

    # 4. Auditory/Vocal Cortex -> Vocal Motor Pools (strong plastic motor command)
    add_projection(s_cortex, s_motor, fan_out=24, sigma_um=220.0, weight_scale=0.58, plastic=True)

    # 5. Global GABAergic Safety Circuit (fixed inhibitory feedback loop)
    add_projection(s_cortex, s_gaba, fan_out=4, sigma_um=300.0, weight_scale=0.25, plastic=False)
    add_projection(s_fly, s_gaba, fan_out=2, sigma_um=300.0, weight_scale=0.18, plastic=False)
    add_projection(s_gaba, s_cortex, fan_out=96, sigma_um=350.0, weight_scale=0.45, plastic=False)
    add_projection(s_gaba, s_fly, fan_out=64, sigma_um=350.0, weight_scale=0.35, plastic=False)
    add_projection(s_gaba, s_motor, fan_out=24, sigma_um=350.0, weight_scale=0.30, plastic=False)

    # 6. Neuromorphic Vision & Multimodal Association pathways
    if num_optic > 0 and num_multimodal > 0:
        add_projection(s_optic, s_multi, fan_out=12, sigma_um=220.0, weight_scale=0.45, plastic=True)
        add_projection(s_multi, s_multi, fan_out=16, sigma_um=120.0, weight_scale=0.28, plastic=True)
        add_projection(s_cortex, s_multi, fan_out=6, sigma_um=240.0, weight_scale=0.28, plastic=True)
        add_projection(s_multi, s_cortex, fan_out=6, sigma_um=240.0, weight_scale=0.26, plastic=True)
        add_projection(s_fly, s_multi, fan_out=4, sigma_um=260.0, weight_scale=0.22, plastic=True)
        add_projection(s_multi, s_fly, fan_out=4, sigma_um=260.0, weight_scale=0.20, plastic=True)
        add_projection(s_multi, s_motor, fan_out=6, sigma_um=250.0, weight_scale=0.36, plastic=True)
        add_projection(s_multi, s_gaba, fan_out=3, sigma_um=300.0, weight_scale=0.22, plastic=False)
        add_projection(s_gaba, s_multi, fan_out=64, sigma_um=350.0, weight_scale=0.38, plastic=False)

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
    gain: float = 1.85,
    max_incoming_exc: float = 7.5,
) -> int:
    """Strengthen excitatory cortex -> vocal_motor synapses within homeostatic bounds."""
    c_start, c_stop = graph.regions.auditory_vocal_cortex.start, graph.regions.auditory_vocal_cortex.stop
    m_start, m_stop = graph.regions.vocal_motor.start, graph.regions.vocal_motor.stop

    cm_mask = (
        (graph.pre_idx >= c_start)
        & (graph.pre_idx < c_stop)
        & (graph.post_idx >= m_start)
        & (graph.post_idx < m_stop)
        & (graph.weights > 0.0)
    )
    count = int(cm_mask.sum().item())
    if count == 0:
        return 0

    graph.weights[cm_mask] = (graph.weights[cm_mask] * gain).clamp(max=1.6)

    # Enforce per-neuron incoming excitatory cap on vocal_motor
    exc_motor = (graph.post_idx >= m_start) & (graph.post_idx < m_stop) & (graph.weights > 0.0)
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
def apply_lateral_motor_wta(
    spikes: torch.Tensor,
    i_ext: torch.Tensor,
    motor_slice: slice,
    strength: float = 0.24,
) -> None:
    """Soft GABAergic lateral winner-take-all across vocal_motor vowel, place & manner pools."""
    m_spikes = spikes[motor_slice].float()
    n_m = m_spikes.numel()
    if n_m < 12:
        return
    pool_sz = n_m // 6
    # Pools 2 (openness) and 3 (frontness) have push-pull halves: winner suppresses antagonist half
    for p in (2, 3):
        s = motor_slice.start + p * pool_sz
        e = motor_slice.start + (p + 1) * pool_sz
        mid = (s + e) // 2
        a_act = float(spikes[s:mid].float().mean().item())
        b_act = float(spikes[mid:e].float().mean().item())
        if a_act > b_act:
            i_ext[mid:e] -= strength * (a_act - b_act) * 4.0
        elif b_act > a_act:
            i_ext[s:mid] -= strength * (b_act - a_act) * 4.0

    # Pool 4 (consonant place: 3 sub-pools) & Pool 5 (consonant manner: 6 sub-pools)
    for pool_idx, n_sub in ((4, 3), (5, 6)):
        ps = motor_slice.start + pool_idx * pool_sz
        pe = motor_slice.stop if pool_idx == 5 else (ps + pool_sz)
        sub_sz = max(1, (pe - ps) // n_sub)
        acts = []
        bounds = []
        for k in range(n_sub):
            ss = ps + k * sub_sz
            ee = pe if k == n_sub - 1 else (ss + sub_sz)
            bounds.append((ss, ee))
            acts.append(float(spikes[ss:ee].float().mean().item()) if ee > ss else 0.0)
        max_act = max(acts)
        if max_act > 0.0:
            win_k = acts.index(max_act)
            for k, (ss, ee) in enumerate(bounds):
                if k != win_k and ee > ss:
                    i_ext[ss:ee] -= strength * (max_act - acts[k]) * 3.5


@torch.no_grad()
def apply_character_wta(
    spikes: torch.Tensor,
    i_ext: torch.Tensor,
    motor_slice: slice,
    num_pools: int = 28,
    strength: float = 0.60,
) -> None:
    """Lateral GABAergic Winner-Take-All across 28 character pools (A-Z, SPACE, END)."""
    m_s, m_e = motor_slice.start, motor_slice.stop
    n_motor = m_e - m_s
    if n_motor < num_pools:
        return
    pool_sz = max(1, n_motor // num_pools)
    bounds: List[Tuple[int, int]] = []
    acts: List[float] = []
    for k in range(num_pools):
        ss = m_s + k * pool_sz
        ee = m_e if k == num_pools - 1 else (ss + pool_sz)
        bounds.append((ss, ee))
        acts.append(float(spikes[ss:ee].float().mean().item()) if ee > ss else 0.0)
    max_act = max(acts)
    if max_act > 0.0:
        win_k = acts.index(max_act)
        for k, (ss, ee) in enumerate(bounds):
            if k != win_k and ee > ss:
                i_ext[ss:ee] -= strength * (max_act - acts[k]) * 4.0


@torch.no_grad()
def apply_sparse_multimodal_wta(
    i_syn: torch.Tensor,
    i_ext: torch.Tensor,
    multi_slice: slice,
    keep_frac: float = 0.10,
    rate_hz: Optional[torch.Tensor] = None,
) -> None:
    """Kenyon-cell-like sparse k-WTA with firing-rate fatigue to prevent ensemble collapse."""
    if multi_slice.stop <= multi_slice.start:
        return
    drive = i_syn[multi_slice] + i_ext[multi_slice]
    if rate_hz is not None:
        drive = drive - 0.03 * rate_hz[multi_slice]
    n = drive.numel()
    k = max(1, int(n * keep_frac))
    if k >= n:
        return
    thresh = torch.topk(drive, k, sorted=False).values.min()
    suppress_mask = drive < thresh
    i_ext[multi_slice][suppress_mask] -= 0.45


def expand_graph_with_vision(
    base_graph: UnifiedBrainGraph,
    num_optic: int = 4096,
    num_multimodal: int = 4096,
    seed: int = 2026,
) -> UnifiedBrainGraph:
    """Expand an existing 5-region UnifiedBrainGraph with optic_lobe + multimodal_association."""
    if base_graph.regions.optic_lobe.stop > base_graph.regions.optic_lobe.start:
        return base_graph

    rng = np.random.default_rng(seed)
    device = base_graph.device
    n_base = base_graph.num_neurons
    s_optic = slice(n_base, n_base + num_optic)
    s_multi = slice(s_optic.stop, s_optic.stop + num_multimodal)
    n_total = s_multi.stop

    regions = RegionSlices(
        drosophila_core=base_graph.regions.drosophila_core,
        cochlea_input=base_graph.regions.cochlea_input,
        auditory_vocal_cortex=base_graph.regions.auditory_vocal_cortex,
        vocal_motor=base_graph.regions.vocal_motor,
        gaba_safety=base_graph.regions.gaba_safety,
        optic_lobe=s_optic,
        multimodal_association=s_multi,
    )

    positions = np.zeros((n_total, 3), dtype=np.float32)
    positions[:n_base] = base_graph.positions.detach().cpu().numpy()

    side = max(1, int(round(np.sqrt(num_optic))))
    gx, gy = np.meshgrid(
        np.linspace(-180.0, 180.0, side, dtype=np.float32),
        np.linspace(-180.0, 180.0, side, dtype=np.float32),
    )
    coords = np.stack([gx.ravel(), np.full(gx.size, -220.0, dtype=np.float32), gy.ravel()], axis=1)
    positions[s_optic] = coords[:num_optic]

    positions[s_multi, 0] = rng.normal(0.0, 130.0, size=num_multimodal).astype(np.float32)
    positions[s_multi, 1] = rng.normal(120.0, 65.0, size=num_multimodal).astype(np.float32)
    positions[s_multi, 2] = rng.normal(85.0, 55.0, size=num_multimodal).astype(np.float32)

    is_inhib = np.zeros(n_total, dtype=bool)
    is_inhib[:n_base] = base_graph.is_inhibitory.detach().cpu().numpy()
    is_inhib[s_optic] = False
    is_inhib[s_multi] = rng.random(num_multimodal) < 0.18

    pre_list = [base_graph.pre_idx.detach().cpu().numpy()]
    post_list = [base_graph.post_idx.detach().cpu().numpy()]
    w_list = [base_graph.weights.detach().cpu().numpy()]
    plastic_list = [base_graph.is_plastic.detach().cpu().numpy()]

    def add_proj(p_slice: slice, q_slice: slice, fan_out: int, sigma_um: float, w_scale: float, plastic: bool) -> None:
        pr, po, ww = _connect_spatial_pools(
            rng=rng,
            pre_start=p_slice.start,
            pre_pos=positions[p_slice],
            post_start=q_slice.start,
            post_pos=positions[q_slice],
            pre_inhib=is_inhib[p_slice],
            fan_out=fan_out,
            sigma_um=sigma_um,
            weight_scale=w_scale,
        )
        if len(ww) > 0:
            pre_list.append(pr)
            post_list.append(po)
            w_list.append(ww)
            plastic_list.append(np.full(len(ww), plastic, dtype=bool))

    add_proj(s_optic, s_multi, fan_out=12, sigma_um=220.0, w_scale=0.45, plastic=True)
    add_proj(s_multi, s_multi, fan_out=16, sigma_um=120.0, w_scale=0.28, plastic=True)
    add_proj(regions.auditory_vocal_cortex, s_multi, fan_out=6, sigma_um=240.0, w_scale=0.28, plastic=True)
    add_proj(s_multi, regions.auditory_vocal_cortex, fan_out=6, sigma_um=240.0, w_scale=0.26, plastic=True)
    add_proj(regions.drosophila_core, s_multi, fan_out=4, sigma_um=260.0, w_scale=0.22, plastic=True)
    add_proj(s_multi, regions.drosophila_core, fan_out=4, sigma_um=260.0, w_scale=0.20, plastic=True)
    add_proj(s_multi, regions.vocal_motor, fan_out=6, sigma_um=250.0, w_scale=0.36, plastic=True)
    add_proj(s_multi, regions.gaba_safety, fan_out=3, sigma_um=300.0, w_scale=0.22, plastic=False)
    add_proj(regions.gaba_safety, s_multi, fan_out=64, sigma_um=350.0, w_scale=0.38, plastic=False)

    return UnifiedBrainGraph(
        num_neurons=n_total,
        regions=regions,
        positions=torch.from_numpy(positions),
        is_inhibitory=torch.from_numpy(is_inhib),
        pre_idx=torch.from_numpy(np.concatenate(pre_list)),
        post_idx=torch.from_numpy(np.concatenate(post_list)),
        weights=torch.from_numpy(np.concatenate(w_list)),
        is_plastic=torch.from_numpy(np.concatenate(plastic_list)),
        device=device,
    )


def wire_semantic_concept_attractors(
    graph: UnifiedBrainGraph,
    concept_names: Sequence[str],
    assembly_size: int = 128,
    seed: int = 42,
) -> Dict[str, slice]:
    """Allocate 128-neuron attractor assemblies per concept inside `multimodal_association`.

    Adds intra-concept recurrent excitation for attractor persistence and plastic
    inter-concept associative projections for R-STDP semantic transitions.
    """
    m_s = graph.regions.multimodal_association.start
    m_e = graph.regions.multimodal_association.stop
    avail = max(0, m_e - m_s)
    if avail < len(concept_names) * 16:
        raise ValueError("multimodal_association too small for semantic concept assemblies")
    actual_size = min(assembly_size, avail // max(1, len(concept_names)))

    assemblies: Dict[str, slice] = {}
    for idx, name in enumerate(concept_names):
        s = m_s + idx * actual_size
        assemblies[name] = slice(s, s + actual_size)

    rng = np.random.default_rng(seed)
    pre_add: List[np.ndarray] = []
    post_add: List[np.ndarray] = []
    w_add: List[np.ndarray] = []
    p_add: List[bool] = []

    for src_name, src_sl in assemblies.items():
        s_ids = np.arange(src_sl.start, src_sl.stop, dtype=np.int64)
        pr = np.repeat(s_ids, 8)
        po = rng.choice(s_ids, size=len(pr), replace=True)
        keep = pr != po
        pre_add.append(pr[keep])
        post_add.append(po[keep])
        w_add.append(rng.uniform(0.10, 0.16, size=int(keep.sum())).astype(np.float32))
        p_add.extend([False] * int(keep.sum()))

        for dst_name, dst_sl in assemblies.items():
            if dst_name == src_name:
                continue
            d_ids = np.arange(dst_sl.start, dst_sl.stop, dtype=np.int64)
            pr_c = np.repeat(s_ids, 4)
            po_c = rng.choice(d_ids, size=len(pr_c), replace=True)
            pre_add.append(pr_c)
            post_add.append(po_c)
            w_add.append(rng.uniform(0.015, 0.035, size=len(pr_c)).astype(np.float32))
            p_add.extend([True] * len(pr_c))

    if pre_add:
        dev = graph.weights.device
        pre_all = torch.cat([graph.pre_idx, torch.from_numpy(np.concatenate(pre_add)).to(dev)])
        post_all = torch.cat([graph.post_idx, torch.from_numpy(np.concatenate(post_add)).to(dev)])
        w_all = torch.cat([graph.weights, torch.from_numpy(np.concatenate(w_add)).to(dev)])
        p_all = torch.cat([graph.is_plastic, torch.tensor(p_add, dtype=torch.bool, device=dev)])

        # Sort by (post_idx, pre_idx) and deduplicate for valid CSR invariants
        keys = post_all * graph.num_neurons + pre_all
        order = torch.argsort(keys)
        pre_all = pre_all[order]
        post_all = post_all[order]
        w_all = w_all[order]
        p_all = p_all[order]
        keys_sorted = keys[order]
        unique_mask = torch.ones_like(keys_sorted, dtype=torch.bool)
        if keys_sorted.numel() > 1:
            unique_mask[1:] = keys_sorted[1:] != keys_sorted[:-1]

        graph.pre_idx = pre_all[unique_mask]
        graph.post_idx = post_all[unique_mask]
        graph.weights = w_all[unique_mask]
        graph.is_plastic = p_all[unique_mask]
        graph.W_csr = graph._build_csr()
    return assemblies


@torch.no_grad()
def apply_concept_adaptation_inhibition(
    i_ext: torch.Tensor,
    concept_assemblies: Dict[str, slice],
    adapted_traces: Dict[str, float],
    strength: float = 0.65,
) -> None:
    """Short-term sensory adaptation / lateral inhibition on recently heard concepts.

    Suppresses blind echolalia (parroting) by hyperpolarizing the just-heard concept
    assembly so associative Concept -> Concept transitions win during response.
    """
    for name, sl in concept_assemblies.items():
        tr = float(adapted_traces.get(name, 0.0))
        if tr > 0.02:
            i_ext[sl] -= strength * min(1.0, tr)
