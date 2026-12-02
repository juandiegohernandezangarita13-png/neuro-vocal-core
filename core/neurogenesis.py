"""Dynamic neurogenesis capacity management and v7 brain scaling (22k-25k+ neurons)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.topology import RegionSlices, UnifiedBrainGraph, isolate_motor_cortex_m1


MAX_DYNAMIC_NEUROGENESIS_NEURONS: int = 2048


@dataclass(frozen=True)
class NeurogenesisConfig:
    """Configuration governing dynamic neurogenesis growth limits."""

    max_dynamic_neurons: int = MAX_DYNAMIC_NEUROGENESIS_NEURONS
    default_new_wernicke: int = 128
    default_new_arcuate: int = 32
    default_new_broca: int = 96
    density: float = 0.05
    freeze_top_k: int = 12_000
    young_lr_scale: float = 2.0


def get_dynamic_neurogenesis_count(graph: UnifiedBrainGraph) -> int:
    """Return total neurons added dynamically via neurogenesis recorded in connectome_trace."""
    trace = getattr(graph, "connectome_trace", None)
    if not isinstance(trace, dict):
        return 0
    events = trace.get("neurogenesis_events", [])
    if not isinstance(events, list):
        return 0
    total = 0
    for ev in events:
        if isinstance(ev, dict):
            total += max(0, int(ev.get("neurons_added", 0)))
    return total


def trigger_dynamic_neurogenesis(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    new_wernicke: int = 128,
    new_arcuate: int = 32,
    new_broca: int = 96,
    density: float = 0.05,
    freeze_top_k: int = 12_000,
    young_lr_scale: float = 2.0,
    max_dynamic_neurons: int = MAX_DYNAMIC_NEUROGENESIS_NEURONS,
) -> Dict[str, object]:
    """Grow dynamic Wernicke/Arcuate/Broca neurons up to the +2048 budget while keeping M1 isolated."""
    used = get_dynamic_neurogenesis_count(graph)
    budget = max(0, int(max_dynamic_neurons) - used)
    req_total = max(0, int(new_wernicke)) + max(0, int(new_arcuate)) + max(0, int(new_broca))
    if budget <= 0 or req_total == 0:
        return {
            "neurons_added": 0,
            "synapses_added": 0,
            "frozen_synapses": 0,
            "total_neurons": int(graph.num_neurons),
            "total_synapses": int(graph.num_synapses),
            "dynamic_neurons_used": used,
            "dynamic_neurons_remaining": 0,
            "budget_exhausted": True,
        }

    nw, na, nb = int(new_wernicke), int(new_arcuate), int(new_broca)
    if req_total > budget:
        scale = float(budget) / float(req_total)
        nw = int(math_floor(nw * scale))
        na = int(math_floor(na * scale))
        nb = max(0, budget - nw - na)

    event = graph.trigger_neurogenesis(
        lif=lif,
        rstdp=rstdp,
        new_wernicke=nw,
        new_arcuate=na,
        new_broca=nb,
        density=density,
        freeze_top_k=freeze_top_k,
        young_lr_scale=young_lr_scale,
        max_dynamic_neurons=int(max_dynamic_neurons),
    )
    if isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("motor_cortex_isolated"):
        isolate_motor_cortex_m1(graph, rstdp=rstdp, keep_gaba_safety=True)
        event["total_synapses"] = int(graph.num_synapses)
    new_used = get_dynamic_neurogenesis_count(graph)
    event["dynamic_neurons_used"] = new_used
    event["dynamic_neurons_remaining"] = max(0, int(max_dynamic_neurons) - new_used)
    event["budget_exhausted"] = bool(new_used >= int(max_dynamic_neurons))
    return event


def math_floor(x: float) -> int:
    return int(np.floor(x))


@torch.no_grad()
def expand_brain_capacity_v7(
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    target_drosophila: int = 1024,
    target_a1: int = 512,
    target_wernicke: int = 1024,
    target_arcuate: int = 512,
    target_broca: int = 1024,
    target_gaba: int = 256,
    target_optic: int = 8192,
    target_multimodal: int = 9216,
    seed: int = 707,
) -> Tuple[UnifiedBrainGraph, UnifiedLIFPopulation, ThreeFactorRSTDP, Dict[str, Any]]:
    """Expand an existing v6 brain to ~22.5k+ neurons while preserving all learned Q&A/phoneme weights.

    M1 (`motor_cortex_m1`) remains strictly isolated from non-Broca inputs and no new random noise
    synapses are injected into already-trained v6 attractors (`qdet_pools`, `concept_pools`,
    `chain_nodes`, or `broca_phoneme_bank`), guaranteeing 100% behavioral preservation plus rich
    audiovisual plasticity across expanded cognitive and sensory substrates.
    """
    device = graph.device
    rng = np.random.default_rng(int(seed))
    old_n = int(graph.num_neurons)
    old_regions = graph.regions.as_dict()

    order = [
        ("drosophila_core", int(target_drosophila)),
        ("cochlea_input", int(old_regions["cochlea_input"].stop - old_regions["cochlea_input"].start)),
        ("auditory_cortex_a1", int(target_a1)),
        ("wernicke_area", int(target_wernicke)),
        ("arcuate_fasciculus", int(target_arcuate)),
        ("broca_area", int(target_broca)),
        ("motor_cortex_m1", int(old_regions["motor_cortex_m1"].stop - old_regions["motor_cortex_m1"].start)),
        ("gaba_safety", int(target_gaba)),
        ("optic_lobe", int(target_optic)),
        ("multimodal_association", int(target_multimodal)),
    ]

    # Collect trailing neurogenesis neurons beyond standard contiguous regions so they move cleanly
    assigned_old = np.zeros(old_n, dtype=bool)
    for key, _ in order:
        sl = old_regions.get(key)
        if sl is not None and sl.stop > sl.start:
            assigned_old[max(0, sl.start) : min(old_n, sl.stop)] = True
    tail_old_ids = np.nonzero(~assigned_old)[0].astype(np.int64)
    n_tail = int(tail_old_ids.size)

    old_to_new = np.full(old_n, -1, dtype=np.int64)
    new_slices: Dict[str, slice] = {}
    new_only_ids: Dict[str, np.ndarray] = {}
    cursor = 0
    for key, tgt_sz in order:
        sl = old_regions.get(key, slice(0, 0))
        old_sz = max(0, sl.stop - sl.start)
        eff_sz = max(old_sz, int(tgt_sz))
        new_slices[key] = slice(cursor, cursor + eff_sz)
        if old_sz > 0:
            old_to_new[sl.start : sl.stop] = np.arange(cursor, cursor + old_sz, dtype=np.int64)
        new_only_ids[key] = np.arange(cursor + old_sz, cursor + eff_sz, dtype=np.int64)
        cursor += eff_sz

    if n_tail > 0:
        old_to_new[tail_old_ids] = np.arange(cursor, cursor + n_tail, dtype=np.int64)
        cursor += n_tail
    new_n = int(cursor)

    if bool((old_to_new < 0).any()):
        raise RuntimeError("Failed to map all original neurons during v7 expansion")

    new_regions = RegionSlices(
        drosophila_core=new_slices["drosophila_core"],
        cochlea_input=new_slices["cochlea_input"],
        auditory_cortex_a1=new_slices["auditory_cortex_a1"],
        wernicke_area=new_slices["wernicke_area"],
        arcuate_fasciculus=new_slices["arcuate_fasciculus"],
        broca_area=new_slices["broca_area"],
        motor_cortex_m1=new_slices["motor_cortex_m1"],
        gaba_safety=new_slices["gaba_safety"],
        optic_lobe=new_slices["optic_lobe"],
        multimodal_association=new_slices["multimodal_association"],
    )

    # Copy spatial coordinates, E/I identity, LIF transient state, and STDP traces
    old_pos = graph.positions.detach().cpu().numpy().astype(np.float32)
    old_inh = graph.is_inhibitory.detach().cpu().numpy().astype(bool)
    new_pos = np.zeros((new_n, 3), dtype=np.float32)
    new_inh = np.zeros(new_n, dtype=bool)
    new_pos[old_to_new] = old_pos
    new_inh[old_to_new] = old_inh

    for key, _ in order:
        added_ids = new_only_ids[key]
        if added_ids.size == 0:
            continue
        sl = old_regions.get(key, slice(0, 0))
        if sl.stop > sl.start:
            base_pts = old_pos[sl.start : sl.stop]
            center = np.mean(base_pts, axis=0, keepdims=True)
            spread = np.maximum(np.std(base_pts, axis=0, keepdims=True), 18.0)
        elif key == "optic_lobe":
            center = np.array([[0.0, -220.0, 0.0]], dtype=np.float32)
            spread = np.array([[110.0, 14.0, 110.0]], dtype=np.float32)
        elif key == "multimodal_association":
            center = np.array([[0.0, 120.0, 60.0]], dtype=np.float32)
            spread = np.array([[120.0, 45.0, 65.0]], dtype=np.float32)
        else:
            center = np.zeros((1, 3), dtype=np.float32)
            spread = np.full((1, 3), 25.0, dtype=np.float32)
        new_pos[added_ids] = center + rng.normal(0.0, 1.0, size=(added_ids.size, 3)).astype(np.float32) * spread

        if key == "gaba_safety":
            new_inh[added_ids] = True
        elif key in ("cochlea_input", "motor_cortex_m1", "arcuate_fasciculus"):
            new_inh[added_ids] = False
        elif key in ("optic_lobe", "multimodal_association"):
            # ~10% local inhibitory gating in association, excitatory optic projection
            if key == "multimodal_association":
                inh_mask = np.zeros(added_ids.size, dtype=bool)
                inh_mask[int(round(added_ids.size * 0.90)) :] = True
                new_inh[added_ids] = inh_mask
            else:
                new_inh[added_ids] = False
        else:
            # 80% excitatory / 20% inhibitory for cortical + central expansions
            inh_mask = np.zeros(added_ids.size, dtype=bool)
            inh_mask[int(round(added_ids.size * 0.80)) :] = True
            new_inh[added_ids] = inh_mask

    # Remap original edges bit-for-bit
    old_pre = graph.pre_idx.detach().cpu().numpy().astype(np.int64)
    old_post = graph.post_idx.detach().cpu().numpy().astype(np.int64)
    old_w = graph.weights.detach().cpu().numpy().astype(np.float32)
    old_pl = graph.is_plastic.detach().cpu().numpy().astype(bool)
    old_base = (
        graph.baseline_weights.detach().cpu().numpy().astype(np.float32)
        if graph.baseline_weights is not None and graph.baseline_weights.numel() == graph.num_synapses
        else old_w.copy()
    )
    old_elig = (
        rstdp.eligibility.detach().cpu().numpy().astype(np.float32)
        if rstdp.eligibility.numel() == graph.num_synapses
        else np.zeros(graph.num_synapses, dtype=np.float32)
    )

    remapped_pre = old_to_new[old_pre]
    remapped_post = old_to_new[old_post]

    # Build sparse plastic pathways for expanded audiovisual + cognitive substrate
    # Strictly avoid feeding new noise edges into Motor M1 or trained v6 QDet/Concept/Chain attractors.
    pre_parts = [remapped_pre]
    post_parts = [remapped_post]
    w_parts = [old_w]
    base_parts = [old_base]
    pl_parts = [old_pl]
    elig_parts = [old_elig]

    def _connect_ids(
        src_ids: np.ndarray,
        dst_ids: np.ndarray,
        fan_out: int,
        w_mag: float,
        plastic: bool = True,
    ) -> None:
        if src_ids.size == 0 or dst_ids.size == 0 or fan_out <= 0:
            return
        k = min(int(fan_out), int(dst_ids.size))
        p_arr = np.repeat(src_ids, k)
        # Fast vectorized pseudo-random fan-out selection without replacement approximation
        q_idx = rng.integers(0, dst_ids.size, size=(src_ids.size, k), dtype=np.int64)
        q_arr = dst_ids[q_idx.ravel()]
        neq = p_arr != q_arr
        p_arr = p_arr[neq]
        q_arr = q_arr[neq]
        if p_arr.size == 0:
            return
        mags = w_mag * rng.uniform(0.75, 1.25, size=p_arr.size).astype(np.float32)
        ww = np.where(new_inh[p_arr], -mags, mags).astype(np.float32)
        pre_parts.append(p_arr)
        post_parts.append(q_arr)
        w_parts.append(ww)
        base_parts.append(ww.copy())
        pl_parts.append(np.full(p_arr.size, plastic, dtype=bool))
        elig_parts.append(np.zeros(p_arr.size, dtype=np.float32))

    # Full region arrays for new projections
    opt_all = np.arange(new_regions.optic_lobe.start, new_regions.optic_lobe.stop, dtype=np.int64)
    new_opt = new_only_ids["optic_lobe"]
    new_mm = new_only_ids["multimodal_association"]
    new_mm_exc = new_mm[~new_inh[new_mm]] if new_mm.size > 0 else new_mm
    coch_all = np.arange(new_regions.cochlea_input.start, new_regions.cochlea_input.stop, dtype=np.int64)

    new_a1 = new_only_ids["auditory_cortex_a1"]
    new_wern = new_only_ids["wernicke_area"]
    new_wern_exc = new_wern[~new_inh[new_wern]] if new_wern.size > 0 else new_wern
    new_dros = new_only_ids["drosophila_core"]
    new_dros_exc = new_dros[~new_inh[new_dros]] if new_dros.size > 0 else new_dros
    new_arc = new_only_ids["arcuate_fasciculus"]
    new_broca = new_only_ids["broca_area"]
    new_gaba = new_only_ids["gaba_safety"]

    # Audiovisual & higher-order cortical wiring: ONLY target newly allocated neurons so all original
    # trained v6 weights, attractors, and E/I balance remain 100% invariant (and ZERO non-Broca inputs -> M1).
    _connect_ids(opt_all, new_mm_exc, fan_out=6, w_mag=0.045, plastic=True)
    _connect_ids(new_mm, new_opt, fan_out=2, w_mag=0.025, plastic=True)
    _connect_ids(opt_all, new_dros_exc, fan_out=3, w_mag=0.040, plastic=True)
    _connect_ids(opt_all, new_wern_exc, fan_out=3, w_mag=0.040, plastic=True)
    _connect_ids(new_mm, new_dros, fan_out=4, w_mag=0.035, plastic=True)
    _connect_ids(new_dros, new_mm, fan_out=12, w_mag=0.035, plastic=True)
    _connect_ids(new_dros, new_wern, fan_out=6, w_mag=0.035, plastic=True)
    _connect_ids(new_wern, new_dros, fan_out=6, w_mag=0.035, plastic=True)
    _connect_ids(new_mm_exc, new_wern_exc, fan_out=4, w_mag=0.035, plastic=True)
    _connect_ids(new_wern_exc, new_mm_exc, fan_out=10, w_mag=0.035, plastic=True)

    # Expanded speech + sensory scaffolding onto new neurons only (never entering M1 or old v6 pools!)
    _connect_ids(coch_all, new_a1, fan_out=6, w_mag=0.14, plastic=True)
    _connect_ids(new_a1, new_wern, fan_out=8, w_mag=0.06, plastic=True)
    _connect_ids(new_wern, new_arc, fan_out=6, w_mag=0.05, plastic=True)
    _connect_ids(new_arc, new_broca, fan_out=6, w_mag=0.05, plastic=True)
    _connect_ids(new_wern, new_wern, fan_out=6, w_mag=0.035, plastic=True)
    _connect_ids(new_broca, new_broca, fan_out=6, w_mag=0.035, plastic=True)
    _connect_ids(new_dros, new_dros, fan_out=6, w_mag=0.035, plastic=True)
    _connect_ids(new_gaba, new_mm_exc, fan_out=16, w_mag=0.05, plastic=False)
    _connect_ids(new_mm_exc, new_gaba, fan_out=2, w_mag=0.03, plastic=False)

    all_pre = torch.from_numpy(np.concatenate(pre_parts).astype(np.int64))
    all_post = torch.from_numpy(np.concatenate(post_parts).astype(np.int64))
    all_w = torch.from_numpy(np.concatenate(w_parts).astype(np.float32))
    all_pl = torch.from_numpy(np.concatenate(pl_parts).astype(bool))
    all_base = torch.from_numpy(np.concatenate(base_parts).astype(np.float32))

    # Build graph and preserve base weights/eligibility aligned to deduplicated CSR ordering
    new_graph = UnifiedBrainGraph(
        num_neurons=new_n,
        regions=new_regions,
        positions=torch.from_numpy(new_pos),
        is_inhibitory=torch.from_numpy(new_inh),
        pre_idx=all_pre,
        post_idx=all_post,
        weights=all_w,
        is_plastic=all_pl,
        device=device,
    )
    # Match baseline_weights and eligibility to UnifiedBrainGraph's deduplicated edge order
    # Note: UnifiedBrainGraph sorts by post * new_n + pre and keeps first occurrence on duplicates
    flat_key = all_post.to(device=device) * new_n + all_pre.to(device=device)
    sort_order = torch.argsort(flat_key)
    flat_sorted = flat_key[sort_order]
    uniq_mask = torch.ones_like(flat_sorted, dtype=torch.bool)
    if flat_sorted.numel() > 1:
        uniq_mask[1:] = flat_sorted[1:] != flat_sorted[:-1]
    keep_idx = sort_order[uniq_mask].detach().cpu().numpy()
    new_graph.baseline_weights = torch.from_numpy(np.concatenate(base_parts).astype(np.float32)[keep_idx]).to(device=device)

    # Remap connectome_trace index structures through old_to_new
    new_trace = copy.deepcopy(graph.connectome_trace if isinstance(graph.connectome_trace, dict) else {})

    def _remap_list(arr: List[int]) -> List[int]:
        return [int(old_to_new[int(x)]) for x in arr]

    if isinstance(new_trace.get("hierarchical_speech_v6"), dict):
        hs = new_trace["hierarchical_speech_v6"]
        for k_list in ("wernicke_cohorts", "qdet_pools", "concept_pools"):
            if isinstance(hs.get(k_list), list):
                hs[k_list] = [_remap_list(c) for c in hs[k_list]]
        if isinstance(hs.get("chain_nodes"), list):
            hs["chain_nodes"] = [[_remap_list(nd) for nd in row] for row in hs["chain_nodes"]]

    if isinstance(new_trace.get("broca_phoneme_bank"), dict):
        bpb = new_trace["broca_phoneme_bank"]
        for k_col in ("exc_columns", "inh_columns"):
            if isinstance(bpb.get(k_col), list):
                bpb[k_col] = [_remap_list(c) for c in bpb[k_col]]

    if isinstance(new_trace.get("neurogenesis_events"), list):
        for ev in new_trace["neurogenesis_events"]:
            if not isinstance(ev, dict):
                continue
            for skey in ("wernicke_slice", "arcuate_slice", "broca_slice"):
                rng_pair = ev.get(skey)
                if isinstance(rng_pair, (list, tuple)) and len(rng_pair) == 2:
                    s0, e0 = int(rng_pair[0]), int(rng_pair[1])
                    if e0 > s0 and s0 >= 0 and e0 <= old_n:
                        mapped_ids = old_to_new[s0:e0]
                        ev[skey] = [int(mapped_ids[0]), int(mapped_ids[-1]) + 1]

    new_trace["brain_capacity_v7"] = {
        "total_neurons": int(new_n),
        "expanded_from_neurons": int(old_n),
        "max_dynamic_neurogenesis": int(MAX_DYNAMIC_NEUROGENESIS_NEURONS),
        "regions_neurons": {k: int(v.stop - v.start) for k, v in new_regions.as_dict().items()},
        "audiovisual_tracts": [
            "optic_to_multimodal",
            "optic_to_drosophila",
            "optic_to_wernicke",
            "multimodal_to_drosophila",
            "drosophila_to_wernicke",
            "wernicke_to_drosophila",
        ],
    }
    new_graph.connectome_trace = new_trace

    # Expand LIF & R-STDP without rescaling trained weights
    new_lif = UnifiedLIFPopulation(new_n, device=device, config=LIFConfig(dt_ms=lif.cfg.dt_ms))
    t_old_map = torch.from_numpy(old_to_new).to(device=device, dtype=torch.long)
    new_lif.v[t_old_map] = lif.v.to(device)
    new_lif.i_syn[t_old_map] = lif.i_syn.to(device)
    new_lif.refrac_ms[t_old_map] = lif.refrac_ms.to(device)
    new_lif.theta_adapt[t_old_map] = lif.theta_adapt.to(device)
    new_lif.rate_hz[t_old_map] = lif.rate_hz.to(device)
    new_lif.spikes[t_old_map] = lif.spikes.to(device)

    new_cfg = copy.deepcopy(rstdp.cfg)
    new_rstdp = ThreeFactorRSTDP(new_graph, config=new_cfg, apply_initial_scaling=False)
    new_rstdp.x_pre[t_old_map] = rstdp.x_pre.to(device)
    new_rstdp.x_post[t_old_map] = rstdp.x_post.to(device)
    new_rstdp.eligibility = torch.from_numpy(np.concatenate(elig_parts).astype(np.float32)[keep_idx]).to(device=device)
    new_rstdp.dopamine = float(rstdp.dopamine)
    new_rstdp.acetylcholine = float(rstdp.acetylcholine)

    # Guarantee M1 receives zero non-Broca synapses
    iso = isolate_motor_cortex_m1(new_graph, rstdp=new_rstdp, keep_gaba_safety=True)
    # Double check M1 non-Broca input count == 0
    m1_sl = new_regions.motor_cortex_m1
    in_m1 = (new_graph.post_idx >= m1_sl.start) & (new_graph.post_idx < m1_sl.stop)
    allowed_m1 = torch.zeros(new_n, dtype=torch.bool, device=device)
    allowed_m1[new_regions.broca_area] = True
    allowed_m1[new_regions.gaba_safety] = True
    for ev in new_trace.get("neurogenesis_events", []):
        if isinstance(ev, dict) and isinstance(ev.get("broca_slice"), list):
            s0, e0 = ev["broca_slice"]
            allowed_m1[max(0, int(s0)) : min(new_n, int(e0))] = True
    non_broca_m1 = int((in_m1 & (~allowed_m1[new_graph.pre_idx])).sum().item())

    summary = {
        "old_neurons": old_n,
        "new_neurons": int(new_graph.num_neurons),
        "new_synapses": int(new_graph.num_synapses),
        "blocked_non_broca_m1": int(iso["blocked_synapses"]),
        "non_broca_m1_inputs": non_broca_m1,
        "max_dynamic_neurogenesis": int(MAX_DYNAMIC_NEUROGENESIS_NEURONS),
        "regions": {k: [v.start, v.stop, v.stop - v.start] for k, v in new_regions.as_dict().items()},
    }
    return new_graph, new_lif, new_rstdp, summary
