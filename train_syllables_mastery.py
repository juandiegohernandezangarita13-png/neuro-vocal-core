"""Continuous Syllabic Mastery Trainer (`train_syllables_mastery.py`).

Trains the unified SNN brain (building on `brain_av_v6.safetensors`) across all
89 Spanish CV syllables & vowels in 4 progressive tiers until mastery criteria
are met (>= 90% per tier, >= 92% overall consolidation), using:
- Two-phase articulatory physics (0-65ms consonant onset + 65-220ms vowel nucleus)
- Soft GABAergic lateral competition across manner, place, and vowel pools
- 4x error-driven sampling & sharp contrastive Dopamine (+1.0 / -0.7)
- Encrypted `safetensors` checkpointing + `exports/syllables_demo.wav` export
"""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from scipy.io import wavfile

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    apply_lateral_motor_wta,
    apply_sparse_multimodal_wta,
    boost_cortico_motor_coupling,
    build_unified_brain,
)
from data.download_connectome import load_or_build_connectome
from main import (
    expand_checkpoint_with_vision,
    load_encrypted_checkpoint,
    save_encrypted_checkpoint,
)
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.retina import RetinaTransducer, render_flashcard
from sensory_motor.syllable_curriculum import (
    SyllableSpec,
    build_syllable_curriculum,
    group_by_tier,
)
from sensory_motor.vocal_tract import CARDINAL_VOWELS, VocalTractSynthesizer

DEMO_SEQUENCE = [
    "A", "E", "I", "O", "U",
    "MA", "ME", "MI", "MO", "MU",
    "PA", "PE", "PI", "PO", "PU",
    "TA", "TE", "TI", "TO", "TU",
    "SA", "SE", "SI", "SO", "SU",
    "LA", "LE", "LI", "LO", "LU",
    "CA", "QUE", "QUI", "CO", "CU",
    "RRA", "RRE", "RRI", "RRO", "RRU",
]


def run_mastery_training(args: argparse.Namespace) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dt_ms = 1.0
    speed_steps = max(1, int(args.speed_steps))
    block_dt_ms = dt_ms * speed_steps
    samples_per_block = max(16, int(round(16000 * block_dt_ms / 1000.0)))

    load_path = (
        args.init_checkpoint
        if (args.init_checkpoint is not None and args.init_checkpoint.exists())
        else args.checkpoint
    )
    if load_path is not None and load_path.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            load_path, device=device, passphrase=args.passphrase, dt_ms=dt_ms
        )
        if graph.regions.optic_lobe.stop == graph.regions.optic_lobe.start:
            graph, lif, rstdp = expand_checkpoint_with_vision(graph, lif, rstdp)
        boost_cortico_motor_coupling(graph, gain=1.25)
        rstdp.cfg.learning_rate = 0.055
        rstdp.cfg.tau_elig_ms = 220.0
        rstdp.cfg.a_plus = 0.025
        rstdp.cfg.a_minus = 0.004
        rstdp.cfg.max_incoming_exc = 30.0
        # Strengthen & densify multimodal_association -> vocal_motor plastic pathway
        m_s, m_e = graph.regions.multimodal_association.start, graph.regions.multimodal_association.stop
        v_s, v_e = graph.regions.vocal_motor.start, graph.regions.vocal_motor.stop
        mv_mask = (graph.pre_idx >= m_s) & (graph.pre_idx < m_e) & (graph.post_idx >= v_s) & (graph.post_idx < v_e) & (graph.weights > 0)
        if mv_mask.any():
            graph.weights[mv_mask] = (graph.weights[mv_mask] * 1.4).clamp(max=1.2)
            graph.sync_csr()
        # Freeze optic_lobe -> multimodal_association as deterministic Kenyon-cell expansion
        o_s, o_e = graph.regions.optic_lobe.start, graph.regions.optic_lobe.stop
        om_mask = (graph.pre_idx >= o_s) & (graph.pre_idx < o_e) & (graph.post_idx >= m_s) & (graph.post_idx < m_e)
        graph.is_plastic[om_mask] = False
        # Prevent non-visual recurrent chatter inside multimodal_association from blurring visual ensembles
        mm_mask = (graph.pre_idx >= m_s) & (graph.pre_idx < m_e) & (graph.post_idx >= m_s) & (graph.post_idx < m_e)
        graph.weights[mm_mask] = 0.0
        graph.sync_csr()

        # Zero out pre-existing biased multimodal -> vocal_motor weights from v6 before fresh 89-syllable specialization
        mv_old = (graph.pre_idx >= m_s) & (graph.pre_idx < m_e) & (graph.post_idx >= v_s) & (graph.post_idx < v_e)
        if mv_old.any():
            graph.weights[mv_old] = 0.0
            graph.sync_csr()

        # Ensure rich excitatory multimodal -> vocal_motor fan-out for sharp 89-syllable separation
        if int(mv_mask.sum().item()) < (m_e - m_s) * 20 or True:
            rng_init = np.random.default_rng(99)
            exc_multi = np.where(~graph.is_inhibitory[m_s:m_e].detach().cpu().numpy())[0] + m_s
            extra_pre = np.repeat(exc_multi, 24)
            extra_post = rng_init.integers(v_s, v_e, size=extra_pre.size, dtype=np.int64)
            extra_w = rng_init.uniform(0.08, 0.14, size=extra_pre.size).astype(np.float32)
            from core.topology import UnifiedBrainGraph
            graph = UnifiedBrainGraph(
                num_neurons=graph.num_neurons,
                regions=graph.regions,
                positions=graph.positions,
                is_inhibitory=graph.is_inhibitory,
                pre_idx=torch.cat([graph.pre_idx, torch.from_numpy(extra_pre).to(device)]),
                post_idx=torch.cat([graph.post_idx, torch.from_numpy(extra_post).to(device)]),
                weights=torch.cat([graph.weights, torch.from_numpy(extra_w).to(device)]),
                is_plastic=torch.cat([graph.is_plastic, torch.ones(extra_pre.size, dtype=torch.bool, device=device)]),
                device=device,
            )
            rstdp = ThreeFactorRSTDP(
                graph, config=RSTDPConfig(dt_ms=dt_ms, learning_rate=0.06, tau_elig_ms=220.0, a_plus=0.030, a_minus=0.002, max_incoming_exc=30.0)
            )
        mv_all_mask = (graph.pre_idx >= m_s) & (graph.pre_idx < m_e) & (graph.post_idx >= v_s) & (graph.post_idx < v_e) & (graph.weights > 0)
        mv_pre = graph.pre_idx[mv_all_mask]
        mv_post = graph.post_idx[mv_all_mask]
        print(
            f"[Mastery] Loaded {load_path} -> {graph.num_neurons:,} neurons, "
            f"{graph.num_synapses:,} synapses"
        )
    else:
        bundle = load_or_build_connectome(
            output_path=args.connectome,
            num_neurons=args.fly_neurons,
            force_synthetic=args.synthetic,
        )
        graph = build_unified_brain(
            connectome_bundle=bundle,
            num_cochlea=256,
            num_cortex=args.cortex_neurons,
            num_motor=192,
            num_gaba_safety=128,
            num_optic=4096,
            num_multimodal=4096,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
        rstdp = ThreeFactorRSTDP(
            graph, config=RSTDPConfig(dt_ms=dt_ms, learning_rate=0.018, tau_elig_ms=300.0)
        )
        sim_time_ms = 0.0

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    retina = RetinaTransducer(graph.regions.optic_lobe, device=device, use_camera=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.vocal_motor, dt_ms=block_dt_ms, use_speaker=False
    )

    curriculum = build_syllable_curriculum(vocal_tract, duration_ms=160.0, dt_ms=block_dt_ms)
    tiers = group_by_tier(curriculum)
    by_text = {s.text: s for s in curriculum}

    vowel_targets = {v[0]: (v[4], v[5]) for v in CARDINAL_VOWELS}
    rng = np.random.default_rng(2026)
    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)

    motor_s = graph.regions.vocal_motor.start
    motor_e = graph.regions.vocal_motor.stop
    pool_sz = (motor_e - motor_s) // 6

    risks: List[float] = []
    total_pruned = 0
    last_save_wall = time.perf_counter()

    def _inject_cv_efference(manner: int, place: int, vowel: str, strength: float = 0.42) -> None:
        """Guide vocal_motor voicing, vowel, place, and manner pools with contrastive suppression."""
        i_ext[motor_s : motor_s + pool_sz] += 0.30
        i_ext[motor_s:motor_e] += 0.14
        openness, frontness = vowel_targets[vowel]
        p2_s, p2_m, p2_e = motor_s + 2 * pool_sz, motor_s + 2 * pool_sz + pool_sz // 2, motor_s + 3 * pool_sz
        p3_s, p3_m, p3_e = motor_s + 3 * pool_sz, motor_s + 3 * pool_sz + pool_sz // 2, motor_s + 4 * pool_sz
        i_ext[p2_s:p2_m] += strength * (openness - 0.35)
        i_ext[p2_m:p2_e] += strength * ((1.0 - openness) - 0.35)
        i_ext[p3_s:p3_m] += strength * (frontness - 0.35)
        i_ext[p3_m:p3_e] += strength * ((1.0 - frontness) - 0.35)

        # Pool 4: Place (0..2) with suppression of non-target places
        p4_s = motor_s + 4 * pool_sz
        p4_sub = max(1, pool_sz // 3)
        for k in range(3):
            ps = p4_s + k * p4_sub
            pe = (p4_s + pool_sz) if k == 2 else (ps + p4_sub)
            i_ext[ps:pe] += (strength * 1.2) if k == place else (-0.28)

        # Pool 5: Manner (0..5) with suppression of non-target manners
        p5_s = motor_s + 5 * pool_sz
        p5_sub = max(1, (motor_e - p5_s) // 6)
        for k in range(6):
            ms_i = p5_s + k * p5_sub
            me_i = motor_e if k == 5 else (ms_i + p5_sub)
            i_ext[ms_i:me_i] += (strength * 1.3) if k == manner else (-0.28)

    def step_snn() -> torch.Tensor:
        nonlocal sim_time_ms
        apply_lateral_motor_wta(lif.spikes, i_ext, graph.regions.vocal_motor)
        i_syn = graph.propagate_spikes(lif.spikes)
        apply_sparse_multimodal_wta(
            i_syn, i_ext, graph.regions.multimodal_association, keep_frac=0.08, rate_hz=None
        )
        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
        sp = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
        # Keep vocal_motor intrinsic threshold neutral & multimodal threshold responsive
        lif.theta_adapt[motor_s:motor_e].zero_()
        lif.theta_adapt[m_s:m_e].clamp_(max=0.9)
        rstdp.step(graph, sp)
        risks.append(gaba.seizure_risk)
        sim_time_ms += dt_ms
        return sp

    def train_one_syllable(spec: SyllableSpec, use_augment: bool = False) -> None:
        # Ensure baseline dopamine is not carrying negative bleed from prior eval
        rstdp.dopamine = max(rstdp.cfg.da_baseline, rstdp.dopamine)
        card_img = render_flashcard(spec.text, size=64, augment=use_augment, rng=rng)
        num_blocks = max(1, spec.target_audio.size // samples_per_block)
        syl_spikes = torch.zeros(graph.num_neurons, dtype=torch.int32, device=device)
        for b in range(num_blocks):
            s = b * samples_per_block
            blk = spec.target_audio[s : s + samples_per_block]
            i_ext.zero_()
            _, a_sal = cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=blk)
            _, v_sal = retina.step(i_ext, external_frame=card_img)
            _inject_cv_efference(spec.manner, spec.place, spec.vowel, strength=0.52)
            rstdp.boost_acetylcholine(a_sal + v_sal + 0.4)
            if b >= num_blocks // 3:
                rstdp.dopamine = rstdp.cfg.da_baseline + 0.85
            for _ in range(speed_steps):
                step_snn()
        rstdp.dopamine = rstdp.cfg.da_baseline

        # Contrastive 3-factor local spike-trace update on multimodal -> vocal_motor:
        # Strengthen active multimodal -> target motor pools; gently depress active multimodal -> non-target pools
        pre_tr = rstdp.x_pre[mv_pre]
        active_e = pre_tr > 0.15
        if active_e.any():
            post_idx_local = mv_post - motor_s
            p_pool = post_idx_local // pool_sz
            is_target = torch.zeros_like(active_e)
            # Proportional graded contrastive plasticity for openness (Pool 2) & frontness (Pool 3)
            openness, frontness = vowel_targets[spec.vowel]
            p2_open = (post_idx_local >= 2 * pool_sz) & (post_idx_local < 2 * pool_sz + pool_sz // 2)
            p2_close = (post_idx_local >= 2 * pool_sz + pool_sz // 2) & (post_idx_local < 3 * pool_sz)
            p3_front = (post_idx_local >= 3 * pool_sz) & (post_idx_local < 3 * pool_sz + pool_sz // 2)
            p3_back = (post_idx_local >= 3 * pool_sz + pool_sz // 2) & (post_idx_local < 4 * pool_sz)

            # Pool 4 (place) & Pool 5 (manner)
            p4_sub = max(1, pool_sz // 3)
            p4_s = 4 * pool_sz + spec.place * p4_sub
            p4_e = (5 * pool_sz) if spec.place == 2 else (p4_s + p4_sub)
            p4_tgt = (post_idx_local >= p4_s) & (post_idx_local < p4_e)
            p4_non = (post_idx_local >= 4 * pool_sz) & (post_idx_local < 5 * pool_sz) & (~p4_tgt)

            p5_sub = max(1, (motor_e - (motor_s + 5 * pool_sz)) // 6)
            p5_s = 5 * pool_sz + spec.manner * p5_sub
            p5_e = (motor_e - motor_s) if spec.manner == 5 else (p5_s + p5_sub)
            p5_tgt = (post_idx_local >= p5_s) & (post_idx_local < p5_e)
            p5_non = (post_idx_local >= 5 * pool_sz) & (~p5_tgt)

            w_mv = graph.weights[mv_all_mask]
            # Pool 0 (voicing) + Place + Manner
            w_mv[active_e & (p_pool == 0)] += 0.06 * pre_tr[active_e & (p_pool == 0)]
            w_mv[active_e & p4_tgt] += 0.10 * pre_tr[active_e & p4_tgt]
            w_mv[active_e & p4_non] -= 0.06 * pre_tr[active_e & p4_non]
            w_mv[active_e & p5_tgt] += 0.12 * pre_tr[active_e & p5_tgt]
            w_mv[active_e & p5_non] -= 0.08 * pre_tr[active_e & p5_non]
            # Graded vowel openness/frontness
            w_mv[active_e & p2_open] += (0.12 * openness - 0.06 * (1.0 - openness)) * pre_tr[active_e & p2_open]
            w_mv[active_e & p2_close] += (0.12 * (1.0 - openness) - 0.06 * openness) * pre_tr[active_e & p2_close]
            w_mv[active_e & p3_front] += (0.12 * frontness - 0.06 * (1.0 - frontness)) * pre_tr[active_e & p3_front]
            w_mv[active_e & p3_back] += (0.12 * (1.0 - frontness) - 0.06 * frontness) * pre_tr[active_e & p3_back]

            w_mv = w_mv.clamp(min=0.0, max=1.6)
            graph.weights[mv_all_mask] = w_mv
            graph.sync_csr()

    def evaluate_visual_recall(
        spec: SyllableSpec, reinforce: bool = True, record_audio: bool = False
    ) -> Tuple[bool, np.ndarray]:
        """Present visual card ONLY (ZERO audio) and verify Consonant + Vowel match."""
        silent = np.zeros(samples_per_block, dtype=np.float32)

        pred_vowels: List[str] = []
        pred_manners: List[int] = []
        pred_places: List[int] = []
        audio_chunks: List[np.ndarray] = []

        # Clear residual motor/tract state & let optic->multimodal->motor settle 80ms before nucleus readout
        vocal_tract.pool_rates.fill(0.0)
        vocal_tract.manner_rates.fill(0.0)
        vocal_tract.place_rates.fill(0.0)
        vocal_tract.push_pull_diff.fill(0.0)
        vocal_tract._prev_raw_wave = 1.0
        vocal_tract._syllabic_phase = 0.05
        vocal_tract._syllable_ms = 0.0

        # 50 blocks * 4ms = 200ms (0-80ms integration, 80-200ms vowel nucleus readout)
        n_eval_blocks = 50
        for b in range(n_eval_blocks):
            i_ext.zero_()
            i_ext[motor_s:motor_e] += 0.14
            retina.step(i_ext, external_frame=spec.flashcard)
            cochlea.step(block_dt_ms, sim_time_ms, i_ext, external_audio=silent)
            for _ in range(speed_steps):
                step_snn()

            if b == 20:
                vocal_tract._prev_raw_wave = -1.0
                vocal_tract._syllabic_phase = 0.0
                vocal_tract._syllable_ms = 0.0

            aud, vst = vocal_tract.step(
                lif.spikes, dt_ms=block_dt_ms, cpg_spikes=lif.spikes[graph.regions.drosophila_core]
            )
            if b >= 20:
                if record_audio:
                    audio_chunks.append(aud)
                pred_manners.append(vst.manner_idx)
                pred_places.append(vst.place_idx)
                if vst.vowel_label != "-":
                    pred_vowels.append(vst.vowel_label)

        top_v = max(set(pred_vowels), key=pred_vowels.count) if pred_vowels else "-"
        top_m = max(set(pred_manners), key=pred_manners.count) if pred_manners else 0
        top_p = max(set(pred_places), key=pred_places.count) if pred_places else 0

        c_ok = (top_m == spec.manner) and (spec.manner == 0 or top_p == spec.place)
        v_ok = top_v == spec.vowel
        exact_ok = bool(c_ok and v_ok)

        if reinforce:
            rstdp.dopamine = rstdp.cfg.da_baseline + (0.75 if exact_ok else -0.05)
            for _ in range(2):
                rstdp.step(graph, lif.spikes)
            rstdp.dopamine = rstdp.cfg.da_baseline

        rec = np.concatenate(audio_chunks) if audio_chunks else np.empty(0, dtype=np.float32)
        return exact_ok, rec

    # --- PROGRESSIVE MASTERY LOOP ---
    tier_order = [1, 2, 3, 4]
    tier_accuracies: Dict[int, float] = {}
    failed_set: Set[str] = set()
    epoch = 0

    try:
        # Stage 1..4: Master each tier (>= 90%) before unlocking the next
        for active_tier in tier_order:
            tier_items = tiers[active_tier]
            failed_set = {s.text for s in tier_items}
            while epoch < args.max_epochs:
                epoch += 1
                # Error-driven 4x sampling of failed/confused syllables
                train_pool: List[SyllableSpec] = []
                for sp_item in tier_items:
                    reps = 4 if sp_item.text in failed_set else 1
                    train_pool.extend([sp_item] * reps)
                rng.shuffle(train_pool)

                for sp_item in train_pool:
                    train_one_syllable(sp_item, use_augment=(epoch > 4 and len(failed_set) <= 1))

                # Evaluate tier accuracy (visual-only)
                hits = 0
                new_failed: Set[str] = set()
                for sp_item in tier_items:
                    ok, _ = evaluate_visual_recall(sp_item, reinforce=True)
                    if ok:
                        hits += 1
                    else:
                        new_failed.add(sp_item.text)
                failed_set = new_failed
                acc = hits / len(tier_items)
                tier_accuracies[active_tier] = acc

                # Periodic gentle pruning & 60s encrypted auto-save
                if epoch % 10 == 0:
                    pruned, new_elig = graph.prune_weak_synapses(
                        min_weight=0.0005, eligibility=rstdp.eligibility
                    )
                    if new_elig is not None:
                        rstdp.eligibility = new_elig
                    rstdp.rebuild_edge_masks(graph)
                    mv_all_mask = (graph.pre_idx >= m_s) & (graph.pre_idx < m_e) & (graph.post_idx >= v_s) & (graph.post_idx < v_e) & (graph.weights > 0)
                    mv_pre = graph.pre_idx[mv_all_mask]
                    mv_post = graph.post_idx[mv_all_mask]
                    total_pruned += pruned

                now = time.perf_counter()
                if (now - last_save_wall) >= 60.0 and args.checkpoint is not None:
                    save_encrypted_checkpoint(
                        args.checkpoint, graph, lif, rstdp, sim_time_ms, args.passphrase
                    )
                    last_save_wall = now

                print(
                    f"[Tier {active_tier} | Epoch {epoch:3d}] Acc={hits}/{len(tier_items)} ({acc:.1%}) | "
                    f"Risk={gaba.seizure_risk:.1%} | Syn={graph.num_synapses:,}"
                )
                if acc >= args.tier_target:
                    print(f"[Tier {active_tier}] MASTERED (>= {args.tier_target:.0%})!")
                    break

            if epoch >= args.max_epochs:
                break

        # Final Mixed-Syllable Consolidation until >= 92% overall (or max_epochs)
        overall_acc = 0.0
        while epoch < args.max_epochs:
            epoch += 1
            train_pool = []
            for sp_item in curriculum:
                reps = 4 if sp_item.text in failed_set else 1
                train_pool.extend([sp_item] * reps)
            rng.shuffle(train_pool)
            # Cap per-epoch batch to keep consolidation iterations crisp
            for sp_item in train_pool[: min(len(train_pool), 120)]:
                train_one_syllable(sp_item, use_augment=True)

            hits = 0
            new_failed = set()
            for sp_item in curriculum:
                ok, _ = evaluate_visual_recall(sp_item, reinforce=True)
                if ok:
                    hits += 1
                else:
                    new_failed.add(sp_item.text)
            failed_set = new_failed
            overall_acc = hits / len(curriculum)
            print(
                f"[Consolidation | Epoch {epoch:3d}] Overall={hits}/{len(curriculum)} ({overall_acc:.1%}) | "
                f"Risk={gaba.seizure_risk:.1%} | Syn={graph.num_synapses:,}"
            )
            if overall_acc >= args.overall_target:
                print(f"[Consolidation] MASTERED (>= {args.overall_target:.0%})!")
                break
    except KeyboardInterrupt:
        print("[Mastery] Interrupted by user; saving progress...")

    # Final checkpoint & demo WAV export (visual-only reading aloud)
    ckpt_out = args.checkpoint or pathlib.Path("checkpoints/brain_syllables_v7.safetensors")
    save_encrypted_checkpoint(ckpt_out, graph, lif, rstdp, sim_time_ms, args.passphrase)

    demo_segments = []
    pause = np.zeros(int(16000 * 0.12), dtype=np.float32)
    for word in DEMO_SEQUENCE:
        spec = by_text.get(word)
        if spec is None:
            continue
        _, rec = evaluate_visual_recall(spec, reinforce=False, record_audio=True)
        if rec.size > 0:
            demo_segments.append(rec)
            demo_segments.append(pause)

    demo_path = pathlib.Path("exports/syllables_demo.wav")
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    if demo_segments:
        full_demo = np.concatenate(demo_segments)
        wavfile.write(demo_path, 16000, (np.clip(full_demo, -1.0, 1.0) * 32767.0).astype(np.int16))

    mean_risk = float(np.mean(risks)) if risks else 0.0
    print("\n=== SYLLABIC MASTERY SUMMARY ===")
    for t in tier_order:
        print(f"  Tier {t}: {tier_accuracies.get(t, 0.0):.1%}")
    print(
        f"  Overall: {overall_acc:.1%} | MeanRisk={mean_risk:.2%} | "
        f"FinalSynapses={graph.num_synapses:,} (Pruned={total_pruned:,}) | "
        f"Checkpoint={ckpt_out} | DemoWAV={demo_path}"
    )
    return {
        "overall_acc": overall_acc,
        "mean_risk": mean_risk,
        "final_synapses": float(graph.num_synapses),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous Spanish CV Syllabic Mastery Trainer")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_av_v6.safetensors"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/brain_syllables_v7.safetensors"))
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--speed-steps", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--tier-target", type=float, default=0.90)
    parser.add_argument("--overall-target", type=float, default=0.92)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096)
    parser.add_argument("--cortex-neurons", type=int, default=4096)
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_mastery_training(parse_args())
