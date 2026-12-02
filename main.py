"""Real-time biological clock & telemetry runner for the pure anatomical SNN brain.

Executes a continuous spiking neural simulation unifying:
- Drosophila melanogaster core connectome (`drosophila_core`)
- Gammatone Cochlea -> Auditory Cortex A1 -> Wernicke Area (`cochlea_input`, `auditory_cortex_a1`, `wernicke_area`)
- Bidirectional Arcuate Fasciculus (`arcuate_fasciculus`)
- Broca Motor Sequence Generator -> M1 -> Physical LF Vocal Tract (`broca_area`, `motor_cortex_m1`)
- Global GABAergic Safety Circuit & 3-Factor R-STDP Plasticity
- Encrypted `safetensors` checkpointing with connectome trace persistence
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys
import time
from typing import Dict, Optional, Tuple

import torch
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import RegionSlices, UnifiedBrainGraph, build_unified_brain, get_all_broca_exc_indices
from data.download_connectome import load_or_build_connectome
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import VocalTractSynthesizer, decode_broca_active_phoneme
from telemetry.brain_monitor import BrainMonitor, TelemetrySnapshot

if os.name == "nt":
    import msvcrt


def _derive_fernet_key(passphrase: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100_000,
    )
    return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))


def save_encrypted_checkpoint(
    path: pathlib.Path,
    graph: UnifiedBrainGraph,
    lif: UnifiedLIFPopulation,
    rstdp: ThreeFactorRSTDP,
    sim_time_ms: float,
    passphrase: str,
    baseline_weights: Optional[torch.Tensor] = None,
    connectome_trace: Optional[Dict[str, object]] = None,
) -> pathlib.Path:
    """Serialize unified SNN state & connectome trace via safetensors + PBKDF2 Fernet."""
    if baseline_weights is not None and baseline_weights.numel() == graph.num_synapses:
        base_w = baseline_weights
    elif graph.baseline_weights is not None and graph.baseline_weights.numel() == graph.num_synapses:
        base_w = graph.baseline_weights
    else:
        base_w = graph.weights
    trace_payload = connectome_trace if connectome_trace is not None else graph.connectome_trace

    tensors: Dict[str, torch.Tensor] = {
        "positions": graph.positions.detach().cpu(),
        "is_inhibitory": graph.is_inhibitory.detach().cpu().to(torch.uint8),
        "pre_idx": graph.pre_idx.detach().cpu(),
        "post_idx": graph.post_idx.detach().cpu(),
        "weights": graph.weights.detach().cpu(),
        "baseline_weights": base_w.detach().cpu().clone(),
        "is_plastic": graph.is_plastic.detach().cpu().to(torch.uint8),
        "v": lif.v.detach().cpu(),
        "i_syn": lif.i_syn.detach().cpu(),
        "refrac_ms": lif.refrac_ms.detach().cpu(),
        "theta_adapt": lif.theta_adapt.detach().cpu(),
        "rate_hz": lif.rate_hz.detach().cpu(),
        "x_pre": rstdp.x_pre.detach().cpu(),
        "x_post": rstdp.x_post.detach().cpu(),
        "eligibility": rstdp.eligibility.detach().cpu(),
        "scalars": torch.tensor(
            [sim_time_ms, rstdp.dopamine, rstdp.acetylcholine],
            dtype=torch.float64,
        ),
    }
    metadata = {
        "regions": json.dumps(
            {k: [v.start, v.stop] for k, v in graph.regions.as_dict().items()}
        ),
        "num_neurons": str(graph.num_neurons),
        "connectome_trace": json.dumps(trace_payload),
    }

    raw_bytes = safetensors_save(tensors, metadata=metadata)
    salt = os.urandom(16)
    token = Fernet(_derive_fernet_key(passphrase, salt)).encrypt(raw_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(salt + token)
    return path


def _decrypt_safetensors_raw(path: pathlib.Path, passphrase: str) -> bytes:
    blob = path.read_bytes()
    if len(blob) < 17:
        raise ValueError(f"Corrupted encrypted checkpoint: {path}")
    salt, token = blob[:16], blob[16:]
    return Fernet(_derive_fernet_key(passphrase, salt)).decrypt(token)


def read_checkpoint_metadata(path: pathlib.Path, passphrase: str) -> Dict[str, object]:
    """Decrypt checkpoint header only and return regions + connectome_trace."""
    raw_bytes = _decrypt_safetensors_raw(path, passphrase)
    header_len = int.from_bytes(raw_bytes[:8], "little")
    header_json = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
    meta = header_json.get("__metadata__", {})
    return {
        "num_neurons": int(meta.get("num_neurons", 0)),
        "regions": json.loads(meta["regions"]) if "regions" in meta else {},
        "connectome_trace": json.loads(meta["connectome_trace"]) if "connectome_trace" in meta else {},
    }


def load_encrypted_checkpoint(
    path: pathlib.Path,
    device: torch.device,
    passphrase: str,
    dt_ms: float = 1.0,
) -> Tuple[UnifiedBrainGraph, UnifiedLIFPopulation, ThreeFactorRSTDP, float]:
    """Decrypt and restore unified anatomical SNN state from safetensors checkpoint."""
    raw_bytes = _decrypt_safetensors_raw(path, passphrase)
    tensors = safetensors_load(raw_bytes)

    header_len = int.from_bytes(raw_bytes[:8], "little")
    header_json = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
    meta = header_json["__metadata__"]
    meta_regions = json.loads(meta["regions"])
    n_total = int(tensors["v"].numel())

    if "auditory_cortex_a1" in meta_regions:
        regions = RegionSlices(
            drosophila_core=slice(*meta_regions["drosophila_core"]),
            cochlea_input=slice(*meta_regions["cochlea_input"]),
            auditory_cortex_a1=slice(*meta_regions["auditory_cortex_a1"]),
            wernicke_area=slice(*meta_regions["wernicke_area"]),
            arcuate_fasciculus=slice(*meta_regions["arcuate_fasciculus"]),
            broca_area=slice(*meta_regions["broca_area"]),
            motor_cortex_m1=slice(*meta_regions["motor_cortex_m1"]),
            gaba_safety=slice(*meta_regions["gaba_safety"]),
            optic_lobe=slice(*meta_regions.get("optic_lobe", [0, 0])),
            multimodal_association=slice(*meta_regions.get("multimodal_association", [0, 0])),
        )
    elif "auditory_vocal_cortex" in meta_regions:
        # Backward compatibility for legacy v1-v4 checkpoints (e.g. brain_conversational_v4)
        c_s, c_e = meta_regions["auditory_vocal_cortex"]
        edges = [c_s + (k * (c_e - c_s)) // 4 for k in range(5)]
        regions = RegionSlices(
            drosophila_core=slice(*meta_regions["drosophila_core"]),
            cochlea_input=slice(*meta_regions["cochlea_input"]),
            auditory_cortex_a1=slice(edges[0], edges[1]),
            wernicke_area=slice(edges[1], edges[2]),
            arcuate_fasciculus=slice(edges[2], edges[3]),
            broca_area=slice(edges[3], edges[4]),
            motor_cortex_m1=slice(*meta_regions["vocal_motor"]),
            gaba_safety=slice(*meta_regions["gaba_safety"]),
            optic_lobe=slice(*meta_regions.get("optic_lobe", [0, 0])),
            multimodal_association=slice(*meta_regions.get("multimodal_association", [0, 0])),
        )
    else:
        raise KeyError(f"Unsupported checkpoint region schema: {list(meta_regions.keys())}")

    graph = UnifiedBrainGraph(
        num_neurons=n_total,
        regions=regions,
        positions=tensors["positions"],
        is_inhibitory=tensors["is_inhibitory"].bool(),
        pre_idx=tensors["pre_idx"],
        post_idx=tensors["post_idx"],
        weights=tensors["weights"],
        is_plastic=tensors["is_plastic"].bool(),
        device=device,
    )
    if "connectome_trace" in meta:
        try:
            graph.connectome_trace = json.loads(meta["connectome_trace"])
        except Exception:
            graph.connectome_trace = {}
    if "baseline_weights" in tensors and tensors["baseline_weights"].numel() == graph.num_synapses:
        graph.baseline_weights = tensors["baseline_weights"].to(device=device, dtype=torch.float32)
    else:
        graph.baseline_weights = graph.snapshot_weights()

    lif = UnifiedLIFPopulation(n_total, device=device, config=LIFConfig(dt_ms=dt_ms))
    lif.v.copy_(tensors["v"].to(device))
    lif.i_syn.copy_(tensors["i_syn"].to(device))
    lif.refrac_ms.copy_(tensors["refrac_ms"].to(device))
    lif.theta_adapt.copy_(tensors["theta_adapt"].to(device))
    lif.rate_hz.copy_(tensors["rate_hz"].to(device))

    qa_meta = graph.connectome_trace.get("qa_vocal_training", {}) if isinstance(graph.connectome_trace, dict) else {}
    syn_meta = graph.connectome_trace.get("broca_synfire_clock", {}) if isinstance(graph.connectome_trace, dict) else {}
    saved_max_exc = qa_meta.get("max_incoming_exc") if isinstance(qa_meta, dict) else None
    if saved_max_exc is not None:
        eff_max_exc = float(saved_max_exc)
    elif isinstance(syn_meta, dict) and syn_meta.get("wire_topographic_arcuate"):
        eff_max_exc = 18.0
    else:
        eff_max_exc = 7.5
    rstdp = ThreeFactorRSTDP(
        graph,
        config=RSTDPConfig(dt_ms=dt_ms, max_incoming_exc=eff_max_exc),
        apply_initial_scaling=False,
    )
    rstdp.x_pre.copy_(tensors["x_pre"].to(device))
    rstdp.x_post.copy_(tensors["x_post"].to(device))
    rstdp.eligibility.copy_(tensors["eligibility"].to(device))

    scalars = tensors["scalars"].tolist()
    sim_time_ms = float(scalars[0])
    rstdp.dopamine = float(scalars[1])
    rstdp.acetylcholine = float(scalars[2])
    return graph, lif, rstdp, sim_time_ms


def _poll_key_nonblocking() -> Optional[str]:
    if os.name == "nt":
        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
        return None
    import select

    if sys.stdin.isatty():
        rlist, _, _ = select.select([sys.stdin], [], [], 0)
        if rlist:
            return sys.stdin.read(1).lower()
    return None


@torch.no_grad()
def _compute_key_tract_dw(
    graph: UnifiedBrainGraph,
    baseline_weights: torch.Tensor,
) -> Dict[str, float]:
    if baseline_weights.numel() != graph.num_synapses:
        return {}
    dw_mag = graph.weights.abs() - baseline_weights.to(device=graph.device, dtype=torch.float32).abs()
    pairs = [
        ("Cochlea->A1", "cochlea_input", "auditory_cortex_a1"),
        ("A1->Wernicke", "auditory_cortex_a1", "wernicke_area"),
        ("Wernicke->Arcuate", "wernicke_area", "arcuate_fasciculus"),
        ("Arcuate->Broca", "arcuate_fasciculus", "broca_area"),
        ("Broca->M1", "broca_area", "motor_cortex_m1"),
    ]
    res: Dict[str, float] = {}
    for label, pre_r, post_r in pairs:
        mask = graph.tract_edge_mask(pre_r, post_r) & graph.is_plastic
        res[label] = float(dw_mag[mask].mean().item()) if mask.any() else 0.0
    return res


def run_attach_live_client(args: argparse.Namespace) -> None:
    """Attach local mic/speaker/TUI peripherals to a running `brain_daemon.py` instance."""
    from brain_daemon import BrainDaemonClient

    client = BrainDaemonClient(host=str(args.live_host), port=int(args.live_port), timeout=3.0)
    st = client.status()
    regs = st["regions"]
    dt_ms = float(args.dt)
    substeps = max(1, int(args.substeps))
    n_total = int(st["num_neurons"])

    s_coch = slice(*regs["cochlea_input"])
    s_m1 = slice(*regs["motor_cortex_m1"])
    s_dros = slice(*regs["drosophila_core"])

    cochlea = CochleaTransducer(
        s_coch,
        device=torch.device("cpu"),
        use_mic=not args.headless,
        mic_gain=args.mic_gain,
        mic_device=args.mic_device,
    )
    vocal_tract = VocalTractSynthesizer(
        s_m1,
        dt_ms=dt_ms,
        use_speaker=not args.headless,
        require_phonation_gate=True,
        use_articulated_diphones=True,
    )
    monitor = BrainMonitor(interactive=not args.headless)
    use_tui = not bool(args.headless or getattr(args, "no_tui", False))
    i_ext = torch.zeros(n_total, dtype=torch.float32)
    step_spikes = torch.zeros(n_total, dtype=torch.float32)
    dummy_band = {name: 0.0 for name in regs}

    sim_time_ms = float(st["sim_time_ms"])
    max_sim_ms = sim_time_ms + args.duration * 1000.0 if args.duration is not None else None
    last_ui_wall = time.perf_counter()
    last_sim_ui = sim_time_ms
    status_msg = f"Attached LIVE -> ws://{args.live_host}:{args.live_port} | State={st['state']}"
    if use_tui:
        monitor.start()
    try:
        while max_sim_ms is None or sim_time_ms < max_sim_ms:
            t0 = time.perf_counter()
            i_ext.zero_()
            band_energies, salience = cochlea.step(dt_ms, sim_time_ms, i_ext)
            coch_list = [float(x) for x in i_ext[s_coch]]
            if len(band_energies) >= 64:
                bands_32 = [
                    round(float((band_energies[2 * i] + band_energies[2 * i + 1]) * 0.5), 3)
                    for i in range(32)
                ]
            else:
                bands_32 = [round(float(x), 3) for x in band_energies[:32]]

            try:
                res = client.cmd(
                    {
                        "cmd": "step_block",
                        "substeps": substeps,
                        "cochlea_currents": coch_list,
                        "salience": float(salience),
                        "mic_rms": float(cochlea.last_mic_rms),
                        "mic_device": cochlea.mic_device_name,
                        "cochlea_bands": bands_32,
                        "apply_plasticity": True,
                        "question": f"Mic RMS {cochlea.last_mic_rms:.3f}" if salience > 0.12 else "",
                        "vocal_state": {
                            "voicing": float(vocal_tract.state.voicing),
                            "f0_hz": float(vocal_tract.state.f0_hz),
                            "f1_hz": float(vocal_tract.state.f1_hz),
                            "f2_hz": float(vocal_tract.state.f2_hz),
                            "f3_hz": float(vocal_tract.state.f3_hz),
                            "aspiration": float(vocal_tract.state.aspiration),
                        },
                    }
                )
            except (OSError, RuntimeError):
                break
            sim_time_ms = float(res["sim_time_ms"])
            step_spikes.zero_()
            step_spikes[s_m1] = torch.tensor(res["motor_spikes"], dtype=torch.float32)
            step_spikes[s_dros] = torch.tensor(res["dros_spikes"], dtype=torch.float32)

            gate_open = bool(res.get("phonation_gate", False))
            active_ph = str(res.get("active_phoneme", "_"))
            _, vocal_state = vocal_tract.step(
                step_spikes,
                dt_ms=dt_ms,
                cpg_spikes=step_spikes[s_dros],
                enqueue_speaker=(not args.headless) and gate_open,
                phonation_gate=gate_open,
                active_phoneme=active_ph,
            )

            key = _poll_key_nonblocking() if use_tui else None
            if key in ("+", "=", "r"):
                r = client.cmd({"cmd": "inject_reward", "delta": 0.85})
                status_msg = f"LIVE Dopamine BURST (+0.85) -> DA={r['dopamine']:+.3f}"
            elif key in ("-", "_", "p"):
                r = client.cmd({"cmd": "inject_reward", "delta": -0.85})
                status_msg = f"LIVE Dopamine DIP (-0.85) -> DA={r['dopamine']:+.3f}"
            elif key == "m":
                client.cmd({"cmd": "motor_probe", "duration_ms": 250.0})
                status_msg = "LIVE Broca Motor Probe -> M1"
            elif key == "x":
                r = client.cmd({"cmd": "prune", "min_weight": 0.01})
                status_msg = f"LIVE Pruned {r['pruned']} weak synapses"
            elif key == "s":
                r = client.cmd({"cmd": "save_now"})
                status_msg = f"LIVE Autosave -> {r['path']} (#{r['save_count']})"
            elif key == "q":
                break

            now = time.perf_counter()
            if use_tui and (
                (now - last_ui_wall) >= 0.085 or (max_sim_ms is not None and sim_time_ms >= max_sim_ms)
            ):
                wall_dt = max(1e-6, now - last_ui_wall)
                sim_dt = sim_time_ms - last_sim_ui
                rtf = (sim_dt / 1000.0) / wall_dt
                cur_st = client.status()
                monitor.update(
                    TelemetrySnapshot(
                        sim_time_ms=sim_time_ms,
                        real_time_factor=rtf,
                        num_neurons=int(cur_st["num_neurons"]),
                        num_synapses=int(cur_st["num_synapses"]),
                        region_rates_hz={k: float(v) for k, v in cur_st["region_rates_hz"].items()},
                        region_dw={k: float(v) for k, v in cur_st.get("region_dw", dummy_band).items()},
                        tract_dw={},
                        dopamine=float(cur_st["dopamine"]),
                        acetylcholine=float(cur_st["acetylcholine"]),
                        gaba_shunt=float(cur_st["gaba_shunt"]),
                        seizure_risk=float(cur_st["seizure_risk"]),
                        band_energies=band_energies,
                        vocal_voicing=vocal_state.voicing,
                        vocal_f0=vocal_state.f0_hz,
                        vocal_f1=vocal_state.f1_hz,
                        vocal_f2=vocal_state.f2_hz,
                        vocal_f3=vocal_state.f3_hz,
                        vocal_aspiration=vocal_state.aspiration,
                        mic_device_name=cochlea.mic_device_name,
                        mic_rms=cochlea.last_mic_rms,
                        status_msg=status_msg,
                    )
                )
                last_ui_wall = now
                last_sim_ui = sim_time_ms

            if not args.fast:
                rem = (dt_ms / 1000.0) - (time.perf_counter() - t0)
                if rem > 0.0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        if use_tui:
            monitor.stop()
        cochlea.close()
        vocal_tract.close()


def run_simulation(args: argparse.Namespace) -> None:
    if getattr(args, "attach_live", False):
        run_attach_live_client(args)
        return
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dt_ms = float(args.dt)
    substeps = max(1, int(args.substeps))
    step_dt = dt_ms / substeps

    if args.checkpoint is not None and args.checkpoint.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            args.checkpoint, device=device, passphrase=args.passphrase, dt_ms=step_dt
        )
        baseline_weights = (
            graph.baseline_weights
            if graph.baseline_weights is not None
            else graph.snapshot_weights()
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
            num_a1=1024,
            num_wernicke=1536,
            num_arcuate=512,
            num_broca=1024,
            num_motor=192,
            num_gaba_safety=128,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=step_dt))
        rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=step_dt))
        baseline_weights = graph.snapshot_weights()
        graph.baseline_weights = baseline_weights
        sim_time_ms = 0.0

    gaba_safety = GABASafetyCircuit(
        graph.regions.gaba_safety, config=GABAConfig(dt_ms=step_dt)
    )
    cochlea = CochleaTransducer(
        graph.regions.cochlea_input,
        device=device,
        use_mic=not args.headless,
        mic_gain=args.mic_gain,
        mic_device=args.mic_device,
    )
    vocal_tract = VocalTractSynthesizer(
        graph.regions.motor_cortex_m1,
        dt_ms=dt_ms,
        use_speaker=not args.headless,
        require_phonation_gate=True,
        use_articulated_diphones=True,
    )
    broca_exc_idx = get_all_broca_exc_indices(graph)
    monitor = BrainMonitor(interactive=not args.headless)

    rust_backend: Optional[RustSNNBackend] = None
    if RUST_AVAILABLE and device.type == "cpu" and not args.no_rust:
        rust_backend = RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba_safety)
        backend_tag = "Rust+Rayon"
    else:
        backend_tag = device.type.upper()

    viz_server = None
    if getattr(args, "viz_3d", False):
        from visualizer_3d.server import BrainVisualizerServer

        viz_server = BrainVisualizerServer(
            graph=graph,
            lif=lif,
            rust_backend=rust_backend,
            port=int(getattr(args, "viz_port", 8765)),
        )
        viz_server.start(open_browser=bool(getattr(args, "viz_open", False)))
        print(f"[Viz 3D] Cerebro 3D WebGL activo en {viz_server.url} (WS: {viz_server.ws_url})", flush=True)

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    step_spikes = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    broca_stages = graph.get_broca_stage_slices(8)
    fly_s, fly_e = graph.regions.drosophila_core.start, graph.regions.drosophila_core.stop
    dros_higher = slice(fly_s + int(0.66 * (fly_e - fly_s)), fly_e)
    motor_probe_ms = 0.0

    status_msg = (
        f"Pure Anatomical SNN on {backend_tag} | dt={dt_ms:.2f}ms | "
        f"Mic: {cochlea.mic_device_name}"
    )
    if viz_server is not None:
        status_msg += f" | Viz3D: {viz_server.url}"

    monitor.start()
    wall_start = time.perf_counter()
    last_ui_wall = wall_start
    last_sim_ui = sim_time_ms
    max_sim_ms = sim_time_ms + args.duration * 1000.0 if args.duration is not None else None

    try:
        while max_sim_ms is None or sim_time_ms < max_sim_ms:
            tick_wall_start = time.perf_counter()
            i_ext.zero_()

            # 1. Pure Cochlear Acoustic Transduction -> Tonotopic current into cochlea_input
            band_energies, salience = cochlea.step(dt_ms, sim_time_ms, i_ext)
            if rust_backend is not None:
                rust_backend.boost_acetylcholine(salience)
            else:
                rstdp.boost_acetylcholine(salience)
            if salience > 0.15:
                i_ext[dros_higher] += min(0.18, salience * 0.20)

            if motor_probe_ms > 0.0:
                motor_probe_ms = max(0.0, motor_probe_ms - dt_ms)
                i_ext[dros_higher] += 0.12
                i_ext[broca_stages[0]] += 0.25
                i_ext[graph.regions.broca_area] += 0.09

            # 2. Sub-stepped Unified LIF + GABA Safety + 3-Factor R-STDP
            if rust_backend is not None:
                counts, _, _, sim_delta = rust_backend.step_substeps(
                    substeps, i_ext, apply_plasticity=True
                )
                step_spikes.copy_(counts)
                sim_time_ms += sim_delta
            else:
                step_spikes.zero_()
                for _ in range(substeps):
                    i_syn_in = graph.propagate_spikes(lif.spikes)
                    gaba_shunt = gaba_safety.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                    spikes = lif.step(
                        i_syn_input=i_syn_in,
                        i_ext=i_ext,
                        gaba_shunt=gaba_shunt,
                        ach_gain=rstdp.acetylcholine,
                    )
                    rstdp.step(graph, spikes)
                    step_spikes.add_(spikes.to(dtype=torch.float32))
                    sim_time_ms += step_dt

            # 3. Pure M1 Spiking Control -> Articulated Vocal Tract (strictly gated off at rest)
            active_ph = "_"
            if motor_probe_ms > 0.0 and broca_exc_idx.numel() >= 22:
                active_ph, _, _ = decode_broca_active_phoneme(
                    step_spikes[broca_exc_idx], min_rate_hz=8.0, dt_ms=dt_ms
                )
            gate_open = bool(motor_probe_ms > 0.0 and active_ph != "_")
            _, vocal_state = vocal_tract.step(
                step_spikes,
                dt_ms=dt_ms,
                cpg_spikes=step_spikes[graph.regions.drosophila_core],
                enqueue_speaker=(not args.headless) and gate_open,
                phonation_gate=gate_open,
                active_phoneme=active_ph,
            )

            # 4. Interactive neurophysiology controls
            viz_event = ""
            key = _poll_key_nonblocking()
            if key in ("+", "=", "r"):
                if rust_backend is not None:
                    rust_backend.inject_reward(+0.85)
                else:
                    rstdp.inject_reward(+0.85)
                viz_event = "dopamine_burst"
                status_msg = f"Dopamine BURST (+0.85) injected -> DA={rstdp.dopamine:+.3f}"
            elif key in ("-", "_", "p"):
                if rust_backend is not None:
                    rust_backend.inject_reward(-0.85)
                else:
                    rstdp.inject_reward(-0.85)
                viz_event = "dopamine_dip"
                status_msg = f"Dopamine DIP (-0.85) injected -> DA={rstdp.dopamine:+.3f}"
            elif key == "m":
                motor_probe_ms = 250.0
                if rust_backend is not None:
                    rust_backend.inject_reward(+0.45)
                else:
                    rstdp.inject_reward(+0.45)
                viz_event = "dopamine_burst"
                status_msg = "Broca Stage-0 Initiation Pulse (250ms) -> M1 Vocal Tract"
            elif key == "x":
                if rust_backend is not None:
                    rust_backend.sync_to_python()
                pruned, new_elig = graph.prune_weak_synapses(
                    min_weight=1e-2, eligibility=rstdp.eligibility
                )
                if new_elig is not None:
                    rstdp.eligibility = new_elig
                if graph.baseline_weights is not None:
                    baseline_weights = graph.baseline_weights
                rstdp.rebuild_edge_masks(graph)
                if rust_backend is not None:
                    rust_backend.sync_from_python()
                if viz_server is not None:
                    viz_server.notify_topology_changed(graph, lif=lif, event="prune")
                status_msg = f"Pruned {pruned} weak synapses."
            elif key == "s":
                if rust_backend is not None:
                    rust_backend.sync_to_python()
                ckpt_path = args.checkpoint or pathlib.Path("checkpoints/brain_anatomical_v1.safetensors")
                save_encrypted_checkpoint(
                    ckpt_path,
                    graph,
                    lif,
                    rstdp,
                    sim_time_ms,
                    args.passphrase,
                    baseline_weights=baseline_weights,
                )
                status_msg = f"Saved anatomical checkpoint -> {ckpt_path}"
            elif key == "q":
                status_msg = "Shutdown requested by user."
                break

            if viz_server is not None:
                viz_server.publish_step(
                    step_spikes,
                    sim_time_ms=sim_time_ms,
                    vocal_state=vocal_state,
                    dopamine=rstdp.dopamine,
                    acetylcholine=rstdp.acetylcholine,
                    seizure_risk=gaba_safety.seizure_risk,
                    question=f"Mic RMS {cochlea.last_mic_rms:.3f}" if salience > 0.12 else "",
                    event=viz_event,
                )

            # 5. Live Regional Rates & Synaptic Weight Delta Telemetry (~12 Hz)
            now = time.perf_counter()
            if now - last_ui_wall >= 0.085 or (max_sim_ms is not None and sim_time_ms >= max_sim_ms):
                if rust_backend is not None:
                    rust_backend.sync_telemetry_to_python()
                wall_dt = max(1e-6, now - last_ui_wall)
                sim_dt = sim_time_ms - last_sim_ui
                rtf = (sim_dt / 1000.0) / wall_dt

                region_rates = {
                    name: float(lif.rate_hz[sl].mean().item())
                    for name, sl in graph.regions.as_dict().items()
                }
                region_dw = graph.measure_region_dw(baseline_weights)
                tract_dw = _compute_key_tract_dw(graph, baseline_weights)
                monitor.update(
                    TelemetrySnapshot(
                        sim_time_ms=sim_time_ms,
                        real_time_factor=rtf,
                        num_neurons=graph.num_neurons,
                        num_synapses=graph.num_synapses,
                        region_rates_hz=region_rates,
                        region_dw=region_dw,
                        tract_dw=tract_dw,
                        dopamine=rstdp.dopamine,
                        acetylcholine=rstdp.acetylcholine,
                        gaba_shunt=gaba_safety.gaba_shunt,
                        seizure_risk=gaba_safety.seizure_risk,
                        band_energies=band_energies,
                        vocal_voicing=vocal_state.voicing,
                        vocal_f0=vocal_state.f0_hz,
                        vocal_f1=vocal_state.f1_hz,
                        vocal_f2=vocal_state.f2_hz,
                        vocal_f3=vocal_state.f3_hz,
                        vocal_aspiration=vocal_state.aspiration,
                        mic_device_name=cochlea.mic_device_name,
                        mic_rms=cochlea.last_mic_rms,
                        status_msg=status_msg,
                    )
                )
                last_ui_wall = now
                last_sim_ui = sim_time_ms

            if not args.fast:
                elapsed_ms = (time.perf_counter() - tick_wall_start) * 1000.0
                remaining_s = (dt_ms - elapsed_ms) / 1000.0
                if remaining_s > 0.0:
                    time.sleep(remaining_s)
    except KeyboardInterrupt:
        pass
    finally:
        if viz_server is not None:
            viz_server.stop()
        monitor.stop()
        cochlea.close()
        vocal_tract.close()
        if args.save_on_exit:
            if rust_backend is not None:
                rust_backend.sync_to_python()
            ckpt_path = args.checkpoint or pathlib.Path("checkpoints/brain_anatomical_v1.safetensors")
            graph.connectome_trace["last_sim_time_ms"] = sim_time_ms
            graph.connectome_trace["live_tract_dw"] = _compute_key_tract_dw(graph, baseline_weights)
            save_encrypted_checkpoint(
                ckpt_path,
                graph,
                lif,
                rstdp,
                sim_time_ms,
                args.passphrase,
                baseline_weights=baseline_weights,
                connectome_trace=graph.connectome_trace,
            )
            print(f"[Checkpoint] Encrypted anatomical state saved to {ckpt_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure Neuroanatomical Drosophila + Speech SNN Monitor")
    parser.add_argument("--dt", type=float, default=2.0, help="Biological clock step in ms")
    parser.add_argument("--substeps", type=int, default=2, help="Physics substeps per dt (1ms substeps)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=2048, help="Drosophila core neuron count")
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic Drosophila connectome")
    parser.add_argument("--headless", action="store_true", help="Disable microphone/speaker & Rich TUI")
    parser.add_argument("--mic-gain", type=float, default=25.0, help="Microphone input gain multiplier")
    parser.add_argument("--mic-device", type=str, default=None, help="Microphone device index or name substring")
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit")
    parser.add_argument("--fast", action="store_true", help="Run at maximum CPU/GPU speed")
    parser.add_argument("--duration", type=float, default=None, help="Run for N simulated seconds and exit")
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_anatomical_v1.safetensors"),
        help="Encrypted safetensors checkpoint path",
    )
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key", help="Encryption passphrase")
    parser.add_argument("--save-on-exit", action="store_true", help="Save encrypted checkpoint on exit")
    parser.add_argument("--no-rust", action="store_true", help="Disable neuro_rust_core and run PyTorch backend")
    parser.add_argument("--viz-3d", action="store_true", help="Start live GPU 3D WebGL visualizer WebSocket server")
    parser.add_argument("--viz-port", type=int, default=8765, help="Port for 3D WebGL visualizer server")
    parser.add_argument("--viz-open", action="store_true", help="Open browser automatically for 3D visualizer")
    parser.add_argument("--attach-live", action="store_true", help="Attach mic/speaker/TUI to live brain_daemon")
    parser.add_argument("--no-tui", action="store_true", help="Disable Rich terminal TUI while keeping mic/speaker bridge active")
    parser.add_argument("--live-host", type=str, default="127.0.0.1", help="Host of brain_daemon")
    parser.add_argument("--live-port", type=int, default=8766, help="Port of brain_daemon")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.list_devices:
        devs = CochleaTransducer.list_input_devices()
        print("Available Audio Input Devices:")
        for d in devs:
            print(
                f"  [{d['index']:2d}] {d['name']} | {d['hostapi']} | "
                f"{d['channels']} ch @ {d['default_samplerate']} Hz"
            )
    else:
        run_simulation(cli_args)
        if getattr(cli_args, "no_tui", False):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
