"""High-Speed Autonomous Video/Audio Immersion Trainer.

Feeds VAD-gated speech chunks from local videos/audio, folders, or URLs into the
unified SNN brain at maximum hardware throughput (uncapped RTF) using a purely
biological Listen -> Vocal Attempt -> Intrinsic Dopamine imitation loop.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
from typing import Optional

import torch

from core.imitation_drive import ImitationDrive, ImitationMetrics
from core.physics import LIFConfig, UnifiedLIFPopulation
from core.plasticity import RSTDPConfig, ThreeFactorRSTDP
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import boost_cortico_motor_coupling, build_unified_brain
from data.download_connectome import load_or_build_connectome
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.media_feeder import MediaChunk, MediaFeeder, fetch_auto_curriculum
from sensory_motor.vocal_tract import VocalTractSynthesizer
from telemetry.brain_monitor import _sparkline

if os.name == "nt":
    import msvcrt

try:
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    HAS_RICH = True
except Exception:  # pragma: no cover
    HAS_RICH = False


def _poll_key() -> Optional[str]:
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


def _build_dashboard(
    chunk: MediaChunk,
    metrics: ImitationMetrics,
    speed_mult: float,
    active_synapses: int,
    total_pruned: int,
    preview_audio: bool,
    epoch: int,
    epochs: int,
    dopamine: float,
    status: str,
):
    header = Table.grid(expand=True)
    header.add_column(justify="left")
    header.add_column(justify="right")
    header.add_row(
        f"[bold cyan]IMMERSION TRAINER[/] | Source: [bold]{chunk.source_name}[/] "
        f"([yellow]{chunk.start_sec:6.2f}s - {chunk.end_sec:6.2f}s[/])",
        f"Epoch [bold]{epoch}/{epochs}[/] | Speed: [bold green]{speed_mult:6.2f}x real-time[/]",
    )

    stats = Table(expand=True, box=None)
    stats.add_column("Metric", style="cyan")
    stats.add_column("Value", justify="right")
    stats.add_row("Rolling Imitation Similarity", f"[bold green]{metrics.rolling_baseline * 100:5.1f}%[/]")
    stats.add_row("Chunk Similarity", f"{metrics.similarity * 100:5.1f}% (adv {metrics.advantage:+.3f})")
    stats.add_row("Intrinsic Dopamine (DA)", f"[magenta]{dopamine:+.3f}[/] (delta {metrics.dopamine_delta:+.3f})")
    stats.add_row("Active Synapses", f"[bold]{active_synapses:,}[/] (pruned {total_pruned:,})")
    stats.add_row(
        "Learned Formants",
        f"[yellow]V={metrics.vocal_state.voicing:.2f} | F0={metrics.vocal_state.f0_hz:5.1f}Hz | "
        f"F1={metrics.vocal_state.f1_hz:4.0f}Hz | F2={metrics.vocal_state.f2_hz:4.0f}Hz | "
        f"F3={metrics.vocal_state.f3_hz:4.0f}Hz[/]",
    )
    stats.add_row(
        "Audio Preview [m]",
        "[bold green]ON (1x speaker)[/]" if preview_audio else "[dim]OFF (uncapped RTF)[/]",
    )

    spec_t = _sparkline(metrics.target_bands_mean, width=44)
    spec_s = _sparkline(metrics.self_bands_mean, width=44)
    spec_txt = Text()
    spec_txt.append("Target Cochlea: ", style="bold cyan")
    spec_txt.append(f"[{spec_t}]\n", style="cyan")
    spec_txt.append("Self   Cochlea: ", style="bold yellow")
    spec_txt.append(f"[{spec_s}]\n", style="yellow")
    spec_txt.append("Controls: [m] Toggle 1x Audio Preview  [s] Save Checkpoint  [q] Save & Quit", style="dim")
    if status:
        spec_txt.append(f"\nStatus: {status}", style="bold white")

    layout = Layout()
    layout.split_column(
        Layout(Panel(header, border_style="cyan"), size=3),
        Layout(Panel(stats, title="Self-Supervised Mirror-Neuron Loop", border_style="green"), size=9),
        Layout(Panel(spec_txt, title="Cochleagram Alignment", border_style="yellow"), size=6),
    )
    return layout


def run_trainer(args: argparse.Namespace) -> None:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    dt_ms = 1.0
    load_path = args.init_checkpoint if (args.init_checkpoint is not None and args.init_checkpoint.exists()) else args.checkpoint
    if load_path is not None and load_path.exists():
        graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
            load_path, device=device, passphrase=args.passphrase, dt_ms=dt_ms
        )
        boosted = boost_cortico_motor_coupling(graph, gain=1.85)
        print(f"[Trainer] Loaded encrypted checkpoint: {load_path} (t={sim_time_ms:.0f}ms, boosted {boosted} CM edges)")
    else:
        bundle = load_or_build_connectome(
            output_path=args.connectome,
            num_neurons=args.fly_neurons,
            force_synthetic=args.synthetic,
        )
        graph = build_unified_brain(
            connectome_bundle=bundle,
            num_cochlea=256,
            num_a1=max(256, args.cortex_neurons // 4),
            num_wernicke=max(512, args.cortex_neurons // 2),
            num_arcuate=512,
            num_broca=max(256, args.cortex_neurons // 4),
            num_motor=192,
            num_gaba_safety=128,
            device=device,
        )
        lif = UnifiedLIFPopulation(graph.num_neurons, device=device, config=LIFConfig(dt_ms=dt_ms))
        rstdp = ThreeFactorRSTDP(graph, config=RSTDPConfig(dt_ms=dt_ms))
        sim_time_ms = 0.0

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.motor_cortex_m1,
        dt_ms=dt_ms * args.speed_steps,
        use_speaker=not args.headless,
    )
    drive = ImitationDrive(
        graph=graph,
        lif=lif,
        rstdp=rstdp,
        gaba=gaba,
        cochlea=cochlea,
        vocal_tract=vocal_tract,
        dt_ms=dt_ms,
        speed_steps=args.speed_steps,
        prune_every=args.prune_every,
    )
    drive.sim_time_ms = sim_time_ms

    source_str = args.source
    if args.auto_curriculum or not source_str:
        media_dir = fetch_auto_curriculum(pathlib.Path("media"))
        source_str = str(media_dir)
        if args.checkpoint is None:
            args.checkpoint = pathlib.Path("checkpoints/brain_vocal_v1.safetensors")

    feeder = MediaFeeder(
        source=source_str,
        min_chunk_sec=args.chunk_sec * 0.6,
        max_chunk_sec=args.chunk_sec,
    )

    preview_audio = False
    total_pruned = 0
    first_sim: Optional[float] = None
    last_sim: float = 0.0
    last_baseline: float = 0.0
    rtf_samples = []
    last_save_wall = time.perf_counter()
    status_msg = f"Device={device.type.upper()} | speed-steps={args.speed_steps}"

    use_live = HAS_RICH and not args.headless and Console().is_terminal
    live = Live(console=Console(), refresh_per_second=8, screen=False) if use_live else None
    if live is not None:
        live.start()

    try:
        for epoch in range(1, args.epochs + 1):
            for chunk in feeder.iter_chunks(epochs=1):
                t0 = time.perf_counter()
                metrics = drive.run_cycle(
                    chunk.samples, sample_rate=16000, preview_audio=preview_audio
                )
                wall_elapsed = max(1e-6, time.perf_counter() - t0)
                total_pruned += metrics.pruned_synapses

                # In preview mode, pace to ~1x so speaker output is intelligible
                if preview_audio:
                    target_wall = (metrics.sim_ms_elapsed * 0.5) / 1000.0
                    if target_wall > wall_elapsed:
                        time.sleep(target_wall - wall_elapsed)
                        wall_elapsed = target_wall

                speed_mult = (metrics.sim_ms_elapsed / 1000.0) / wall_elapsed
                if first_sim is None:
                    first_sim = metrics.similarity
                last_sim = metrics.similarity
                last_baseline = metrics.rolling_baseline
                rtf_samples.append(speed_mult)

                key = _poll_key()
                if key == "m":
                    preview_audio = not preview_audio
                    status_msg = f"Audio preview {'ENABLED (1x)' if preview_audio else 'DISABLED (uncapped)'}"
                elif key == "s" and args.checkpoint is not None:
                    save_encrypted_checkpoint(
                        args.checkpoint, graph, lif, rstdp, drive.sim_time_ms, args.passphrase
                    )
                    last_save_wall = time.perf_counter()
                    status_msg = f"Saved checkpoint -> {args.checkpoint}"
                elif key == "q":
                    status_msg = "Quit requested."
                    raise KeyboardInterrupt

                now = time.perf_counter()
                if args.checkpoint is not None and (now - last_save_wall) >= 60.0:
                    save_encrypted_checkpoint(
                        args.checkpoint, graph, lif, rstdp, drive.sim_time_ms, args.passphrase
                    )
                    last_save_wall = now
                    status_msg = f"Auto-saved encrypted checkpoint -> {args.checkpoint}"

                if live is not None:
                    live.update(
                        _build_dashboard(
                            chunk=chunk,
                            metrics=metrics,
                            speed_mult=speed_mult,
                            active_synapses=graph.num_synapses,
                            total_pruned=total_pruned,
                            preview_audio=preview_audio,
                            epoch=epoch,
                            epochs=args.epochs,
                            dopamine=rstdp.dopamine,
                            status=status_msg,
                        )
                    )
                else:
                    print(
                        f"[Epoch {epoch}/{args.epochs} | {chunk.source_name} {chunk.start_sec:.1f}-{chunk.end_sec:.1f}s | "
                        f"{speed_mult:.1f}x] Sim={metrics.rolling_baseline * 100:.1f}% "
                        f"DA={rstdp.dopamine:+.2f} V={metrics.vocal_state.voicing:.2f} "
                        f"F0={metrics.vocal_state.f0_hz:.0f}Hz F1={metrics.vocal_state.f1_hz:.0f}Hz "
                        f"Risk={gaba.seizure_risk:.1%} Syn={graph.num_synapses:,}"
                    )

                if args.max_chunks is not None and drive.chunk_count >= args.max_chunks:
                    break
            if args.max_chunks is not None and drive.chunk_count >= args.max_chunks:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if live is not None:
            live.stop()
        cochlea.close()
        vocal_tract.close()
        if args.checkpoint is not None:
            save_encrypted_checkpoint(
                args.checkpoint, graph, lif, rstdp, drive.sim_time_ms, args.passphrase
            )
            print(f"[Trainer] Final encrypted checkpoint saved -> {args.checkpoint}")
        if first_sim is not None:
            avg_rtf = sum(rtf_samples) / max(1, len(rtf_samples))
            print(
                f"[Summary] Chunks={drive.chunk_count} | StartSim={first_sim * 100:.1f}% | "
                f"EndSim={last_sim * 100:.1f}% (Rolling={last_baseline * 100:.1f}%) | "
                f"AvgRTF={avg_rtf:.2f}x | FinalSynapses={graph.num_synapses:,} (Pruned={total_pruned:,})"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Video/Audio Immersion SNN Trainer")
    parser.add_argument("--source", type=str, default=None, help="Video/audio file, directory, or URL")
    parser.add_argument("--auto-curriculum", action="store_true", help="Auto-fetch clean speech curriculum into media/")
    parser.add_argument("--epochs", type=int, default=1, help="Number of immersion passes")
    parser.add_argument("--speed-steps", type=int, default=4, help="Physics substeps per audio block")
    parser.add_argument("--chunk-sec", type=float, default=0.8, help="Max speech phrase chunk duration (s)")
    parser.add_argument("--prune-every", type=int, default=25, help="Prune weak synapses every N chunks")
    parser.add_argument("--max-chunks", type=int, default=None, help="Optional cap on processed chunks")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fly-neurons", type=int, default=4096, help="Drosophila core neuron count")
    parser.add_argument("--cortex-neurons", type=int, default=4096, help="Auditory/vocal cortex neuron count")
    parser.add_argument("--connectome", type=pathlib.Path, default=pathlib.Path("data/flywire_drosophila.pt"))
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic Drosophila connectome")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None, help="Encrypted safetensors checkpoint (load/save)")
    parser.add_argument("--init-checkpoint", type=pathlib.Path, default=None, help="Optional base checkpoint to initialize from")
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key", help="Checkpoint passphrase")
    parser.add_argument("--headless", action="store_true", help="Disable Rich TUI and speaker hardware")
    return parser.parse_args()


if __name__ == "__main__":
    run_trainer(parse_args())
