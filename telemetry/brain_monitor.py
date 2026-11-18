"""Lightweight real-time terminal visualizer for the unified SNN brain.

Displays:
- Biological clock & real-time factor (RTF)
- Regional firing rates (Drosophila Core, Cochlea, Cortex, Vocal Motor, GABA Safety)
- Neuromodulators (Dopamine, Acetylcholine) & GABA seizure-risk guard
- Cochlea Gammatone frequency band spectrum (80 Hz - 8000 Hz)
- Vocal tract physical formants (F0, F1, F2, F3, voicing)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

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


BAR_CHARS = " ▁▂▃▄▅▆▇█"


@dataclass
class TelemetrySnapshot:
    sim_time_ms: float
    real_time_factor: float
    num_neurons: int
    num_synapses: int
    region_rates_hz: Dict[str, float]
    dopamine: float
    acetylcholine: float
    gaba_shunt: float
    seizure_risk: float
    band_energies: np.ndarray
    vocal_voicing: float
    vocal_f0: float
    vocal_f1: float
    vocal_f2: float
    vocal_f3: float
    vocal_vowel: str = "-"
    mic_device_name: str = "Synthetic/Headless"
    mic_rms: float = 0.0
    camera_name: str = "Synthetic"
    retina_preview: List[str] = field(default_factory=list)
    heard_concept: str = "-"
    heard_confidence: float = 0.0
    active_thought: str = "-"
    speaking_concept: str = "-"
    status_msg: str = ""


def _sparkline(values: np.ndarray, width: int = 32) -> str:
    if values.size == 0:
        return ""
    # Downsample to width bins
    bins = np.array_split(values, width)
    chars = []
    for b in bins:
        v = float(np.mean(b))
        idx = int(np.clip(round(v * (len(BAR_CHARS) - 1)), 0, len(BAR_CHARS) - 1))
        chars.append(BAR_CHARS[idx])
    return "".join(chars)


class BrainMonitor:
    """Real-time terminal UI or headless logger."""

    def __init__(self, interactive: bool = True) -> None:
        self.interactive = bool(interactive and HAS_RICH)
        self._console = Console() if HAS_RICH else None
        self._live: Live | None = None

    def start(self) -> None:
        if self.interactive and self._console is not None and self._console.is_terminal:
            self._live = Live(console=self._console, refresh_per_second=12, screen=False)
            self._live.start()

    def stop(self) -> None:
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
            self._live = None

    def _build_renderable(self, snap: TelemetrySnapshot):
        header = Table.grid(expand=True)
        header.add_column(justify="left")
        header.add_column(justify="right")
        header.add_row(
            f"[bold cyan]NEURO-VOCAL CORE[/] | Neurons: [bold]{snap.num_neurons:,}[/] | Synapses: [bold]{snap.num_synapses:,}[/]",
            f"t = [bold green]{snap.sim_time_ms / 1000.0:7.2f} s[/] | RTF = [bold]{snap.real_time_factor:.2f}x[/]",
        )

        # Region rates table
        rates_tbl = Table(title="Unified SNN Regional Firing Rates", expand=True, box=None)
        rates_tbl.add_column("Region", style="cyan")
        rates_tbl.add_column("Rate (Hz)", justify="right")
        rates_tbl.add_column("Activity", justify="left")
        for name, hz in snap.region_rates_hz.items():
            bar_len = int(np.clip(hz / 4.0, 0, 20))
            bar = "█" * bar_len + "░" * (20 - bar_len)
            rates_tbl.add_row(name, f"{hz:6.2f}", f"[green]{bar}[/]")

        # Neuromodulators & GABA safety
        mod_tbl = Table(title="Neuromodulators & GABA Safety", expand=True, box=None)
        mod_tbl.add_column("Signal", style="magenta")
        mod_tbl.add_column("Value", justify="right")
        da_color = "green" if snap.dopamine >= 0.1 else "red"
        risk_color = "green" if snap.seizure_risk < 0.4 else ("yellow" if snap.seizure_risk < 0.75 else "red")
        mod_tbl.add_row("Dopamine (DA)", f"[{da_color}]{snap.dopamine:+.3f}[/]")
        mod_tbl.add_row("Acetylcholine (ACh)", f"[yellow]{snap.acetylcholine:.3f}[/]")
        mod_tbl.add_row("GABA Shunt", f"[blue]{snap.gaba_shunt:.3f}[/]")
        mod_tbl.add_row("Seizure Risk", f"[{risk_color}]{snap.seizure_risk:.1%}[/]")

        # Cochlea & Vocal Tract
        spec = _sparkline(snap.band_energies, width=48)
        io_text = Text()
        io_text.append(
            f"Mic: {snap.mic_device_name} | RMS={snap.mic_rms:.4f}   "
            f"Cam: {snap.camera_name}\n",
            style="bold green",
        )
        io_text.append("Cochlea (80Hz..8kHz): ", style="bold cyan")
        io_text.append(f"[{spec}]\n", style="bright_cyan")
        io_text.append(
            f"Vocal Tract: [{snap.vocal_vowel}] Voicing={snap.vocal_voicing:.2f} | "
            f"F0={snap.vocal_f0:5.1f}Hz | F1={snap.vocal_f1:5.0f}Hz | "
            f"F2={snap.vocal_f2:5.0f}Hz | F3={snap.vocal_f3:5.0f}Hz\n",
            style="bold yellow",
        )
        io_text.append(
            f"Heard Words: \"{snap.heard_concept}\" ({snap.heard_confidence:.0%})   ",
            style="bold bright_green",
        )
        io_text.append(
            f"Active Thought -> Speaking: Thought: [{snap.active_thought}] -> Speaking: \"{snap.speaking_concept}\"\n",
            style="bold bright_magenta",
        )
        io_text.append(
            "Controls: [1-5] Speak  [b] Babble  [+] Reward  [-] Punish  [t] Teach  [s] Save  [q] Quit",
            style="dim",
        )
        if snap.status_msg:
            io_text.append(f"\nStatus: {snap.status_msg}", style="bold white")

        retina_txt = Text()
        if snap.retina_preview:
            for row in snap.retina_preview:
                retina_txt.append(f"{row}\n", style="bright_white")
        else:
            retina_txt.append("(no retina)", style="dim")

        layout = Layout()
        layout.split_column(
            Layout(Panel(header, border_style="cyan"), size=3),
            Layout(name="mid", size=10),
            Layout(name="bot", size=10),
        )
        layout["mid"].split_row(
            Layout(Panel(rates_tbl, border_style="green")),
            Layout(Panel(mod_tbl, border_style="magenta")),
        )
        layout["bot"].split_row(
            Layout(Panel(io_text, title="Sensory-Motor I/O", border_style="yellow"), ratio=3),
            Layout(Panel(retina_txt, title="Fovea (16x8)", border_style="bright_cyan"), ratio=1),
        )
        return layout

    def update(self, snap: TelemetrySnapshot) -> None:
        if self._live is not None:
            self._live.update(self._build_renderable(snap))
        else:
            cortex_hz = snap.region_rates_hz.get("auditory_vocal_cortex", 0.0)
            core_hz = snap.region_rates_hz.get("drosophila_core", 0.0)
            print(
                f"[t={snap.sim_time_ms:7.0f}ms | RTF={snap.real_time_factor:.2f}x] "
                f"Core={core_hz:5.1f}Hz Cortex={cortex_hz:5.1f}Hz "
                f"DA={snap.dopamine:+.2f} GABA={snap.gaba_shunt:.2f} "
                f"F0={snap.vocal_f0:.0f}Hz F1={snap.vocal_f1:.0f}Hz F2={snap.vocal_f2:.0f}Hz"
            )
