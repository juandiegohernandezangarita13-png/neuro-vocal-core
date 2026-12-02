"""Pure neuroanatomical real-time monitor for the Drosophila + Speech SNN brain.

Displays ONLY biological & physical telemetry (ZERO canned text/word labels):
- Biological clock & real-time factor (RTF)
- Regional firing rates (Hz) & synaptic weight growth (ΔW):
  Drosophila, Cochlea, A1, Wernicke, Arcuate, Broca, M1, GABA
- Active anatomical tracts ΔW (Cochlea->A1, A1->Wernicke, Wernicke->Arcuate, Arcuate->Broca, Broca->M1)
- Neuromodulators (Dopamine, Acetylcholine) & GABA seizure-risk guard
- Cochlea Gammatone band energies (80 Hz - 8000 Hz)
- Physical vocal tract acoustics (Voicing, F0, F1, F2, F3, Aspiration)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from core.topology import REGION_DISPLAY_NAMES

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
MONITOR_REGION_ORDER: List[str] = [
    "drosophila_core",
    "cochlea_input",
    "auditory_cortex_a1",
    "wernicke_area",
    "arcuate_fasciculus",
    "broca_area",
    "motor_cortex_m1",
    "gaba_safety",
]


@dataclass
class TelemetrySnapshot:
    sim_time_ms: float
    real_time_factor: float
    num_neurons: int
    num_synapses: int
    region_rates_hz: Dict[str, float]
    region_dw: Dict[str, float] = field(default_factory=dict)
    tract_dw: Dict[str, float] = field(default_factory=dict)
    dopamine: float = 0.1
    acetylcholine: float = 1.0
    gaba_shunt: float = 0.0
    seizure_risk: float = 0.0
    band_energies: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    vocal_voicing: float = 0.0
    vocal_f0: float = 150.0
    vocal_f1: float = 550.0
    vocal_f2: float = 1575.0
    vocal_f3: float = 2625.0
    vocal_aspiration: float = 0.0
    mic_device_name: str = "Synthetic/Headless"
    mic_rms: float = 0.0
    status_msg: str = ""


def _sparkline(values: np.ndarray, width: int = 32) -> str:
    if values.size == 0:
        return ""
    bins = np.array_split(values, width)
    chars = []
    for b in bins:
        v = float(np.mean(b))
        idx = int(np.clip(round(v * (len(BAR_CHARS) - 1)), 0, len(BAR_CHARS) - 1))
        chars.append(BAR_CHARS[idx])
    return "".join(chars)


class BrainMonitor:
    """Real-time terminal UI or headless logger for pure neural telemetry."""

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
            f"[bold cyan]NEURO-VOCAL CONNECTOME[/] | Neurons: [bold]{snap.num_neurons:,}[/] | Synapses: [bold]{snap.num_synapses:,}[/]",
            f"t = [bold green]{snap.sim_time_ms / 1000.0:7.2f} s[/] | RTF = [bold]{snap.real_time_factor:.2f}x[/]",
        )

        # Anatomical Region Firing Rates & ΔW Table
        rates_tbl = Table(title="Anatomical Regions (Firing Rate & Incoming ΔW)", expand=True, box=None)
        rates_tbl.add_column("Region", style="cyan")
        rates_tbl.add_column("Rate (Hz)", justify="right")
        rates_tbl.add_column("Synaptic ΔW", justify="right")
        rates_tbl.add_column("Activity", justify="left")

        seen = set()
        ordered_keys = [k for k in MONITOR_REGION_ORDER if k in snap.region_rates_hz] + [
            k for k in snap.region_rates_hz if k not in MONITOR_REGION_ORDER
        ]
        for key in ordered_keys:
            if key in seen:
                continue
            seen.add(key)
            hz = float(snap.region_rates_hz.get(key, 0.0))
            dw = float(snap.region_dw.get(key, 0.0))
            label = REGION_DISPLAY_NAMES.get(key, key)
            dw_color = "bright_green" if dw > 1e-5 else ("red" if dw < -1e-5 else "dim")
            bar_len = int(np.clip(hz / 4.0, 0, 18))
            bar = "█" * bar_len + "░" * (18 - bar_len)
            rates_tbl.add_row(label, f"{hz:6.2f}", f"[{dw_color}]{dw:+.5f}[/]", f"[green]{bar}[/]")

        # Neuromodulators & Active Tracts ΔW Table
        mod_tbl = Table(title="Neuromodulators, GABA & Active Tracts ΔW", expand=True, box=None)
        mod_tbl.add_column("Signal / Tract", style="magenta")
        mod_tbl.add_column("Value", justify="right")
        da_color = "green" if snap.dopamine >= 0.1 else "red"
        risk_color = "green" if snap.seizure_risk < 0.4 else ("yellow" if snap.seizure_risk < 0.75 else "red")
        mod_tbl.add_row("Dopamine (DA)", f"[{da_color}]{snap.dopamine:+.3f}[/]")
        mod_tbl.add_row("Acetylcholine (ACh)", f"[yellow]{snap.acetylcholine:.3f}[/]")
        mod_tbl.add_row("GABA Shunt / Risk", f"[blue]{snap.gaba_shunt:.3f}[/] ([{risk_color}]{snap.seizure_risk:.1%}[/])")
        for t_label, t_dw in snap.tract_dw.items():
            c = "bright_green" if t_dw > 1e-5 else ("red" if t_dw < -1e-5 else "dim")
            mod_tbl.add_row(f"Tract {t_label}", f"[{c}]{t_dw:+.5f}[/]")

        # Cochlea & Vocal Tract Physical I/O
        spec = _sparkline(snap.band_energies, width=52)
        io_text = Text()
        io_text.append(
            f"Mic: {snap.mic_device_name} | RMS={snap.mic_rms:.4f}\n",
            style="bold green",
        )
        io_text.append("Cochlea (80Hz..8kHz): ", style="bold cyan")
        io_text.append(f"[{spec}]\n", style="bright_cyan")
        io_text.append(
            f"Vocal Tract (M1): Voicing={snap.vocal_voicing:.2f} | Asp={snap.vocal_aspiration:.2f} | "
            f"F0={snap.vocal_f0:5.1f}Hz | F1={snap.vocal_f1:5.0f}Hz | "
            f"F2={snap.vocal_f2:5.0f}Hz | F3={snap.vocal_f3:5.0f}Hz\n",
            style="bold yellow",
        )
        io_text.append(
            "Controls: [+] +DA  [-] -DA  [m] Broca Motor Probe  [x] Prune  [s] Save  [q] Quit",
            style="dim",
        )
        if snap.status_msg:
            io_text.append(f"\nStatus: {snap.status_msg}", style="bold white")

        layout = Layout()
        layout.split_column(
            Layout(Panel(header, border_style="cyan"), size=3),
            Layout(name="mid", size=12),
            Layout(Panel(io_text, title="Pure Sensory-Motor Acoustics", border_style="yellow"), size=8),
        )
        layout["mid"].split_row(
            Layout(Panel(rates_tbl, border_style="green"), ratio=3),
            Layout(Panel(mod_tbl, border_style="magenta"), ratio=2),
        )
        return layout

    def update(self, snap: TelemetrySnapshot) -> None:
        if self._live is not None:
            self._live.update(self._build_renderable(snap))
        else:
            r = snap.region_rates_hz
            dw = snap.region_dw
            print(
                f"[t={snap.sim_time_ms:7.0f}ms | RTF={snap.real_time_factor:.2f}x] "
                f"Dros={r.get('drosophila_core', 0.0):4.1f}Hz(Δ{dw.get('drosophila_core', 0.0):+.4f}) "
                f"A1={r.get('auditory_cortex_a1', 0.0):4.1f}Hz(Δ{dw.get('auditory_cortex_a1', 0.0):+.4f}) "
                f"Wern={r.get('wernicke_area', 0.0):4.1f}Hz(Δ{dw.get('wernicke_area', 0.0):+.4f}) "
                f"Arc={r.get('arcuate_fasciculus', 0.0):4.1f}Hz(Δ{dw.get('arcuate_fasciculus', 0.0):+.4f}) "
                f"Broca={r.get('broca_area', 0.0):4.1f}Hz(Δ{dw.get('broca_area', 0.0):+.4f}) "
                f"M1={r.get('motor_cortex_m1', 0.0):4.1f}Hz(Δ{dw.get('motor_cortex_m1', 0.0):+.4f}) | "
                f"DA={snap.dopamine:+.2f} GABA={snap.gaba_shunt:.2f} V={snap.vocal_voicing:.2f} "
                f"F0={snap.vocal_f0:.0f} F1={snap.vocal_f1:.0f} F2={snap.vocal_f2:.0f} F3={snap.vocal_f3:.0f}"
            )
