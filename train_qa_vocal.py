"""Entrenamiento vocal Q&A matemático en español sobre el conectoma SNN.

Reutiliza directamente `load_encrypted_checkpoint`, `save_encrypted_checkpoint` (main.py),
`CochleaTransducer` (sensory_motor/cochlea.py), `VocalTractSynthesizer`
(sensory_motor/vocal_tract.py) e `ImitationDrive` (core/imitation_drive.py):
1. Carga `checkpoints/brain_conversational_v4.safetensors`.
2. Sintetiza WAVs offline mono a 16 kHz (pyttsx3 o PowerShell SAPI5) para un currículo
   de preguntas y respuestas matemáticas básicas en español.
3. Fase 1 (Escucha): estimula la cóclea con la pregunta dejando propagar la actividad por
   A1, Wernicke, Arcuate y Broca con modulación colinérgica (`rstdp.boost_acetylcholine`).
4. Fase 2 (Respuesta motora libre y refuerzo): deja vocalizar libremente por `vocal_tract.step()`
   sin inyectar corrientes forzadas en M1, mide la similitud entre su cochleagrama y el
   audio objetivo de la respuesta, e inyecta `rstdp.inject_reward()` proporcional a la ventaja
   sobre la media móvil (`rolling_baseline`).
5. Guarda periódicamente (cada 60 s) y al finalizar en `checkpoints/brain_conversational_v5.safetensors`.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import re
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile

from core.imitation_drive import (
    ImitationDrive,
    compute_cochleagram_similarity,
    compute_frame_mfcc,
    compute_mfcc_delta_similarity,
    extract_cochleagram_mfcc,
)
from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
from core.safety_gaba import GABAConfig, GABASafetyCircuit
from core.topology import (
    _get_all_broca_mask,
    boost_broca_working_memory,
    boost_cortico_motor_coupling,
    configure_broca_phoneme_columns,
    configure_broca_synfire_clock,
    configure_reasoning_sequencer_bridge,
    ensure_dense_broca_to_m1_readout,
    get_all_broca_exc_indices,
    get_broca_phoneme_columns,
    get_broca_synfire_forward_mask,
    isolate_motor_cortex_m1,
    rescale_broca_synfire_gain,
)
from main import load_encrypted_checkpoint, save_encrypted_checkpoint
from sensory_motor.cochlea import CochleaTransducer
from sensory_motor.vocal_tract import (
    SPANISH_PHONEME_SPECS,
    SPANISH_PHONEMES_22,
    VocalTractSynthesizer,
    exact_articulatory_to_12hz,
    extract_oracle_motor_trajectory,
    synthesize_phoneme_reference,
    word_to_phonemes,
)

TARGET_SAMPLE_RATE = 16000

DEFAULT_QA_CURRICULUM: List[Tuple[str, str]] = [
    ("uno más uno", "dos"),
    ("dos más uno", "tres"),
    ("dos más dos", "cuatro"),
    ("tres más uno", "cuatro"),
    ("dos más tres", "cinco"),
    ("tres más dos", "cinco"),
    ("tres más tres", "seis"),
    ("cuatro más uno", "cinco"),
    ("tres menos uno", "dos"),
    ("cuatro menos dos", "dos"),
    ("cinco menos dos", "tres"),
    ("cinco menos uno", "cuatro"),
]

CHEMISTRY_QA_CURRICULUM: List[Tuple[str, str]] = [
    ("símbolo del agua", "hache dos o"),
    ("símbolo del oro", "a u"),
    ("símbolo del oxígeno", "o"),
    ("símbolo del carbono", "ce"),
    ("símbolo del hierro", "efe e"),
    ("símbolo del sodio", "ene a"),
]

MIXED_QA_CURRICULUM: List[Tuple[str, str]] = [
    pair
    for i in range(0, len(DEFAULT_QA_CURRICULUM), 2)
    for pair in (
        DEFAULT_QA_CURRICULUM[i : i + 2]
        + ([CHEMISTRY_QA_CURRICULUM[i // 2]] if (i // 2) < len(CHEMISTRY_QA_CURRICULUM) else [])
    )
]

REPEAT_QA_CURRICULUM: List[Tuple[str, str]] = [
    ("cuatro", "cuatro"),
    ("dos", "dos"),
    ("tres", "tres"),
    ("cinco", "cinco"),
    ("o", "o"),
]

EVAL_EXPORT_QUESTIONS: List[str] = [
    "dos más dos",
    "cinco menos dos",
    "cuatro menos dos",
]


@dataclass
class QAPairMetrics:
    """Telemetría biológica de un ciclo Q&A (Escucha -> Vocalización libre -> +DA)."""

    question: str
    answer: str
    a1_hz: float
    wernicke_hz: float
    arcuate_hz: float
    broca_hz: float
    m1_hz: float
    mean_voicing: float
    similarity: float
    rolling_baseline: float
    advantage: float
    da_delta: float
    seizure_risk: float
    da_motor: float = 0.0
    broca_resp_hz: float = 0.0
    mfcc_sim: float = 0.0
    delta_sim: float = 0.0
    env_sim: float = 0.0
    var_penalty: float = 0.0
    mean_aspiration: float = 0.0


@dataclass
class CachedQuestionCochlea:
    """Corrientes cocleares y estado final de filtros precalculados en RAM."""

    currents: torch.Tensor
    saliences: List[float]
    end_fb_states: np.ndarray
    end_prev_compressed: np.ndarray
    end_last_band_energy: np.ndarray


def _slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", norm).strip("_")


def trim_and_normalize_speech(
    arr: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Recorta silencios iniciales/finales y normaliza amplitud pico a 0.65 (16 kHz mono)."""
    data = np.asarray(arr, dtype=np.float32).reshape(-1)
    if sample_rate != TARGET_SAMPLE_RATE and data.size > 0:
        g = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // g
        down = int(sample_rate) // g
        data = signal.resample_poly(data, up, down).astype(np.float32)

    active = np.where(np.abs(data) > 0.015)[0]
    if active.size > 0:
        margin = int(0.030 * TARGET_SAMPLE_RATE)
        s = max(0, int(active[0]) - margin)
        e = min(data.size, int(active[-1]) + 1 + margin)
        data = data[s:e]

    min_len = int(0.20 * TARGET_SAMPLE_RATE)
    if data.size < min_len:
        data = np.pad(data, (0, min_len - data.size))

    peak = float(np.max(np.abs(data))) if data.size > 0 else 0.0
    if peak > 1e-6:
        data = (data * (0.65 / peak)).astype(np.float32)
    return data.astype(np.float32, copy=False)


def _trim_resample_normalize_wav(src_path: pathlib.Path, dst_path: pathlib.Path) -> np.ndarray:
    """Normaliza cualquier WAV de entrada a PCM 16-bit mono 16 kHz recortando silencios."""
    sr, data = wavfile.read(src_path)
    arr = data.astype(np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        arr /= float(max(1, abs(np.iinfo(data.dtype).min)))

    arr = trim_and_normalize_speech(arr, sample_rate=int(sr))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(dst_path, TARGET_SAMPLE_RATE, np.clip(arr * 32767.0, -32767.0, 32767.0).astype(np.int16))
    return arr


def _synthesize_with_pyttsx3(items: List[Tuple[str, pathlib.Path]]) -> bool:
    try:
        import pyttsx3  # type: ignore
    except Exception:
        return False

    try:
        engine = pyttsx3.init()
        for v in engine.getProperty("voices") or []:
            if "es" in str(getattr(v, "languages", "")) or "spanish" in str(v.name).lower() or "helena" in str(v.name).lower():
                engine.setProperty("voice", v.id)
                break
        engine.setProperty("rate", 160)
        for text, raw_path in items:
            engine.save_to_file(text, str(raw_path))
        engine.runAndWait()
        engine.stop()
        return all(p.exists() and p.stat().st_size > 100 for _, p in items)
    except Exception:
        return False


def _synthesize_with_sapi5_powershell(items: List[Tuple[str, pathlib.Path]]) -> None:
    """Genera audios WAV offline en una sola invocación PowerShell SAPI5 (sin internet)."""
    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$esVoice = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name.StartsWith('es') } | Select-Object -First 1",
        "if ($null -ne $esVoice) { $synth.SelectVoice($esVoice.VoiceInfo.Name) }",
        "$synth.Rate = -1",
    ]
    for text, raw_path in items:
        safe_txt = text.replace("'", "''")
        safe_path = str(raw_path.resolve()).replace("'", "''")
        lines.append(f"$synth.SetOutputToWaveFile('{safe_path}')")
        lines.append(f"$synth.Speak('{safe_txt}')")
    lines.extend(["$synth.SetOutputToNull()", "$synth.Dispose()"])

    script = "\n".join(lines)
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PowerShell SAPI5 falló ({proc.returncode}): {proc.stderr or proc.stdout}")


def ensure_qa_wavs(
    curriculum: List[Tuple[str, str]],
    wav_dir: pathlib.Path,
) -> Dict[str, np.ndarray]:
    """Garantiza WAVs mono 16 kHz para todas las preguntas y respuestas del currículo."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    needed: List[Tuple[str, pathlib.Path, pathlib.Path]] = []
    seen_files = set()

    for q_txt, a_txt in curriculum:
        for prefix, txt in (("q", q_txt), ("a", a_txt)):
            dst = wav_dir / f"{prefix}_{_slugify(txt)}.wav"
            if str(dst) in seen_files:
                continue
            seen_files.add(str(dst))
            if not dst.exists() or dst.stat().st_size < 1000:
                raw = wav_dir / f"_raw_{prefix}_{_slugify(txt)}.wav"
                needed.append((txt, raw, dst))

    if needed:
        raw_items = [(txt, raw) for txt, raw, _ in needed]
        used_pyttsx3 = _synthesize_with_pyttsx3(raw_items)
        if not used_pyttsx3:
            _synthesize_with_sapi5_powershell(raw_items)

        for _, raw, dst in needed:
            if not raw.exists() or raw.stat().st_size <= 44:
                raise RuntimeError(f"No se pudo generar audio WAV válido: {raw}")
            _trim_resample_normalize_wav(raw, dst)
            raw.unlink(missing_ok=True)

    loaded: Dict[str, np.ndarray] = {}
    for q_txt, a_txt in curriculum:
        for prefix, txt in (("q", q_txt), ("a", a_txt)):
            key = f"{prefix}:{txt}"
            if key in loaded:
                continue
            sr, data = wavfile.read(wav_dir / f"{prefix}_{_slugify(txt)}.wav")
            if sr != TARGET_SAMPLE_RATE or data.ndim != 1:
                raise ValueError(f"Se esperaba mono 16kHz en {prefix}_{_slugify(txt)}.wav, recibido sr={sr}, shape={data.shape}")
            loaded[key] = (data.astype(np.float32) / 32767.0).astype(np.float32)
    return loaded


def extract_reference_cochleagram(
    samples: np.ndarray,
    num_cochlea: int,
    block_dt_ms: float,
    device: torch.device,
) -> np.ndarray:
    """Extrae el cochleagrama objetivo (64 bandas ERB) sin alterar el estado de la cóclea viva."""
    ref_cochlea = CochleaTransducer(slice(0, max(1, num_cochlea)), device=device, use_mic=False)
    ref_i = torch.zeros(max(1, num_cochlea), dtype=torch.float32, device=device)
    samples_per_block = max(16, int(round(TARGET_SAMPLE_RATE * block_dt_ms / 1000.0)))
    num_blocks = max(1, samples.size // samples_per_block)
    frames = []
    for b in range(num_blocks):
        blk = samples[b * samples_per_block : (b + 1) * samples_per_block]
        ref_i.zero_()
        bands, _ = ref_cochlea.step(block_dt_ms, float(b) * block_dt_ms, ref_i, external_audio=blk)
        frames.append(bands)
    return np.asarray(frames, dtype=np.float32)


def precompute_question_cochlea(
    samples: np.ndarray,
    num_cochlea: int,
    block_dt_ms: float,
    device: torch.device,
) -> CachedQuestionCochlea:
    """Precalcula en RAM el tensor de corrientes cocleares de una pregunta."""
    n_coch = max(1, int(num_cochlea))
    cache_cochlea = CochleaTransducer(slice(0, n_coch), device=device, use_mic=False)
    buf_i = torch.zeros(n_coch, dtype=torch.float32, device=device)
    samples_per_block = max(16, int(round(TARGET_SAMPLE_RATE * block_dt_ms / 1000.0)))
    num_blocks = max(1, samples.size // samples_per_block)
    currents = torch.zeros((num_blocks, n_coch), dtype=torch.float32, device=device)
    saliences: List[float] = []
    for b in range(num_blocks):
        blk = samples[b * samples_per_block : (b + 1) * samples_per_block]
        buf_i.zero_()
        _, sal = cache_cochlea.step(
            block_dt_ms, float(b) * block_dt_ms, buf_i, external_audio=blk
        )
        currents[b].copy_(buf_i)
        saliences.append(float(sal))
    return CachedQuestionCochlea(
        currents=currents,
        saliences=saliences,
        end_fb_states=cache_cochlea.filterbank.states.copy(),
        end_prev_compressed=cache_cochlea.prev_compressed.copy(),
        end_last_band_energy=cache_cochlea.last_band_energy.copy(),
    )


def _get_all_broca_exc_stages(graph: Any, num_stages: int = 12) -> List[torch.Tensor]:
    """Return all excitatory Broca neurons (base + neurogenesis) partitioned into sequential stages."""
    b_s, b_e = graph.regions.broca_area.start, graph.regions.broca_area.stop
    broca_mask = torch.zeros(graph.num_neurons, dtype=torch.bool, device=graph.device)
    if b_e > b_s:
        broca_mask[b_s : min(graph.num_neurons, b_e)] = True
    trace = getattr(graph, "connectome_trace", None)
    events = trace.get("neurogenesis_events", []) if isinstance(trace, dict) else []
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            sl_pair = ev.get("broca_slice")
            if isinstance(sl_pair, (list, tuple)) and len(sl_pair) == 2:
                s = max(0, int(sl_pair[0]))
                e = min(graph.num_neurons, int(sl_pair[1]))
                if e > s:
                    broca_mask[s:e] = True
    exc_ids = torch.nonzero(broca_mask & (~graph.is_inhibitory), as_tuple=False).squeeze(1)
    if exc_ids.numel() == 0:
        return [torch.empty(0, dtype=torch.long, device=graph.device) for _ in range(num_stages)]
    edges = np.linspace(0, int(exc_ids.numel()), num_stages + 1, dtype=int)
    return [exc_ids[int(edges[k]) : int(edges[k + 1])] for k in range(num_stages)]


def _compute_m1_guide_current(
    num_motor: int,
    tgt_v: float,
    tgt_f0: float,
    tgt_f1: float,
    tgt_f2: float,
    tgt_f3: float,
    tgt_asp: float,
    tgt_ff: float,
    alpha_guide: float,
    device: torch.device,
) -> torch.Tensor:
    """Compute gentle efferent M1 guidance current across the 6 neuromuscular pools scaled by alpha_guide."""
    cur = torch.zeros(num_motor, dtype=torch.float32, device=device)
    if alpha_guide <= 1e-6 or num_motor <= 0:
        return cur
    pool_size = max(1, num_motor // 6)

    def _bounds(p: int) -> Tuple[int, int, int]:
        s = p * pool_size
        e = num_motor if p == 5 else min(num_motor, (p + 1) * pool_size)
        return s, (s + e) // 2, e

    # Pool 0: Voicing gate
    s0, _, e0 = _bounds(0)
    if e0 > s0:
        cur[s0:e0] = (0.7 + 2.4 * float(tgt_v)) if tgt_v > 0.04 else -1.8

    # Pool 1: F0 pitch (second half = high F0)
    s1, m1, e1 = _bounds(1)
    if e1 > s1:
        pitch_bias = float(np.clip((tgt_f0 - 150.0) / 45.0, -1.0, 1.0)) * 1.6
        v_scale = 0.35 + 0.65 * float(np.clip(tgt_v * 2.0, 0.0, 1.0))
        cur[s1:m1] = v_scale * (0.9 - pitch_bias)
        cur[m1:e1] = v_scale * (0.9 + pitch_bias)

    # Pool 2: F1 jaw openness (first half = open)
    s2, m2, e2 = _bounds(2)
    if e2 > s2:
        jaw = float(np.clip((tgt_f1 - 250.0) / 670.0, 0.03, 0.97))
        f1_bias = (2.0 * jaw - 1.0) * 1.8
        cur[s2:m2] = 0.9 + f1_bias
        cur[m2:e2] = 0.9 - f1_bias

    # Pool 3: F2 tongue frontness (first half = front)
    s3, m3, e3 = _bounds(3)
    if e3 > s3:
        front = float(np.clip((tgt_f2 - 700.0) / 1850.0, 0.03, 0.97))
        f2_bias = (2.0 * front - 1.0) * 1.8
        cur[s3:m3] = 0.9 + f2_bias
        cur[m3:e3] = 0.9 - f2_bias

    # Pool 4: F3 lip spread/round (first half = spread)
    s4, m4, e4 = _bounds(4)
    if e4 > s4:
        spread = float(np.clip((tgt_f3 - 2050.0) / 1200.0, 0.03, 0.97))
        f3_bias = (2.0 * spread - 1.0) * 1.5
        cur[s4:m4] = 0.8 + f3_bias
        cur[m4:e4] = 0.8 - f3_bias

    # Pool 5: Frication intensity + locus (second half = high freq)
    s5, m5, e5 = _bounds(5)
    if e5 > s5:
        if tgt_asp > 0.03:
            ff_bias = float(np.clip((tgt_ff - 4300.0) / 1800.0, -1.0, 1.0)) * 1.5
            base_asp = 0.8 + 2.3 * float(tgt_asp)
            cur[s5:m5] = base_asp - ff_bias
            cur[m5:e5] = base_asp + ff_bias
        else:
            cur[s5:e5] = -1.6

    return cur * float(alpha_guide)


def oracle_params_to_subpool_hz(
    tgt_v: float,
    tgt_f0: float,
    tgt_f1: float,
    tgt_f2: float,
    tgt_f3: float,
    tgt_asp: float,
    tgt_ff: float,
) -> np.ndarray:
    """Invert VocalTractSynthesizer push-pull mapping into 12 target M1 sub-pool rates (Hz)."""
    r = np.zeros(12, dtype=np.float32)
    if tgt_v <= 0.03:
        r[0] = r[1] = 2.0
    else:
        v_hz = float(np.clip(12.0 + 55.0 * min(0.95, tgt_v / 0.78), 14.0, 72.0))
        r[0] = r[1] = v_hz
    d1 = 30.0 * float(np.arctanh(np.clip((tgt_f0 - 150.0) / 75.0, -0.92, 0.92)))
    r[2] = float(np.clip(32.0 - 0.5 * d1, 2.0, 75.0))
    r[3] = float(np.clip(32.0 + 0.5 * d1, 2.0, 75.0))
    jaw = float(np.clip((tgt_f1 - 250.0) / 670.0, 0.03, 0.97))
    d2 = 25.0 * float(np.arctanh(np.clip(2.0 * jaw - 1.0, -0.94, 0.94)))
    r[4] = float(np.clip(32.0 + 0.5 * d2, 2.0, 75.0))
    r[5] = float(np.clip(32.0 - 0.5 * d2, 2.0, 75.0))
    fr = float(np.clip((tgt_f2 - 700.0) / 1850.0, 0.03, 0.97))
    d3 = 25.0 * float(np.arctanh(np.clip(2.0 * fr - 1.0, -0.94, 0.94)))
    r[6] = float(np.clip(32.0 + 0.5 * d3, 2.0, 75.0))
    r[7] = float(np.clip(32.0 - 0.5 * d3, 2.0, 75.0))
    sp = float(np.clip((tgt_f3 - 2050.0) / 1200.0, 0.03, 0.97))
    d4 = 25.0 * float(np.arctanh(np.clip(2.0 * sp - 1.0, -0.94, 0.94)))
    r[8] = float(np.clip(32.0 + 0.5 * d4, 2.0, 75.0))
    r[9] = float(np.clip(32.0 - 0.5 * d4, 2.0, 75.0))
    if tgt_asp <= 0.03:
        r[10] = r[11] = 2.0
    else:
        m5 = float(np.clip(12.0 + 50.0 * min(0.85, tgt_asp), 14.0, 65.0))
        fl = float(np.clip((tgt_ff - 2200.0) / 4200.0, 0.03, 0.97))
        d5 = 25.0 * float(np.arctanh(np.clip(2.0 * fl - 1.0, -0.94, 0.94)))
        r[10] = float(np.clip(m5 - 0.5 * d5, 2.0, 75.0))
        r[11] = float(np.clip(m5 + 0.5 * d5, 2.0, 75.0))
    return r


@torch.no_grad()
def run_qa_pair(
    drive: ImitationDrive,
    question: str,
    answer: str,
    q_samples: np.ndarray,
    c_target: np.ndarray,
    preview_audio: bool,
    apply_plasticity: bool = True,
    audio_out: Optional[List[np.ndarray]] = None,
    rust_backend: Optional[RustSNNBackend] = None,
    q_cochlea_cache: Optional[CachedQuestionCochlea] = None,
    da_motor_reward: float = 0.15,
    motor_min_exc_weight: float = 0.04,
    m1_listen_inhib: float = 1.40,
    m1_turn_theta_scale: float = 0.50,
    m1_turn_theta_max: float = 0.15,
    ref_mfcc_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    premotor_sequence_pacing: bool = False,
    viz_server: Optional[Any] = None,
    epoch_idx: Optional[int] = None,
    motor_targets: Optional[Dict[str, np.ndarray]] = None,
    alpha_guide: float = 0.0,
    use_vector_motor_da: bool = False,
    vector_da_gain: float = 0.45,
    phonological_loop_replay: bool = False,
    clean_repeat_reset: bool = False,
    sensory_theta_ref: Optional[torch.Tensor] = None,
    use_eprop_motor: bool = False,
    eprop_eta: float = 0.008,
    eprop_tau_ms: float = 25.0,
) -> QAPairMetrics:
    """Ejecuta Escucha (pregunta) -> Vocalización libre sin forzar M1 -> R-STDP (+DA) o e-prop motor."""
    graph = drive.graph
    lif = drive.lif
    rstdp = drive.rstdp
    gaba = drive.gaba
    cochlea = drive.cochlea
    vocal_tract = drive.vocal_tract
    step_plasticity = bool(apply_plasticity and (not use_eprop_motor))

    def _step() -> torch.Tensor:
        if step_plasticity:
            return drive._step_snn()
        i_syn_in = graph.propagate_spikes(lif.spikes)
        gaba_shunt = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
        sp = lif.step(
            i_syn_input=i_syn_in,
            i_ext=drive.i_ext,
            gaba_shunt=gaba_shunt,
            ach_gain=1.0,
        )
        drive.sim_time_ms += drive.dt_ms
        return sp

    if apply_plasticity:
        drive.chunk_count += 1
    block_dt_ms = drive.dt_ms * drive.speed_steps
    samples_per_block = max(16, int(round(TARGET_SAMPLE_RATE * block_dt_ms / 1000.0)))
    q_blocks = (
        int(q_cochlea_cache.currents.shape[0])
        if q_cochlea_cache is not None
        else max(1, q_samples.size // samples_per_block)
    )
    a_blocks = max(1, int(c_target.shape[0]))

    # Limpia envolvente coclear residual entre pares sin tocar pesos sinápticos
    cochlea.filterbank.states.fill(0.0)
    cochlea.prev_compressed.fill(0.0)
    cochlea.last_band_energy.fill(0.0)
    vocal_tract.speaker_active = bool(preview_audio and vocal_tract._stream is not None)

    if phonological_loop_replay and clean_repeat_reset:
        lif.v.zero_()
        lif.i_syn.zero_()
        lif.refrac_ms.zero_()
        lif.spikes.zero_()
        lif.reset_kwta_trace()
        lif.rate_hz.fill_(lif.cfg.target_rate_hz)
        if sensory_theta_ref is not None and sensory_theta_ref.numel() == graph.num_neurons:
            lif.theta_adapt.copy_(sensory_theta_ref.to(device=lif.theta_adapt.device, dtype=lif.theta_adapt.dtype))
        broca_full_mask = _get_all_broca_mask(graph)
        lif.theta_adapt[broca_full_mask] = 0.0
        lif.theta_adapt[graph.regions.motor_cortex_m1] = 0.0
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

    # --- FASE 1: ESCUCHA (pregunta -> Cóclea -> A1 -> Wernicke -> Arcuate -> Broca) ---
    a1_spikes = 0.0
    wern_spikes = 0.0
    arc_spikes = 0.0
    broca_spikes = 0.0
    trial_spikes = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
    q_viz_sp = (
        torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
        if (viz_server is not None and rust_backend is None)
        else None
    )

    for b in range(q_blocks):
        drive.i_ext.zero_()
        if q_cochlea_cache is not None:
            drive.i_ext[graph.regions.cochlea_input] = q_cochlea_cache.currents[b]
            salience = q_cochlea_cache.saliences[b]
        else:
            s = b * samples_per_block
            blk = q_samples[s : s + samples_per_block]
            _, salience = cochlea.step(block_dt_ms, drive.sim_time_ms, drive.i_ext, external_audio=blk)
        if m1_listen_inhib > 0.0:
            drive.i_ext[graph.regions.motor_cortex_m1] -= float(m1_listen_inhib)
        if step_plasticity:
            if rust_backend is not None:
                rust_backend.boost_acetylcholine(salience)
            else:
                rstdp.boost_acetylcholine(salience)
        if rust_backend is not None:
            blk_sp, _, _, sim_delta = rust_backend.step_substeps(
                drive.speed_steps, drive.i_ext, apply_plasticity=step_plasticity
            )
            drive.sim_time_ms += sim_delta
            trial_spikes.add_(blk_sp)
            a1_spikes += float(blk_sp[graph.regions.auditory_cortex_a1].sum().item())
            wern_spikes += float(blk_sp[graph.regions.wernicke_area].sum().item())
            arc_spikes += float(blk_sp[graph.regions.arcuate_fasciculus].sum().item())
            broca_spikes += float(blk_sp[graph.regions.broca_area].sum().item())
            if viz_server is not None:
                viz_server.publish_step(
                    blk_sp,
                    sim_time_ms=drive.sim_time_ms,
                    vocal_state=vocal_tract.state,
                    dopamine=rstdp.dopamine,
                    acetylcholine=rstdp.acetylcholine,
                    seizure_risk=gaba.seizure_risk,
                    question=question,
                    answer="(escuchando...)",
                    epoch=epoch_idx,
                )
        else:
            if q_viz_sp is not None:
                q_viz_sp.zero_()
            for _ in range(drive.speed_steps):
                sp = _step()
                sp_f = sp.to(dtype=torch.float32)
                trial_spikes.add_(sp_f)
                if q_viz_sp is not None:
                    q_viz_sp.add_(sp_f)
                a1_spikes += float(sp[graph.regions.auditory_cortex_a1].sum().item())
                wern_spikes += float(sp[graph.regions.wernicke_area].sum().item())
                arc_spikes += float(sp[graph.regions.arcuate_fasciculus].sum().item())
                broca_spikes += float(sp[graph.regions.broca_area].sum().item())
            if viz_server is not None and q_viz_sp is not None:
                viz_server.publish_step(
                    q_viz_sp,
                    sim_time_ms=drive.sim_time_ms,
                    vocal_state=vocal_tract.state,
                    dopamine=rstdp.dopamine,
                    acetylcholine=rstdp.acetylcholine,
                    seizure_risk=gaba.seizure_risk,
                    question=question,
                    answer="(escuchando...)",
                    epoch=epoch_idx,
                )

    if q_cochlea_cache is not None:
        cochlea.filterbank.states[:] = q_cochlea_cache.end_fb_states
        cochlea.prev_compressed[:] = q_cochlea_cache.end_prev_compressed
        cochlea.last_band_energy[:] = q_cochlea_cache.end_last_band_energy

    q_sec = max(1e-4, (q_blocks * block_dt_ms) / 1000.0)
    a1_hz = a1_spikes / (max(1, graph.regions.auditory_cortex_a1.stop - graph.regions.auditory_cortex_a1.start) * q_sec)
    wern_hz = wern_spikes / (max(1, graph.regions.wernicke_area.stop - graph.regions.wernicke_area.start) * q_sec)
    arc_hz = arc_spikes / (max(1, graph.regions.arcuate_fasciculus.stop - graph.regions.arcuate_fasciculus.start) * q_sec)
    broca_hz = broca_spikes / (max(1, graph.regions.broca_area.stop - graph.regions.broca_area.start) * q_sec)

    # --- FASE 2: VOCALIZACIÓN LIBRE (ZERO corrientes forzadas en M1) Y REFUERZO ---
    if m1_turn_theta_scale < 1.0 or m1_turn_theta_max < lif.cfg.theta_max:
        if rust_backend is not None:
            rust_backend.relax_region_adaptation(
                graph.regions.motor_cortex_m1,
                scale=m1_turn_theta_scale,
                max_theta=m1_turn_theta_max,
            )
        else:
            lif.relax_region_adaptation(
                graph.regions.motor_cortex_m1,
                scale=m1_turn_theta_scale,
                max_theta=m1_turn_theta_max,
            )
    if phonological_loop_replay and clean_repeat_reset:
        if rust_backend is not None:
            rust_backend.sync_to_python()
        broca_full_mask = _get_all_broca_mask(graph)
        for reg in (
            graph.regions.cochlea_input,
            graph.regions.auditory_cortex_a1,
            graph.regions.wernicke_area,
            graph.regions.arcuate_fasciculus,
            graph.regions.broca_area,
            graph.regions.motor_cortex_m1,
        ):
            lif.v[reg] = 0.0
            lif.i_syn[reg] = 0.0
            lif.refrac_ms[reg] = 0.0
            lif.spikes[reg] = False
            lif.rate_hz[reg] = lif.cfg.target_rate_hz
            if reg in (graph.regions.broca_area, graph.regions.motor_cortex_m1):
                lif.theta_adapt[reg] = 0.0
            elif sensory_theta_ref is not None and sensory_theta_ref.numel() == graph.num_neurons:
                lif.theta_adapt[reg].copy_(
                    sensory_theta_ref[reg].to(device=lif.theta_adapt.device, dtype=lif.theta_adapt.dtype)
                )
        if broca_full_mask.any():
            lif.v[broca_full_mask] = 0.0
            lif.i_syn[broca_full_mask] = 0.0
            lif.refrac_ms[broca_full_mask] = 0.0
            lif.spikes[broca_full_mask] = False
            lif.rate_hz[broca_full_mask] = lif.cfg.target_rate_hz
            lif.theta_adapt[broca_full_mask] = 0.0
        lif.reset_kwta_trace()
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)
    if ref_mfcc_pair is not None:
        tgt_mfcc, tgt_dmfcc = ref_mfcc_pair
    else:
        tgt_mfcc, tgt_dmfcc, _ = extract_cochleagram_mfcc(c_target)
    c_self_frames: List[np.ndarray] = []
    voicings: List[float] = []
    aspirations: List[float] = []
    prev_self_mfcc: Optional[np.ndarray] = None
    m1_spikes = 0.0
    broca_resp_spikes = 0.0
    block_spikes = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
    fly_s, fly_e = graph.regions.drosophila_core.start, graph.regions.drosophila_core.stop
    dros_higher = slice(fly_s + int(0.66 * (fly_e - fly_s)), fly_e)
    broca_stages = graph.get_broca_stage_slices(8)
    synfire_active = bool(
        isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("broca_synfire_clock")
    )
    n_replay_stages = 8 if synfire_active else 12
    all_broca_stages = _get_all_broca_exc_stages(graph, num_stages=n_replay_stages) if phonological_loop_replay else []
    all_broca_mask = (
        torch.cat(all_broca_stages, dim=0)
        if all_broca_stages
        else torch.empty(0, dtype=torch.long, device=graph.device)
    )
    m1_slice = graph.regions.motor_cortex_m1
    num_motor = max(0, m1_slice.stop - m1_slice.start)
    bm_full_mask = graph.broca_to_m1_mask() if (use_vector_motor_da or use_eprop_motor) else None

    sub_m1_slices: List[np.ndarray] = []
    if use_eprop_motor and num_motor > 0:
        _pool_sz = max(1, num_motor // 6)
        _rel = np.arange(num_motor, dtype=np.int64)
        _p = np.clip(_rel // _pool_sz, 0, 5)
        _ps = _p * _pool_sz
        _pe = np.where(_p == 5, num_motor, np.minimum((_p + 1) * _pool_sz, num_motor))
        _pm = (_ps + _pe) // 2
        _sub_idx = _p * 2 + (_rel >= _pm).astype(np.int64)
        for _s in range(12):
            sub_m1_slices.append(np.nonzero(_sub_idx == _s)[0])
    eprop_pre_elig = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
    m1_sub_hz = np.zeros(12, dtype=np.float32)
    eprop_decay_e = float(math.exp(-block_dt_ms / max(1.0, float(eprop_tau_ms))))
    eprop_trace_gain = (1.0 - eprop_decay_e) * 4.0
    eprop_decay_m = float(math.exp(-block_dt_ms / 10.0))
    inv_dt_ms_to_hz = 1000.0 / max(1e-3, block_dt_ms)

    win_blocks = max(1, int(round(40.0 / max(1e-3, block_dt_ms))))
    win_broca_spikes = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
    win_act_v: List[float] = []
    win_act_f0: List[float] = []
    win_act_f1: List[float] = []
    win_act_f2: List[float] = []
    win_act_f3: List[float] = []
    win_act_asp: List[float] = []
    win_act_ff: List[float] = []
    win_tgt_idx: List[int] = []

    sf_meta = (
        graph.connectome_trace.get("broca_synfire_clock", {})
        if isinstance(graph.connectome_trace, dict)
        else {}
    )
    is_topo_synfire = bool(
        synfire_active
        and (getattr(drive.lif, "kwta_num_groups", 1) > 1)
        and isinstance(sf_meta, dict)
        and sf_meta.get("wire_topographic_arcuate")
    )
    coch_replay_gain = 1.05 if is_topo_synfire else 0.65

    for b in range(a_blocks):
        drive.i_ext.zero_()  # Sin guía: ZERO corrientes forzadas en M1
        if phonological_loop_replay:
            # Bucle fonológico: re-alimenta la huella ecoica auditiva y secuencia todas las cohortes de Broca
            if q_cochlea_cache is not None:
                qb = min(b, int(q_cochlea_cache.currents.shape[0]) - 1)
                drive.i_ext[graph.regions.cochlea_input] += coch_replay_gain * q_cochlea_cache.currents[qb]
            st_idx = min(len(all_broca_stages) - 1, int((len(all_broca_stages) * b) / max(1, a_blocks)))
            drive.i_ext[dros_higher] += 0.08
            if synfire_active:
                use_grouped = getattr(drive.lif, "kwta_num_groups", 1) > 1
                if use_grouped:
                    if is_topo_synfire:
                        if all_broca_mask.numel() > 0:
                            drive.i_ext[all_broca_mask] -= 2.50
                        if all_broca_stages[st_idx].numel() > 0:
                            drive.i_ext[all_broca_stages[st_idx]] += 2.72
                    elif all_broca_stages[st_idx].numel() > 0:
                        drive.i_ext[all_broca_stages[st_idx]] += 0.36
                else:
                    if all_broca_mask.numel() > 0:
                        drive.i_ext[all_broca_mask] -= 0.08
                    if all_broca_stages[st_idx].numel() > 0:
                        drive.i_ext[all_broca_stages[st_idx]] += 0.68
            else:
                if all_broca_mask.numel() > 0:
                    drive.i_ext[all_broca_mask] -= 0.35
                if all_broca_stages[st_idx].numel() > 0:
                    drive.i_ext[all_broca_stages[st_idx]] += 0.77
        elif premotor_sequence_pacing:
            stage_idx = min(7, int((8 * b) / max(1, a_blocks)))
            drive.i_ext[dros_higher] += 0.08
            drive.i_ext[broca_stages[stage_idx]] += 0.26
        elif b * block_dt_ms < 40.0:
            drive.i_ext[dros_higher] += 0.08
            drive.i_ext[broca_stages[0]] += 0.20

        if motor_targets is not None and alpha_guide > 1e-6 and num_motor > 0:
            mi = min(b, len(motor_targets["voicing"]) - 1)
            if use_eprop_motor:
                tgt_guide_12 = oracle_params_to_subpool_hz(
                    tgt_v=float(motor_targets["voicing"][mi]),
                    tgt_f0=float(motor_targets["f0_hz"][mi]),
                    tgt_f1=float(motor_targets["f1_hz"][mi]),
                    tgt_f2=float(motor_targets["f2_hz"][mi]),
                    tgt_f3=float(motor_targets["f3_hz"][mi]),
                    tgt_asp=float(motor_targets["aspiration"][mi]),
                    tgt_ff=float(motor_targets["fric_freq_hz"][mi]),
                )
                g_cur = np.zeros(num_motor, dtype=np.float32)
                for _s in range(12):
                    _idxs = sub_m1_slices[_s]
                    if _idxs.size > 0:
                        g_cur[_idxs] = float(alpha_guide) * ((tgt_guide_12[_s] - 20.0) / 25.0)
                drive.i_ext[m1_slice] += torch.from_numpy(g_cur).to(device=graph.device)
            else:
                drive.i_ext[m1_slice] += _compute_m1_guide_current(
                    num_motor=num_motor,
                    tgt_v=float(motor_targets["voicing"][mi]),
                    tgt_f0=float(motor_targets["f0_hz"][mi]),
                    tgt_f1=float(motor_targets["f1_hz"][mi]),
                    tgt_f2=float(motor_targets["f2_hz"][mi]),
                    tgt_f3=float(motor_targets["f3_hz"][mi]),
                    tgt_asp=float(motor_targets["aspiration"][mi]),
                    tgt_ff=float(motor_targets["fric_freq_hz"][mi]),
                    alpha_guide=alpha_guide,
                    device=graph.device,
                )

        if rust_backend is not None:
            blk_sp, _, _, sim_delta = rust_backend.step_substeps(
                drive.speed_steps, drive.i_ext, apply_plasticity=step_plasticity
            )
            drive.sim_time_ms += sim_delta
            block_spikes.copy_(blk_sp)
            trial_spikes.add_(block_spikes)
            m1_spikes += float(block_spikes[m1_slice].sum().item())
            broca_resp_spikes += float(block_spikes[graph.regions.broca_area].sum().item())
        else:
            block_spikes.zero_()
            for _ in range(drive.speed_steps):
                sp = _step()
                block_spikes.add_(sp.to(dtype=torch.float32))
                m1_spikes += float(sp[m1_slice].sum().item())
            trial_spikes.add_(block_spikes)
            broca_resp_spikes += float(block_spikes[graph.regions.broca_area].sum().item())

        vocal_audio, v_state = vocal_tract.step(
            block_spikes,
            dt_ms=block_dt_ms,
            cpg_spikes=block_spikes[graph.regions.drosophila_core],
            enqueue_speaker=preview_audio,
        )
        voicings.append(v_state.voicing)
        aspirations.append(v_state.aspiration)
        if audio_out is not None:
            audio_out.append(np.asarray(vocal_audio, dtype=np.float32).copy())

        # Retroalimentación auditiva propia (efference monitoring vía cóclea)
        drive.i_ext.zero_()
        self_bands, _ = cochlea.step(
            block_dt_ms, drive.sim_time_ms, drive.i_ext, external_audio=vocal_audio
        )
        c_self_frames.append(self_bands)

        if apply_plasticity and use_eprop_motor and motor_targets is not None and bm_full_mask is not None and num_motor > 0:
            eprop_pre_elig.mul_(eprop_decay_e).add_(block_spikes, alpha=eprop_trace_gain)
            m1_sp_np = block_spikes[m1_slice].detach().cpu().numpy()
            for _s in range(12):
                _idxs = sub_m1_slices[_s]
                if _idxs.size > 0:
                    inst_hz = float(m1_sp_np[_idxs].sum()) * inv_dt_ms_to_hz / float(_idxs.size)
                    m1_sub_hz[_s] = m1_sub_hz[_s] * eprop_decay_m + (1.0 - eprop_decay_m) * inst_hz
            mi = min(b, len(motor_targets["voicing"]) - 1)
            tgt_sub_hz = oracle_params_to_subpool_hz(
                tgt_v=float(motor_targets["voicing"][mi]),
                tgt_f0=float(motor_targets["f0_hz"][mi]),
                tgt_f1=float(motor_targets["f1_hz"][mi]),
                tgt_f2=float(motor_targets["f2_hz"][mi]),
                tgt_f3=float(motor_targets["f3_hz"][mi]),
                tgt_asp=float(motor_targets["aspiration"][mi]),
                tgt_ff=float(motor_targets["fric_freq_hz"][mi]),
            )
            tgt_norm = tgt_sub_hz / 50.0
            act_norm = m1_sub_hz / 50.0
            if rust_backend is not None:
                rust_backend.apply_eprop_motor_delta(
                    bm_full_mask,
                    tgt_norm,
                    act_norm,
                    eprop_pre_elig,
                    m1_slice.start,
                    m1_slice.stop,
                    eta=eprop_eta,
                )
            else:
                rstdp.apply_eprop_motor_delta(
                    graph,
                    bm_full_mask,
                    torch.from_numpy(tgt_norm),
                    torch.from_numpy(act_norm),
                    eprop_pre_elig,
                    m1_slice.start,
                    m1_slice.stop,
                    eta=eprop_eta,
                )
        elif step_plasticity and use_vector_motor_da and motor_targets is not None and bm_full_mask is not None:
            win_broca_spikes.add_(block_spikes)
            win_act_v.append(v_state.voicing)
            win_act_f0.append(v_state.f0_hz)
            win_act_f1.append(v_state.f1_hz)
            win_act_f2.append(v_state.f2_hz)
            win_act_f3.append(v_state.f3_hz)
            win_act_asp.append(v_state.aspiration)
            win_act_ff.append(v_state.fric_freq_hz)
            win_tgt_idx.append(min(b, len(motor_targets["voicing"]) - 1))

            if ((b + 1) % win_blocks == 0) or (b == a_blocks - 1):
                t_v = float(np.mean(motor_targets["voicing"][win_tgt_idx]))
                t_f0 = float(np.mean(motor_targets["f0_hz"][win_tgt_idx]))
                t_f1 = float(np.mean(motor_targets["f1_hz"][win_tgt_idx]))
                t_f2 = float(np.mean(motor_targets["f2_hz"][win_tgt_idx]))
                t_f3 = float(np.mean(motor_targets["f3_hz"][win_tgt_idx]))
                t_asp = float(np.mean(motor_targets["aspiration"][win_tgt_idx]))
                t_ff = float(np.mean(motor_targets["fric_freq_hz"][win_tgt_idx]))

                a_v = float(np.mean(win_act_v))
                a_f0 = float(np.mean(win_act_f0))
                a_f1 = float(np.mean(win_act_f1))
                a_f2 = float(np.mean(win_act_f2))
                a_f3 = float(np.mean(win_act_f3))
                a_asp = float(np.mean(win_act_asp))
                a_ff = float(np.mean(win_act_ff))

                v_gate = 1.0 if (t_v > 0.08 or a_v > 0.08) else 0.0
                e0 = float(np.clip((t_v - a_v) / 0.28, -1.0, 1.0))
                e1 = v_gate * float(np.clip((t_f0 - a_f0) / 40.0, -1.0, 1.0))
                e2 = v_gate * float(np.clip((t_f1 - a_f1) / 180.0, -1.0, 1.0))
                e3 = v_gate * float(np.clip((t_f2 - a_f2) / 420.0, -1.0, 1.0))
                e4 = v_gate * float(np.clip((t_f3 - a_f3) / 350.0, -1.0, 1.0))
                e5 = float(np.clip((t_asp - a_asp) / 0.25, -1.0, 1.0))
                fric_locus_r = (1.0 if (t_asp > 0.04 or a_asp > 0.04) else 0.0) * float(
                    np.clip((t_ff - a_ff) / 1400.0, -1.0, 1.0)
                ) * float(vector_da_gain)

                pool_rew = torch.tensor(
                    [e0, e1, e2, e3, e4, e5], dtype=torch.float32, device=graph.device
                ) * float(vector_da_gain)
                pre_act_win = (win_broca_spikes / max(1.0, len(win_tgt_idx) * 0.45)).clamp(0.0, 1.0)
                if rust_backend is not None:
                    rust_backend.apply_motor_pool_vector_reward(
                        bm_full_mask,
                        pool_rew,
                        pre_act_win,
                        m1_slice.start,
                        m1_slice.stop,
                        effective_steps=4.0,
                        fric_locus_reward=fric_locus_r,
                    )
                else:
                    rstdp.apply_motor_pool_vector_reward(
                        graph,
                        bm_full_mask,
                        pool_rew,
                        pre_act_win,
                        m1_slice.start,
                        m1_slice.stop,
                        effective_steps=4.0,
                        fric_locus_reward=fric_locus_r,
                    )
                win_broca_spikes.zero_()
                win_act_v.clear()
                win_act_f0.clear()
                win_act_f1.clear()
                win_act_f2.clear()
                win_act_f3.clear()
                win_act_asp.clear()
                win_act_ff.clear()
                win_tgt_idx.clear()

        self_mfcc_b = compute_frame_mfcc(self_bands)
        self_dmfcc_b = (
            (self_mfcc_b - prev_self_mfcc) if prev_self_mfcc is not None else np.zeros_like(self_mfcc_b)
        )
        prev_self_mfcc = self_mfcc_b
        nm_t = float(np.linalg.norm(tgt_mfcc[b]))
        nm_s = float(np.linalg.norm(self_mfcc_b))
        cos_m = (
            float(np.clip(np.dot(tgt_mfcc[b], self_mfcc_b) / (nm_t * nm_s), 0.0, 1.0))
            if (nm_t > 1e-6 and nm_s > 1e-6)
            else 0.0
        )
        nd_t = float(np.linalg.norm(tgt_dmfcc[b]))
        nd_s = float(np.linalg.norm(self_dmfcc_b))
        cos_d = (
            float(np.clip(np.dot(tgt_dmfcc[b], self_dmfcc_b) / (nd_t * nd_s), 0.0, 1.0))
            if (nd_t > 1e-6 and nd_s > 1e-6)
            else 0.0
        )
        frame_sim = 0.55 * cos_m + 0.45 * cos_d
        frame_adv = frame_sim - drive.rolling_baseline
        if step_plasticity and (v_state.voicing >= 0.02 or v_state.aspiration >= 0.05):
            if frame_adv > 0.0:
                rew = float(np.clip(0.8 * frame_adv, 0.0, 0.25))
            elif frame_adv < -0.04 and not (use_vector_motor_da and alpha_guide > 1e-6):
                rew = float(np.clip(0.8 * frame_adv, -0.15, 0.0))
            else:
                rew = 0.0
            if rew != 0.0:
                if rust_backend is not None:
                    rust_backend.inject_reward(rew)
                else:
                    rstdp.inject_reward(rew)
        if viz_server is not None:
            viz_server.publish_step(
                block_spikes,
                sim_time_ms=drive.sim_time_ms,
                vocal_state=v_state,
                dopamine=rstdp.dopamine,
                acetylcholine=rstdp.acetylcholine,
                seizure_risk=gaba.seizure_risk,
                question=question,
                answer=answer,
                epoch=epoch_idx,
            )

    a_sec = max(1e-4, (a_blocks * block_dt_ms) / 1000.0)
    m1_hz = m1_spikes / (max(1, graph.regions.motor_cortex_m1.stop - graph.regions.motor_cortex_m1.start) * a_sec)
    broca_resp_hz = broca_resp_spikes / (
        max(1, graph.regions.broca_area.stop - graph.regions.broca_area.start) * a_sec
    )
    broca_active_hz = max(broca_hz, broca_resp_hz)

    # --- FASE 3: RECOMPENSA SEPARADA (MOTORA ANTI-MUTISMO vs. ACÚSTICA MFCC+ΔMFCC) + R-STDP ---
    c_self = np.asarray(c_self_frames, dtype=np.float32)
    similarity, sim_details = compute_mfcc_delta_similarity(c_target, c_self)
    advantage = similarity - drive.rolling_baseline
    mean_voicing = float(np.mean(voicings)) if voicings else 0.0
    mean_aspiration = float(np.mean(aspirations)) if aspirations else 0.0
    has_vocal_output = (mean_voicing >= 0.02) or (mean_aspiration >= 0.04)
    min_neg_da = (0.0 if alpha_guide > 1e-6 else -0.05) if use_vector_motor_da else -0.25
    allow_neg_da = ((mean_voicing >= 0.04) and (min_neg_da < 0.0)) if use_vector_motor_da else has_vocal_output
    if has_vocal_output:
        if advantage > 0.0:
            da_delta = float(np.clip(2.5 * advantage, 0.0, 0.85))
        elif advantage < -0.04 and allow_neg_da:
            da_delta = float(np.clip(2.5 * advantage, min_neg_da, 0.0))
        else:
            da_delta = 0.0
    else:
        da_delta = 0.0

    da_motor_applied = 0.0
    if (not use_eprop_motor) and broca_active_hz > 10.0 and (m1_hz < 6.0 or not has_vocal_output):
        da_motor_applied = float(da_motor_reward)

    if step_plasticity:
        if da_motor_applied > 0.0:
            pre_act = (trial_spikes / max(1.0, (q_sec + a_sec) * 15.0)).clamp(0.0, 1.0)
            bm_exc_mask = graph.broca_to_m1_exc_mask()
            if rust_backend is not None:
                rust_backend.apply_tract_motor_reward(
                    bm_exc_mask, pre_act, da_motor=da_motor_applied, effective_steps=12.0
                )
            else:
                rstdp.apply_tract_motor_reward(
                    graph, bm_exc_mask, pre_act, da_motor=da_motor_applied, effective_steps=12.0
                )
        if rust_backend is not None:
            if da_delta != 0.0:
                rust_backend.inject_reward(da_delta)
            if similarity > 0.45:
                rust_backend.protect_active_synapses_ltd(elig_thresh=1e-4, scale=0.5)
            rust_backend.rstdp_step_only()
        else:
            if da_delta != 0.0:
                rstdp.inject_reward(da_delta)
            if similarity > 0.45:
                rstdp.protect_active_synapses_ltd(graph, elig_thresh=1e-4, scale=0.5)
            rstdp.step(graph, lif.spikes)

        if drive.chunk_count % drive.prune_every == 0:
            if rust_backend is not None:
                rust_backend.sync_to_python()
            _, new_elig = graph.prune_weak_synapses(
                min_weight=drive.prune_min_weight,
                eligibility=rstdp.eligibility,
                protected_mask=graph.broca_to_m1_mask(),
            )
            if new_elig is not None:
                rstdp.eligibility = new_elig
            rstdp.rebuild_edge_masks(graph)
            rstdp.set_motor_weight_floor(graph, motor_min_exc_weight)
            if rust_backend is not None:
                rust_backend.sync_from_python()

    if apply_plasticity:
        drive.rolling_baseline = 0.94 * drive.rolling_baseline + 0.06 * similarity

    if viz_server is not None:
        ev = "dopamine_burst" if da_delta > 0.08 else ("dopamine_dip" if da_delta < -0.05 else "")
        viz_server.publish_step(
            block_spikes,
            sim_time_ms=drive.sim_time_ms,
            vocal_state=vocal_tract.state,
            dopamine=rstdp.dopamine,
            acetylcholine=rstdp.acetylcholine,
            seizure_risk=gaba.seizure_risk,
            question=question,
            answer=answer,
            similarity=similarity,
            epoch=epoch_idx,
            event=ev,
        )

    return QAPairMetrics(
        question=question,
        answer=answer,
        a1_hz=a1_hz,
        wernicke_hz=wern_hz,
        arcuate_hz=arc_hz,
        broca_hz=broca_hz,
        m1_hz=m1_hz,
        mean_voicing=mean_voicing,
        similarity=similarity,
        rolling_baseline=drive.rolling_baseline,
        advantage=advantage,
        da_delta=da_delta,
        seizure_risk=gaba.seizure_risk,
        da_motor=da_motor_applied,
        broca_resp_hz=broca_resp_hz,
        mfcc_sim=sim_details["mfcc_sim"],
        delta_sim=sim_details["delta_sim"],
        env_sim=sim_details["env_sim"],
        var_penalty=sim_details["var_penalty"],
        mean_aspiration=mean_aspiration,
    )


@torch.no_grad()
def export_eval_vocalizations(
    export_dir: pathlib.Path,
    drive: ImitationDrive,
    wavs: Dict[str, np.ndarray],
    ref_cochleagrams: Dict[str, np.ndarray],
    questions: List[str] = EVAL_EXPORT_QUESTIONS,
    rust_backend: Optional[RustSNNBackend] = None,
    q_cochlea_cache: Optional[Dict[str, CachedQuestionCochlea]] = None,
    premotor_sequence_pacing: bool = False,
    phonological_loop_replay: bool = False,
    plain_repeat_names: bool = False,
    clean_repeat_reset: bool = False,
    sensory_theta_ref: Optional[torch.Tensor] = None,
) -> List[Dict[str, object]]:
    """Evalúa sin plasticidad (alpha_guide=0.0) y exporta el audio real de VocalTractSynthesizer."""
    export_dir.mkdir(parents=True, exist_ok=True)
    qa_map = dict(DEFAULT_QA_CURRICULUM + CHEMISTRY_QA_CURRICULUM + REPEAT_QA_CURRICULUM)
    results: List[Dict[str, object]] = []

    for q_txt in questions:
        a_txt = qa_map[q_txt]
        audio_chunks: List[np.ndarray] = []
        metrics = run_qa_pair(
            drive=drive,
            question=q_txt,
            answer=a_txt,
            q_samples=wavs[f"q:{q_txt}"],
            c_target=ref_cochleagrams[a_txt],
            preview_audio=False,
            apply_plasticity=False,
            audio_out=audio_chunks,
            rust_backend=rust_backend,
            q_cochlea_cache=q_cochlea_cache.get(q_txt) if q_cochlea_cache is not None else None,
            premotor_sequence_pacing=premotor_sequence_pacing,
            alpha_guide=0.0,
            phonological_loop_replay=phonological_loop_replay,
            clean_repeat_reset=clean_repeat_reset,
            sensory_theta_ref=sensory_theta_ref,
        )
        waveform = (
            np.concatenate(audio_chunks).astype(np.float32)
            if audio_chunks
            else np.zeros(1, dtype=np.float32)
        )
        if q_txt == a_txt:
            wav_name = f"{_slugify(a_txt)}.wav" if plain_repeat_names else f"repeat_test_{_slugify(a_txt)}.wav"
        else:
            wav_name = f"{_slugify(q_txt)}_resp_{_slugify(a_txt)}.wav"
        wav_path = export_dir / wav_name
        wavfile.write(
            wav_path,
            TARGET_SAMPLE_RATE,
            np.clip(waveform * 32767.0, -32767.0, 32767.0).astype(np.int16),
        )
        rms = float(np.sqrt(np.mean(waveform ** 2)))
        peak = float(np.max(np.abs(waveform)))
        duration_sec = float(waveform.size / TARGET_SAMPLE_RATE)
        print(
            f"[Eval Export] Q=\"{q_txt}\" -> A=\"{a_txt}\" | M1={metrics.m1_hz:.1f}Hz | "
            f"Voicing={metrics.mean_voicing:.3f} | Sim={metrics.similarity * 100:.1f}% "
            f"(MFCC={metrics.mfcc_sim * 100:.1f}% dMFCC={metrics.delta_sim * 100:.1f}% VarP={metrics.var_penalty:.2f}) | "
            f"RMS={rms:.4f} | WAV={wav_path}",
            flush=True,
        )
        results.append(
            {
                "question": q_txt,
                "expected_answer": a_txt,
                "wav_file": str(wav_path),
                "duration_sec": round(duration_sec, 4),
                "rms": round(rms, 6),
                "peak": round(peak, 6),
                "m1_hz": round(metrics.m1_hz, 3),
                "mean_voicing": round(metrics.mean_voicing, 5),
                "mean_aspiration": round(metrics.mean_aspiration, 5),
                "similarity": round(metrics.similarity, 5),
                "mfcc_sim": round(metrics.mfcc_sim, 5),
                "delta_sim": round(metrics.delta_sim, 5),
                "env_sim": round(metrics.env_sim, 5),
                "var_penalty": round(metrics.var_penalty, 5),
                "a1_hz": round(metrics.a1_hz, 3),
                "wernicke_hz": round(metrics.wernicke_hz, 3),
                "arcuate_hz": round(metrics.arcuate_hz, 3),
                "broca_hz": round(metrics.broca_hz, 3),
                "seizure_risk": round(metrics.seizure_risk, 5),
            }
        )

    (export_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


def _save_qa_checkpoint(
    path: pathlib.Path,
    drive: ImitationDrive,
    passphrase: str,
    baseline_weights: torch.Tensor,
    epochs_done: int,
    best_sim_media: Optional[float] = None,
    broca_wm_boosted: bool = False,
    curriculum_name: str = "mixed",
) -> None:
    trace = dict(drive.graph.connectome_trace)
    qa_info = {
        "cycles": drive.chunk_count,
        "epochs_completed": epochs_done,
        "rolling_baseline": round(drive.rolling_baseline, 5),
        "sim_time_ms": round(drive.sim_time_ms, 2),
        "cortico_motor_boosted": True,
        "broca_wm_boosted": bool(broca_wm_boosted),
        "learning_rate": round(float(drive.rstdp.cfg.learning_rate), 7),
        "max_incoming_exc": round(float(drive.rstdp.cfg.max_incoming_exc), 3),
        "similarity_metric": "mfcc_delta_v1",
        "curriculum": str(curriculum_name),
    }
    if best_sim_media is not None:
        qa_info["best_sim_media"] = round(float(best_sim_media), 5)
    trace["qa_vocal_training"] = qa_info
    save_encrypted_checkpoint(
        path=path,
        graph=drive.graph,
        lif=drive.lif,
        rstdp=drive.rstdp,
        sim_time_ms=drive.sim_time_ms,
        passphrase=passphrase,
        baseline_weights=baseline_weights,
        connectome_trace=trace,
    )


def run_attach_live_training(args: argparse.Namespace) -> None:
    """Attach a live training curriculum directly onto a running `brain_daemon.py` instance."""
    from brain_daemon import BrainDaemonClient

    client = BrainDaemonClient(host=str(args.live_host), port=int(args.live_port))
    st = client.status()
    regs = st["regions"]
    n_total = int(st["num_neurons"])
    dt_ms = float(args.dt)
    substeps = max(1, int(args.speed_steps))
    block_dt_ms = dt_ms * substeps

    s_coch = slice(*regs["cochlea_input"])
    s_m1 = slice(*regs["motor_cortex_m1"])
    n_coch = s_coch.stop - s_coch.start
    num_motor = s_m1.stop - s_m1.start

    is_repeat_mode = args.curriculum == "repeat"
    if args.curriculum == "math":
        curriculum = DEFAULT_QA_CURRICULUM
    elif is_repeat_mode:
        curriculum = REPEAT_QA_CURRICULUM
    else:
        curriculum = MIXED_QA_CURRICULUM

    wavs = ensure_qa_wavs(curriculum, args.wav_dir)
    cochlea = CochleaTransducer(s_coch, device=torch.device("cpu"), use_mic=False)
    vocal_tract = VocalTractSynthesizer(
        s_m1, sample_rate=TARGET_SAMPLE_RATE, dt_ms=block_dt_ms, use_speaker=False
    )
    unique_answers = list(dict.fromkeys(a_txt for _, a_txt in curriculum))
    unique_questions = list(dict.fromkeys(q_txt for q_txt, _ in curriculum))
    ref_cochleagrams = {
        a_txt: extract_reference_cochleagram(
            wavs[f"a:{a_txt}"], num_cochlea=n_coch, block_dt_ms=block_dt_ms, device=torch.device("cpu")
        )
        for a_txt in unique_answers
    }
    ref_mfcc_cache = {a_txt: extract_cochleagram_mfcc(c_tgt)[:2] for a_txt, c_tgt in ref_cochleagrams.items()}
    ref_motor_targets = (
        {
            a_txt: extract_oracle_motor_trajectory(wavs[f"a:{a_txt}"], sample_rate=TARGET_SAMPLE_RATE, dt_ms=block_dt_ms)
            for a_txt in unique_answers
        }
        if is_repeat_mode
        else {}
    )
    q_cochlea_cache = {
        q_txt: precompute_question_cochlea(
            wavs[f"q:{q_txt}"], num_cochlea=n_coch, block_dt_ms=block_dt_ms, device=torch.device("cpu")
        )
        for q_txt in unique_questions
    }

    use_synfire = is_repeat_mode if getattr(args, "broca_synfire", None) is None else bool(args.broca_synfire)
    use_kwta = is_repeat_mode if getattr(args, "broca_kwta", None) is None else bool(args.broca_kwta)
    synfire_gain_scale = float(getattr(args, "broca_synfire_gain", 1.45))
    kwta_groups = int(max(1, getattr(args, "broca_kwta_groups", 8)))

    client.cmd(
        {
            "cmd": "set_broca_calibration",
            "enable_kwta": use_kwta,
            "k_frac": float(args.broca_kwta_frac),
            "window_ms": float(args.broca_kwta_window),
            "inhib_gain": float(args.broca_kwta_gain),
            "num_groups": kwta_groups,
            "enable_synfire": use_synfire,
            "synfire_gain_scale": synfire_gain_scale,
        }
    )
    if is_repeat_mode:
        client.cmd(
            {
                "cmd": "configure_repeat_plasticity",
                "lr_floor": 0.012,
                "motor_floor": min(float(args.motor_min_exc_weight), 0.015),
                "young_lr_scale": float(args.young_lr_scale),
            }
        )

    rolling_base = 0.12
    best_sim_media = -1.0
    guided_epochs = max(0, int(args.epochs) - int(args.autonomous_tail_epochs)) if is_repeat_mode else 0
    step_spikes = torch.zeros(n_total, dtype=torch.float32)
    win_blocks = max(1, int(round(40.0 / block_dt_ms)))
    use_vector_motor_da = bool(is_repeat_mode and len(ref_motor_targets) > 0)
    broca_all_inhib = 0.0 if (is_repeat_mode and kwta_groups > 1) else (0.12 if is_repeat_mode else 0.0)
    broca_pulse_amp = 0.36 if (is_repeat_mode and kwta_groups > 1) else (0.55 if is_repeat_mode else 0.25)
    last_v_dict: Dict[str, float] = {
        "voicing": 0.0,
        "aspiration": 0.0,
        "f0_hz": 110.0,
        "f1_hz": 500.0,
        "f2_hz": 1400.0,
        "f3_hz": 2550.0,
    }
    print(
        f"[Q&A --attach-live] Conectado a ws://{args.live_host}:{args.live_port} | "
        f"state={st['state']} | {n_total:,} neuronas | curriculum={args.curriculum} | "
        f"k-WTA={'ON' if use_kwta else 'OFF'}(gain={args.broca_kwta_gain:.2f},grp={kwta_groups}) | "
        f"Synfire={synfire_gain_scale:.2f}x",
        flush=True,
    )

    try:
        for epoch in range(1, args.epochs + 1):
            if is_repeat_mode and guided_epochs > 0 and epoch <= guided_epochs:
                alpha_guide = (
                    float(args.alpha_guide_start) * (1.0 - (epoch - 1) / float(guided_epochs - 1))
                    if guided_epochs > 1
                    else float(args.alpha_guide_start)
                )
                alpha_guide = max(0.0, alpha_guide)
            else:
                alpha_guide = 0.0

            ep_sims: List[float] = []
            for q_txt, a_txt in curriculum:
                qc = q_cochlea_cache[q_txt]
                c_target = ref_cochleagrams[a_txt]
                m_tgt = ref_motor_targets.get(a_txt)
                a_blocks = max(1, int(c_target.shape[0]))
                cochlea.filterbank.states.fill(0.0)
                cochlea.prev_compressed.fill(0.0)
                cochlea.last_band_energy.fill(0.0)

                for b in range(int(qc.currents.shape[0])):
                    client.cmd(
                        {
                            "cmd": "step_block",
                            "substeps": substeps,
                            "cochlea_currents": [float(x) for x in qc.currents[b]],
                            "vocal_state": last_v_dict,
                            "m1_inhib": float(args.m1_listen_inhib),
                            "salience": float(qc.saliences[b]),
                            "apply_plasticity": True,
                            "question": q_txt,
                            "answer": "(escuchando en vivo...)",
                            "similarity": rolling_base,
                            "epoch": epoch,
                        }
                    )
                client.cmd(
                    {
                        "cmd": "relax_m1",
                        "scale": float(args.m1_turn_theta_scale),
                        "max_theta": float(args.m1_turn_theta_max),
                    }
                )

                c_self_frames: List[np.ndarray] = []
                voicings: List[float] = []
                broca_resp_spikes = 0.0
                win_broca_exc: Optional[np.ndarray] = None
                win_act_v: List[float] = []
                win_act_f0: List[float] = []
                win_act_f1: List[float] = []
                win_act_f2: List[float] = []
                win_act_f3: List[float] = []
                win_act_asp: List[float] = []
                win_act_ff: List[float] = []
                win_tgt_idx: List[int] = []

                for b in range(a_blocks):
                    st_idx = min(7, int((8 * b) / max(1, a_blocks)))
                    qb = min(b, int(qc.currents.shape[0]) - 1)
                    guide_vec = None
                    if m_tgt is not None and alpha_guide > 1e-6 and num_motor > 0:
                        mi = min(b, len(m_tgt["voicing"]) - 1)
                        g_t = _compute_m1_guide_current(
                            num_motor=num_motor,
                            tgt_v=float(m_tgt["voicing"][mi]),
                            tgt_f0=float(m_tgt["f0_hz"][mi]),
                            tgt_f1=float(m_tgt["f1_hz"][mi]),
                            tgt_f2=float(m_tgt["f2_hz"][mi]),
                            tgt_f3=float(m_tgt["f3_hz"][mi]),
                            tgt_asp=float(m_tgt["aspiration"][mi]),
                            tgt_ff=float(m_tgt["fric_freq_hz"][mi]),
                            alpha_guide=alpha_guide,
                            device=torch.device("cpu"),
                        )
                        guide_vec = [float(x) for x in g_t]

                    res = client.cmd(
                        {
                            "cmd": "step_block",
                            "substeps": substeps,
                            "cochlea_currents": [float(0.65 * x) for x in qc.currents[qb]],
                            "broca_stage": st_idx,
                            "broca_all_inhib": broca_all_inhib,
                            "broca_pulse": broca_pulse_amp if (is_repeat_mode or b * block_dt_ms < 40.0) else 0.0,
                            "m1_guide": guide_vec,
                            "vocal_state": last_v_dict,
                            "apply_plasticity": True,
                            "question": q_txt,
                            "answer": a_txt,
                            "similarity": rolling_base,
                            "epoch": epoch,
                        }
                    )
                    step_spikes.zero_()
                    step_spikes[s_m1] = torch.tensor(res["motor_spikes"], dtype=torch.float32)
                    vocal_audio, v_state = vocal_tract.step(step_spikes, dt_ms=block_dt_ms, enqueue_speaker=False)
                    voicings.append(v_state.voicing)
                    last_v_dict = {
                        "voicing": float(v_state.voicing),
                        "aspiration": float(v_state.aspiration),
                        "f0_hz": float(v_state.f0_hz),
                        "f1_hz": float(v_state.f1_hz),
                        "f2_hz": float(v_state.f2_hz),
                        "f3_hz": float(v_state.f3_hz),
                    }
                    tmp_ext = torch.zeros(n_total, dtype=torch.float32)
                    self_bands, _ = cochlea.step(block_dt_ms, float(res["sim_time_ms"]), tmp_ext, external_audio=vocal_audio)
                    c_self_frames.append(self_bands)

                    b_exc_sp = np.asarray(res.get("broca_exc_spikes", []), dtype=np.float32)
                    broca_resp_spikes += float(res.get("region_spikes", {}).get("broca", float(b_exc_sp.sum())))
                    if use_vector_motor_da and m_tgt is not None and b_exc_sp.size > 0:
                        if win_broca_exc is None:
                            win_broca_exc = np.zeros_like(b_exc_sp)
                        win_broca_exc += b_exc_sp
                        win_act_v.append(v_state.voicing)
                        win_act_f0.append(v_state.f0_hz)
                        win_act_f1.append(v_state.f1_hz)
                        win_act_f2.append(v_state.f2_hz)
                        win_act_f3.append(v_state.f3_hz)
                        win_act_asp.append(v_state.aspiration)
                        win_act_ff.append(v_state.fric_freq_hz)
                        win_tgt_idx.append(min(b, len(m_tgt["voicing"]) - 1))

                        if ((b + 1) % win_blocks == 0) or (b == a_blocks - 1):
                            t_v = float(np.mean(m_tgt["voicing"][win_tgt_idx]))
                            t_f0 = float(np.mean(m_tgt["f0_hz"][win_tgt_idx]))
                            t_f1 = float(np.mean(m_tgt["f1_hz"][win_tgt_idx]))
                            t_f2 = float(np.mean(m_tgt["f2_hz"][win_tgt_idx]))
                            t_f3 = float(np.mean(m_tgt["f3_hz"][win_tgt_idx]))
                            t_asp = float(np.mean(m_tgt["aspiration"][win_tgt_idx]))
                            t_ff = float(np.mean(m_tgt["fric_freq_hz"][win_tgt_idx]))

                            a_v = float(np.mean(win_act_v))
                            a_f0 = float(np.mean(win_act_f0))
                            a_f1 = float(np.mean(win_act_f1))
                            a_f2 = float(np.mean(win_act_f2))
                            a_f3 = float(np.mean(win_act_f3))
                            a_asp = float(np.mean(win_act_asp))
                            a_ff = float(np.mean(win_act_ff))

                            v_gate = 1.0 if (t_v > 0.08 or a_v > 0.08) else 0.0
                            e0 = float(np.clip((t_v - a_v) / 0.28, -1.0, 1.0))
                            e1 = v_gate * float(np.clip((t_f0 - a_f0) / 40.0, -1.0, 1.0))
                            e2 = v_gate * float(np.clip((t_f1 - a_f1) / 180.0, -1.0, 1.0))
                            e3 = v_gate * float(np.clip((t_f2 - a_f2) / 420.0, -1.0, 1.0))
                            e4 = v_gate * float(np.clip((t_f3 - a_f3) / 350.0, -1.0, 1.0))
                            e5 = float(np.clip((t_asp - a_asp) / 0.25, -1.0, 1.0))
                            vg = float(args.vector_da_gain)
                            fric_r = (1.0 if (t_asp > 0.04 or a_asp > 0.04) else 0.0) * float(
                                np.clip((t_ff - a_ff) / 1400.0, -1.0, 1.0)
                            ) * vg
                            pool_rew = [float(x * vg) for x in (e0, e1, e2, e3, e4, e5)]
                            pre_act = np.clip(win_broca_exc / max(1.0, len(win_tgt_idx) * 0.45), 0.0, 1.0)
                            client.cmd(
                                {
                                    "cmd": "apply_vector_reward",
                                    "pool_rewards": pool_rew,
                                    "fric_locus_reward": fric_r,
                                    "broca_exc_activity": [float(x) for x in pre_act],
                                    "effective_steps": 4.0,
                                }
                            )
                            win_broca_exc.fill(0.0)
                            win_act_v.clear()
                            win_act_f0.clear()
                            win_act_f1.clear()
                            win_act_f2.clear()
                            win_act_f3.clear()
                            win_act_asp.clear()
                            win_act_ff.clear()
                            win_tgt_idx.clear()

                c_self = np.asarray(c_self_frames, dtype=np.float32)
                sim, _ = compute_mfcc_delta_similarity(c_target, c_self)
                adv = sim - rolling_base
                mean_voicing = float(np.mean(voicings)) if voicings else 0.0
                da_delta = 0.0
                min_neg_da = -0.12 if use_vector_motor_da else -0.25
                allow_neg_da = (mean_voicing >= 0.04) if use_vector_motor_da else (mean_voicing >= 0.02)
                if mean_voicing >= 0.02:
                    if adv > 0.0:
                        da_delta = float(np.clip(2.5 * adv, 0.0, 0.85))
                    elif adv < -0.04 and allow_neg_da:
                        da_delta = float(np.clip(2.5 * adv, min_neg_da, 0.0))
                    if da_delta != 0.0:
                        client.cmd({"cmd": "inject_reward", "delta": da_delta})
                rolling_base = 0.94 * rolling_base + 0.06 * sim
                client.cmd(
                    {
                        "cmd": "set_label",
                        "question": q_txt,
                        "answer": a_txt,
                        "similarity": sim,
                        "epoch": epoch,
                    }
                )
                ep_sims.append(sim)
                print(
                    f"[LIVE Ep {epoch}/{args.epochs} | Guide={alpha_guide:.2f} | Q=\"{q_txt}\" -> A=\"{a_txt}\"] "
                    f"Sim={sim * 100:5.1f}% Base={rolling_base * 100:5.1f}% DA={da_delta:+.3f} Voic={mean_voicing:.2f}",
                    flush=True,
                )
            ep_sim_media = float(np.mean(ep_sims)) if ep_sims else 0.0
            is_autonomous = alpha_guide <= 1e-6 or guided_epochs == 0
            if is_autonomous and ep_sim_media > best_sim_media:
                best_sim_media = ep_sim_media
                client.cmd({"cmd": "save_copy", "path": str(args.best_checkpoint)})
                print(
                    f"[LIVE Elitismo] Nuevo récord autónomo SimMedia={best_sim_media * 100:.1f}% -> {args.best_checkpoint}",
                    flush=True,
                )
            print(
                f"=== [LIVE] Época {epoch}/{args.epochs} | Guide={alpha_guide:.2f} | "
                f"SimMedia={ep_sim_media * 100:.1f}% | BestAutónomo={max(0.0, best_sim_media) * 100:.1f}% ===",
                flush=True,
            )
    finally:
        client.cmd({"cmd": "save_now"})
        if getattr(args, "checkpoint", None) is not None:
            client.cmd({"cmd": "save_copy", "path": str(args.checkpoint)})
        cochlea.close()
        vocal_tract.close()


@torch.no_grad()
def evaluate_phoneme_bank(
    drive: ImitationDrive,
    phonemes: List[str],
    exc_cols: List[torch.Tensor],
    ref_cochleagrams: Dict[str, np.ndarray],
    rust_backend: Optional[RustSNNBackend] = None,
    sensory_theta_ref: Optional[torch.Tensor] = None,
    duration_ms: float = 144.0,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate all 22 isolated Spanish phoneme columns with plasticity frozen and zero M1 guide."""
    graph = drive.graph
    lif = drive.lif
    gaba = drive.gaba
    cochlea = drive.cochlea
    vocal_tract = drive.vocal_tract
    b_all = _get_all_broca_mask(graph)
    b_exc_all = get_all_broca_exc_indices(graph)
    m1_sl = graph.regions.motor_cortex_m1
    non_bm = ~b_all
    non_bm[m1_sl] = False
    block_dt_ms = drive.dt_ms * drive.speed_steps
    n_frames = max(4, int(round(duration_ms / max(0.5, block_dt_ms))))
    closure_end = max(1, int(round(0.42 * n_frames)))
    off_start = max(closure_end + 4, n_frames - 4) if n_frames >= 8 else n_frames

    per_sim: Dict[str, float] = {}
    for c_idx, sym in enumerate(phonemes):
        col = exc_cols[c_idx]
        mid_c = max(1, int(col.numel()) // 2)
        early_c = col[:mid_c]
        late_c = col[mid_c:] if col.numel() > 1 else col
        kind = SPANISH_PHONEME_SPECS[sym].kind

        cochlea.filterbank.states.fill(0.0)
        cochlea.prev_compressed.fill(0.0)
        cochlea.last_band_energy.fill(0.0)
        vocal_tract.reset_state()
        lif.v.zero_()
        lif.i_syn.zero_()
        lif.refrac_ms.zero_()
        lif.spikes.zero_()
        lif.reset_kwta_trace()
        lif.rate_hz.fill_(lif.cfg.target_rate_hz)
        lif.theta_adapt.zero_()
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

        frames: List[np.ndarray] = []
        audio_chunks: List[np.ndarray] = []
        for b in range(n_frames):
            drive.i_ext.zero_()
            drive.i_ext[non_bm] = -2.0
            drive.i_ext[b_exc_all] = -1.20
            if kind != "silence" and b < off_start:
                if kind in ("plosive", "affricate", "tap"):
                    act_sub = early_c if b < closure_end else late_c
                    drive.i_ext[act_sub] = 0.36
                else:
                    drive.i_ext[col] = 0.30
            if rust_backend is not None:
                blk_sp, _, _, sim_delta = rust_backend.step_substeps(
                    drive.speed_steps, drive.i_ext, apply_plasticity=False
                )
                drive.sim_time_ms += sim_delta
            else:
                blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
                for _ in range(drive.speed_steps):
                    i_syn = graph.propagate_spikes(lif.spikes)
                    sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
                    sp = lif.step(i_syn, i_ext=drive.i_ext, gaba_shunt=sh, ach_gain=1.0)
                    blk_sp.add_(sp.to(dtype=torch.float32))
                    drive.sim_time_ms += drive.dt_ms
            wa, _ = vocal_tract.step(
                blk_sp,
                dt_ms=block_dt_ms,
                cpg_spikes=blk_sp[graph.regions.drosophila_core],
                enqueue_speaker=False,
            )
            audio_chunks.append(wa)
            drive.i_ext.zero_()
            bands, _ = cochlea.step(block_dt_ms, drive.sim_time_ms, drive.i_ext, external_audio=wa)
            frames.append(bands)

        wav_out = np.concatenate(audio_chunks) if audio_chunks else np.zeros(1, dtype=np.float32)
        if kind == "silence":
            rms_out = float(np.sqrt(np.mean(wav_out * wav_out)))
            sim = 1.0 if rms_out < 1e-3 else 0.0
        else:
            sim, _ = compute_mfcc_delta_similarity(
                ref_cochleagrams[sym], np.asarray(frames, dtype=np.float32)
            )
        per_sim[sym] = float(sim)

    mean_sim = float(np.mean(list(per_sim.values()))) if per_sim else 0.0
    return mean_sim, per_sim


@torch.no_grad()
def run_phoneme_bank_training(args: argparse.Namespace) -> None:
    """Stage 1 (--curriculum phonemes): isolate M1 & train 22 orthogonal Broca phoneme columns -> M1 via e-prop."""
    device = torch.device("cpu") if args.device == "auto" else torch.device(args.device)
    src_ckpt = args.checkpoint if (args.resume and args.checkpoint.exists()) else args.init_checkpoint
    if not src_ckpt.exists():
        raise FileNotFoundError(f"No se encontró checkpoint base: {src_ckpt}")

    dt_ms = float(args.dt)
    graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
        src_ckpt, device=device, passphrase=args.passphrase, dt_ms=dt_ms
    )
    saved_sensory_theta = lif.theta_adapt.detach().cpu().clone()

    p_info = configure_broca_phoneme_columns(
        graph, rstdp=rstdp, phonemes=SPANISH_PHONEMES_22, m1_density=1.0, init_weight=0.035, seed=206
    )
    rstdp.cfg.w_max = 3.0
    rstdp.cfg.max_incoming_exc = 120.0
    rstdp.set_motor_weight_floor(graph, 0.0)
    bm_mask = graph.broca_to_m1_mask()
    graph.is_plastic.zero_()
    graph.is_plastic[bm_mask] = True
    rstdp.rebuild_edge_masks(graph)

    print(
        f"[Stage 1 Fonemas] M1 aislado (-{p_info['blocked_non_broca_m1']} sinapsis no-Broca) | "
        f"{p_info['num_phonemes']} columnas Broca ortogonales ({p_info['broca_exc']} exc, {p_info['broca_inh']} inh) | "
        f"Broca->M1={p_info['broca_to_m1']:,} sinapsis | w_max={rstdp.cfg.w_max:.1f} maxInE={rstdp.cfg.max_incoming_exc:.1f}",
        flush=True,
    )

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    block_dt_ms = dt_ms * max(1, int(args.speed_steps))
    vocal_tract = VocalTractSynthesizer(
        graph.regions.motor_cortex_m1,
        sample_rate=TARGET_SAMPLE_RATE,
        tau_muscle_ms=16.0,
        dt_ms=block_dt_ms,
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
    rust_backend: Optional[RustSNNBackend] = None
    if RUST_AVAILABLE and device.type == "cpu" and not args.no_rust:
        rust_backend = RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba, seed=206)
        m1_sl = graph.regions.motor_cortex_m1
        allowed_m1 = _get_all_broca_mask(graph)
        if graph.regions.gaba_safety.stop > graph.regions.gaba_safety.start:
            allowed_m1[graph.regions.gaba_safety] = True
        rust_backend.isolate_motor_inputs(m1_sl.start, m1_sl.stop, allowed_m1)

    b_all = _get_all_broca_mask(graph)
    b_exc_all = get_all_broca_exc_indices(graph)
    m1_sl = graph.regions.motor_cortex_m1
    non_bm = ~b_all
    non_bm[m1_sl] = False
    quiet_mask = ~b_all
    quiet_mask[m1_sl] = False
    q_idx = torch.nonzero(quiet_mask, as_tuple=False).squeeze(1)
    m1_idx = torch.arange(m1_sl.start, m1_sl.stop, device=device, dtype=torch.long)
    if rust_backend is not None:
        rust_backend.set_region_noise_std(q_idx, 0.004)
        rust_backend.set_region_noise_std(b_exc_all, 0.07)
        rust_backend.set_region_noise_std(m1_idx, 0.06)
        rust_backend.configure_region_kwta(b_exc_all, k_frac=12.0 / max(1, int(b_exc_all.numel())), window_ms=20.0, inhib_gain=0.22, num_groups=1)
    else:
        lif.set_region_noise_std(q_idx, 0.004)
        lif.set_region_noise_std(b_exc_all, 0.07)
        lif.set_region_noise_std(m1_idx, 0.06)
        lif.configure_region_kwta(b_exc_all, k_frac=12.0 / max(1, int(b_exc_all.numel())), window_ms=20.0, inhib_gain=0.22, num_groups=1)

    duration_ms = 144.0
    n_frames = max(4, int(round(duration_ms / max(0.5, block_dt_ms))))
    closure_end = max(1, int(round(0.42 * n_frames)))
    off_start = max(closure_end + 4, n_frames - 4) if n_frames >= 8 else n_frames
    n_coch = graph.regions.cochlea_input.stop - graph.regions.cochlea_input.start
    ref_cochs: Dict[str, np.ndarray] = {}
    ref_tgt12: Dict[str, np.ndarray] = {}
    for sym in SPANISH_PHONEMES_22:
        wav_ref, traj = synthesize_phoneme_reference(sym, duration_ms=duration_ms, sample_rate=TARGET_SAMPLE_RATE, dt_ms=block_dt_ms)
        if SPANISH_PHONEME_SPECS[sym].kind == "silence":
            ref_cochs[sym] = np.zeros((n_frames, n_coch), dtype=np.float32)
            ref_tgt12[sym] = np.zeros((n_frames, 12), dtype=np.float32)
        else:
            ref_cochs[sym] = extract_reference_cochleagram(wav_ref, n_coch, block_dt_ms, device)
            t_seq = np.stack(
                [
                    np.zeros(12, dtype=np.float32)
                    if b >= off_start
                    else exact_articulatory_to_12hz(
                        float(traj["voicing"][b]),
                        float(traj["f0_hz"][b]),
                        float(traj["f1_hz"][b]),
                        float(traj["f2_hz"][b]),
                        float(traj["f3_hz"][b]),
                        float(traj["aspiration"][b]),
                        float(traj["fric_freq_hz"][b]),
                    )
                    for b in range(n_frames)
                ],
                axis=0,
            )
            ref_tgt12[sym] = t_seq

    exc_cols = get_broca_phoneme_columns(graph)
    num_motor = m1_sl.stop - m1_sl.start
    pool_sz = max(1, num_motor // 6)
    rel = np.arange(num_motor, dtype=np.int64)
    p_arr = np.clip(rel // pool_sz, 0, 5)
    ps = p_arr * pool_sz
    pe = np.where(p_arr == 5, num_motor, np.minimum((p_arr + 1) * pool_sz, num_motor))
    pm = (ps + pe) // 2
    sub_idx = p_arr * 2 + (rel >= pm).astype(np.int64)
    sub_slices = [np.nonzero(sub_idx == s)[0] for s in range(12)]

    dec_e = float(math.exp(-block_dt_ms / 5.0))
    gain_e = (1.0 - dec_e) * 4.0
    dec_m = float(math.exp(-block_dt_ms / 16.0))
    inv_dt_hz = 1000.0 / max(1e-3, block_dt_ms)

    epochs = max(1, int(args.epochs))
    eta0, eta1 = 0.0045, 0.00025
    best_mean = -1.0
    best_per: Dict[str, float] = {}
    baseline_weights = graph.baseline_weights.clone() if graph.baseline_weights is not None else graph.snapshot_weights()

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        frac = (ep - 1) / float(max(1, epochs - 1))
        eta = eta0 * ((eta1 / eta0) ** frac)
        ag = 0.0
        for c_idx, sym in enumerate(SPANISH_PHONEMES_22):
            col = exc_cols[c_idx]
            mid_c = max(1, int(col.numel()) // 2)
            early_c = col[:mid_c]
            late_c = col[mid_c:] if col.numel() > 1 else col
            kind = SPANISH_PHONEME_SPECS[sym].kind
            t12_seq = ref_tgt12[sym]
            n_rep = 2 if kind in ("plosive", "affricate", "tap") else 1
            for _rep in range(n_rep):
                lif.v.zero_()
                lif.i_syn.zero_()
                lif.refrac_ms.zero_()
                lif.spikes.zero_()
                lif.reset_kwta_trace()
                lif.rate_hz.fill_(lif.cfg.target_rate_hz)
                lif.theta_adapt.copy_(saved_sensory_theta)
                lif.theta_adapt[b_all] = 0.0
                lif.theta_adapt[m1_sl] = 0.0
                gaba.gaba_shunt = 0.0
                gaba.seizure_risk = 0.0
                if rust_backend is not None:
                    rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

                e_pre = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
                m1_hz12 = np.zeros(12, dtype=np.float32)
                for b in range(n_frames):
                    drive.i_ext.zero_()
                    drive.i_ext[non_bm] = -2.0
                    drive.i_ext[b_exc_all] = -1.20
                    if kind != "silence" and b < off_start:
                        if kind in ("plosive", "affricate", "tap"):
                            drive.i_ext[early_c if b < closure_end else late_c] = 0.36
                        else:
                            drive.i_ext[col] = 0.30

                    if rust_backend is not None:
                        blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                        drive.sim_time_ms += sim_delta
                    else:
                        blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
                        for _ in range(drive.speed_steps):
                            i_syn = graph.propagate_spikes(lif.spikes)
                            sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
                            sp = lif.step(i_syn, i_ext=drive.i_ext, gaba_shunt=sh, ach_gain=1.0)
                            blk_sp.add_(sp.to(dtype=torch.float32))
                            drive.sim_time_ms += drive.dt_ms
                    e_pre.mul_(dec_e).add_(blk_sp, alpha=gain_e)
                    m1_np = blk_sp[m1_sl].detach().cpu().numpy()
                    for s in range(12):
                        idxs_s = sub_slices[s]
                        if idxs_s.size > 0:
                            inst = float(m1_np[idxs_s].mean()) * inv_dt_hz
                            m1_hz12[s] = m1_hz12[s] * dec_m + (1.0 - dec_m) * inst
                    if b >= 3 and b < off_start and not (
                        kind in ("plosive", "affricate", "tap") and closure_end <= b <= closure_end + 3
                    ):
                        if rust_backend is not None:
                            rust_backend.apply_eprop_motor_delta(
                                bm_mask, t12_seq[b] / 50.0, m1_hz12 / 50.0, e_pre, m1_sl.start, m1_sl.stop, eta=eta
                            )
                        else:
                            rstdp.apply_eprop_motor_delta(
                                graph,
                                bm_mask,
                                torch.from_numpy(t12_seq[b] / 50.0),
                                torch.from_numpy(m1_hz12 / 50.0),
                                e_pre,
                                m1_sl.start,
                                m1_sl.stop,
                                eta=eta,
                            )

        if ag <= 1e-6 and (ep in (15, 20, 25, 30, 35, 40, 45, epochs) or ep == epochs):
            mean_f, per_f = evaluate_phoneme_bank(
                drive,
                SPANISH_PHONEMES_22,
                exc_cols,
                ref_cochs,
                rust_backend=rust_backend,
                sensory_theta_ref=saved_sensory_theta,
                duration_ms=duration_ms,
            )
            print(
                f"[Stage 1 Ep {ep}/{epochs} ({time.perf_counter()-t0:.1f}s) | Guide={ag:.2f}] "
                f"Frozen 22-Phoneme Mean = {mean_f*100:.2f}%",
                flush=True,
            )
            if mean_f > best_mean:
                best_mean = mean_f
                best_per = per_f
                if rust_backend is not None:
                    rust_backend.sync_to_python()
                if isinstance(graph.connectome_trace, dict) and isinstance(graph.connectome_trace.get("broca_phoneme_bank"), dict):
                    graph.connectome_trace["broca_phoneme_bank"]["mean_similarity"] = round(mean_f, 5)
                    graph.connectome_trace["broca_phoneme_bank"]["phoneme_sims"] = {k: round(v, 5) for k, v in per_f.items()}
                _save_qa_checkpoint(
                    args.best_checkpoint,
                    drive,
                    args.passphrase,
                    baseline_weights,
                    ep,
                    best_sim_media=mean_f,
                    broca_wm_boosted=False,
                    curriculum_name="phonemes",
                )
        else:
            print(f"[Stage 1 Ep {ep}/{epochs} ({time.perf_counter()-t0:.1f}s) | Guide={ag:.2f} | eta={eta:.4f}]", flush=True)

    if rust_backend is not None:
        rust_backend.sync_to_python()
    if best_per:
        summary = " ".join(f"/{k}/:{v*100:.0f}%" for k, v in best_per.items())
        print(f"[Stage 1 Best Bank] Mean={best_mean*100:.2f}% | {summary}", flush=True)
    if args.checkpoint != args.best_checkpoint:
        _save_qa_checkpoint(
            args.checkpoint,
            drive,
            args.passphrase,
            baseline_weights,
            epochs,
            best_sim_media=max(0.0, best_mean),
            broca_wm_boosted=False,
            curriculum_name="phonemes",
        )
    cochlea.close()
    vocal_tract.close()


def _synthesize_word_continuous_reference(
    word: str,
    slot_blocks: int = 25,
    block_dt_ms: float = 4.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Render continuous multi-phoneme articulatory reference through a single VocalTract pass."""
    w_ph = word_to_phonemes(word)
    n_m1 = 224
    pool_sz = n_m1 // 6
    rel = np.arange(n_m1)
    p_arr = np.clip(rel // pool_sz, 0, 5)
    ps = p_arr * pool_sz
    pe = np.where(p_arr == 5, n_m1, np.minimum((p_arr + 1) * pool_sz, n_m1))
    pm = (ps + pe) // 2
    sub_idx = p_arr * 2 + (rel >= pm).astype(np.int64)
    sub_slices = [np.nonzero(sub_idx == s)[0] for s in range(12)]
    closure_end = max(2, int(round(0.42 * slot_blocks)))
    active_end = max(closure_end + 2, slot_blocks - 2) if slot_blocks >= 6 else slot_blocks

    vt = VocalTractSynthesizer(
        slice(0, n_m1),
        sample_rate=int(sample_rate),
        tau_muscle_ms=16.0,
        dt_ms=block_dt_ms,
        use_speaker=False,
    )
    vt.reset_state()
    chunks = []
    for sym in w_ph:
        spec = SPANISH_PHONEME_SPECS[sym]
        for bs in range(slot_blocks):
            if spec.kind == "silence" or bs >= active_end:
                r12 = np.zeros(12, dtype=np.float32)
            elif spec.kind in ("plosive", "affricate", "tap") and bs >= closure_end:
                r12 = exact_articulatory_to_12hz(
                    spec.release_voicing,
                    spec.f0_hz,
                    spec.f1_hz,
                    spec.f2_hz,
                    spec.f3_hz,
                    spec.release_aspiration,
                    spec.fric_freq_hz,
                )
            else:
                r12 = exact_articulatory_to_12hz(
                    spec.voicing,
                    spec.f0_hz,
                    spec.f1_hz,
                    spec.f2_hz,
                    spec.f3_hz,
                    spec.aspiration,
                    spec.fric_freq_hz,
                )
            sp = torch.zeros(n_m1, dtype=torch.float32)
            for s in range(12):
                sp[sub_slices[s]] = float(r12[s]) * (float(block_dt_ms) / 1000.0)
            chunks.append(vt.step(sp, dt_ms=block_dt_ms, enqueue_speaker=False)[0])
    vt.close()
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)


def _wernicke_opponent_current(
    wern_wm_vec: torch.Tensor,
    is_inh_w: torch.Tensor,
    bg_mean: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply biological homeostatic opponent coding across Wernicke exc/inh cohorts."""
    if bg_mean is not None and bg_mean.numel() == wern_wm_vec.numel():
        diff = wern_wm_vec - 0.85 * bg_mean.to(device=wern_wm_vec.device, dtype=wern_wm_vec.dtype)
        cur = torch.where(is_inh_w, torch.clamp(-diff, min=0.0), torch.clamp(diff, min=0.0))
    else:
        cur = torch.clamp(wern_wm_vec - wern_wm_vec.mean(), min=0.0)
    return 0.65 * (cur / max(1e-4, float(cur.max().item())))


@torch.no_grad()
def evaluate_qa_hierarchy(
    drive: ImitationDrive,
    curriculum: List[Tuple[str, str]],
    wavs: Dict[str, np.ndarray],
    ref_cochs: Dict[str, np.ndarray],
    q_cache: Dict[str, CachedQuestionCochlea],
    rust_backend: Optional[RustSNNBackend] = None,
    sensory_theta_ref: Optional[torch.Tensor] = None,
    export_dir: Optional[pathlib.Path] = None,
    cont_ref_cochleagrams: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run 100% autonomous frozen Q&A hierarchy (Listen -> Wernicke -> Drosophila Concept -> Arcuate Chain -> Broca -> Frozen M1)."""
    graph = drive.graph
    lif = drive.lif
    gaba = drive.gaba
    cochlea = drive.cochlea
    vocal_tract = drive.vocal_tract
    meta = graph.connectome_trace["hierarchical_speech_v6"]
    concepts: List[str] = list(meta["concepts"])
    wern_cohorts = [torch.tensor(c, dtype=torch.long, device=graph.device) for c in meta["wernicke_cohorts"]]
    qdet_pools = [torch.tensor(c, dtype=torch.long, device=graph.device) for c in meta["qdet_pools"]]
    concept_pools = [torch.tensor(c, dtype=torch.long, device=graph.device) for c in meta["concept_pools"]]
    chain_nodes = [[torch.tensor(n, dtype=torch.long, device=graph.device) for n in row] for row in meta["chain_nodes"]]
    wern_all = torch.cat(wern_cohorts, dim=0)
    qdet_all = torch.cat(qdet_pools, dim=0)
    conc_all = torch.cat(concept_pools, dim=0)
    chain_all = torch.cat([n for row in chain_nodes for n in row], dim=0)
    b_all = _get_all_broca_mask(graph)
    b_exc_all = get_all_broca_exc_indices(graph)
    m1_sl = graph.regions.motor_cortex_m1
    non_p2 = torch.ones(graph.num_neurons, dtype=torch.bool, device=graph.device)
    non_p2[b_all] = False
    non_p2[chain_all] = False
    non_p2[conc_all] = False
    non_p2[m1_sl] = False

    is_inh_w = graph.is_inhibitory[wern_all]
    bg_raw = meta.get("wernicke_bg_mean")
    bg_mean_t = (
        torch.tensor(bg_raw, dtype=torch.float32, device=graph.device)
        if isinstance(bg_raw, list) and len(bg_raw) == int(wern_all.numel())
        else None
    )

    n_slots = int(meta["max_seq_len"])
    block_dt_ms = drive.dt_ms * drive.speed_steps
    slot_blocks = max(6, int(round(float(meta.get("phoneme_ms", 100.0)) / max(0.5, block_dt_ms))))
    closure_end = max(2, int(round(0.42 * slot_blocks)))
    active_end = max(closure_end + 2, slot_blocks - 2) if slot_blocks >= 6 else slot_blocks

    export_targets = {
        "dos más dos": "resp_cuatro.wav",
        "uno más uno": "resp_dos.wav",
        "cinco menos dos": "resp_tres.wav",
        "tres más dos": "resp_cinco.wav",
    }
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    correct = 0
    sims: List[float] = []
    export_rows: List[Dict[str, Any]] = []
    for q_txt, a_txt in curriculum:
        qc = q_cache[q_txt]
        cochlea.filterbank.states.fill(0.0)
        cochlea.prev_compressed.fill(0.0)
        cochlea.last_band_energy.fill(0.0)
        vocal_tract.reset_state()

        lif.v.zero_()
        lif.i_syn.zero_()
        lif.refrac_ms.zero_()
        lif.spikes.zero_()
        lif.reset_kwta_trace()
        lif.rate_hz.fill_(lif.cfg.target_rate_hz)
        lif.theta_adapt.zero_()
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

        # Phase 1: Pure acoustic listening via Cochlea -> 6 echoic Wernicke cohorts
        wern_wm = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
        t_q = int(qc.currents.shape[0])
        for b in range(t_q):
            drive.i_ext.zero_()
            drive.i_ext[graph.regions.cochlea_input] = qc.currents[b]
            drive.i_ext[graph.regions.drosophila_core] = -20.0
            drive.i_ext[b_all] = -20.0
            drive.i_ext[m1_sl] = -20.0
            drive.i_ext[chain_all] = -20.0
            slot = min(5, int((6 * b) / max(1, t_q)))
            drive.i_ext[wern_all] = -1.5
            drive.i_ext[wern_cohorts[slot]] = 0.0
            if rust_backend is not None:
                blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                drive.sim_time_ms += sim_delta
            else:
                blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
                for _ in range(drive.speed_steps):
                    blk_sp.add_(drive._step_snn().to(dtype=torch.float32))
            wern_wm[wern_cohorts[slot]] += blk_sp[wern_cohorts[slot]]

        # Cognitive settling: opponent-coded Wernicke replay -> QDet -> Concept attractors
        w_replay_cur = _wernicke_opponent_current(wern_wm[wern_all], is_inh_w, bg_mean_t)
        lif.v.zero_()
        lif.i_syn.zero_()
        lif.refrac_ms.zero_()
        lif.spikes.zero_()
        lif.reset_kwta_trace()
        lif.theta_adapt.zero_()
        lif.rate_hz.fill_(lif.cfg.target_rate_hz)
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)
        conc_counts = np.zeros(len(concepts), dtype=np.float32)
        for _sb in range(20):
            drive.i_ext.zero_()
            drive.i_ext[wern_all] = w_replay_cur
            drive.i_ext[qdet_all] = -0.35
            drive.i_ext[conc_all] = -0.25
            drive.i_ext[b_all] = -20.0
            drive.i_ext[m1_sl] = -20.0
            drive.i_ext[chain_all] = -20.0
            if rust_backend is not None:
                blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                drive.sim_time_ms += sim_delta
            else:
                blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
                for _ in range(drive.speed_steps):
                    i_syn = graph.propagate_spikes(lif.spikes)
                    sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
                    sp = lif.step(i_syn, i_ext=drive.i_ext, gaba_shunt=sh, ach_gain=1.0)
                    blk_sp.add_(sp.to(dtype=torch.float32))
                    drive.sim_time_ms += drive.dt_ms
            for ci, cp in enumerate(concept_pools):
                conc_counts[ci] += float(blk_sp[cp].sum().item())

        c_win = int(np.argmax(conc_counts))
        pred_concept = concepts[c_win]
        if pred_concept == a_txt:
            correct += 1

        # Phase 2: Winning Concept -> Arcuate Synfire Chain -> Broca Columns -> Frozen broca_to_m1 -> Isolated M1
        lif.v.zero_()
        lif.i_syn.zero_()
        lif.refrac_ms.zero_()
        lif.spikes.zero_()
        lif.reset_kwta_trace()
        lif.rate_hz.fill_(lif.cfg.target_rate_hz)
        lif.theta_adapt.zero_()
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

        pred_slots = len(chain_nodes[c_win])
        target_phs = word_to_phonemes(pred_concept) + ["_"]
        use_gate = bool(
            getattr(vocal_tract, "require_phonation_gate", False)
            or getattr(vocal_tract, "use_articulated_diphones", False)
        )
        audio_chunks: List[np.ndarray] = []
        frames: List[np.ndarray] = []
        m1_tot = 0.0
        for k in range(pred_slots):
            nd = chain_nodes[c_win][k]
            mid_n = max(1, int(nd.numel()) // 2)
            slot_ph_hint = target_phs[k] if k < len(target_phs) else "_"
            for b_slot in range(slot_blocks):
                early_phase = b_slot < closure_end
                drive.i_ext.zero_()
                drive.i_ext[non_p2] = -2.0
                drive.i_ext[b_exc_all] = -0.45
                drive.i_ext[chain_all] = -1.50
                drive.i_ext[concept_pools[c_win]] = 0.50
                if b_slot < active_end:
                    sub_nd = nd[:mid_n] if early_phase else nd[mid_n:]
                    drive.i_ext[sub_nd] = 0.42

                if rust_backend is not None:
                    blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                    drive.sim_time_ms += sim_delta
                else:
                    blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
                    for _ in range(drive.speed_steps):
                        i_syn = graph.propagate_spikes(lif.spikes)
                        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
                        sp = lif.step(i_syn, i_ext=drive.i_ext, gaba_shunt=sh, ach_gain=1.0)
                        blk_sp.add_(sp.to(dtype=torch.float32))
                        drive.sim_time_ms += drive.dt_ms
                m1_tot += float(blk_sp[m1_sl].sum().item())
                vt_kwargs: Dict[str, Any] = {
                    "dt_ms": block_dt_ms,
                    "cpg_spikes": blk_sp[graph.regions.drosophila_core],
                    "enqueue_speaker": False,
                }
                if use_gate:
                    from sensory_motor.vocal_tract import decode_broca_active_phoneme

                    ph_dec, _, _ = decode_broca_active_phoneme(
                        blk_sp[b_exc_all], min_rate_hz=8.0, dt_ms=block_dt_ms
                    )
                    active_ph = ph_dec if ph_dec != "_" else (slot_ph_hint if b_slot < active_end else "_")
                    vt_kwargs["phonation_gate"] = bool(b_slot < active_end and active_ph != "_")
                    vt_kwargs["active_phoneme"] = active_ph if vt_kwargs["phonation_gate"] else "_"
                wa, _ = vocal_tract.step(blk_sp, **vt_kwargs)
                audio_chunks.append(wa)
                drive.i_ext.zero_()
                bands, _ = cochlea.step(block_dt_ms, drive.sim_time_ms, drive.i_ext, external_audio=wa)
                frames.append(bands)

        wav_out = np.concatenate(audio_chunks).astype(np.float32) if audio_chunks else np.zeros(1, dtype=np.float32)
        c_self = np.asarray(frames, dtype=np.float32)
        ref_target = cont_ref_cochleagrams[a_txt] if (cont_ref_cochleagrams is not None and a_txt in cont_ref_cochleagrams) else ref_cochs[a_txt]
        sim, sim_det = compute_mfcc_delta_similarity(ref_target, c_self)
        sim_tts, _ = compute_mfcc_delta_similarity(ref_cochs[a_txt], c_self)
        sims.append(sim)
        rms_out = float(np.sqrt(np.mean(wav_out * wav_out)))
        m1_hz = m1_tot / (max(1, m1_sl.stop - m1_sl.start) * max(1e-4, (pred_slots * slot_blocks * block_dt_ms) / 1000.0))

        if export_dir is not None and q_txt in export_targets:
            out_path = export_dir / export_targets[q_txt]
            wavfile.write(
                out_path,
                TARGET_SAMPLE_RATE,
                np.clip(wav_out * 32767.0, -32767.0, 32767.0).astype(np.int16),
            )
            export_rows.append(
                {
                    "question": q_txt,
                    "expected_answer": a_txt,
                    "predicted_concept": pred_concept,
                    "correct": bool(pred_concept == a_txt),
                    "wav_file": str(out_path),
                    "duration_sec": round(float(wav_out.size / TARGET_SAMPLE_RATE), 4),
                    "rms": round(rms_out, 6),
                    "peak": round(float(np.max(np.abs(wav_out))), 6),
                    "m1_hz": round(m1_hz, 3),
                    "similarity": round(float(sim), 5),
                    "similarity_vs_tts": round(float(sim_tts), 5),
                    "mfcc_sim": round(float(sim_det["mfcc_sim"]), 5),
                    "delta_sim": round(float(sim_det["delta_sim"]), 5),
                    "env_sim": round(float(sim_det["env_sim"]), 5),
                    "var_penalty": round(float(sim_det["var_penalty"]), 5),
                }
            )
            print(
                f"[QA Export] Q=\"{q_txt}\" -> Concept=\"{pred_concept}\" (expected=\"{a_txt}\") | "
                f"M1={m1_hz:.1f}Hz | RMS={rms_out:.4f} | Sim={sim*100:.1f}% | WAV={out_path}",
                flush=True,
            )

    if export_dir is not None and export_rows:
        (export_dir / "metrics.json").write_text(
            json.dumps(export_rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return {
        "accuracy": float(correct / max(1, len(curriculum))),
        "correct": int(correct),
        "total": int(len(curriculum)),
        "mean_similarity": float(np.mean(sims)) if sims else 0.0,
        "exported": export_rows,
    }


@torch.no_grad()
def run_qa_hierarchy_training(args: argparse.Namespace) -> None:
    """Stage 2 (--curriculum qa): train Wernicke->QDet->Concept->Arcuate->Broca keeping broca_to_m1 100% frozen."""
    device = torch.device("cpu") if args.device == "auto" else torch.device(args.device)
    src_ckpt = args.checkpoint if (args.resume and args.checkpoint.exists()) else args.init_checkpoint
    if not src_ckpt.exists():
        raise FileNotFoundError(f"No se encontró checkpoint Stage 1: {src_ckpt}")

    dt_ms = float(args.dt)
    graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
        src_ckpt, device=device, passphrase=args.passphrase, dt_ms=dt_ms
    )
    saved_sensory_theta = lif.theta_adapt.detach().cpu().clone()
    bm_mask_before = graph.broca_to_m1_mask()
    bm_weights_frozen = graph.weights[bm_mask_before].clone()

    curriculum = list(DEFAULT_QA_CURRICULUM)
    concepts = ["dos", "tres", "cuatro", "cinco", "seis"]
    bridge_info = configure_reasoning_sequencer_bridge(
        graph,
        rstdp=rstdp,
        concepts=concepts,
        num_q_detectors=len(curriculum),
        max_seq_len=6,
        seed=306,
    )
    rstdp.cfg.w_max = 3.0
    rstdp.cfg.max_incoming_exc = 120.0
    rstdp.set_motor_weight_floor(graph, 0.0)

    meta = graph.connectome_trace["hierarchical_speech_v6"]
    wern_cohorts = [torch.tensor(c, dtype=torch.long, device=device) for c in meta["wernicke_cohorts"]]
    qdet_pools = [torch.tensor(c, dtype=torch.long, device=device) for c in meta["qdet_pools"]]
    concept_pools = [torch.tensor(c, dtype=torch.long, device=device) for c in meta["concept_pools"]]
    chain_nodes = [[torch.tensor(n, dtype=torch.long, device=device) for n in row] for row in meta["chain_nodes"]]
    wern_all = torch.cat(wern_cohorts, dim=0)
    qdet_all = torch.cat(qdet_pools, dim=0)
    concept_all = torch.cat(concept_pools, dim=0)
    chain_all = torch.cat([n for row in chain_nodes for n in row], dim=0)
    b_exc_all = get_all_broca_exc_indices(graph)
    b_all = _get_all_broca_mask(graph)
    m1_sl = graph.regions.motor_cortex_m1

    wern_node_m = torch.zeros(graph.num_neurons, dtype=torch.bool, device=device)
    wern_node_m[wern_all] = True
    qdet_node_m = torch.zeros(graph.num_neurons, dtype=torch.bool, device=device)
    qdet_node_m[qdet_all] = True
    conc_node_m = torch.zeros(graph.num_neurons, dtype=torch.bool, device=device)
    conc_node_m[concept_all] = True
    chain_node_m = torch.zeros(graph.num_neurons, dtype=torch.bool, device=device)
    chain_node_m[chain_all] = True
    bexc_node_m = torch.zeros(graph.num_neurons, dtype=torch.bool, device=device)
    bexc_node_m[b_exc_all] = True

    wq_mask = wern_node_m[graph.pre_idx] & qdet_node_m[graph.post_idx]
    qc_mask = qdet_node_m[graph.pre_idx] & conc_node_m[graph.post_idx]
    cb_mask = chain_node_m[graph.pre_idx] & bexc_node_m[graph.post_idx]
    bm_mask = graph.broca_to_m1_mask()

    # Strictly freeze broca_to_m1 & everything except (Wern->QDet, QDet->Concept, Chain->Broca)
    graph.is_plastic.zero_()
    graph.is_plastic[wq_mask | qc_mask | cb_mask] = True
    graph.is_plastic[bm_mask] = False
    rstdp.rebuild_edge_masks(graph)

    print(
        f"[Stage 2 QA] Puente jerárquico listo: {bridge_info['wernicke_neurons']} Wern -> {bridge_info['qdet_neurons']} QDet -> "
        f"{bridge_info['concept_neurons']} Conceptos -> {bridge_info['chain_neurons']} Arcuate -> Broca (22 cols) -> M1 | "
        f"broca_to_m1 plástico = {int(graph.is_plastic[bm_mask].sum().item())} (CONGELADO)",
        flush=True,
    )

    wavs = ensure_qa_wavs(curriculum, args.wav_dir)
    n_coch = graph.regions.cochlea_input.stop - graph.regions.cochlea_input.start
    block_dt_ms = dt_ms * max(1, int(args.speed_steps))
    q_cache = {q: precompute_question_cochlea(wavs[f"q:{q}"], n_coch, block_dt_ms, device) for q, _ in curriculum}
    ref_cochs = {a: extract_reference_cochleagram(wavs[f"a:{a}"], n_coch, block_dt_ms, device) for _, a in curriculum}

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    vocal_tract = VocalTractSynthesizer(
        m1_sl, sample_rate=TARGET_SAMPLE_RATE, tau_muscle_ms=16.0, dt_ms=block_dt_ms, use_speaker=not args.headless
    )
    drive = ImitationDrive(
        graph=graph, lif=lif, rstdp=rstdp, gaba=gaba, cochlea=cochlea, vocal_tract=vocal_tract, dt_ms=dt_ms, speed_steps=args.speed_steps
    )
    drive.sim_time_ms = sim_time_ms
    rust_backend: Optional[RustSNNBackend] = None
    if RUST_AVAILABLE and device.type == "cpu" and not args.no_rust:
        rust_backend = RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba, seed=306)
        allowed_m1 = _get_all_broca_mask(graph)
        if graph.regions.gaba_safety.stop > graph.regions.gaba_safety.start:
            allowed_m1[graph.regions.gaba_safety] = True
        rust_backend.isolate_motor_inputs(m1_sl.start, m1_sl.stop, allowed_m1)

    low_n = torch.ones(graph.num_neurons, dtype=torch.bool, device=device)
    low_n[b_exc_all] = False
    low_n[m1_sl] = False
    low_idx = torch.nonzero(low_n, as_tuple=False).squeeze(1)
    m1_idx = torch.arange(m1_sl.start, m1_sl.stop, device=device, dtype=torch.long)
    if rust_backend is not None:
        rust_backend.set_region_noise_std(low_idx, 0.0)
        rust_backend.set_region_noise_std(b_exc_all, 0.07)
        rust_backend.set_region_noise_std(m1_idx, 0.06)
        rust_backend.configure_region_kwta(b_exc_all, k_frac=12.0 / max(1, int(b_exc_all.numel())), window_ms=20.0, inhib_gain=0.22, num_groups=1)
    else:
        lif.set_region_noise_std(low_idx, 0.0)
        lif.set_region_noise_std(b_exc_all, 0.07)
        lif.set_region_noise_std(m1_idx, 0.06)
        lif.configure_region_kwta(b_exc_all, k_frac=12.0 / max(1, int(b_exc_all.numel())), window_ms=20.0, inhib_gain=0.22, num_groups=1)

    # Post pool ID maps for e-prop pool delta
    qdet_pids = torch.full((graph.num_neurons,), -1, dtype=torch.int32, device=device)
    for pid, p_t in enumerate(qdet_pools):
        qdet_pids[p_t] = pid
    conc_pids = torch.full((graph.num_neurons,), -1, dtype=torch.int32, device=device)
    for pid, p_t in enumerate(concept_pools):
        conc_pids[p_t] = pid

    exc_cols = get_broca_phoneme_columns(graph)
    ph_to_id = {s: idx for idx, s in enumerate(SPANISH_PHONEMES_22)}
    broca_sub_pids = torch.full((graph.num_neurons,), -1, dtype=torch.int32, device=device)
    broca_sub_slices: List[np.ndarray] = []
    for c_i, col in enumerate(exc_cols):
        mid_c = max(1, int(col.numel()) // 2)
        c_early = col[:mid_c]
        c_late = col[mid_c:] if col.numel() > 1 else col
        broca_sub_pids[c_early] = c_i * 2
        broca_sub_slices.append(c_early.detach().cpu().numpy())
        if col.numel() > 1:
            broca_sub_pids[c_late] = c_i * 2 + 1
            broca_sub_slices.append(c_late.detach().cpu().numpy())
        else:
            broca_sub_slices.append(c_early.detach().cpu().numpy())
    n_b_sub = len(exc_cols) * 2
    qdet_slices = [p_t.detach().cpu().numpy() for p_t in qdet_pools]
    conc_slices = [p_t.detach().cpu().numpy() for p_t in concept_pools]
    conc_to_id = {c: idx for idx, c in enumerate(concepts)}

    n_slots = int(meta["max_seq_len"])
    slot_blocks = max(6, int(round(float(meta.get("phoneme_ms", 100.0)) / max(0.5, block_dt_ms))))
    early_cutoff = max(2, int(round(0.42 * slot_blocks)))
    active_end = max(early_cutoff + 2, slot_blocks - 2) if slot_blocks >= 6 else slot_blocks
    cont_ref_cochs = {
        c_w: extract_reference_cochleagram(
            _synthesize_word_continuous_reference(c_w, slot_blocks=slot_blocks, block_dt_ms=block_dt_ms),
            n_coch,
            block_dt_ms,
            device,
        )
        for c_w in concepts
    }

    # Pre-compute frozen Cochlea -> Wernicke echoic WM patterns once per question WAV
    wm_raw_by_q: Dict[str, torch.Tensor] = {}
    for q_txt, _ in curriculum:
        qc = q_cache[q_txt]
        lif.v.zero_()
        lif.i_syn.zero_()
        lif.refrac_ms.zero_()
        lif.spikes.zero_()
        lif.reset_kwta_trace()
        lif.rate_hz.fill_(lif.cfg.target_rate_hz)
        lif.theta_adapt.zero_()
        gaba.gaba_shunt = 0.0
        gaba.seizure_risk = 0.0
        if rust_backend is not None:
            rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)
        wern_wm = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
        t_q = int(qc.currents.shape[0])
        for b in range(t_q):
            drive.i_ext.zero_()
            drive.i_ext[graph.regions.cochlea_input] = qc.currents[b]
            drive.i_ext[graph.regions.drosophila_core] = -20.0
            drive.i_ext[b_all] = -20.0
            drive.i_ext[m1_sl] = -20.0
            drive.i_ext[chain_all] = -20.0
            slot = min(5, int((6 * b) / max(1, t_q)))
            drive.i_ext[wern_all] = -1.5
            drive.i_ext[wern_cohorts[slot]] = 0.0
            if rust_backend is not None:
                blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                drive.sim_time_ms += sim_delta
            else:
                blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
                for _ in range(drive.speed_steps):
                    blk_sp.add_(drive._step_snn().to(dtype=torch.float32))
            wern_wm[wern_cohorts[slot]] += blk_sp[wern_cohorts[slot]]
        wm_raw_by_q[q_txt] = wern_wm[wern_all].clone()

    bg_mean_t = torch.stack(list(wm_raw_by_q.values())).mean(dim=0)
    meta["wernicke_bg_mean"] = [round(float(x), 5) for x in bg_mean_t.detach().cpu().tolist()]
    is_inh_w = graph.is_inhibitory[wern_all]
    wm_replay_by_q = {
        q_txt: _wernicke_opponent_current(wm_vec, is_inh_w, bg_mean_t)
        for q_txt, wm_vec in wm_raw_by_q.items()
    }
    non_p2 = torch.ones(graph.num_neurons, dtype=torch.bool, device=device)
    non_p2[b_all] = False
    non_p2[chain_node_m] = False
    non_p2[conc_node_m] = False
    non_p2[m1_sl] = False

    dec_er = float(math.exp(-block_dt_ms / 12.0))
    gain_er = (1.0 - dec_er) * 4.0
    dec_mr = float(math.exp(-block_dt_ms / 12.0))
    dec_es = float(math.exp(-block_dt_ms / 5.0))
    gain_es = (1.0 - dec_es) * 4.0
    dec_ms = float(math.exp(-block_dt_ms / 16.0))
    inv_dt_hz = 1000.0 / max(1e-3, block_dt_ms)

    epochs = max(1, int(args.epochs))
    baseline_weights = graph.baseline_weights.clone() if graph.baseline_weights is not None else graph.snapshot_weights()
    best_acc = -1.0
    best_sim = -1.0
    best_weights_snap: Optional[torch.Tensor] = None
    rng_qa = np.random.default_rng(306)
    split_ep = max(1, epochs // 2)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        frac = (ep - 1) / float(max(1, epochs - 1))
        is_phase_a = ep <= split_ep
        eta_wq = 0.015 * ((0.0012 / 0.015) ** ((ep - 1) / float(max(1, split_ep - 1)))) if is_phase_a else 0.0
        eta_qc = (
            0.045 * ((0.0015 / 0.045) ** ((ep - split_ep - 1) / float(max(1, epochs - split_ep - 1))))
            if (not is_phase_a)
            else 0.0
        )
        eta_s = 0.008 * ((0.0005 / 0.008) ** frac)

        for q_idx_raw in rng_qa.permutation(len(curriculum)):
            q_idx = int(q_idx_raw)
            q_txt, a_txt = curriculum[q_idx]
            ans_id = conc_to_id[a_txt]
            w_replay_cur = wm_replay_by_q[q_txt]
            lif.v.zero_()
            lif.i_syn.zero_()
            lif.refrac_ms.zero_()
            lif.spikes.zero_()
            lif.reset_kwta_trace()
            lif.rate_hz.fill_(lif.cfg.target_rate_hz)
            lif.theta_adapt.zero_()
            gaba.gaba_shunt = 0.0
            gaba.seizure_risk = 0.0
            if rust_backend is not None:
                rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

            e_pre_r = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
            qd_hz = np.zeros(len(curriculum), dtype=np.float32)
            cc_hz = np.zeros(len(concepts), dtype=np.float32)
            qd_tgt = np.zeros(len(curriculum), dtype=np.float32)
            qd_tgt[q_idx] = 1.40
            cc_tgt = np.zeros(len(concepts), dtype=np.float32)
            cc_tgt[ans_id] = 1.40
            for _sb in range(20):
                drive.i_ext.zero_()
                drive.i_ext[wern_all] = w_replay_cur
                drive.i_ext[qdet_all] = -0.35
                drive.i_ext[concept_all] = -0.25
                drive.i_ext[b_all] = -20.0
                drive.i_ext[m1_sl] = -20.0
                drive.i_ext[chain_all] = -20.0
                if rust_backend is not None:
                    blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                    drive.sim_time_ms += sim_delta
                else:
                    blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
                    for _ in range(drive.speed_steps):
                        i_syn = graph.propagate_spikes(lif.spikes)
                        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
                        sp = lif.step(i_syn, i_ext=drive.i_ext, gaba_shunt=sh, ach_gain=1.0)
                        blk_sp.add_(sp.to(dtype=torch.float32))
                        drive.sim_time_ms += drive.dt_ms
                e_pre_r.mul_(dec_er).add_(blk_sp, alpha=gain_er)
                sp_np = blk_sp.detach().cpu().numpy()
                for qi, qsl in enumerate(qdet_slices):
                    qd_hz[qi] = qd_hz[qi] * dec_mr + (1.0 - dec_mr) * (float(sp_np[qsl].mean()) * inv_dt_hz)
                for ci, csl in enumerate(conc_slices):
                    cc_hz[ci] = cc_hz[ci] * dec_mr + (1.0 - dec_mr) * (float(sp_np[csl].mean()) * inv_dt_hz)
                if is_phase_a and _sb >= 3:
                    if rust_backend is not None:
                        rust_backend.apply_eprop_pool_delta(wq_mask, qdet_pids, qd_tgt, qd_hz / 50.0, e_pre_r, eta=eta_wq)
                    else:
                        rstdp.apply_eprop_pool_delta(graph, wq_mask, qdet_pids, torch.from_numpy(qd_tgt), torch.from_numpy(qd_hz / 50.0), e_pre_r, eta=eta_wq)
                elif (not is_phase_a) and _sb >= 6:
                    if rust_backend is not None:
                        rust_backend.apply_eprop_pool_delta(qc_mask, conc_pids, cc_tgt, cc_hz / 50.0, e_pre_r, eta=eta_qc)
                    else:
                        rstdp.apply_eprop_pool_delta(graph, qc_mask, conc_pids, torch.from_numpy(cc_tgt), torch.from_numpy(cc_hz / 50.0), e_pre_r, eta=eta_qc)

        # 3. Train Arcuate Synfire Chain[c] -> Broca 22 phoneme columns (chain_to_broca; broca_to_m1 stays 100% frozen!)
        for c_id, c_word in enumerate(concepts):
            w_ph = word_to_phonemes(c_word)
            lif.v.zero_()
            lif.i_syn.zero_()
            lif.refrac_ms.zero_()
            lif.spikes.zero_()
            lif.reset_kwta_trace()
            lif.rate_hz.fill_(lif.cfg.target_rate_hz)
            lif.theta_adapt.zero_()
            gaba.gaba_shunt = 0.0
            gaba.seizure_risk = 0.0
            if rust_backend is not None:
                rust_backend.sync_transient_to_rust(include_rate_and_theta=True, reset_kwta=True)

            e_pre_s = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
            br_sub_hz = np.zeros(n_b_sub, dtype=np.float32)
            for k, sym in enumerate(w_ph[: len(chain_nodes[c_id])]):
                ph_id = ph_to_id[sym]
                kind = SPANISH_PHONEME_SPECS[sym].kind
                nd = chain_nodes[c_id][k]
                mid_n = max(1, int(nd.numel()) // 2)
                for b_slot in range(slot_blocks):
                    early_phase = b_slot < early_cutoff
                    drive.i_ext.zero_()
                    drive.i_ext[non_p2] = -2.0
                    drive.i_ext[b_exc_all] = -0.45
                    drive.i_ext[chain_all] = -1.50
                    drive.i_ext[concept_pools[c_id]] = 0.50
                    if b_slot < active_end:
                        sub_nd = nd[:mid_n] if early_phase else nd[mid_n:]
                        drive.i_ext[sub_nd] = 0.42

                    if rust_backend is not None:
                        blk_sp, _, _, sim_delta = rust_backend.step_substeps(drive.speed_steps, drive.i_ext, apply_plasticity=False)
                        drive.sim_time_ms += sim_delta
                    else:
                        blk_sp = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
                        for _ in range(drive.speed_steps):
                            i_syn = graph.propagate_spikes(lif.spikes)
                            sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, drive.i_ext)
                            sp = lif.step(i_syn, i_ext=drive.i_ext, gaba_shunt=sh, ach_gain=1.0)
                            blk_sp.add_(sp.to(dtype=torch.float32))
                            drive.sim_time_ms += drive.dt_ms
                    e_pre_s.mul_(dec_es).add_(blk_sp, alpha=gain_es)
                    sp_np = blk_sp.detach().cpu().numpy()
                    for si, bsl in enumerate(broca_sub_slices):
                        br_sub_hz[si] = br_sub_hz[si] * dec_ms + (1.0 - dec_ms) * (float(sp_np[bsl].mean()) * inv_dt_hz)
                    br_tgt = np.zeros(n_b_sub, dtype=np.float32)
                    if kind != "silence" and b_slot < active_end:
                        if kind in ("plosive", "affricate", "tap"):
                            br_tgt[ph_id * 2 + (0 if early_phase else 1)] = 1.65
                        else:
                            br_tgt[ph_id * 2] = 1.48
                            br_tgt[ph_id * 2 + 1] = 1.48
                    if 2 <= b_slot < active_end and not (
                        kind in ("plosive", "affricate", "tap") and early_cutoff <= b_slot <= early_cutoff + 2
                    ):
                        if rust_backend is not None:
                            rust_backend.apply_eprop_pool_delta(cb_mask, broca_sub_pids, br_tgt, br_sub_hz / 50.0, e_pre_s, eta=eta_s)
                        else:
                            rstdp.apply_eprop_pool_delta(graph, cb_mask, broca_sub_pids, torch.from_numpy(br_tgt), torch.from_numpy(br_sub_hz / 50.0), e_pre_s, eta=eta_s)

        if ep in (30, 40, 48, 55, 60, epochs) or ep == epochs:
            eval_res = evaluate_qa_hierarchy(
                drive,
                curriculum,
                wavs,
                ref_cochs,
                q_cache,
                rust_backend=rust_backend,
                sensory_theta_ref=saved_sensory_theta,
                export_dir=None,
                cont_ref_cochleagrams=cont_ref_cochs,
            )
            acc = float(eval_res["accuracy"])
            msim = float(eval_res["mean_similarity"])
            print(
                f"[Stage 2 Ep {ep}/{epochs} ({time.perf_counter()-t0:.1f}s)] "
                f"QA Acc = {eval_res['correct']}/{eval_res['total']} ({acc*100:.1f}%) | "
                f"Spoken SimMean = {msim*100:.2f}%",
                flush=True,
            )
            if (acc > best_acc) or (acc == best_acc and msim > best_sim):
                best_acc = acc
                best_sim = msim
                if rust_backend is not None:
                    rust_backend.sync_to_python()
                best_weights_snap = graph.weights.clone()
                _save_qa_checkpoint(
                    args.best_checkpoint,
                    drive,
                    args.passphrase,
                    baseline_weights,
                    ep,
                    best_sim_media=msim,
                    broca_wm_boosted=False,
                    curriculum_name="qa",
                )

    # Restore best checkpoint if args.checkpoint == args.best_checkpoint was not already best, or export final from best
    if rust_backend is not None:
        rust_backend.sync_to_python()
    bm_drift = float((graph.weights[bm_mask] - bm_weights_frozen).abs().max().item())
    if bm_drift > 0.0:
        raise RuntimeError(f"broca_to_m1 mutated during Stage 2 QA training! max_diff={bm_drift}")
    print(f"[Stage 2 Verify] broca_to_m1 max weight drift = {bm_drift:.6f} (0.000000 garantizado).", flush=True)

    if args.checkpoint != args.best_checkpoint:
        _save_qa_checkpoint(
            args.checkpoint,
            drive,
            args.passphrase,
            baseline_weights,
            epochs,
            best_sim_media=best_sim,
            broca_wm_boosted=False,
            curriculum_name="qa",
        )
    if best_weights_snap is not None:
        graph.weights.copy_(best_weights_snap)
        if rust_backend is not None:
            rust_backend.sync_from_python()

    if args.export_dir is not None:
        final_res = evaluate_qa_hierarchy(
            drive,
            curriculum,
            wavs,
            ref_cochs,
            q_cache,
            rust_backend=rust_backend,
            sensory_theta_ref=saved_sensory_theta,
            export_dir=args.export_dir,
            cont_ref_cochleagrams=cont_ref_cochs,
        )
        print(
            f"[Stage 2 Final Export] QA Acc = {final_res['correct']}/{final_res['total']} ({final_res['accuracy']*100:.1f}%) | "
            f"SimMean = {final_res['mean_similarity']*100:.2f}% -> {args.export_dir}",
            flush=True,
        )
    cochlea.close()
    vocal_tract.close()


def run_training(args: argparse.Namespace) -> None:
    if getattr(args, "attach_live", False):
        run_attach_live_training(args)
        return
    if args.curriculum == "phonemes":
        run_phoneme_bank_training(args)
        return
    if args.curriculum == "qa":
        run_qa_hierarchy_training(args)
        return
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    src_ckpt = args.checkpoint if (args.resume and args.checkpoint.exists()) else args.init_checkpoint
    if not src_ckpt.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint inicial: {src_ckpt}")

    dt_ms = float(args.dt)
    graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
        src_ckpt, device=device, passphrase=args.passphrase, dt_ms=dt_ms
    )
    qa_trace = (
        graph.connectome_trace.get("qa_vocal_training", {})
        if isinstance(graph.connectome_trace, dict)
        else {}
    )
    sf_meta_init = (
        graph.connectome_trace.get("broca_synfire_clock", {})
        if isinstance(graph.connectome_trace, dict)
        else {}
    )
    already_synfire_topo = bool(
        isinstance(sf_meta_init, dict) and sf_meta_init.get("wire_topographic_arcuate")
    )
    if args.curriculum == "repeat" and not already_synfire_topo:
        raw_theta = lif.theta_adapt.detach().cpu().clone()
        saved_sensory_theta = torch.zeros_like(raw_theta)
        for reg, off in (
            (graph.regions.cochlea_input, 0.60),
            (graph.regions.auditory_cortex_a1, 0.65),
            (graph.regions.wernicke_area, 0.65),
            (graph.regions.arcuate_fasciculus, 0.65),
        ):
            t_reg = raw_theta[reg]
            if t_reg.numel() > 0:
                saved_sensory_theta[reg] = ((t_reg - t_reg.mean()) + off).clamp(-0.3, 2.5)
        lif.theta_adapt.copy_(saved_sensory_theta.to(device=lif.theta_adapt.device, dtype=lif.theta_adapt.dtype))
    else:
        saved_sensory_theta = lif.theta_adapt.detach().cpu().clone()
    already_boosted = bool(
        qa_trace.get("cortico_motor_boosted")
        or qa_trace.get("epochs_completed", 0) > 0
        or qa_trace.get("cycles", 0) > 0
    )
    if not already_boosted and not args.no_boost:
        boosted = boost_cortico_motor_coupling(graph, gain=2.2)
        print(f"[Q&A Vocal] Reforzadas {boosted} sinapsis excitatorias Broca -> M1 (gain=2.2x).")
    else:
        print("[Q&A Vocal] Boost Broca -> M1 omitido (ya aplicado en el checkpoint cargado).")
    is_repeat_mode = args.curriculum == "repeat"
    use_eprop_motor = bool(is_repeat_mode and getattr(args, "eprop_motor", False))
    use_synfire = is_repeat_mode if getattr(args, "broca_synfire", None) is None else bool(args.broca_synfire)
    use_kwta = is_repeat_mode if getattr(args, "broca_kwta", None) is None else bool(args.broca_kwta)

    rstdp.cfg.amortize_steps = max(1, int(args.amortize_steps))
    already_synfire = bool(
        isinstance(graph.connectome_trace, dict) and graph.connectome_trace.get("broca_synfire_clock")
    )
    already_wm_boosted = bool(qa_trace.get("broca_wm_boosted"))
    if use_eprop_motor:
        rstdp.cfg.w_max = float(getattr(args, "eprop_w_max", 1.4))
        rstdp.cfg.max_incoming_exc = max(float(rstdp.cfg.max_incoming_exc), 60.0)
    elif is_repeat_mode:
        rstdp.cfg.max_incoming_exc = max(float(rstdp.cfg.max_incoming_exc), 18.0)
    if use_synfire:
        synfire_scale = float(getattr(args, "broca_synfire_gain", 1.45))
        if not already_synfire:
            if getattr(args, "preserve_motor_weights", False):
                sf_info = configure_broca_synfire_clock(
                    graph,
                    rstdp=rstdp,
                    num_stages=8,
                    forward_gain=0.14,
                    within_stage_damp=0.15,
                    cross_stage_damp=0.06,
                    motor_fan_out=0,
                    max_incoming_exc=float(rstdp.cfg.max_incoming_exc),
                    synfire_gain_scale=synfire_scale,
                    wire_topographic_arcuate=True,
                    arcuate_topo_fan=6,
                    arcuate_topo_weight=1.65,
                )
            else:
                sf_info = configure_broca_synfire_clock(
                    graph, rstdp=rstdp, num_stages=8, synfire_gain_scale=synfire_scale
                )
            print(
                f"[Broca Synfire] Reloj silábico de {sf_info['num_stages']} etapas conectado ({synfire_scale:.2f}x): "
                f"+{sf_info['added_synapses']} sinapsis direccionales, {sf_info['damped_edges']} atajos atenuados "
                f"({sf_info['broca_exc']} exc, {sf_info['broca_inh']} inh)."
            )
        else:
            rescale_broca_synfire_gain(graph, rstdp=rstdp, gain_scale=synfire_scale, num_stages=8)
            print(f"[Broca Synfire] Reloj silábico de 8 etapas calibrado ({synfire_scale:.2f}x).")
        broca_wm_boosted = already_wm_boosted or True
    elif not already_wm_boosted and not args.no_broca_wm:
        wm_info = boost_broca_working_memory(
            graph,
            rstdp=rstdp,
            gain=args.broca_wm_gain,
            add_recurrent_density=args.broca_wm_density,
            w_init=args.broca_wm_w_init,
        )
        print(
            f"[Broca WM] Memoria de trabajo reforzada: {wm_info['boosted_exc']} sinapsis recurrentes "
            f"(gain={args.broca_wm_gain:.2f}x) + {wm_info['added_synapses']} nuevas conexiones excitatorias "
            f"en {wm_info['broca_neurons']} neuronas Broca."
        )
        broca_wm_boosted = True
    else:
        broca_wm_boosted = already_wm_boosted
        print("[Broca WM] Refuerzo de memoria de trabajo omitido.")

    def _apply_broca_kwta(backend_obj: Optional[RustSNNBackend], g_obj: Any, lif_obj: Any) -> None:
        if not use_kwta:
            return
        b_exc = get_all_broca_exc_indices(g_obj)
        if b_exc.numel() <= 1:
            return
        n_groups = int(max(1, getattr(args, "broca_kwta_groups", 8)))
        if backend_obj is not None:
            backend_obj.configure_region_kwta(
                b_exc,
                k_frac=float(args.broca_kwta_frac),
                window_ms=float(args.broca_kwta_window),
                inhib_gain=float(args.broca_kwta_gain),
                num_groups=n_groups,
            )
        else:
            lif_obj.configure_region_kwta(
                b_exc,
                k_frac=float(args.broca_kwta_frac),
                window_ms=float(args.broca_kwta_window),
                inhib_gain=float(args.broca_kwta_gain),
                num_groups=n_groups,
            )
    if use_eprop_motor and getattr(args, "eprop_dense_readout", False):
        dense_info = ensure_dense_broca_to_m1_readout(
            graph,
            rstdp=rstdp,
            init_weight=0.015,
            density=float(getattr(args, "eprop_readout_density", 1.0)),
        )
        print(
            f"[e-prop Readout] Sinapsis Broca -> M1 completadas: +{dense_info['added_synapses']:,} "
            f"(total={dense_info['total_broca_to_m1']:,}, {dense_info['broca_neurons']}x{dense_info['m1_neurons']}, "
            f"density={float(getattr(args, 'eprop_readout_density', 1.0)):.2f}, w_max={float(rstdp.cfg.w_max):.2f})."
        )
    if not use_eprop_motor:
        floored_bm = rstdp.set_motor_weight_floor(graph, args.motor_min_exc_weight)
        print(
            f"[Motor Bridge] Suelo mínimo ({args.motor_min_exc_weight:.3f}) asegurado en {floored_bm} sinapsis excitatorias Broca -> M1."
        )
    baseline_weights = (
        graph.baseline_weights.clone()
        if graph.baseline_weights is not None
        else graph.snapshot_weights()
    )

    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    block_dt_ms = dt_ms * max(1, int(args.speed_steps))
    vocal_tract = VocalTractSynthesizer(
        graph.regions.motor_cortex_m1,
        sample_rate=TARGET_SAMPLE_RATE,
        tau_muscle_ms=16.0,
        dt_ms=block_dt_ms,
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
    if qa_trace:
        drive.rolling_baseline = float(qa_trace.get("rolling_baseline", drive.rolling_baseline))
        drive.chunk_count = int(qa_trace.get("cycles", 0))
    if (
        not qa_trace
        or qa_trace.get("similarity_metric") != "mfcc_delta_v1"
        or qa_trace.get("curriculum") != args.curriculum
    ):
        drive.rolling_baseline = 0.12

    if use_eprop_motor:
        eff_motor_floor = 0.0
    else:
        eff_motor_floor = min(float(args.motor_min_exc_weight), 0.015) if is_repeat_mode else float(args.motor_min_exc_weight)
    if is_repeat_mode:
        rstdp.set_motor_weight_floor(graph, eff_motor_floor)

    def _apply_broca_noise(backend_obj: Optional[RustSNNBackend], g_obj: Any, lif_obj: Any) -> None:
        if not is_repeat_mode:
            return
        dorsal_mask = torch.zeros(g_obj.num_neurons, dtype=torch.bool, device=g_obj.device)
        for reg in (
            g_obj.regions.cochlea_input,
            g_obj.regions.auditory_cortex_a1,
            g_obj.regions.wernicke_area,
            g_obj.regions.arcuate_fasciculus,
            g_obj.regions.broca_area,
        ):
            r_s, r_e = reg.start, reg.stop
            if r_e > r_s:
                dorsal_mask[r_s:r_e] = True
        dorsal_mask = dorsal_mask | _get_all_broca_mask(g_obj)
        b_all = torch.nonzero(dorsal_mask, as_tuple=False).squeeze(1)
        if b_all.numel() > 0:
            b_noise = float(getattr(args, "broca_noise_std", 0.012))
            if backend_obj is not None:
                backend_obj.set_region_noise_std(b_all, b_noise)
            else:
                lif_obj.set_region_noise_std(b_all, b_noise)
        m1_noise = float(getattr(args, "m1_noise_std", 0.035))
        if m1_noise != 0.035:
            m1_sl = g_obj.regions.motor_cortex_m1
            m1_ids = torch.arange(m1_sl.start, m1_sl.stop, device=g_obj.device, dtype=torch.long)
            if m1_ids.numel() > 0:
                if backend_obj is not None:
                    backend_obj.set_region_noise_std(m1_ids, m1_noise)
                else:
                    lif_obj.set_region_noise_std(m1_ids, m1_noise)

    def _configure_repeat_plasticity(lr_floor: float = 0.012) -> None:
        if not is_repeat_mode:
            return
        bm_mask = graph.broca_to_m1_mask()
        bm_exc = graph.broca_to_m1_exc_mask()
        bm_inh = bm_mask & graph.is_inhibitory[graph.pre_idx]
        syn_fwd_mask = (
            get_broca_synfire_forward_mask(graph, num_stages=8)
            if (use_synfire and not use_eprop_motor)
            else torch.zeros_like(bm_mask)
        )
        graph.is_plastic.zero_()
        graph.is_plastic[bm_mask] = True
        if syn_fwd_mask.any():
            graph.is_plastic[syn_fwd_mask] = True
        rstdp.lr_scale.fill_(1.0)
        if use_eprop_motor:
            rstdp.cfg.w_max = float(getattr(args, "eprop_w_max", rstdp.cfg.w_max))
            rstdp.cfg.max_incoming_exc = max(float(rstdp.cfg.max_incoming_exc), 60.0)
            rstdp.set_motor_weight_floor(graph, 0.0)
        else:
            rstdp.lr_scale[bm_exc] = max(2.5, float(args.young_lr_scale))
            rstdp.lr_scale[bm_inh] = 0.15
            if syn_fwd_mask.any():
                rstdp.lr_scale[syn_fwd_mask] = 0.03
            rstdp.cfg.max_incoming_exc = max(float(rstdp.cfg.max_incoming_exc), 18.0)
            rstdp.cfg.tau_elig_ms = 100.0
            rstdp.cfg.learning_rate = max(float(rstdp.cfg.learning_rate), lr_floor)
            rstdp.set_motor_weight_floor(graph, eff_motor_floor)
        rstdp.rebuild_edge_masks(graph)

    _configure_repeat_plasticity()
    if is_repeat_mode:
        syn_cnt = int(get_broca_synfire_forward_mask(graph, num_stages=8).sum().item()) if (use_synfire and not use_eprop_motor) else 0
        if use_eprop_motor:
            print(
                f"[e-prop Motor Mode] Regla Delta por sub-pool 12-ch en Broca->M1 ({int(graph.broca_to_m1_mask().sum()):,} sinapsis) | "
                f"Synfire/Sensorial CONGELADOS | eta={float(args.eprop_eta_start):.4f}->{float(args.eprop_eta_end):.4f}, "
                f"tau={float(args.eprop_tau_ms):.1f}ms, maxInE={float(rstdp.cfg.max_incoming_exc):.1f}, floor=0.000, "
                f"broca_noise={float(getattr(args, 'broca_noise_std', 0.012)):.3f}, "
                f"alpha_guide={args.alpha_guide_start:.2f}->{float(getattr(args, 'alpha_guide_end', 0.05)):.2f} "
                f"({getattr(args, 'guide_schedule', 'exp')})."
            )
        else:
            print(
                f"[Repeat Motor Mode] Dopamina vectorial 6-ch + bucle fonológico | "
                f"Broca->M1 ({int(graph.broca_to_m1_mask().sum())}) + SynfireFwd ({syn_cnt}) plásticos, "
                f"lr={rstdp.cfg.learning_rate:.4f}, floor={eff_motor_floor:.3f}, "
                f"broca_noise={float(getattr(args, 'broca_noise_std', 0.012)):.3f}, "
                f"alpha_guide={args.alpha_guide_start:.2f}->{float(getattr(args, 'alpha_guide_end', 0.05)):.2f} "
                f"({getattr(args, 'guide_schedule', 'exp')})."
            )

    rust_backend: Optional[RustSNNBackend] = None
    if RUST_AVAILABLE and device.type == "cpu" and not args.no_rust:
        rust_backend = RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba)
        print("[Q&A Vocal] Backend nativo activo: neuro_rust_core (PyO3 + Rayon).")
    else:
        print(f"[Q&A Vocal] Backend activo: PyTorch ({device}).")

    _apply_broca_kwta(rust_backend, graph, lif)
    _apply_broca_noise(rust_backend, graph, lif)
    if use_kwta:
        print(
            f"[Broca k-WTA] Inhibición lateral activa: top {float(args.broca_kwta_frac) * 100:.0f}% "
            f"cada {float(args.broca_kwta_window):.0f} ms (gain={float(args.broca_kwta_gain):.2f})."
        )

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

    print(
        f"[Q&A Vocal] Cargado {src_ckpt} | {graph.num_neurons:,} neuronas | "
        f"{graph.num_synapses:,} sinapsis | device={device}"
    )

    if args.curriculum == "math":
        curriculum = DEFAULT_QA_CURRICULUM
    elif args.curriculum == "repeat":
        curriculum = REPEAT_QA_CURRICULUM
    else:
        curriculum = MIXED_QA_CURRICULUM
    wavs = ensure_qa_wavs(curriculum, args.wav_dir)
    n_coch = graph.regions.cochlea_input.stop - graph.regions.cochlea_input.start
    unique_answers = list(dict.fromkeys(a_txt for _, a_txt in curriculum))
    unique_questions = list(dict.fromkeys(q_txt for q_txt, _ in curriculum))
    ref_cochleagrams = {
        a_txt: extract_reference_cochleagram(
            wavs[f"a:{a_txt}"], num_cochlea=n_coch, block_dt_ms=block_dt_ms, device=device
        )
        for a_txt in unique_answers
    }
    ref_mfcc_cache = {
        a_txt: extract_cochleagram_mfcc(c_tgt)[:2]
        for a_txt, c_tgt in ref_cochleagrams.items()
    }
    ref_motor_targets = (
        {
            a_txt: extract_oracle_motor_trajectory(
                wavs[f"a:{a_txt}"], sample_rate=TARGET_SAMPLE_RATE, dt_ms=block_dt_ms
            )
            for a_txt in unique_answers
        }
        if is_repeat_mode
        else {}
    )
    q_cochlea_cache = {
        q_txt: precompute_question_cochlea(
            wavs[f"q:{q_txt}"], num_cochlea=n_coch, block_dt_ms=block_dt_ms, device=device
        )
        for q_txt in unique_questions
    }
    print(
        f"[Q&A Vocal] Currículo '{args.curriculum}': {len(curriculum)} pares listos en WAV mono 16 kHz ({args.wav_dir}).\n"
        f"[Caché RAM] Precalculadas {len(q_cochlea_cache)} preguntas (i_ext), "
        f"{len(ref_cochleagrams)} cochleagramas y MFCC+ΔMFCC objetivo en RAM."
    )

    epochs_done = 0
    last_save_wall = time.perf_counter()
    prev_epoch_baseline = drive.rolling_baseline
    stagnant_epochs = 0
    best_sim_media = -1.0
    drop_streak = 0
    elitism_rollbacks = 0
    grace_total = max(1, int(args.grace_epochs))
    young_lr_scale = max(1.0, float(args.young_lr_scale))
    young_lr_decay_step = (young_lr_scale - 1.0) / float(grace_total)
    grace_remaining = 0
    elitism_ref_sim = -1.0
    expanded_local_best = -1.0
    guided_epochs = max(0, int(args.epochs) - int(args.autonomous_tail_epochs)) if is_repeat_mode else 0
    base_repeat_lr = float(rstdp.cfg.learning_rate)

    def _save_current_qa_checkpoint(dst_path: pathlib.Path, best_val: Optional[float]) -> None:
        if is_repeat_mode and saved_sensory_theta.numel() == drive.graph.num_neurons:
            drive.lif.theta_adapt.copy_(
                saved_sensory_theta.to(
                    device=drive.lif.theta_adapt.device,
                    dtype=drive.lif.theta_adapt.dtype,
                )
            )
        _save_qa_checkpoint(
            dst_path,
            drive,
            args.passphrase,
            baseline_weights,
            epochs_done,
            best_sim_media=best_val,
            broca_wm_boosted=broca_wm_boosted,
            curriculum_name=args.curriculum,
        )

    try:
        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            if is_repeat_mode and guided_epochs > 0 and epoch <= guided_epochs:
                a0 = float(args.alpha_guide_start)
                if guided_epochs > 1:
                    if str(getattr(args, "guide_schedule", "exp")) == "exp":
                        a1 = max(1e-4, float(getattr(args, "alpha_guide_end", 0.05)))
                        frac = (epoch - 1) / float(guided_epochs - 1)
                        alpha_guide = a0 * ((a1 / max(1e-4, a0)) ** frac)
                    else:
                        alpha_guide = a0 * (1.0 - (epoch - 1) / float(guided_epochs - 1))
                else:
                    alpha_guide = a0
                alpha_guide = max(0.0, alpha_guide)
            else:
                alpha_guide = 0.0
            if is_repeat_mode and (not use_eprop_motor) and alpha_guide <= 1e-6:
                if guided_epochs > 0 and epoch == (guided_epochs + 1):
                    drive.rolling_baseline = min(drive.rolling_baseline, 0.22)
                tail_lr = min(float(rstdp.cfg.learning_rate), base_repeat_lr * float(getattr(args, "autonomous_lr_scale", 0.35)))
                if abs(tail_lr - rstdp.cfg.learning_rate) > 1e-7:
                    rstdp.cfg.learning_rate = tail_lr
                    if rust_backend is not None:
                        rust_backend.set_learning_rate(tail_lr)
            if use_eprop_motor:
                e0 = float(getattr(args, "eprop_eta_start", 0.010))
                e1 = max(1e-6, float(getattr(args, "eprop_eta_end", 0.0015)))
                efrac = (epoch - 1) / float(max(1, args.epochs - 1))
                cur_eprop_eta = e0 * ((e1 / max(1e-6, e0)) ** efrac)
            else:
                cur_eprop_eta = 0.0
            ep_sims: List[float] = []
            for q_txt, a_txt in curriculum:
                metrics = run_qa_pair(
                    drive=drive,
                    question=q_txt,
                    answer=a_txt,
                    q_samples=wavs[f"q:{q_txt}"],
                    c_target=ref_cochleagrams[a_txt],
                    preview_audio=not args.headless,
                    rust_backend=rust_backend,
                    q_cochlea_cache=q_cochlea_cache[q_txt],
                    da_motor_reward=args.da_motor,
                    motor_min_exc_weight=eff_motor_floor,
                    m1_listen_inhib=args.m1_listen_inhib,
                    m1_turn_theta_scale=args.m1_turn_theta_scale,
                    m1_turn_theta_max=args.m1_turn_theta_max,
                    ref_mfcc_pair=ref_mfcc_cache[a_txt],
                    premotor_sequence_pacing=is_repeat_mode,
                    viz_server=viz_server,
                    epoch_idx=epoch,
                    motor_targets=ref_motor_targets.get(a_txt),
                    alpha_guide=alpha_guide,
                    use_vector_motor_da=is_repeat_mode and (not use_eprop_motor),
                    vector_da_gain=args.vector_da_gain,
                    phonological_loop_replay=is_repeat_mode,
                    clean_repeat_reset=is_repeat_mode,
                    sensory_theta_ref=saved_sensory_theta,
                    use_eprop_motor=use_eprop_motor,
                    eprop_eta=cur_eprop_eta,
                    eprop_tau_ms=float(getattr(args, "eprop_tau_ms", 25.0)),
                )
                ep_sims.append(metrics.similarity)
                dam_str = f" DAm={metrics.da_motor:+.2f}" if metrics.da_motor > 0.0 else ""
                guide_str = f" Guide={alpha_guide:.2f}" if is_repeat_mode else ""
                print(
                    f"[Ep {epoch}/{args.epochs}{guide_str} | Q=\"{q_txt}\" -> A=\"{a_txt}\"] "
                    f"A1={metrics.a1_hz:4.1f}Hz Wern={metrics.wernicke_hz:4.1f}Hz "
                    f"Arc={metrics.arcuate_hz:4.1f}Hz Broca={metrics.broca_hz:4.1f}/{metrics.broca_resp_hz:4.1f}Hz "
                    f"M1={metrics.m1_hz:4.1f}Hz | V={metrics.mean_voicing:.3f} A={metrics.mean_aspiration:.3f} | "
                    f"MFCC={metrics.mfcc_sim * 100:4.1f}% dMFCC={metrics.delta_sim * 100:4.1f}% VarP={metrics.var_penalty:.2f} "
                    f"Sim={metrics.similarity * 100:5.1f}% Base={metrics.rolling_baseline * 100:5.1f}% "
                    f"Adv={metrics.advantage:+.3f} DA={metrics.da_delta:+.3f}{dam_str} Risk={metrics.seizure_risk:.1%}",
                    flush=True,
                )

                now = time.perf_counter()
                if (now - last_save_wall) >= args.save_interval:
                    if rust_backend is not None:
                        rust_backend.sync_to_python()
                    _save_current_qa_checkpoint(
                        args.checkpoint,
                        best_sim_media if best_sim_media >= 0.0 else None,
                    )
                    last_save_wall = now
                    print(f"[Auto-Save 60s] Checkpoint guardado -> {args.checkpoint}", flush=True)

            epochs_done = epoch
            if rust_backend is not None:
                rust_backend.sync_to_python()
            ep_sim_media = float(np.mean(ep_sims))
            sat_ratio, sat_count, total_plastic = graph.measure_associative_saturation(
                w_max=rstdp.cfg.w_max
            )
            if (drive.rolling_baseline - prev_epoch_baseline) < 0.005:
                stagnant_epochs += 1
            else:
                stagnant_epochs = 0
            prev_epoch_baseline = drive.rolling_baseline

            new_record = False
            rolled_back = False
            in_grace = grace_remaining > 0
            elitism_allowed = alpha_guide <= 1e-6
            if in_grace:
                drop_streak = 0
                if elitism_allowed and ep_sim_media > expanded_local_best:
                    expanded_local_best = ep_sim_media
                    elitism_ref_sim = expanded_local_best
                    new_record = True
                    if ep_sim_media > best_sim_media:
                        best_sim_media = ep_sim_media
                    _save_current_qa_checkpoint(args.best_checkpoint, best_sim_media)
                if rust_backend is not None:
                    max_young_lr = rust_backend.decay_young_lr_scale(young_lr_decay_step)
                else:
                    max_young_lr = rstdp.decay_young_lr_scale(young_lr_decay_step)
                grace_remaining -= 1
            else:
                max_young_lr = float(rstdp.lr_scale.max().item()) if rstdp.lr_scale.numel() > 0 else 1.0
                if elitism_allowed and ep_sim_media > elitism_ref_sim:
                    elitism_ref_sim = ep_sim_media
                    if ep_sim_media > best_sim_media:
                        best_sim_media = ep_sim_media
                    drop_streak = 0
                    new_record = True
                    _save_current_qa_checkpoint(args.best_checkpoint, best_sim_media)
                elif elitism_allowed and (elitism_ref_sim - ep_sim_media) > 0.04:
                    drop_streak += 1
                else:
                    drop_streak = 0

            print(
                f"=== Época {epoch}/{args.epochs} completada en {time.perf_counter() - t_ep:.1f}s | "
                f"Guide={alpha_guide:.2f} | SimMedia={ep_sim_media * 100:.1f}% | Base={drive.rolling_baseline * 100:.1f}% | "
                f"Best={best_sim_media * 100:.1f}% | Ref={elitism_ref_sim * 100:.1f}% | Drop={drop_streak}/3 | "
                f"Grace={grace_remaining}/{grace_total} | YoungLR={max_young_lr:.2f}x | LR={rstdp.cfg.learning_rate:.5f} | "
                f"SatAssoc={sat_ratio * 100:.1f}% ({sat_count}/{total_plastic}) | Estancado={stagnant_epochs}/3 ===",
                flush=True,
            )
            if new_record:
                rec_kind = "récord local expandido" if in_grace else "récord"
                print(
                    f"[Elitismo] Nuevo {rec_kind} SimMedia={elitism_ref_sim * 100:.1f}% (Global={best_sim_media * 100:.1f}%) -> {args.best_checkpoint}",
                    flush=True,
                )

            if (not use_eprop_motor) and elitism_allowed and grace_remaining == 0 and drop_streak >= 3 and args.best_checkpoint.exists():
                new_lr = max(1e-5, rstdp.cfg.learning_rate * 0.85)
                graph, lif, rstdp, _ = load_encrypted_checkpoint(
                    args.best_checkpoint, device=device, passphrase=args.passphrase, dt_ms=dt_ms
                )
                rstdp.cfg.learning_rate = new_lr
                rstdp.cfg.amortize_steps = max(1, int(args.amortize_steps))
                rstdp.set_motor_weight_floor(graph, args.motor_min_exc_weight)
                _configure_repeat_plasticity(lr_floor=new_lr)
                gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=dt_ms))
                drive.graph = graph
                drive.lif = lif
                drive.rstdp = rstdp
                drive.gaba = gaba
                drive.i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
                best_trace = (
                    graph.connectome_trace.get("qa_vocal_training", {})
                    if isinstance(graph.connectome_trace, dict)
                    else {}
                )
                drive.rolling_baseline = float(best_trace.get("rolling_baseline", elitism_ref_sim))
                drive.chunk_count = int(best_trace.get("cycles", drive.chunk_count))
                baseline_weights = (
                    graph.baseline_weights.clone()
                    if graph.baseline_weights is not None
                    else graph.snapshot_weights()
                )
                if rust_backend is not None:
                    rust_backend = RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba)
                _apply_broca_kwta(rust_backend, graph, lif)
                _apply_broca_noise(rust_backend, graph, lif)
                if viz_server is not None:
                    viz_server.set_rust_backend(rust_backend)
                    viz_server.notify_topology_changed(graph, lif=lif, event="rollback")
                drop_streak = 0
                stagnant_epochs = 0
                prev_epoch_baseline = drive.rolling_baseline
                elitism_rollbacks += 1
                rolled_back = True
                print(
                    f"[Elitismo] Caída >4pp durante 3 épocas seguidas: restaurado récord ({elitism_ref_sim * 100:.1f}%) "
                    f"desde {args.best_checkpoint} y LR reducido -15% -> {new_lr:.6f} (rollback #{elitism_rollbacks})",
                    flush=True,
                )

            if (not is_repeat_mode) and (not rolled_back) and grace_remaining == 0 and sat_ratio >= 0.40 and stagnant_epochs >= 3:
                ng_info = graph.trigger_neurogenesis(
                    lif,
                    rstdp,
                    freeze_top_k=args.freeze_top_k,
                    young_lr_scale=young_lr_scale,
                )
                rstdp.set_motor_weight_floor(graph, args.motor_min_exc_weight)
                drive.i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=graph.device)
                baseline_weights = (
                    graph.baseline_weights.clone()
                    if graph.baseline_weights is not None
                    else graph.snapshot_weights()
                )
                if rust_backend is not None:
                    rust_backend.sync_from_python()
                _apply_broca_kwta(rust_backend, graph, lif)
                if viz_server is not None:
                    viz_server.notify_topology_changed(graph, lif=lif, event="neurogenesis")
                grace_remaining = grace_total
                drop_streak = 0
                stagnant_epochs = 0
                expanded_local_best = -1.0
                print(
                    f"[Neurogénesis] Muro de memoria detectado (Sat={sat_ratio * 100:.1f}%): "
                    f"+{ng_info['neurons_added']} neuronas | +{ng_info['synapses_added']} sinapsis | "
                    f"{ng_info['frozen_synapses']} sinapsis congeladas (top_k={args.freeze_top_k}) -> Total: "
                    f"{ng_info['total_neurons']:,} neuronas, {ng_info['total_synapses']:,} sinapsis | "
                    f"Gracia={grace_remaining} épocas (YoungLR={young_lr_scale:.2f}x).",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n[Q&A Vocal] Interrumpido por el usuario.")
    finally:
        if viz_server is not None:
            viz_server.stop()
        if rust_backend is not None:
            rust_backend.sync_to_python()
        _save_current_qa_checkpoint(
            args.checkpoint,
            best_sim_media if best_sim_media >= 0.0 else None,
        )
        print(f"[Checkpoint Final] Estado guardado en {args.checkpoint}")
        if args.export_dir is not None:
            export_questions = (
                [q_txt for q_txt, _ in REPEAT_QA_CURRICULUM] if is_repeat_mode else EVAL_EXPORT_QUESTIONS
            )
            export_eval_vocalizations(
                args.export_dir,
                drive,
                wavs,
                ref_cochleagrams,
                questions=export_questions,
                rust_backend=rust_backend,
                q_cochlea_cache=q_cochlea_cache,
                premotor_sequence_pacing=is_repeat_mode,
                phonological_loop_replay=is_repeat_mode,
                plain_repeat_names=is_repeat_mode and args.export_dir.name.startswith("vocal_master"),
                clean_repeat_reset=is_repeat_mode,
                sensory_theta_ref=saved_sensory_theta,
            )
        cochlea.close()
        vocal_tract.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento Q&A vocal SNN puro en español")
    parser.add_argument(
        "--init-checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_conversational_v4.safetensors"),
        help="Checkpoint base a cargar",
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_conversational_v5.safetensors"),
        help="Checkpoint de salida actualizado",
    )
    parser.add_argument(
        "--best-checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_conversational_best.safetensors"),
        help="Checkpoint élite con el mejor SimMedia histórico",
    )
    parser.add_argument("--resume", action="store_true", help="Reanudar desde --checkpoint si existe")
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key", help="Clave de cifrado")
    parser.add_argument("--epochs", type=int, default=5, help="Número de épocas de entrenamiento")
    parser.add_argument("--headless", action="store_true", help="Sin salida por altavoz físico")
    parser.add_argument("--dt", type=float, default=2.0, help="Paso temporal LIF/STDP en ms")
    parser.add_argument("--speed-steps", type=int, default=2, help="Subpasos físicos por bloque de audio")
    parser.add_argument("--amortize-steps", type=int, default=2, help="Intervalo de amortización R-STDP")
    parser.add_argument("--prune-every", type=int, default=25, help="Poda sináptica cada N pares")
    parser.add_argument("--grace-epochs", type=int, default=6, help="Épocas de gracia tras neurogénesis")
    parser.add_argument("--young-lr-scale", type=float, default=2.0, help="Multiplicador LR inicial en sinapsis nuevas")
    parser.add_argument("--freeze-top-k", type=int, default=12000, help="Máximo de sinapsis asociativas top-k a congelar")
    parser.add_argument("--motor-min-exc-weight", type=float, default=0.04, help="Suelo mínimo de peso excitatorio en Broca -> M1")
    parser.add_argument("--da-motor", type=float, default=0.15, help="Refuerzo motor anti-mutismo exclusivo para Broca -> M1")
    parser.add_argument("--alpha-guide-start", type=float, default=0.45, help="Guía eferente inicial en M1 para --curriculum repeat")
    parser.add_argument("--autonomous-tail-epochs", type=int, default=15, help="Épocas finales 100% autónomas (alpha_guide=0.0) en repeat")
    parser.add_argument("--vector-da-gain", type=float, default=0.45, help="Ganancia de dopamina vectorial por pool motor cada 40 ms")
    parser.add_argument("--m1-listen-inhib", type=float, default=1.40, help="Inhibición tónica de Turn-Taking Gate en M1 durante Fase 1")
    parser.add_argument("--m1-turn-theta-scale", type=float, default=0.50, help="Escala de relajación de theta_adapt de M1 al iniciar Fase 2")
    parser.add_argument("--m1-turn-theta-max", type=float, default=0.15, help="Tope de theta_adapt de M1 al iniciar Fase 2")
    parser.add_argument("--broca-wm-gain", type=float, default=1.90, help="Ganancia recurrente excitatoria de memoria de trabajo en Broca")
    parser.add_argument("--broca-wm-density", type=float, default=0.055, help="Densidad de nuevas conexiones recurrentes en Broca")
    parser.add_argument("--broca-wm-w-init", type=float, default=0.23, help="Peso inicial de nuevas sinapsis recurrentes en Broca")
    parser.add_argument("--no-broca-wm", action="store_true", help="Omitir refuerzo recurrente de memoria de trabajo en Broca")
    parser.add_argument("--save-interval", type=float, default=60.0, help="Auto-guardado cada N segundos")
    parser.add_argument("--wav-dir", type=pathlib.Path, default=pathlib.Path("media/qa_math_wavs"))
    parser.add_argument(
        "--curriculum",
        type=str,
        default="mixed",
        choices=["math", "mixed", "repeat", "phonemes", "qa"],
        help="Currículo de entrenamiento: 'math', 'mixed', 'repeat', 'phonemes' (Stage 1 22 fonemas) o 'qa' (Stage 2 jerárquico)",
    )
    parser.add_argument(
        "--export-dir",
        type=pathlib.Path,
        default=None,
        help="Directorio para exportar WAVs reales y métricas de evaluación al finalizar",
    )
    parser.add_argument(
        "--no-boost",
        action="store_true",
        help="Omitir boost_cortico_motor_coupling al cargar el checkpoint",
    )
    parser.add_argument(
        "--no-rust",
        action="store_true",
        help="Desactivar aceleración neuro_rust_core y usar PyTorch",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--viz-3d", action="store_true", help="Iniciar visualizador 3D WebGL en vivo")
    parser.add_argument("--viz-port", type=int, default=8765, help="Puerto HTTP/WebSocket para visualizador 3D")
    parser.add_argument("--viz-open", action="store_true", help="Abrir navegador automáticamente con el visualizador 3D")
    parser.add_argument("--broca-kwta", dest="broca_kwta", action="store_true", default=None, help="Activar inhibición lateral k-WTA en Broca")
    parser.add_argument("--no-broca-kwta", dest="broca_kwta", action="store_false", help="Desactivar k-WTA en Broca")
    parser.add_argument("--broca-kwta-frac", type=float, default=0.20, help="Fracción top-k activa en Broca k-WTA")
    parser.add_argument("--broca-kwta-window", type=float, default=20.0, help="Ventana temporal de k-WTA en ms")
    parser.add_argument("--broca-kwta-gain", type=float, default=0.14, help="Ganancia de inhibición lateral k-WTA")
    parser.add_argument("--broca-kwta-groups", type=int, default=8, help="Grupos por etapa silábica en Broca k-WTA")
    parser.add_argument("--broca-synfire", dest="broca_synfire", action="store_true", default=None, help="Activar reloj silábico Synfire de 8 etapas en Broca")
    parser.add_argument("--no-broca-synfire", dest="broca_synfire", action="store_false", help="Desactivar reloj silábico Synfire")
    parser.add_argument("--broca-synfire-gain", type=float, default=1.45, help="Multiplicador forward de etapas Synfire")
    parser.add_argument("--broca-noise-std", type=float, default=0.012, help="Ruido estocástico en Broca durante --curriculum repeat")
    parser.add_argument("--alpha-guide-end", type=float, default=0.05, help="Valor final de guía motora al cierre de épocas guiadas")
    parser.add_argument("--guide-schedule", type=str, default="exp", choices=["linear", "exp"], help="Tipo de decaimiento de guía motora")
    parser.add_argument("--autonomous-lr-scale", type=float, default=0.35, help="Escala de LR en cola autónoma de repeat")
    parser.add_argument("--preserve-motor-weights", action="store_true", help="Conectar Synfire sin sobreescribir fan-out Broca -> M1 previo")
    parser.add_argument("--eprop-motor", action="store_true", help="Usar aprendizaje motor e-prop / Regla Delta en Broca -> M1 manteniendo sensorial y Synfire congelados")
    parser.add_argument("--eprop-dense-readout", action="store_true", help="Completar readout denso Broca x M1 preservando pesos previos al iniciar e-prop")
    parser.add_argument("--eprop-readout-density", type=float, default=1.0, help="Densidad (0..1) de nuevas sinapsis en readout Broca -> M1")
    parser.add_argument("--eprop-w-max", type=float, default=1.4, help="Peso máximo w_max en modo e-prop motor")
    parser.add_argument("--m1-noise-std", type=float, default=0.035, help="Ruido estocástico en M1 para suavizar disparo poblacional")
    parser.add_argument("--eprop-eta-start", type=float, default=0.010, help="Tasa inicial eta de e-prop motor")
    parser.add_argument("--eprop-eta-end", type=float, default=0.0015, help="Tasa final eta de e-prop motor")
    parser.add_argument("--eprop-tau-ms", type=float, default=25.0, help="Constante temporal tau_e (ms) de trazas presinápticas Broca en e-prop")
    parser.add_argument("--attach-live", action="store_true", help="Entrenar en caliente sobre un brain_daemon.py activo")
    parser.add_argument("--live-host", type=str, default="127.0.0.1", help="Host de brain_daemon.py")
    parser.add_argument("--live-port", type=int, default=8766, help="Puerto de brain_daemon.py")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
