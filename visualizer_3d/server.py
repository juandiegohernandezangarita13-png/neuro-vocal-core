"""Lightweight single-port HTTP + RFC 6455 WebSocket 3D telemetry server for neuro-vocal-core.

Serves the Three.js GPU visualizer (`visualizer_3d/index.html`, `app.js`, `style.css`)
and streams compact binary neuron/synapse frames (`NVC1`) at ~20-30 FPS without slowing down
the 1-2ms Rust/PyTorch physics loop.

Standalone demo:
    python visualizer_3d/server.py --checkpoint checkpoints/brain_conversational_v11.safetensors
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

if False:  # type-check helper without forcing heavy torch import in --attach-live bridge
    import torch

_ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

_VIZ_DIR = pathlib.Path(__file__).resolve().parent
_KIDS_VIDEOS_DIR = _ROOT_DIR / "media" / "kids_videos"
_YOUTUBE_CACHE_DIR = _ROOT_DIR / "media" / "youtube_cache"
_YT_TMP_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "neuro_yt_cache"
_YT_PROGRESS: Dict[str, Dict[str, Any]] = {}
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_BINARY_MAGIC = b"NVC1"

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
_YOUTUBE_STOP_WORDS = {
    "para", "con", "los", "las", "del", "una", "uno", "unos", "unas", "por",
    "que", "como", "the", "and", "for", "with", "kids", "ninos", "niños",
    "infantil", "video", "videos", "cancion", "canción", "aprender", "aprende",
    "youtube", "oficial", "official", "full", "hd", "mp4",
}

# Ordered region metadata shared between server binary frames and Three.js shaders.
REGION_DEFS: List[Dict[str, Any]] = [
    {"id": 0, "key": "drosophila_core", "label": "Prefrontal (Der)", "color": "#3b82f6", "speech": False},
    {"id": 1, "key": "cochlea_input", "label": "Cóclea Estéreo", "color": "#38bdf8", "speech": True},
    {"id": 2, "key": "auditory_cortex_a1", "label": "A1 / Oliva Sup.", "color": "#00e5ff", "speech": True},
    {"id": 3, "key": "wernicke_area", "label": "Wernicke", "color": "#b388ff", "speech": True},
    {"id": 4, "key": "arcuate_fasciculus", "label": "Arcuate", "color": "#ffd54f", "speech": True},
    {"id": 5, "key": "broca_area", "label": "Broca", "color": "#00e676", "speech": True},
    {"id": 6, "key": "motor_cortex_m1", "label": "M1 Motor", "color": "#ff5722", "speech": True},
    {"id": 7, "key": "gaba_safety", "label": "GABA Safety", "color": "#f06292", "speech": False},
    {"id": 8, "key": "optic_lobe", "label": "Lóbulo Óptico", "color": "#3f51b5", "speech": False},
    {"id": 9, "key": "multimodal_association", "label": "Asociación Multimodal", "color": "#6366f1", "speech": False},
    {"id": 10, "key": "neurogenesis", "label": "Neurogénesis", "color": "#fff8e1", "speech": True},
]
_REGION_ID_BY_KEY = {r["key"]: int(r["id"]) for r in REGION_DEFS}

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".ogg": "video/ogg",
    ".wav": "audio/wav",
}

_BUILTIN_KIDS_LESSONS: List[Dict[str, str]] = [
    {"id": "numeros", "title": "Números 1 al 5 (Voz + Pizarra)", "category": "numeros"},
    {"id": "colores", "title": "Colores Primarios (Voz + Pizarra)", "category": "colores"},
    {"id": "animales", "title": "Animales Básicos (Voz + Pizarra)", "category": "animales"},
    {"id": "silabas", "title": "Sílabas Ma-Me-Mi-Mo-Mu", "category": "silabas"},
    {"id": "silabas_p", "title": "Sílabas Pa-Pe-Pi-Po-Pu", "category": "silabas_p"},
    {"id": "silabas_s", "title": "Sílabas Sa-Se-Si-So-Su", "category": "silabas_s"},
    {"id": "silabas_l", "title": "Sílabas La-Le-Li-Lo-Lu", "category": "silabas_l"},
    {"id": "silabas_t", "title": "Sílabas Ta-Te-Ti-To-Tu", "category": "silabas_t"},
    {"id": "silabas_c", "title": "Sílabas Ca-Co-Cu / Que-Qui", "category": "silabas_c"},
    {"id": "silabas_r", "title": "Sílabas Ra-Re-Ri-Ro-Ru", "category": "silabas_r"},
    {"id": "palabras", "title": "Vocabulario: Casa, Agua, Sol, Luna...", "category": "palabras"},
    {"id": "frases", "title": "Frases Cortas de Interacción", "category": "frases"},
]


def extract_youtube_id(url: str) -> Optional[str]:
    """Validate a YouTube URL and return its canonical video ID (or None if invalid)."""
    raw = str(url or "").strip()
    if not raw:
        return None
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        return None
    path = (parsed.path or "").strip("/")
    if "youtu.be" in host:
        vid = path.split("/")[0]
    else:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            vid = qs["v"][0]
        elif path.startswith(("shorts/", "embed/", "live/")):
            parts = path.split("/")
            vid = parts[1] if len(parts) > 1 else ""
        else:
            vid = ""
    vid = re.sub(r"[^A-Za-z0-9_-]", "", vid)
    if len(vid) >= 6:
        return vid[:16]
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12] if raw else None


def _extract_title_keywords(title: str, max_words: int = 8) -> List[str]:
    words = re.findall(r"[a-záéíóúñ]{2,12}", str(title or "").lower())
    out: List[str] = []
    seen: Set[str] = set()
    for w in words:
        if w in _YOUTUBE_STOP_WORDS or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= max_words:
            break
    return out


def _parse_vtt_ts(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        return float(parts[0])
    except Exception:
        return 0.0


def parse_webvtt_segments(vtt_text: str, max_segments: int = 120) -> List[Dict[str, Any]]:
    """Parse WebVTT subtitle cues into timed text segments for classroom blackboard sync."""
    segments: List[Dict[str, Any]] = []
    cur_start: Optional[float] = None
    cur_end: Optional[float] = None
    cur_lines: List[str] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_lines
        if cur_start is not None and cur_end is not None and cur_lines:
            raw_txt = re.sub(r"<[^>]+>", " ", " ".join(cur_lines))
            clean_txt = re.sub(r"\s+", " ", raw_txt).strip()
            if clean_txt and (not segments or segments[-1]["text"] != clean_txt):
                segments.append(
                    {
                        "start": round(float(cur_start), 2),
                        "end": round(float(max(cur_end, cur_start + 0.5)), 2),
                        "text": clean_txt[:80],
                    }
                )
        cur_start = None
        cur_end = None
        cur_lines = []

    for line in str(vtt_text or "").splitlines():
        s = line.strip()
        if "-->" in s:
            _flush()
            left, right = s.split("-->", 1)
            cur_start = _parse_vtt_ts(left.strip())
            cur_end = _parse_vtt_ts(right.strip().split(" ")[0])
        elif not s:
            _flush()
        elif cur_start is not None and not s.startswith(("WEBVTT", "Kind:", "Language:")):
            cur_lines.append(s)
        if len(segments) >= max_segments:
            break
    _flush()
    return segments


def _build_fallback_segments(keywords: List[str], duration: float) -> List[Dict[str, Any]]:
    kws = list(keywords) if keywords else ["hola"]
    dur = max(float(duration or 0.0), float(len(kws) * 2.5))
    step = max(1.5, dur / max(1, len(kws)))
    return [
        {"start": round(i * step, 2), "end": round((i + 1) * step, 2), "text": w}
        for i, w in enumerate(kws)
    ]


def resolve_or_download_youtube_video(
    url: str,
    cache_dir: pathlib.Path = _YOUTUBE_CACHE_DIR,
    check_extra_dirs: Optional[List[pathlib.Path]] = None,
) -> Dict[str, Any]:
    """Resolve a YouTube kids URL from local cache or download lightweight <=360p MP4 + subtitles via yt_dlp."""
    vid_id = extract_youtube_id(url)
    if not vid_id:
        return {"ok": False, "error": "URL de YouTube inválida (usa https://youtube.com/... o https://youtu.be/...)"}

    cache_dir = pathlib.Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    search_dirs: List[pathlib.Path] = []
    if check_extra_dirs:
        search_dirs.extend(pathlib.Path(d) for d in check_extra_dirs)
    search_dirs.append(cache_dir)

    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        meta_path = sdir / f"{vid_id}.json"
        for ext in (".mp4", ".webm", ".ogg"):
            cand = sdir / f"{vid_id}{ext}"
            if cand.is_file() and cand.stat().st_size > 0:
                meta: Dict[str, Any] = {}
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                title = str(meta.get("title") or f"YouTube Infantil ({vid_id})")
                duration = float(meta.get("duration") or 0.0)
                keywords = meta.get("keywords") if isinstance(meta.get("keywords"), list) else _extract_title_keywords(title)
                segments = meta.get("segments") if isinstance(meta.get("segments"), list) else _build_fallback_segments(list(keywords), duration)
                stream_url = f"/yt_video_stream?id={vid_id}"
                is_static_yt = sdir.resolve() == _YOUTUBE_CACHE_DIR.resolve()
                _YT_PROGRESS[vid_id] = {"status": "ready", "percent": 100.0, "title": title}
                return {
                    "ok": True,
                    "video_id": vid_id,
                    "title": title,
                    "duration": duration,
                    "keywords": list(keywords),
                    "segments": list(segments),
                    "stream_url": stream_url,
                    "url": f"/media/youtube_cache/{cand.name}" if is_static_yt else stream_url,
                    "cached": True,
                }

    try:
        import yt_dlp
    except Exception as exc:
        _YT_PROGRESS[vid_id] = {"status": "error", "percent": 0.0, "error": f"yt_dlp no disponible en el entorno: {exc}"}
        return {"ok": False, "error": f"yt_dlp no disponible en el entorno: {exc}"}

    def _yt_hook(d: Dict[str, Any]) -> None:
        st = str(d.get("status") or "")
        if st == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            pct = (100.0 * float(done) / float(total)) if total else 0.0
            _YT_PROGRESS[vid_id] = {
                "status": "downloading",
                "percent": round(min(99.5, max(0.0, pct)), 1),
                "detail": str(d.get("_percent_str") or "").strip(),
            }
        elif st == "finished":
            _YT_PROGRESS[vid_id] = {"status": "processing", "percent": 99.0, "detail": "Procesando MP4..."}

    _YT_PROGRESS[vid_id] = {"status": "downloading", "percent": 0.0, "detail": "Conectando con YouTube..."}
    meta_path = cache_dir / f"{vid_id}.json"
    ydl_opts: Dict[str, Any] = {
        "format": "best[ext=mp4][height<=360]/best[height<=360]/best",
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 20,
        "outtmpl": str(cache_dir / f"{vid_id}.%(ext)s"),
        "overwrites": False,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["es", "es-419", "es-ES", "en"],
        "subtitlesformat": "vtt",
        "progress_hooks": [_yt_hook],
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(str(url).strip(), download=True)
            title = str((info or {}).get("title") or f"YouTube Infantil ({vid_id})")
            duration = float((info or {}).get("duration") or 0.0)
            chosen_file: Optional[pathlib.Path] = None
            prep = pathlib.Path(ydl.prepare_filename(info)) if info else None
            if prep is not None and prep.is_file():
                chosen_file = prep
            else:
                for ext in (".mp4", ".webm", ".mkv", ".ogg"):
                    c = cache_dir / f"{vid_id}{ext}"
                    if c.is_file():
                        chosen_file = c
                        break
            if chosen_file is None or not chosen_file.is_file():
                err_msg = "No se pudo descargar un stream MP4/WebM reproducible de YouTube."
                _YT_PROGRESS[vid_id] = {"status": "error", "percent": 0.0, "error": err_msg}
                return {"ok": False, "error": err_msg}

            segments: List[Dict[str, Any]] = []
            for vtt_fp in sorted(cache_dir.glob(f"{vid_id}*.vtt")):
                try:
                    segments = parse_webvtt_segments(vtt_fp.read_text(encoding="utf-8", errors="ignore"))
                    if segments:
                        break
                except Exception:
                    pass
            keywords = _extract_title_keywords(title)
            if not segments:
                segments = _build_fallback_segments(keywords, duration)
            elif not keywords:
                seg_words = _extract_title_keywords(" ".join(s["text"] for s in segments[:6]))
                if seg_words:
                    keywords = seg_words

            meta_payload = {
                "video_id": vid_id,
                "title": title,
                "duration": duration,
                "keywords": keywords,
                "segments": segments,
                "filename": chosen_file.name,
                "source_url": str(url).strip(),
            }
            meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            stream_url = f"/yt_video_stream?id={vid_id}"
            is_static_yt = cache_dir.resolve() == _YOUTUBE_CACHE_DIR.resolve()
            _YT_PROGRESS[vid_id] = {"status": "ready", "percent": 100.0, "title": title}
            return {
                "ok": True,
                "video_id": vid_id,
                "title": title,
                "duration": duration,
                "keywords": keywords,
                "segments": segments,
                "stream_url": stream_url,
                "url": f"/media/youtube_cache/{chosen_file.name}" if is_static_yt else stream_url,
                "cached": False,
            }
    except Exception as exc:
        err_msg = f"Error descargando video de YouTube: {exc}"
        _YT_PROGRESS[vid_id] = {"status": "error", "percent": 0.0, "error": err_msg}
        return {"ok": False, "error": err_msg}


def _normalize_local_cloud(pts: np.ndarray, target_radii: Tuple[float, float, float]) -> np.ndarray:
    """Center a neuron coordinate slice and scale smoothly into a target ellipsoid."""
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    centered = pts.astype(np.float64) - np.mean(pts, axis=0, keepdims=True)
    std = np.std(centered, axis=0, keepdims=True)
    std = np.where(std < 1e-4, 1.0, std)
    normed = np.clip(centered / (1.8 * std), -1.6, 1.6)
    return (normed * np.asarray(target_radii, dtype=np.float64)[None, :]).astype(np.float32)


def compute_anatomical_3d_layout(
    graph: Any,
    max_synapses: int = 4500,
) -> Dict[str, Any]:
    """Project brain neurons into well-separated 3D cortical lobes & extract top excitatory synapses."""
    n = int(graph.num_neurons)
    raw_pos = graph.positions.detach().cpu().numpy().astype(np.float32)
    is_inhib = graph.is_inhibitory.detach().cpu().numpy().astype(np.uint8)
    regions_dict = graph.regions.as_dict()

    pos_3d = np.zeros((n, 3), dtype=np.float32)
    region_ids = np.zeros(n, dtype=np.uint8)
    assigned = np.zeros(n, dtype=bool)

    lobe_specs: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
        # Right Hemisphere: deep 3D cortical volume (Prefrontal/Prosody/Attention + Multimodal + GABA)
        "drosophila_core": ((10.5, 3.5, -7.0), (4.8, 4.0, 4.8)),
        "multimodal_association": ((11.5, 4.0, 4.5), (6.4, 5.8, 7.4)),
        # Left Hemisphere: Wernicke, Broca, A1
        "wernicke_area": ((-11.5, 4.0, 7.5), (4.2, 3.8, 4.4)),
        "broca_area": ((-10.5, 4.0, -9.0), (4.2, 3.8, 4.2)),
        "gaba_safety": ((5.5, -3.5, 4.0), (3.5, 2.0, 3.5)),
    }

    for key, sl in regions_dict.items():
        s = max(0, int(sl.start))
        e = min(n, int(sl.stop))
        if e <= s:
            continue
        cnt = e - s
        rid = _REGION_ID_BY_KEY.get(key, 0)
        region_ids[s:e] = rid
        assigned[s:e] = True

        if key == "cochlea_input":
            # Binaural Stereo Ears on Left/Right Sides (x = ±19.0)
            half = cnt // 2
            for e_s, e_e, sign_x in ((s, s + half, -1.0), (s + half, e, 1.0)):
                ecnt = max(1, e_e - e_s)
                t = np.linspace(0.0, 1.0, ecnt, dtype=np.float32)
                ang = t * (3.0 * math.pi)
                rad = 2.2 - 1.1 * t
                pos_3d[e_s:e_e, 0] = sign_x * (19.0 + 0.6 * np.cos(ang))
                pos_3d[e_s:e_e, 1] = -4.5 + rad * np.sin(ang) * 0.65
                pos_3d[e_s:e_e, 2] = -1.5 + rad * np.cos(ang) * 0.8 + t * 1.8
        elif key == "auditory_cortex_a1":
            # First 256 neurons -> central Auditory Convergence nucleus (0, -4.5, -1.5); rest -> Left Temporal (-11.0, -1.2, -1.5)
            conv_cnt = min(cnt, 256)
            if conv_cnt > 0:
                pos_3d[s : s + conv_cnt] = _normalize_local_cloud(raw_pos[s : s + conv_cnt], (2.4, 1.8, 2.0)) + np.array(
                    [0.0, -4.5, -1.5], dtype=np.float32
                )[None, :]
            if cnt > conv_cnt:
                pos_3d[s + conv_cnt : e] = _normalize_local_cloud(raw_pos[s + conv_cnt : e], (2.8, 2.5, 2.8)) + np.array(
                    [-11.0, -1.2, -1.5], dtype=np.float32
                )[None, :]
        elif key == "arcuate_fasciculus":
            # Curved white-matter arch inside Left Hemisphere sweeping Wernicke -> Broca
            t = np.linspace(0.0, 1.0, cnt, dtype=np.float32)
            jitter = _normalize_local_cloud(raw_pos[s:e], (1.2, 1.2, 1.1))
            p0 = np.array([-11.5, 4.0, 7.5], dtype=np.float32)
            p1 = np.array([-8.0, 12.0, -0.5], dtype=np.float32)
            p2 = np.array([-10.5, 4.0, -9.0], dtype=np.float32)
            omt = (1.0 - t)[:, None]
            tcol = t[:, None]
            curve = (omt * omt) * p0 + 2.0 * omt * tcol * p1 + (tcol * tcol) * p2
            pos_3d[s:e] = curve + jitter
        elif key == "motor_cortex_m1":
            # Anterior-basal Vocal Motor Mouth (M1 / vocal_tract)
            t = np.linspace(-1.0, 1.0, cnt, dtype=np.float32)
            jitter = _normalize_local_cloud(raw_pos[s:e], (0.9, 0.7, 0.9))
            pos_3d[s:e, 0] = t * 2.8 + jitter[:, 0] * 0.45
            pos_3d[s:e, 1] = -9.5 + 0.6 * (1.0 - t * t) + jitter[:, 1] * 0.5
            pos_3d[s:e, 2] = -12.5 + jitter[:, 2] * 0.7
        elif key == "optic_lobe":
            # 4-Station Visual Pathway:
            # 1) Curved Binocular Retinal Cups: retina_left [0..22%], retina_right [22..44%] (50% Fovea center / 50% Periphery)
            # 2) Thalamic Relay: lgn_left / lgn_right [44..56%]
            # 3) Occipital Visual Cortex V1: visual_v1_left / visual_v1_right [56..100%]
            if cnt >= 10:
                rl_e = s + int(round(0.22 * cnt))
                rr_e = s + int(round(0.44 * cnt))
                lgn_e = s + int(round(0.56 * cnt))
                v1_mid = lgn_e + (e - lgn_e) // 2
                rng = np.random.default_rng(101)

                def _fill_curved_retina(r_s: int, r_e: int, cx: float) -> None:
                    rc = max(1, r_e - r_s)
                    fov_c = rc // 2
                    per_c = rc - fov_c
                    # Fovea: tight bright central cone on front retinal pole facing -Z
                    if fov_c > 0:
                        th_f = rng.uniform(0.03, 0.42, size=fov_c).astype(np.float32)
                        ph_f = rng.uniform(0.0, 2.0 * math.pi, size=fov_c).astype(np.float32)
                        rad_f = rng.uniform(2.35, 2.75, size=fov_c).astype(np.float32)
                        pos_3d[r_s : r_s + fov_c, 0] = cx + rad_f * np.sin(th_f) * np.cos(ph_f)
                        pos_3d[r_s : r_s + fov_c, 1] = 1.2 + rad_f * np.sin(th_f) * np.sin(ph_f)
                        pos_3d[r_s : r_s + fov_c, 2] = -17.8 - rad_f * np.cos(th_f)
                    # Periphery: wider curved retinal hemisphere ring
                    if per_c > 0:
                        th_p = rng.uniform(0.45, 1.25, size=per_c).astype(np.float32)
                        ph_p = rng.uniform(0.0, 2.0 * math.pi, size=per_c).astype(np.float32)
                        rad_p = rng.uniform(2.55, 2.95, size=per_c).astype(np.float32)
                        p0 = r_s + fov_c
                        pos_3d[p0:r_e, 0] = cx + rad_p * np.sin(th_p) * np.cos(ph_p)
                        pos_3d[p0:r_e, 1] = 1.2 + rad_p * np.sin(th_p) * np.sin(ph_p)
                        pos_3d[p0:r_e, 2] = -17.8 - rad_p * np.cos(th_p)

                _fill_curved_retina(s, rl_e, -6.8)
                _fill_curved_retina(rl_e, rr_e, 6.8)
                lgn_mid = rr_e + (lgn_e - rr_e) // 2
                if lgn_mid > rr_e:
                    pos_3d[rr_e:lgn_mid] = _normalize_local_cloud(raw_pos[rr_e:lgn_mid], (1.8, 1.5, 1.8)) + np.array(
                        [-5.2, 0.5, 2.5], dtype=np.float32
                    )[None, :]
                if lgn_e > lgn_mid:
                    pos_3d[lgn_mid:lgn_e] = _normalize_local_cloud(raw_pos[lgn_mid:lgn_e], (1.8, 1.5, 1.8)) + np.array(
                        [5.2, 0.5, 2.5], dtype=np.float32
                    )[None, :]
                pos_3d[lgn_e:v1_mid] = _normalize_local_cloud(raw_pos[lgn_e:v1_mid], (4.6, 3.8, 3.2)) + np.array(
                    [-7.2, 1.8, 16.0], dtype=np.float32
                )[None, :]
                pos_3d[v1_mid:e] = _normalize_local_cloud(raw_pos[v1_mid:e], (4.6, 3.8, 3.2)) + np.array(
                    [7.2, 1.8, 16.0], dtype=np.float32
                )[None, :]
            else:
                pos_3d[s:e] = _normalize_local_cloud(raw_pos[s:e], (5.0, 3.5, 3.2)) + np.array(
                    [0.0, 1.5, 16.0], dtype=np.float32
                )[None, :]
        elif key in lobe_specs:
            center, radii = lobe_specs[key]
            local = _normalize_local_cloud(raw_pos[s:e], radii)
            pos_3d[s:e] = local + np.asarray(center, dtype=np.float32)[None, :]

    # Tag neurogenesis slices with dedicated region_id = 10 & place halos near parent lobes
    neuro_mask = np.zeros(n, dtype=bool)
    trace = getattr(graph, "connectome_trace", None)
    ng_events = trace.get("neurogenesis_events", []) if isinstance(trace, dict) else []
    ng_slice_centers = {
        "wernicke_slice": (np.array([-13.2, 4.8, 7.8], dtype=np.float32), (5.6, 5.0, 5.8)),
        "arcuate_slice": (np.array([-8.5, 13.0, -0.5], dtype=np.float32), (2.8, 2.6, 5.8)),
        "broca_slice": (np.array([-12.2, 4.8, -8.8], dtype=np.float32), (5.4, 4.8, 5.4)),
        "multimodal_slice": (np.array([12.8, 4.8, 2.2], dtype=np.float32), (6.8, 6.0, 8.2)),
        "auditory_converge_slice": (np.array([0.0, -4.5, -1.5], dtype=np.float32), (3.2, 2.2, 2.6)),
    }
    if isinstance(ng_events, list):
        for ev in ng_events:
            if not isinstance(ev, dict):
                continue
            for skey, (center, radii) in ng_slice_centers.items():
                sl_pair = ev.get(skey)
                if isinstance(sl_pair, (list, tuple)) and len(sl_pair) == 2:
                    s = max(0, int(sl_pair[0]))
                    e = min(n, int(sl_pair[1]))
                    if e > s:
                        region_ids[s:e] = 10
                        neuro_mask[s:e] = True
                        assigned[s:e] = True
                        local = _normalize_local_cloud(raw_pos[s:e], radii)
                        pos_3d[s:e] = local + center[None, :]

    # Fallback for any unassigned trailing neurons (e.g. fresh neurogenesis without named trace)
    if np.any(~assigned):
        un_idx = np.where(~assigned)[0]
        region_ids[un_idx] = 10
        neuro_mask[un_idx] = True
        pos_3d[un_idx] = _normalize_local_cloud(raw_pos[un_idx], (4.5, 4.5, 4.5)) + np.array(
            [-11.0, 7.0, -2.0], dtype=np.float32
        )[None, :]

    # Extract top `max_synapses` strongest excitatory synapses by weight,
    # PLUS always include all excitatory Cochlea -> A1 synapses so the auditory tract stays visible.
    pre_np = graph.pre_idx.detach().cpu().numpy().astype(np.int64)
    post_np = graph.post_idx.detach().cpu().numpy().astype(np.int64)
    w_np = graph.weights.detach().cpu().numpy().astype(np.float32)

    exc_mask = (w_np > 0.0) & (pre_np >= 0) & (pre_np < n) & (post_np >= 0) & (post_np < n)
    exc_idx = np.where(exc_mask)[0]
    if exc_idx.size > max_synapses:
        exc_w = w_np[exc_idx]
        top_part = np.argpartition(exc_w, -max_synapses)[-max_synapses:]
        top_global = exc_idx[top_part]
    else:
        top_global = exc_idx

    s_coch = regions_dict.get("cochlea_input", slice(0, 0))
    s_a1 = regions_dict.get("auditory_cortex_a1", slice(0, 0))
    coch_a1_mask = (
        exc_mask
        & (pre_np >= s_coch.start)
        & (pre_np < s_coch.stop)
        & (post_np >= s_a1.start)
        & (post_np < s_a1.stop)
    )
    coch_a1_idx = np.flatnonzero(coch_a1_mask)
    sel = np.union1d(top_global, coch_a1_idx) if coch_a1_idx.size > 0 else top_global
    # Include real Visual Pathway synapses (Retina -> Chiasm -> LGN -> V1 -> Wernicke/Parietal)
    s_opt = regions_dict.get("optic_lobe", slice(0, 0))
    opt_cnt = max(0, int(s_opt.stop) - int(s_opt.start))
    if opt_cnt >= 10:
        vis_mask = exc_mask & (pre_np >= s_opt.start) & (pre_np < s_opt.stop)
        vis_idx = np.flatnonzero(vis_mask)
        if vis_idx.size > 480:
            vis_idx = vis_idx[np.linspace(0, vis_idx.size - 1, num=480, dtype=np.int64)]
        if vis_idx.size > 0:
            sel = np.union1d(sel, vis_idx)

    left_n = np.zeros(n, dtype=bool)
    right_n = np.zeros(n, dtype=bool)
    for lk in ("wernicke_area", "broca_area", "auditory_cortex_a1"):
        sl_l = regions_dict.get(lk, slice(0, 0))
        if sl_l.stop > sl_l.start:
            left_n[max(0, sl_l.start) : min(n, sl_l.stop)] = True
    for rk in ("drosophila_core", "multimodal_association", "optic_lobe"):
        sl_r = regions_dict.get(rk, slice(0, 0))
        if sl_r.stop > sl_r.start:
            right_n[max(0, sl_r.start) : min(n, sl_r.stop)] = True
    if isinstance(ng_events, list):
        for ev in ng_events:
            if not isinstance(ev, dict):
                continue
            for lk in ("wernicke_slice", "broca_slice", "auditory_converge_slice"):
                pr = ev.get(lk)
                if isinstance(pr, (list, tuple)) and len(pr) == 2:
                    left_n[max(0, int(pr[0])) : min(n, int(pr[1]))] = True
            pr_m = ev.get("multimodal_slice")
            if isinstance(pr_m, (list, tuple)) and len(pr_m) == 2:
                right_n[max(0, int(pr_m[0])) : min(n, int(pr_m[1]))] = True
    cc_mask = exc_mask & ((left_n[pre_np] & right_n[post_np]) | (right_n[pre_np] & left_n[post_np]))
    cc_idx = np.flatnonzero(cc_mask)
    if cc_idx.size > 420:
        cc_idx = cc_idx[np.linspace(0, cc_idx.size - 1, num=420, dtype=np.int64)]
    if cc_idx.size > 0:
        sel = np.union1d(sel, cc_idx)

    # Include descending Broca -> Motor Mouth (M1 / vocal_tract) tracts so mouth connects to Left Hemisphere
    broca_n = np.zeros(n, dtype=bool)
    s_broca = regions_dict.get("broca_area", slice(0, 0))
    if s_broca.stop > s_broca.start:
        broca_n[max(0, s_broca.start) : min(n, s_broca.stop)] = True
    if isinstance(ng_events, list):
        for ev in ng_events:
            if isinstance(ev, dict) and isinstance(ev.get("broca_slice"), (list, tuple)) and len(ev["broca_slice"]) == 2:
                bs, be = max(0, int(ev["broca_slice"][0])), min(n, int(ev["broca_slice"][1]))
                if be > bs:
                    broca_n[bs:be] = True
    s_m1 = regions_dict.get("motor_cortex_m1", slice(0, 0))
    if s_m1.stop > s_m1.start:
        bm_mask = exc_mask & broca_n[pre_np] & (post_np >= s_m1.start) & (post_np < s_m1.stop)
        bm_idx = np.flatnonzero(bm_mask)
        if bm_idx.size > 450:
            bm_idx = bm_idx[np.linspace(0, bm_idx.size - 1, num=450, dtype=np.int64)]
        if bm_idx.size > 0:
            sel = np.union1d(sel, bm_idx)
    if sel.size > 0:
        sel = sel[np.argsort(-w_np[sel], kind="stable")]

    if sel.size > 0:
        edges = np.empty((sel.size, 2), dtype=np.uint32)
        edges[:, 0] = pre_np[sel].astype(np.uint32)
        edges[:, 1] = post_np[sel].astype(np.uint32)
        sel_w = w_np[sel]
        w_max = float(np.max(sel_w))
        w_norm = (sel_w / max(1e-6, w_max)).astype(np.float32)
    else:
        edges = np.zeros((0, 2), dtype=np.uint32)
        w_norm = np.zeros((0,), dtype=np.float32)

    neuro_indices = np.where(neuro_mask)[0].astype(np.int64)

    return {
        "num_neurons": n,
        "num_synapses": int(graph.num_synapses),
        "displayed_synapses": int(edges.shape[0]),
        "cochlea_a1_synapses": int(coch_a1_idx.size),
        "neuro_count": int(neuro_indices.size),
        "neuro_indices": neuro_indices,
        "positions_b64": base64.b64encode(np.ascontiguousarray(pos_3d, dtype=np.float32).tobytes()).decode("ascii"),
        "region_ids_b64": base64.b64encode(np.ascontiguousarray(region_ids, dtype=np.uint8).tobytes()).decode("ascii"),
        "is_inhib_b64": base64.b64encode(np.ascontiguousarray(is_inhib, dtype=np.uint8).tobytes()).decode("ascii"),
        "synapse_edges_b64": base64.b64encode(np.ascontiguousarray(edges, dtype=np.uint32).tobytes()).decode("ascii"),
        "synapse_weights_b64": base64.b64encode(np.ascontiguousarray(w_norm, dtype=np.float32).tobytes()).decode("ascii"),
    }


def _encode_ws_frame(opcode: int, payload: bytes) -> bytes:
    """Encode an unmasked server->client RFC 6455 WebSocket frame."""
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


def _encode_ws_client_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a masked client->server RFC 6455 WebSocket frame."""
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    arr = bytearray(payload)
    for i in range(len(arr)):
        arr[i] ^= mask[i & 3]
    return bytes(header) + bytes(arr)


def build_topology_json(
    graph: Any,
    max_synapses: int = 4500,
    event: str = "",
) -> Tuple[str, np.ndarray]:
    """Serialize 3D anatomical topology payload + return neurogenesis neuron indices."""
    layout = compute_anatomical_3d_layout(graph, max_synapses=max_synapses)
    neuro_idx = layout.pop("neuro_indices")
    payload_obj = {
        "type": "topology",
        "event": event,
        "regions": REGION_DEFS,
        **layout,
    }
    return json.dumps(payload_obj, separators=(",", ":")), neuro_idx


def pack_nvc1_frame(
    meta: Dict[str, Any],
    n_neurons: int,
    sim_time_ms: float,
    active_indices: np.ndarray,
    v_u8: np.ndarray,
    rate_u8: np.ndarray,
) -> bytes:
    """Pack an NVC1 binary telemetry frame as a WebSocket binary frame."""
    meta_raw = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (-len(meta_raw)) & 3
    if pad_len:
        meta_raw += b" " * pad_len
    header = struct.pack(
        "<4sIIfI",
        _BINARY_MAGIC,
        len(meta_raw),
        int(n_neurons),
        float(sim_time_ms),
        int(active_indices.size),
    )
    raw_payload = (
        header
        + meta_raw
        + np.ascontiguousarray(active_indices, dtype=np.uint32).tobytes()
        + np.ascontiguousarray(v_u8, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(rate_u8, dtype=np.uint8).tobytes()
    )
    return _encode_ws_frame(0x2, raw_payload)


class BrainVisualizerServer:
    """Background HTTP + WebSocket 3D state streamer synchronized with SNN loops."""

    def __init__(
        self,
        graph: Any,
        lif: Any,
        rust_backend: Optional[Any] = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        target_fps: float = 25.0,
        max_synapses: int = 3000,
        command_handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.graph = graph
        self.lif = lif
        self.rust_backend = rust_backend
        self.host = str(host)
        self.port = int(port)
        self.target_fps = max(1.0, float(target_fps))
        self.min_frame_interval = 1.0 / self.target_fps
        self.max_synapses = int(max_synapses)
        self._command_handler = command_handler

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._clients: Set[asyncio.Queue[bytes]] = set()
        self._client_count: int = 0

        self._layout_msg: bytes = b""
        self._neuro_indices: np.ndarray = np.zeros(0, dtype=np.int64)
        self._accum_spikes: np.ndarray = np.zeros(int(graph.num_neurons), dtype=bool)
        self._v_proxy: np.ndarray = np.full(int(graph.num_neurons), -65.0, dtype=np.float32)
        self._last_emit_wall: float = 0.0
        self._pending_event: str = ""
        self._pov_forwarder: Optional[Callable[[bytes], None]] = None

        self._rebuild_topology(graph)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/ws"

    def set_rust_backend(self, rust_backend: Optional[Any]) -> None:
        with self._lock:
            self.rust_backend = rust_backend

    def _rebuild_topology(self, graph: Any, event: str = "") -> str:
        txt, neuro_idx = build_topology_json(graph, max_synapses=self.max_synapses, event=event)
        with self._lock:
            self.graph = graph
            n = int(graph.num_neurons)
            if self._accum_spikes.size != n:
                self._accum_spikes = np.zeros(n, dtype=bool)
                self._v_proxy = np.full(n, -65.0, dtype=np.float32)
            self._neuro_indices = neuro_idx
            self._layout_msg = _encode_ws_frame(0x1, txt.encode("utf-8"))
        return txt

    def start(self, open_browser: bool = False) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run_thread, name="viz-3d-ws", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=5.0)
        if open_browser:
            try:
                webbrowser.open(self.url)
            except Exception:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(lambda: None)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def notify_topology_changed(self, graph: Any, lif: Optional[Any] = None, event: str = "neurogenesis") -> None:
        if lif is not None:
            self.lif = lif
        self._rebuild_topology(graph, event=event)
        with self._lock:
            self._pending_event = event
            frame = self._layout_msg
        self._broadcast_frame(frame)

    def _broadcast_frame(self, frame: bytes) -> None:
        loop = self._loop
        if loop is None or not loop.is_running() or self._client_count == 0:
            return

        def _push_all() -> None:
            for q in list(self._clients):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(frame)
                except asyncio.QueueFull:
                    pass

        try:
            loop.call_soon_threadsafe(_push_all)
        except RuntimeError:
            pass

    def publish_step(
        self,
        spikes: Any,
        *,
        sim_time_ms: float = 0.0,
        vocal_state: Optional[Any] = None,
        dopamine: float = 0.0,
        acetylcholine: float = 1.0,
        seizure_risk: float = 0.0,
        gaba_shunt: float = 0.0,
        rtf: float = 1.0,
        region_dw: Optional[Dict[str, float]] = None,
        mic_rms: float = 0.0,
        mic_device: str = "Local/Offline",
        cochlea_bands: Optional[List[float]] = None,
        state: str = "WAKE",
        question: str = "",
        answer: str = "",
        similarity: Optional[float] = None,
        epoch: Optional[int] = None,
        event: str = "",
    ) -> None:
        """Accumulate active spikes and broadcast a throttled NVC1 binary frame when clients listen."""
        if event:
            self._pending_event = event
        if self._client_count == 0:
            return

        n = int(self.graph.num_neurons)
        if hasattr(spikes, "detach"):
            sp_np = spikes.detach().cpu().numpy()
        else:
            sp_np = np.asarray(spikes)
        if sp_np.size >= n:
            self._accum_spikes[:n] |= sp_np[:n] > 0

        now = time.perf_counter()
        if (now - self._last_emit_wall) < self.min_frame_interval and not self._pending_event:
            return
        self._last_emit_wall = now

        active_indices = np.flatnonzero(self._accum_spikes).astype(np.uint32)
        if self.rust_backend is not None:
            rates_np = np.asarray(self.rust_backend.engine.get_rate_hz(), dtype=np.float32)[:n]
            # Smooth sub-millisecond voltage visual proxy without full Rust state copy
            self._v_proxy *= 0.65
            self._v_proxy += 0.35 * (-65.0 + 13.0 * np.clip(rates_np / 45.0, 0.0, 1.0))
            if active_indices.size > 0:
                self._v_proxy[active_indices] = -50.5
            v_np = self._v_proxy
        else:
            rates_np = self.lif.rate_hz.detach().cpu().numpy().astype(np.float32)[:n]
            v_np = self.lif.v.detach().cpu().numpy().astype(np.float32)[:n]

        v_u8 = np.clip((v_np + 70.0) * (255.0 / 20.0), 0.0, 255.0).astype(np.uint8)
        rate_u8 = np.clip(rates_np * (255.0 / 60.0), 0.0, 255.0).astype(np.uint8)

        rdict = self.graph.regions.as_dict()
        def _mean_hz(key: str) -> float:
            sl = rdict.get(key)
            if sl is None or sl.stop <= sl.start:
                return 0.0
            s, e = max(0, sl.start), min(n, sl.stop)
            return float(np.mean(rates_np[s:e])) if e > s else 0.0

        neuro_hz = float(np.mean(rates_np[self._neuro_indices])) if self._neuro_indices.size > 0 else 0.0

        ev_str = self._pending_event
        self._pending_event = ""
        self._accum_spikes.fill(False)

        meta = {
            "sim_time_ms": round(float(sim_time_ms), 1),
            "rtf": round(float(rtf), 2),
            "num_neurons": n,
            "num_synapses": int(self.graph.num_synapses),
            "active_count": int(active_indices.size),
            "drosophila_hz": round(_mean_hz("drosophila_core"), 2),
            "cochlea_hz": round(_mean_hz("cochlea_input"), 2),
            "a1_hz": round(_mean_hz("auditory_cortex_a1"), 2),
            "wernicke_hz": round(_mean_hz("wernicke_area"), 2),
            "arcuate_hz": round(_mean_hz("arcuate_fasciculus"), 2),
            "broca_hz": round(_mean_hz("broca_area"), 2),
            "m1_hz": round(_mean_hz("motor_cortex_m1"), 2),
            "gaba_hz": round(_mean_hz("gaba_safety"), 2),
            "neuro_hz": round(neuro_hz, 2),
            "region_dw": region_dw or {},
            "voicing": round(float(getattr(vocal_state, "voicing", 0.0) or 0.0), 3),
            "aspiration": round(float(getattr(vocal_state, "aspiration", 0.0) or 0.0), 3),
            "f0_hz": round(float(getattr(vocal_state, "f0_hz", 150.0) or 150.0), 1),
            "f1_hz": round(float(getattr(vocal_state, "f1_hz", 550.0) or 550.0), 1),
            "f2_hz": round(float(getattr(vocal_state, "f2_hz", 1575.0) or 1575.0), 1),
            "f3_hz": round(float(getattr(vocal_state, "f3_hz", 2550.0) or 2550.0), 1),
            "dopamine": round(float(dopamine), 4),
            "acetylcholine": round(float(acetylcholine), 3),
            "gaba_shunt": round(float(gaba_shunt), 3),
            "seizure_risk": round(float(seizure_risk), 4),
            "mic_rms": round(float(mic_rms), 4),
            "mic_device": mic_device,
            "cochlea_bands": cochlea_bands if cochlea_bands is not None else [],
            "question": question,
            "answer": answer,
            "similarity": round(float(similarity), 4) if similarity is not None else None,
            "epoch": int(epoch) if epoch is not None else None,
            "event": ev_str,
            "state": state,
        }
        frame = pack_nvc1_frame(
            meta=meta,
            n_neurons=n,
            sim_time_ms=float(sim_time_ms),
            active_indices=active_indices,
            v_u8=v_u8,
            rate_u8=rate_u8,
        )
        self._broadcast_frame(frame)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        finally:
            loop.close()

    async def _serve(self) -> None:
        server = await asyncio.start_server(self._handle_connection, self.host, self.port)
        if server.sockets:
            self.port = int(server.sockets[0].getsockname()[1])
        self._ready_event.set()
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(0.1)
        finally:
            server.close()
            await server.wait_closed()

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            writer.close()
            return

        lines = raw_hdr.decode("latin-1", errors="replace").split("\r\n")
        if not lines:
            writer.close()
            return
        req_parts = lines[0].split(" ")
        method = req_parts[0].upper() if len(req_parts) >= 1 else "GET"
        raw_path = req_parts[1] if len(req_parts) >= 2 else "/"
        if "?" in raw_path:
            path, query = raw_path.split("?", 1)
        else:
            path, query = raw_path, ""

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
            await self._handle_websocket(reader, writer, headers)
            return

        body_bytes = b""
        content_len = int(headers.get("content-length", "0") or 0)
        if content_len > 0:
            try:
                body_bytes = await asyncio.wait_for(reader.readexactly(content_len), timeout=15.0)
            except Exception:
                writer.close()
                return

        await self._handle_http(method, path, body_bytes, headers, writer, query=query)

    async def _serve_range_file(
        self,
        target: pathlib.Path,
        base_dir: pathlib.Path,
        method: str,
        headers: Dict[str, str],
        writer: asyncio.StreamWriter,
    ) -> None:
        if not target.is_relative_to(base_dir.resolve()) or not target.is_file():
            body = b"Not Found"
            writer.write(
                b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n"
                + b"Access-Control-Allow-Origin: *\r\n"
                + b"Cross-Origin-Resource-Policy: cross-origin\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
            return
        total_len = int(target.stat().st_size)
        ctype = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        rng_hdr = headers.get("range", "")
        if rng_hdr.startswith("bytes="):
            spec = rng_hdr[6:].split(",", 1)[0].strip()
            parts = spec.split("-", 1)
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if (len(parts) > 1 and parts[1]) else (total_len - 1)
            start = max(0, min(start, max(0, total_len - 1)))
            end = max(start, min(end, max(0, total_len - 1)))
            chunk_len = (end - start + 1) if total_len > 0 else 0
            with target.open("rb") as f:
                f.seek(start)
                chunk = f.read(chunk_len)
            hdr = (
                f"HTTP/1.1 206 Partial Content\r\n"
                f"Content-Type: {ctype}\r\n"
                f"Accept-Ranges: bytes\r\n"
                f"Content-Range: bytes {start}-{end}/{total_len}\r\n"
                f"Content-Length: {len(chunk)}\r\n"
                f"Access-Control-Allow-Origin: *\r\n"
                f"Cross-Origin-Resource-Policy: cross-origin\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(hdr if method == "HEAD" else hdr + chunk)
            await writer.drain()
            return
        body = target.read_bytes()
        hdr = (
            f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nAccept-Ranges: bytes\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Cross-Origin-Resource-Policy: cross-origin\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr if method == "HEAD" else hdr + body)
        await writer.drain()

    async def _handle_http(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: Dict[str, str],
        writer: asyncio.StreamWriter,
        query: str = "",
    ) -> None:
        try:
            if method == "OPTIONS":
                writer.write(
                    b"HTTP/1.1 204 No Content\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    b"Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n"
                    b"Access-Control-Allow-Headers: Content-Type, Range\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                return

            if path == "/cmd" and method == "POST":
                if self._command_handler is None:
                    err = json.dumps({"ok": False, "error": "Command handler not attached"}).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 501 Not Implemented\r\nContent-Type: application/json\r\n"
                        + b"Access-Control-Allow-Origin: *\r\n"
                        + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode("ascii")
                        + err
                    )
                    await writer.drain()
                    return
                req = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                res = await asyncio.to_thread(self._command_handler, req)
                resp = json.dumps(res, ensure_ascii=False).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                    + b"Access-Control-Allow-Origin: *\r\n"
                    + f"Content-Length: {len(resp)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + resp
                )
                await writer.drain()
                return

            if path == "/status" and method == "GET" and self._command_handler is not None:
                res = await asyncio.to_thread(self._command_handler, {"cmd": "status"})
                resp = json.dumps(res, ensure_ascii=False).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                    + b"Access-Control-Allow-Origin: *\r\n"
                    + f"Content-Length: {len(resp)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + resp
                )
                await writer.drain()
                return

            if path == "/api/youtube_load" and method == "POST":
                req = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                yt_url = str(req.get("url", "") or "").strip()
                res = await asyncio.to_thread(
                    resolve_or_download_youtube_video,
                    yt_url,
                    _YT_TMP_CACHE_DIR,
                    [_YOUTUBE_CACHE_DIR],
                )
                code_line = "200 OK" if res.get("ok") else "400 Bad Request"
                resp = json.dumps(res, ensure_ascii=False).encode("utf-8")
                writer.write(
                    f"HTTP/1.1 {code_line}\r\nContent-Type: application/json; charset=utf-8\r\n"
                    f"Access-Control-Allow-Origin: *\r\nContent-Length: {len(resp)}\r\n"
                    f"Connection: close\r\n\r\n".encode("ascii")
                    + resp
                )
                await writer.drain()
                return

            if path == "/api/youtube_status" and method == "GET":
                qs = urllib.parse.parse_qs(query)
                vid_id = re.sub(r"[^A-Za-z0-9_-]", "", (qs.get("id") or [""])[0])
                st_payload = _YT_PROGRESS.get(vid_id, {"status": "idle", "percent": 0.0})
                resp = json.dumps(st_payload, ensure_ascii=False).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                    + b"Access-Control-Allow-Origin: *\r\n"
                    + f"Content-Length: {len(resp)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + resp
                )
                await writer.drain()
                return

            if path == "/yt_video_stream" and method in ("GET", "HEAD"):
                qs = urllib.parse.parse_qs(query)
                vid_id = re.sub(r"[^A-Za-z0-9_-]", "", (qs.get("id") or [""])[0])
                vfile: Optional[pathlib.Path] = None
                vbase: pathlib.Path = _YT_TMP_CACHE_DIR
                if vid_id:
                    for bdir in (_YT_TMP_CACHE_DIR, _YOUTUBE_CACHE_DIR):
                        for ext in (".mp4", ".webm", ".ogg", ".mkv"):
                            cand = (bdir / f"{vid_id}{ext}").resolve()
                            if cand.is_relative_to(bdir.resolve()) and cand.is_file():
                                vfile, vbase = cand, bdir
                                break
                        if vfile is not None:
                            break
                if vfile is None:
                    vfile = _YT_TMP_CACHE_DIR / "_missing_.mp4"
                await self._serve_range_file(vfile, vbase, method, headers, writer)
                return

            if path == "/api/kids_videos" and method in ("GET", "HEAD"):
                _KIDS_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
                _YOUTUBE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                _YT_TMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                local_vids = []
                for fp in sorted(_KIDS_VIDEOS_DIR.iterdir()):
                    if fp.is_file() and fp.suffix.lower() in (".mp4", ".webm", ".ogg"):
                        local_vids.append(
                            {
                                "name": fp.name,
                                "title": f"MP4 Local: {fp.stem}",
                                "url": f"/media/kids_videos/{fp.name}",
                                "source": "local",
                                "keywords": _extract_title_keywords(fp.stem.replace("_", " ").replace("-", " ")),
                                "size_bytes": int(fp.stat().st_size),
                            }
                        )
                yt_vids = []
                seen_yt: Set[str] = set()
                for ydir, is_static_dir in ((_YOUTUBE_CACHE_DIR, True), (_YT_TMP_CACHE_DIR, False)):
                    for fp in sorted(ydir.iterdir()):
                        if fp.is_file() and fp.suffix.lower() in (".mp4", ".webm", ".ogg"):
                            if fp.stem in seen_yt:
                                continue
                            seen_yt.add(fp.stem)
                            meta_fp = fp.with_suffix(".json")
                            meta_j: Dict[str, Any] = {}
                            if meta_fp.is_file():
                                try:
                                    meta_j = json.loads(meta_fp.read_text(encoding="utf-8"))
                                except Exception:
                                    meta_j = {}
                            title = str(meta_j.get("title") or f"YouTube: {fp.stem}")
                            vid_key = str(meta_j.get("video_id") or fp.stem)
                            s_url = f"/yt_video_stream?id={vid_key}"
                            yt_vids.append(
                                {
                                    "name": fp.name,
                                    "video_id": vid_key,
                                    "title": f"YT: {title}",
                                    "url": f"/media/youtube_cache/{fp.name}" if is_static_dir else s_url,
                                    "stream_url": s_url,
                                    "source": "youtube",
                                    "keywords": meta_j.get("keywords") or _extract_title_keywords(title),
                                    "segments": meta_j.get("segments") or [],
                                    "size_bytes": int(fp.stat().st_size),
                                }
                            )
                payload = json.dumps(
                    {
                        "videos": local_vids + yt_vids,
                        "youtube_videos": yt_vids,
                        "builtin_lessons": _BUILTIN_KIDS_LESSONS,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                hdr = (
                    f"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                    f"Access-Control-Allow-Origin: *\r\nContent-Length: {len(payload)}\r\n"
                    f"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(hdr if method == "HEAD" else hdr + payload)
                await writer.drain()
                return

            if path.startswith("/media/kids_videos/") and method in ("GET", "HEAD"):
                _KIDS_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
                rel_v = urllib.parse.unquote(path[len("/media/kids_videos/") :]).lstrip("/")
                vtarget = (_KIDS_VIDEOS_DIR / rel_v).resolve()
                await self._serve_range_file(vtarget, _KIDS_VIDEOS_DIR, method, headers, writer)
                return

            if path.startswith("/media/youtube_cache/") and method in ("GET", "HEAD"):
                _YOUTUBE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                rel_y = urllib.parse.unquote(path[len("/media/youtube_cache/") :]).lstrip("/")
                ytarget = (_YOUTUBE_CACHE_DIR / rel_y).resolve()
                await self._serve_range_file(ytarget, _YOUTUBE_CACHE_DIR, method, headers, writer)
                return

            if method not in ("GET", "HEAD"):
                writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return

            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (_VIZ_DIR / rel).resolve()
            if not target.is_relative_to(_VIZ_DIR.resolve()) or not target.is_file():
                body = b"Not Found"
                writer.write(
                    b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + body
                )
                await writer.drain()
                return

            body = target.read_bytes()
            ctype = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
            hdr = (
                f"HTTP/1.1 200 OK\r\n"
                f"Content-Type: {ctype}\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Cache-Control: no-cache\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(hdr if method == "HEAD" else hdr + body)
            await writer.drain()
        except Exception as exc:
            err = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
            try:
                writer.write(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json; charset=utf-8\r\n"
                    + b"Access-Control-Allow-Origin: *\r\n"
                    + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + err
                )
                await writer.drain()
            except Exception:
                pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: Dict[str, str],
    ) -> None:
        key = headers.get("sec-websocket-key", "")
        if not key:
            writer.close()
            return
        accept = base64.b64encode(
            hashlib.sha1((key + _WS_MAGIC_GUID).encode("ascii")).digest()
        ).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
        writer.write(handshake)
        await writer.drain()

        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)
        with self._lock:
            init_frame = self._layout_msg
        await queue.put(init_frame)

        self._clients.add(queue)
        self._client_count = len(self._clients)

        async def _ws_writer() -> None:
            while not self._stop_event.is_set():
                frame = await queue.get()
                writer.write(frame)
                await writer.drain()

        ws_tasks: Set[asyncio.Task] = set()

        async def _dispatch_ws_cmd(req: Dict[str, Any]) -> None:
            if self._command_handler is None:
                return
            is_pov = str(req.get("cmd", "")).strip().lower() == "pov_frame"
            try:
                res = await asyncio.to_thread(self._command_handler, req)
                if is_pov:
                    return
                reply = json.dumps(
                    {
                        "type": "cmd_result",
                        "cmd": req.get("cmd"),
                        "req_id": req.get("req_id"),
                        **res,
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(_encode_ws_frame(0x1, reply))
                except asyncio.QueueFull:
                    pass
            except Exception:
                pass

        async def _ws_reader() -> None:
            try:
                while not self._stop_event.is_set():
                    b1b2 = await reader.readexactly(2)
                    opcode = b1b2[0] & 0x0F
                    masked = bool(b1b2[1] & 0x80)
                    plen = b1b2[1] & 0x7F
                    if plen == 126:
                        plen = struct.unpack("!H", await reader.readexactly(2))[0]
                    elif plen == 127:
                        plen = struct.unpack("!Q", await reader.readexactly(8))[0]
                    mask = await reader.readexactly(4) if masked else b""
                    data = await reader.readexactly(plen) if plen > 0 else b""
                    if masked and data:
                        arr = bytearray(data)
                        for i in range(len(arr)):
                            arr[i] ^= mask[i & 3]
                        data = bytes(arr)
                    if opcode == 0x8:  # Close
                        try:
                            writer.write(_encode_ws_frame(0x8, b""))
                            await writer.drain()
                        except Exception:
                            pass
                        break
                    if opcode == 0x9:  # Ping -> Pong
                        writer.write(_encode_ws_frame(0xA, data))
                        await writer.drain()
                    elif opcode == 0x1 and data:
                        if b'"pov_frame"' in data:
                            if self._pov_forwarder is not None:
                                try:
                                    self._pov_forwarder(data)
                                except Exception:
                                    pass
                                continue
                        if self._command_handler is not None:
                            try:
                                req = json.loads(data.decode("utf-8"))
                                if isinstance(req, dict) and "cmd" in req:
                                    t = asyncio.create_task(_dispatch_ws_cmd(req))
                                    ws_tasks.add(t)
                                    t.add_done_callback(ws_tasks.discard)
                            except Exception:
                                pass
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                pass

        writer_task = asyncio.create_task(_ws_writer())
        reader_task = asyncio.create_task(_ws_reader())
        try:
            done, pending = await asyncio.wait(
                [writer_task, reader_task], return_when=asyncio.FIRST_COMPLETED
            )
            for t in done:
                try:
                    t.result()
                except Exception:
                    pass
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except Exception:
            writer_task.cancel()
            reader_task.cancel()
        finally:
            self._clients.discard(queue)
            self._client_count = len(self._clients)
            try:
                writer.close()
            except Exception:
                pass


def run_standalone_demo(args: argparse.Namespace) -> None:
    """Load an encrypted checkpoint and stream live SNN neural activity to the 3D visualizer."""
    import torch
    from scipy.io import wavfile

    from core.rust_backend import RUST_AVAILABLE, RustSNNBackend
    from core.safety_gaba import GABAConfig, GABASafetyCircuit
    from main import load_encrypted_checkpoint
    from sensory_motor.cochlea import CochleaTransducer
    from sensory_motor.vocal_tract import VocalTractSynthesizer

    ckpt = pathlib.Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint: {ckpt}")

    device = torch.device("cpu")
    dt_ms = float(args.dt)
    substeps = max(1, int(args.substeps))
    step_dt = dt_ms / substeps

    graph, lif, rstdp, sim_time_ms = load_encrypted_checkpoint(
        ckpt, device=device, passphrase=args.passphrase, dt_ms=step_dt
    )
    gaba = GABASafetyCircuit(graph.regions.gaba_safety, config=GABAConfig(dt_ms=step_dt))
    cochlea = CochleaTransducer(graph.regions.cochlea_input, device=device, use_mic=False)
    vocal_tract = VocalTractSynthesizer(
        graph.regions.motor_cortex_m1, sample_rate=16000, dt_ms=dt_ms, use_speaker=bool(args.audio)
    )

    rust_backend: Optional[RustSNNBackend] = None
    if RUST_AVAILABLE and not args.no_rust:
        rust_backend = RustSNNBackend(graph=graph, lif=lif, rstdp=rstdp, gaba=gaba)

    viz = BrainVisualizerServer(
        graph=graph,
        lif=lif,
        rust_backend=rust_backend,
        host=args.host,
        port=args.port,
        target_fps=args.fps,
    )
    viz.start(open_browser=args.open)
    print(f"[Viz 3D] Servidor activo en {viz.url} (WS: {viz.ws_url})", flush=True)
    print(
        f"[Viz 3D] Checkpoint: {ckpt} | {graph.num_neurons:,} neuronas | {graph.num_synapses:,} sinapsis | "
        f"Backend: {'Rust+Rayon' if rust_backend is not None else 'PyTorch'}",
        flush=True,
    )

    # Load WAV prompts if available; otherwise generate resonant vocal probe tones
    sr = 16000
    samples_per_block = max(16, int(round(sr * dt_ms / 1000.0)))
    phrases: List[Tuple[str, str, np.ndarray]] = []
    wav_dir = pathlib.Path(args.wav_dir)
    qa_pairs = [
        ("dos más dos", "cuatro", wav_dir / "q_dos_mas_dos.wav"),
        ("uno más uno", "dos", wav_dir / "q_uno_mas_uno.wav"),
        ("cuatro menos dos", "dos", wav_dir / "q_cuatro_menos_dos.wav"),
        ("símbolo del agua", "hache dos o", wav_dir / "q_simbolo_del_agua.wav"),
    ]
    for q_txt, a_txt, wp in qa_pairs:
        if wp.exists():
            wsr, raw = wavfile.read(wp)
            arr = raw.astype(np.float32) / 32767.0
            if wsr == sr and arr.size > samples_per_block:
                phrases.append((q_txt, a_txt, arr))
    if not phrases:
        t = np.arange(int(0.65 * sr), dtype=np.float64) / sr
        tone = (
            0.35 * np.sin(2.0 * np.pi * 160.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 550.0 * t)
            + 0.18 * np.sin(2.0 * np.pi * 1450.0 * t)
        ).astype(np.float32)
        phrases = [("pulso auditivo", "vocalización libre", tone)]

    i_ext = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    step_spikes = torch.zeros(graph.num_neurons, dtype=torch.float32, device=device)
    broca_stages = graph.get_broca_stage_slices(8)
    fly_s, fly_e = graph.regions.drosophila_core.start, graph.regions.drosophila_core.stop
    dros_higher = slice(fly_s + int(0.66 * (fly_e - fly_s)), fly_e)
    idx = 0
    max_wall = float(args.duration) if args.duration is not None else None
    t_start = time.perf_counter()

    try:
        while max_wall is None or (time.perf_counter() - t_start) < max_wall:
            q_txt, a_txt, q_wav = phrases[idx % len(phrases)]
            idx += 1
            n_q_blocks = max(1, q_wav.size // samples_per_block)

            # Listen phase
            for b in range(n_q_blocks):
                if max_wall is not None and (time.perf_counter() - t_start) >= max_wall:
                    break
                tick_t0 = time.perf_counter()
                i_ext.zero_()
                blk = q_wav[b * samples_per_block : (b + 1) * samples_per_block]
                _, sal = cochlea.step(dt_ms, sim_time_ms, i_ext, external_audio=blk)
                i_ext[graph.regions.motor_cortex_m1] -= 1.2
                if rust_backend is not None:
                    rust_backend.boost_acetylcholine(sal)
                    cnt, _, _, delta = rust_backend.step_substeps(substeps, i_ext, apply_plasticity=False)
                    step_spikes.copy_(cnt)
                    sim_time_ms += delta
                else:
                    rstdp.boost_acetylcholine(sal)
                    step_spikes.zero_()
                    for _ in range(substeps):
                        i_syn = graph.propagate_spikes(lif.spikes)
                        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                        sp = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
                        step_spikes.add_(sp.to(dtype=torch.float32))
                        sim_time_ms += step_dt

                viz.publish_step(
                    step_spikes,
                    sim_time_ms=sim_time_ms,
                    vocal_state=vocal_tract.state,
                    dopamine=rstdp.dopamine,
                    acetylcholine=rstdp.acetylcholine,
                    seizure_risk=gaba.seizure_risk,
                    question=q_txt,
                    answer="(escuchando...)",
                )
                rem = (dt_ms * 1.5 / 1000.0) - (time.perf_counter() - tick_t0)
                if rem > 0.0:
                    time.sleep(rem)

            # Vocalize phase
            lif.relax_region_adaptation(graph.regions.motor_cortex_m1, scale=0.5, max_theta=0.15)
            if rust_backend is not None:
                rust_backend.relax_region_adaptation(graph.regions.motor_cortex_m1, scale=0.5, max_theta=0.15)

            for b in range(140):
                if max_wall is not None and (time.perf_counter() - t_start) >= max_wall:
                    break
                tick_t0 = time.perf_counter()
                i_ext.zero_()
                if b < 15:
                    i_ext[dros_higher] += 0.08
                    i_ext[broca_stages[0]] += 0.20
                if rust_backend is not None:
                    cnt, _, _, delta = rust_backend.step_substeps(substeps, i_ext, apply_plasticity=False)
                    step_spikes.copy_(cnt)
                    sim_time_ms += delta
                else:
                    step_spikes.zero_()
                    for _ in range(substeps):
                        i_syn = graph.propagate_spikes(lif.spikes)
                        sh = gaba.compute_feedback(lif.spikes, lif.rate_hz, i_ext)
                        sp = lif.step(i_syn, i_ext=i_ext, gaba_shunt=sh, ach_gain=rstdp.acetylcholine)
                        step_spikes.add_(sp.to(dtype=torch.float32))
                        sim_time_ms += step_dt

                _, v_state = vocal_tract.step(
                    step_spikes,
                    dt_ms=dt_ms,
                    cpg_spikes=step_spikes[graph.regions.drosophila_core],
                    enqueue_speaker=bool(args.audio),
                )
                ev = "dopamine_burst" if b == 139 else ""
                if ev:
                    if rust_backend is not None:
                        rust_backend.inject_reward(+0.25)
                    else:
                        rstdp.inject_reward(+0.25)
                viz.publish_step(
                    step_spikes,
                    sim_time_ms=sim_time_ms,
                    vocal_state=v_state,
                    dopamine=rstdp.dopamine,
                    acetylcholine=rstdp.acetylcholine,
                    seizure_risk=gaba.seizure_risk,
                    question=q_txt,
                    answer=a_txt,
                    event=ev,
                )
                rem = (dt_ms * 1.5 / 1000.0) - (time.perf_counter() - tick_t0)
                if rem > 0.0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        print("\n[Viz 3D] Detenido por el usuario.")
    finally:
        viz.stop()
        cochlea.close()
        vocal_tract.close()


def run_attach_live_bridge(args: argparse.Namespace) -> None:
    """Attach the 3D WebGL UI to one or two independent `brain_daemon.py` instances (Cerebro A + Cerebro B)."""
    import os
    import signal
    import urllib.request

    from llm_peer import LLMTutorPeer

    live_host = str(getattr(args, "live_host", "127.0.0.1"))
    live_port = int(getattr(args, "live_port", 8766))
    peer_port = int(getattr(args, "peer_port", 0) or 0)
    agent_ports: Dict[str, int] = {"A": live_port}
    if peer_port > 0 and peer_port != live_port:
        agent_ports["B"] = peer_port

    llm_peer = LLMTutorPeer()
    active_agent: Dict[str, str] = {"id": "A"}
    bicameral_state: Dict[str, Any] = {
        "enabled": True,
        "last_sync": {"A": 0.0, "B": 0.0},
    }
    social_state: Dict[str, Any] = {
        "last_relay_wall": 0.0,
        "last_student_wall": time.perf_counter(),
        "turn_depth": 0,
        "last_turn_wall": 0.0,
    }

    def _base_url(aid: str) -> str:
        port = agent_ports.get(aid, live_port)
        return f"http://{live_host}:{port}"

    def _get_json(path: str, aid: str = "A") -> Dict[str, Any]:
        with urllib.request.urlopen(f"{_base_url(aid)}{path}", timeout=20.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_cmd_to(aid: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{_base_url(aid)}/cmd", data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"ok": False, "error": f"Bridge RPC ({aid}) timeout/connection: {exc}"}

    topo_dict = _get_json("/topology", "A")
    topo_dict["agent_id"] = "A"
    topo_dict["available_agents"] = list(agent_ports.keys())
    topo_bytes = json.dumps(topo_dict, separators=(",", ":")).encode("utf-8")
    topo_frame = _encode_ws_frame(0x1, topo_bytes)
    n_neurons = int(topo_dict["num_neurons"])

    class _DummyRegions:
        def as_dict(self) -> Dict[str, slice]:
            return {}

    class _DummyGraph:
        num_neurons = n_neurons
        num_synapses = int(topo_dict.get("num_synapses", 0))
        regions = _DummyRegions()

    class _DummyLIF:
        v = np.zeros(1, dtype=np.float32)
        rate_hz = np.zeros(1, dtype=np.float32)

    viz = BrainVisualizerServer.__new__(BrainVisualizerServer)
    viz.graph = _DummyGraph()
    viz.lif = _DummyLIF()
    viz.rust_backend = None
    viz.host = str(args.host)
    viz.port = int(args.port)
    viz.target_fps = max(1.0, float(args.fps))
    viz.min_frame_interval = 1.0 / viz.target_fps
    viz.max_synapses = 4500
    viz._lock = threading.Lock()
    viz._stop_event = threading.Event()
    viz._ready_event = threading.Event()
    viz._loop = None
    viz._thread = None
    viz._clients = set()
    viz._client_count = 0
    viz._layout_msg = topo_frame
    viz._neuro_indices = np.zeros(0, dtype=np.int64)
    viz._accum_spikes = np.zeros(0, dtype=bool)
    viz._v_proxy = np.zeros(0, dtype=np.float32)
    viz._last_emit_wall = 0.0
    viz._pending_event = ""

    def _post_cmd(payload: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(payload.get("cmd", "")).strip().lower()
        if cmd == "set_bicameral_mode":
            enabled = bool(payload.get("enabled", False))
            bicameral_state["enabled"] = enabled
            results: Dict[str, Any] = {}
            for aid_k in list(agent_ports.keys()):
                results[aid_k] = _post_cmd_to(aid_k, {"cmd": "set_bicameral_mode", "enabled": enabled})
            pkt = json.dumps(
                {
                    "type": "bicameral_state",
                    "enabled": enabled,
                    "total_neurons": int(topo_dict["num_neurons"]) * len(agent_ports),
                    "agents": list(agent_ports.keys()),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            viz._broadcast_frame(_encode_ws_frame(0x1, pkt))
            return {
                "ok": True,
                "cmd": "set_bicameral_mode",
                "enabled": enabled,
                "total_neurons": int(topo_dict["num_neurons"]) * len(agent_ports),
                "results": results,
            }
        if cmd == "llm_peer_prompt":
            text_seed = str(payload.get("text", "") or "").strip()
            src_dx = float(payload.get("source_dx")) if payload.get("source_dx") is not None else None
            src_dz = float(payload.get("source_dz")) if payload.get("source_dz") is not None else None
            res = llm_peer.reply_to_student(student_text=text_seed, phonemes=[], rms=0.0, self_similarity=0.0)
            _broadcast_llm_and_feed_snn(res, delay_s=0.55, source_dx=src_dx, source_dz=src_dz)
            return {
                "ok": True,
                "cmd": "llm_peer_prompt",
                "reply": res["reply"],
                "target_word": res["target_word"],
                "board_word": res.get("board_word", res["target_word"]),
                "intent": res.get("intent", "teach_board"),
                "backend": res["backend"],
                "turn": res["turn"],
            }
        if cmd == "select_agent":
            req_id = str(payload.get("agent_id", "A")).strip().upper()
            if req_id == "LLM":
                return {"ok": True, "cmd": "select_agent", "agent_id": "LLM", "available_agents": ["A", "LLM"]}
            if req_id not in agent_ports:
                return {"ok": False, "error": f"Agente {req_id} no disponible ({list(agent_ports.keys())})"}
            active_agent["id"] = req_id
            try:
                td = _get_json("/topology", req_id)
                td["agent_id"] = req_id
                td["available_agents"] = list(agent_ports.keys())
                tf = _encode_ws_frame(0x1, json.dumps(td, separators=(",", ":")).encode("utf-8"))
                with viz._lock:
                    viz._layout_msg = tf
                viz._broadcast_frame(tf)
            except Exception:
                pass
            return {"ok": True, "cmd": "select_agent", "agent_id": req_id, "available_agents": list(agent_ports.keys())}
        target_aid = str(payload.get("agent_id") or active_agent["id"]).strip().upper()
        if target_aid not in agent_ports:
            target_aid = active_agent["id"]
        res = _post_cmd_to(target_aid, payload)
        if isinstance(res, dict):
            res.setdefault("agent_id", target_aid)
        if cmd == "grow_cortex" and isinstance(res, dict) and res.get("ok"):
            try:
                td = _get_json("/topology", target_aid)
                td["agent_id"] = target_aid
                td["available_agents"] = list(agent_ports.keys())
                tf = _encode_ws_frame(0x1, json.dumps(td, separators=(",", ":")).encode("utf-8"))
                with viz._lock:
                    viz._layout_msg = tf
                viz._broadcast_frame(tf)
            except Exception:
                pass
        return res

    viz._command_handler = _post_cmd
    viz._pov_forwarder = None

    upstream_states: Dict[str, Dict[str, Any]] = {
        aid: {"loop": None, "tx_q": None, "last_peer_push": 0.0} for aid in agent_ports
    }

    def _forward_pov_ws(raw_json_bytes: bytes) -> None:
        target_aid = active_agent["id"]
        try:
            obj = json.loads(raw_json_bytes.decode("utf-8"))
            req_aid = str(obj.get("agent_id") or "").strip().upper()
            if req_aid in upstream_states:
                target_aid = req_aid
        except Exception:
            pass
        st = upstream_states.get(target_aid)
        if not st:
            return
        up_loop = st["loop"]
        tx_q = st["tx_q"]
        if up_loop is None or tx_q is None:
            return
        frame = _encode_ws_client_frame(0x1, raw_json_bytes)

        def _enqueue() -> None:
            if tx_q.full():
                try:
                    tx_q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                tx_q.put_nowait(frame)
            except asyncio.QueueFull:
                pass

        try:
            up_loop.call_soon_threadsafe(_enqueue)
        except RuntimeError:
            pass

    viz._pov_forwarder = _forward_pov_ws

    def _sig_stop(_signum, _frame) -> None:
        viz._stop_event.set()

    signal.signal(signal.SIGTERM, _sig_stop)
    signal.signal(signal.SIGINT, _sig_stop)

    viz.start(open_browser=bool(args.open))
    peers_txt = ", ".join(f"{k}:ws://{live_host}:{p}/ws" for k, p in agent_ports.items())
    print(f"[Viz 3D --attach-live] UI en {viz.url} -> proxy WS [{peers_txt}]", flush=True)

    def _synth_tutor_waveform(text: str, phonemes: List[str], sample_rate: int = 16000) -> Tuple[str, float]:
        phs_clean = [str(p) for p in (phonemes or []) if str(p) and str(p) != "_"]
        n_syl = max(2, len(phs_clean), len(str(text or "").split()))
        dur_s = float(min(2.0, max(1.2, 0.85 + 0.14 * float(n_syl))))
        n_samp = max(160, int(round(dur_s * float(sample_rate))))
        t = np.linspace(0.0, dur_s, n_samp, dtype=np.float32)
        carrier = (
            0.55 * np.sin(2.0 * math.pi * 165.0 * t)
            + 0.30 * np.sin(2.0 * math.pi * 520.0 * t)
            + 0.18 * np.sin(2.0 * math.pi * 1450.0 * t)
        )
        env = 0.28 + 0.72 * np.abs(np.sin(math.pi * float(n_syl) * (t / max(1e-4, dur_s))))
        wav = (0.55 * carrier * env).astype(np.float32)
        return base64.b64encode(wav.tobytes()).decode("ascii"), dur_s

    def _broadcast_llm_and_feed_snn(
        llm_res: Dict[str, Any],
        delay_s: float = 0.65,
        source_dx: Optional[float] = None,
        source_dz: Optional[float] = None,
    ) -> None:
        reply_txt = str(llm_res.get("reply") or "Hola, di agua")
        target_word = str(llm_res.get("target_word") or "agua")
        board_word = str(llm_res.get("board_word") or target_word)
        intent = str(llm_res.get("intent") or "teach_board")
        phs = llm_res.get("phonemes") if isinstance(llm_res.get("phonemes"), list) else []
        intent_pos = {
            "teach_board": (1.65, -4.6),
            "praise": (1.10, -1.2),
            "listen_student": (-1.25, -2.3),
        }
        def_dx, def_dz = intent_pos.get(intent, (1.45, -2.4))
        src_dx = float(source_dx) if source_dx is not None else def_dx
        src_dz = float(source_dz) if source_dz is not None else def_dz
        wav_f32_b64, dur_s = _synth_tutor_waveform(reply_txt, phs, sample_rate=16000)

        pkt = json.dumps(
            {
                "type": "llm_peer_speech",
                "agent_id": "LLM",
                "text": reply_txt,
                "target_word": target_word,
                "board_word": board_word,
                "intent": intent,
                "mastery": float(llm_res.get("mastery", 0.0) or 0.0),
                "phonemes": phs,
                "backend": str(llm_res.get("backend") or "cognitive_es_tutor"),
                "student_heard": str(llm_res.get("student_heard") or ""),
                "source_dx": round(src_dx, 3),
                "source_dz": round(src_dz, 3),
                "duration_s": round(dur_s, 2),
                "turn": int(llm_res.get("turn") or 1),
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        viz._broadcast_frame(_encode_ws_frame(0x1, pkt))

        # Immediately send full synthesized waveform + phonemes + 3D coords to port 8766
        threading.Thread(
            target=_post_cmd_to,
            args=(
                "A",
                {
                    "cmd": "binaural_listen",
                    "audio_waveform_b64": wav_f32_b64,
                    "sample_rate": 16000,
                    "phonemes": phs,
                    "source_dx": src_dx,
                    "source_dz": src_dz,
                    "duration_s": dur_s,
                    "rms": 0.35,
                    "text": reply_txt,
                },
            ),
            daemon=True,
        ).start()

        delay_eff = max(float(delay_s), dur_s * 0.75)

        def _feed() -> None:
            if delay_eff > 0:
                time.sleep(delay_eff)
            if viz._stop_event.is_set():
                return
            if "B" in agent_ports:
                _post_cmd_to("B", {"cmd": "peer_speaking", "duration_s": 1.2})
            _post_cmd_to(
                "A",
                {
                    "cmd": "classroom_lesson",
                    "text": target_word,
                    "mode": "repeat",
                    "target_text": target_word,
                    "source_dx": src_dx,
                    "source_dz": src_dz,
                    "nonblocking": True,
                },
            )

        threading.Thread(target=_feed, daemon=True).start()

    def _relay_acoustic_social(from_aid: str, msg: Dict[str, Any]) -> None:
        now_w = time.perf_counter()
        social_state["last_student_wall"] = now_w
        if (now_w - float(social_state.get("last_relay_wall", 0.0))) < 4.5:
            return
        rms = float(msg.get("student_rms", 0.0) or 0.0)
        ans = str(msg.get("answer", "") or "").strip()
        phs = msg.get("phonemes") if isinstance(msg.get("phonemes"), list) else []
        if rms <= 0.008 or (not ans and not phs):
            return
        social_state["last_relay_wall"] = now_w
        social_state["turn_depth"] = int(social_state["turn_depth"]) + 1
        self_sim = float(msg.get("self_similarity", 0.0) or 0.0)

        def _think_and_reply() -> None:
            res = llm_peer.reply_to_student(
                student_text=ans,
                phonemes=phs,
                rms=rms,
                self_similarity=self_sim,
                dopamine=float(msg.get("dopamine", 0.1) or 0.1),
            )
            _broadcast_llm_and_feed_snn(res, delay_s=0.75)

        threading.Thread(target=_think_and_reply, daemon=True).start()

    def _idle_llm_watchdog() -> None:
        while not viz._stop_event.wait(3.0):
            now_w = time.perf_counter()
            if (now_w - float(social_state.get("last_student_wall", 0.0))) >= 22.0 and (
                now_w - float(social_state.get("last_relay_wall", 0.0))
            ) >= 22.0:
                social_state["last_relay_wall"] = now_w
                res = llm_peer.initiate_prompt()
                _broadcast_llm_and_feed_snn(res, delay_s=0.65)

    threading.Thread(target=_idle_llm_watchdog, daemon=True).start()

    async def _upstream_agent_loop(aid: str, port: int) -> None:
        max_wall = float(args.duration) if args.duration is not None else None
        t0 = time.perf_counter()
        st = upstream_states[aid]
        st["loop"] = asyncio.get_running_loop()
        while not viz._stop_event.is_set():
            if max_wall is not None and (time.perf_counter() - t0) >= max_wall:
                break
            writer = None
            tx_task: Optional[asyncio.Task] = None
            try:
                reader, writer = await asyncio.open_connection(live_host, port)
                ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
                req = (
                    f"GET /ws HTTP/1.1\r\nHost: {live_host}:{port}\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                writer.write(req)
                await writer.drain()
                await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
                tx_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
                st["tx_q"] = tx_q

                async def _upstream_writer() -> None:
                    while not viz._stop_event.is_set():
                        pkt = await tx_q.get()
                        writer.write(pkt)
                        await writer.drain()

                tx_task = asyncio.create_task(_upstream_writer())
                while not viz._stop_event.is_set():
                    if max_wall is not None and (time.perf_counter() - t0) >= max_wall:
                        break
                    try:
                        b1b2 = await asyncio.wait_for(reader.readexactly(2), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                    opcode = b1b2[0] & 0x0F
                    masked = bool(b1b2[1] & 0x80)
                    plen = b1b2[1] & 0x7F
                    if plen == 126:
                        plen = struct.unpack("!H", await reader.readexactly(2))[0]
                    elif plen == 127:
                        plen = struct.unpack("!Q", await reader.readexactly(8))[0]
                    mask = await reader.readexactly(4) if masked else b""
                    data = await reader.readexactly(plen) if plen > 0 else b""
                    if masked and data:
                        arr = bytearray(data)
                        for i in range(len(arr)):
                            arr[i] ^= mask[i & 3]
                        data = bytes(arr)
                    if opcode == 0x8:
                        break
                    if opcode == 0x2:
                        if active_agent["id"] == aid:
                            viz._broadcast_frame(_encode_ws_frame(0x2, data))
                        else:
                            now_p = time.perf_counter()
                            if (now_p - float(st["last_peer_push"])) >= 0.08:
                                st["last_peer_push"] = now_p
                                # Forward peer binary NVC1 frames so WebGL animates both 3D brains side-by-side
                                viz._broadcast_frame(_encode_ws_frame(0x2, data))
                        if bicameral_state["enabled"] and len(agent_ports) > 1 and len(data) >= 20 and data[:4] == _BINARY_MAGIC:
                            now_c = time.perf_counter()
                            if (now_c - float(bicameral_state["last_sync"].get(aid, 0.0))) >= 0.25:
                                bicameral_state["last_sync"][aid] = now_c
                                other_h = "B" if aid == "A" else "A"
                                try:
                                    meta_len = struct.unpack_from("<I", data, 4)[0]
                                    meta = json.loads(data[20 : 20 + meta_len].decode("utf-8"))
                                    callosum_req = {
                                        "cmd": "corpus_callosum",
                                        "from_agent": aid,
                                        "wernicke_hz": float(meta.get("wernicke_hz", 0.0) or 0.0),
                                        "assoc_hz": float(meta.get("multimodal_hz", 0.0) or 0.0) + float(meta.get("drosophila_hz", 0.0) or 0.0),
                                        "broca_hz": float(meta.get("broca_hz", 0.0) or 0.0),
                                        "m1_hz": float(meta.get("m1_hz", 0.0) or 0.0),
                                        "dopamine": float(meta.get("dopamine", 0.0) or 0.0),
                                    }
                                    threading.Thread(
                                        target=_post_cmd_to,
                                        args=(other_h, callosum_req),
                                        daemon=True,
                                    ).start()
                                    cal_pkt = json.dumps(
                                        {
                                            "type": "callosum_pulse",
                                            "from_agent": aid,
                                            "to_agent": other_h,
                                            "intensity": round(min(1.0, 0.35 + 0.02 * (callosum_req["wernicke_hz"] + callosum_req["assoc_hz"] + callosum_req["broca_hz"])), 3),
                                        },
                                        separators=(",", ":"),
                                    ).encode("utf-8")
                                    viz._broadcast_frame(_encode_ws_frame(0x1, cal_pkt))
                                except Exception:
                                    pass
                    elif opcode == 0x1:
                        try:
                            msg = json.loads(data.decode("utf-8"))
                            if isinstance(msg, dict):
                                msg["agent_id"] = aid
                                if msg.get("type") == "topology":
                                    msg["available_agents"] = list(agent_ports.keys())
                                    if active_agent["id"] != aid:
                                        continue
                                    tf = _encode_ws_frame(0x1, json.dumps(msg, separators=(",", ":")).encode("utf-8"))
                                    with viz._lock:
                                        viz._layout_msg = tf
                                    viz._broadcast_frame(tf)
                                    continue
                                if msg.get("type") == "classroom_audio" and msg.get("role") == "student":
                                    _relay_acoustic_social(aid, msg)
                                out = json.dumps(msg, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                                viz._broadcast_frame(_encode_ws_frame(0x1, out))
                                continue
                        except Exception:
                            pass
                        if active_agent["id"] == aid:
                            viz._broadcast_frame(_encode_ws_frame(0x1, data))
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                await asyncio.sleep(0.8)
            finally:
                st["tx_q"] = None
                if tx_task is not None:
                    tx_task.cancel()
                    try:
                        await tx_task
                    except BaseException:
                        pass
                if writer is not None:
                    try:
                        writer.close()
                    except Exception:
                        pass

    async def _run_all_upstreams() -> None:
        await asyncio.gather(*(_upstream_agent_loop(aid, port) for aid, port in agent_ports.items()))

    try:
        asyncio.run(_run_all_upstreams())
    except KeyboardInterrupt:
        print("\n[Viz 3D] Puente desconectado.", flush=True)
    finally:
        viz.stop()


def _parse_demo_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone 3D WebGL Brain Visualizer Server")
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path("checkpoints/brain_conversational_v11.safetensors"),
        help="Checkpoint cifrado a visualizar",
    )
    parser.add_argument("--passphrase", type=str, default="neuro-vocal-core-key")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--dt", type=float, default=4.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--wav-dir", type=pathlib.Path, default=pathlib.Path("media/qa_math_wavs"))
    parser.add_argument("--audio", action="store_true", help="Reproducir vocalización por altavoz")
    parser.add_argument("--open", action="store_true", help="Abrir navegador automáticamente")
    parser.add_argument("--no-rust", action="store_true", help="Usar PyTorch en lugar de neuro_rust_core")
    parser.add_argument("--duration", type=float, default=None, help="Duración máxima en segundos")
    parser.add_argument("--attach-live", action="store_true", help="Conectar al demonio continuo en vivo en lugar de cargar checkpoint")
    parser.add_argument("--live-host", type=str, default="127.0.0.1", help="Host de brain_daemon.py")
    parser.add_argument("--live-port", type=int, default=8766, help="Puerto de brain_daemon.py (Cerebro A)")
    parser.add_argument("--peer-port", type=int, default=0, help="Puerto opcional de Cerebro B independiente (ej. 8767)")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_demo_args()
    if cli_args.attach_live:
        run_attach_live_bridge(cli_args)
    else:
        run_standalone_demo(cli_args)
