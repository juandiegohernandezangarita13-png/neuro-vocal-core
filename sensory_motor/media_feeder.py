"""High-speed media ingestion pipeline with VAD energy gate.

Streams 16 kHz mono PCM float32 audio from:
- Local video/audio files (.mp4, .mkv, .webm, .wav, .mp3, .flac, .ogg, .m4a)
- Directories of media files
- Direct URLs (e.g., YouTube) via `yt-dlp` -> `ffmpeg` pipe (zero disk bloat)

Includes an energy-based Voice Activity Detection (VAD) gate that skips silent
stretches instantaneously and yields dense speech phrase chunks (0.4s - 1.2s).
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np
from scipy import signal
from scipy.io import wavfile

try:
    import imageio_ffmpeg
except Exception:  # pragma: no cover
    imageio_ffmpeg = None


SUPPORTED_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".webm",
    ".avi",
    ".mov",
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
}


@dataclass
class MediaChunk:
    """A dense, VAD-gated speech/audio phrase ready for cochlear transduction."""

    samples: np.ndarray  # float32 mono 16kHz
    start_sec: float
    end_sec: float
    source_name: str


def _get_ffmpeg_exe() -> str:
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError(
        "No ffmpeg binary found. Install `imageio-ffmpeg` or add `ffmpeg` to PATH."
    )


def _is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def _discover_sources(source: str) -> List[str]:
    if _is_url(source):
        return [source]
    p = pathlib.Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Media source not found: {source}")
    if p.is_file():
        return [str(p)]
    files = sorted(
        str(f) for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No supported media files found in directory: {source}")
    return files


def _iter_pcm_blocks(
    source: str,
    sample_rate: int = 16000,
    block_samples: int = 320,  # 20 ms at 16 kHz
) -> Iterator[np.ndarray]:
    """Yield 20 ms float32 mono PCM blocks from a file or URL."""
    if not _is_url(source) and pathlib.Path(source).suffix.lower() == ".wav":
        try:
            sr, data = wavfile.read(source)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if np.issubdtype(data.dtype, np.integer):
                max_val = float(np.iinfo(data.dtype).max)
                audio = (data.astype(np.float32) / max_val)
            else:
                audio = data.astype(np.float32)
            if sr != sample_rate and audio.size > 0:
                num_out = max(1, int(round(audio.size * sample_rate / sr)))
                audio = signal.resample(audio, num_out).astype(np.float32)
            for idx in range(0, audio.size, block_samples):
                blk = audio[idx : idx + block_samples]
                if blk.size > 0:
                    yield blk
            return
        except Exception:
            pass  # Fall back to ffmpeg for non-PCM/compressed WAV

    ffmpeg_exe = _get_ffmpeg_exe()
    ytdlp_proc: Optional[subprocess.Popen] = None

    if _is_url(source):
        ytdlp_exe = shutil.which("yt-dlp") or "yt-dlp"
        ytdlp_proc = subprocess.Popen(
            [ytdlp_exe, "-f", "bestaudio/best", "-o", "-", "--quiet", "--no-warnings", source],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        ffmpeg_cmd = [
            ffmpeg_exe,
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ]
        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=ytdlp_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if ytdlp_proc.stdout is not None:
            ytdlp_proc.stdout.close()
    else:
        ffmpeg_cmd = [
            ffmpeg_exe,
            "-loglevel",
            "error",
            "-i",
            source,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ]
        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    bytes_per_block = block_samples * 4
    try:
        assert ffmpeg_proc.stdout is not None
        while True:
            raw = ffmpeg_proc.stdout.read(bytes_per_block)
            if not raw:
                break
            n_floats = len(raw) // 4
            if n_floats > 0:
                yield np.frombuffer(raw[: n_floats * 4], dtype=np.float32).copy()
    finally:
        if ffmpeg_proc.stdout is not None:
            ffmpeg_proc.stdout.close()
        ffmpeg_proc.wait(timeout=5)
        if ytdlp_proc is not None:
            ytdlp_proc.wait(timeout=5)


class MediaFeeder:
    """Streams VAD-gated speech phrase chunks from media files, folders, or URLs."""

    def __init__(
        self,
        source: str,
        sample_rate: int = 16000,
        min_chunk_sec: float = 0.45,
        max_chunk_sec: float = 1.25,
        vad_rms_threshold: float = 0.012,
        hangover_blocks: int = 8,
    ) -> None:
        self.source = source
        self.sources = _discover_sources(source)
        self.sample_rate = int(sample_rate)
        self.block_samples = max(160, int(self.sample_rate * 0.02))  # 20 ms
        self.min_samples = int(min_chunk_sec * self.sample_rate)
        self.max_samples = int(max_chunk_sec * self.sample_rate)
        self.vad_rms_threshold = float(vad_rms_threshold)
        self.hangover_blocks = int(hangover_blocks)

    def iter_chunks(self, epochs: int = 1) -> Iterator[MediaChunk]:
        """Iterate over VAD-filtered speech chunks for `epochs` passes."""
        for _ in range(max(1, epochs)):
            for src in self.sources:
                src_name = src if _is_url(src) else pathlib.Path(src).name
                buf: List[np.ndarray] = []
                buf_samples = 0
                silence_streak = 0
                total_samples = 0
                chunk_start_sample = 0

                for blk in _iter_pcm_blocks(
                    src, sample_rate=self.sample_rate, block_samples=self.block_samples
                ):
                    rms = float(np.sqrt(np.mean(blk * blk)))
                    is_active = rms >= self.vad_rms_threshold

                    if is_active:
                        if buf_samples == 0:
                            chunk_start_sample = total_samples
                        buf.append(blk)
                        buf_samples += blk.size
                        silence_streak = 0
                    elif buf_samples > 0:
                        silence_streak += 1
                        if silence_streak <= self.hangover_blocks:
                            buf.append(blk)
                            buf_samples += blk.size
                        else:
                            if buf_samples >= self.min_samples:
                                samples = np.concatenate(buf)
                                yield MediaChunk(
                                    samples=samples,
                                    start_sec=chunk_start_sample / self.sample_rate,
                                    end_sec=(chunk_start_sample + samples.size) / self.sample_rate,
                                    source_name=src_name,
                                )
                            buf.clear()
                            buf_samples = 0
                            silence_streak = 0

                    if buf_samples >= self.max_samples:
                        samples = np.concatenate(buf)
                        yield MediaChunk(
                            samples=samples,
                            start_sec=chunk_start_sample / self.sample_rate,
                            end_sec=(chunk_start_sample + samples.size) / self.sample_rate,
                            source_name=src_name,
                        )
                        buf.clear()
                        buf_samples = 0
                        silence_streak = 0

                    total_samples += blk.size

                if buf_samples >= self.min_samples:
                    samples = np.concatenate(buf)
                    yield MediaChunk(
                        samples=samples,
                        start_sec=chunk_start_sample / self.sample_rate,
                        end_sec=(chunk_start_sample + samples.size) / self.sample_rate,
                        source_name=src_name,
                    )


CURRICULUM_YTDLP_QUERIES = [
    ("en_vowels_phonetics", "ytsearch1:english vowel sounds pronunciation clear slow"),
    ("es_vowels_phonetics", "ytsearch1:pronunciacion vocales espanol clara"),
    ("en_clear_speech", "ytsearch1:english clear slow reading practice"),
    ("es_clear_speech", "ytsearch1:lectura lenta pronunciacion espanol"),
]

# Open-access direct speech samples (Wikimedia / public domain speech) as fallback
OPEN_SPEECH_FALLBACK_URLS = [
    (
        "en_librispeech_sample",
        "https://upload.wikimedia.org/wikipedia/commons/c/c8/Example.ogg",
    ),
    (
        "en_vowel_a",
        "https://upload.wikimedia.org/wikipedia/commons/6/65/Open_front_unrounded_vowel.ogg",
    ),
    (
        "es_vowel_e",
        "https://upload.wikimedia.org/wikipedia/commons/e/e0/Close-mid_front_unrounded_vowel.ogg",
    ),
    (
        "es_vowel_o",
        "https://upload.wikimedia.org/wikipedia/commons/8/84/Close-mid_back_rounded_vowel.ogg",
    ),
]


def _convert_to_16k_wav(src_path_or_url: str, dest_wav: pathlib.Path, max_sec: int = 50) -> bool:
    """Transcode any audio/video file or stream into a lightweight 16kHz mono WAV."""
    try:
        ffmpeg_exe = _get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            src_path_or_url,
            "-t",
            str(max_sec),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dest_wav),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
        return res.returncode == 0 and dest_wav.exists() and dest_wav.stat().st_size > 8000
    except Exception:
        return False


def _synthesize_phonetic_fallback(dest_wav: pathlib.Path, formants_seq: List[tuple]) -> None:
    """Generate a clean multi-formant phonetic vowel/syllable WAV if offline."""
    sr = 16000
    segments = []
    for f0, f1, f2, dur in formants_seq:
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        env = np.sin(np.pi * np.arange(n) / max(1, n - 1)) ** 0.4
        sig = env * (
            0.40 * np.sin(2.0 * np.pi * f0 * t)
            + 0.35 * np.sin(2.0 * np.pi * f1 * t)
            + 0.25 * np.sin(2.0 * np.pi * f2 * t)
        )
        segments.append(sig.astype(np.float32))
        segments.append(np.zeros(int(sr * 0.15), dtype=np.float32))
    audio = np.concatenate(segments)
    wavfile.write(dest_wav, sr, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))


def _synthesize_cv_syllables(dest_wav: pathlib.Path) -> None:
    """Synthesize crisp isolated vowels (a,e,i,o,u) and CV syllables (ma,pa,ba,la,ho-la)."""
    sr = 16000
    # (f0, f1_start, f1_end, f2_start, f2_end, dur_s, burst_ms, pause_s)
    syllables = [
        # Isolated vowels: a, e, i, o, u
        (135, 750, 750, 1150, 1150, 0.35, 0, 0.25),
        (145, 480, 480, 1950, 1950, 0.35, 0, 0.25),
        (155, 280, 280, 2300, 2300, 0.35, 0, 0.25),
        (140, 500, 500, 880, 880, 0.35, 0, 0.25),
        (130, 300, 300, 800, 800, 0.35, 0, 0.30),
        # ma-ma (nasal murmur -> /a/)
        (140, 250, 750, 950, 1150, 0.28, 0, 0.12),
        (140, 250, 750, 950, 1150, 0.28, 0, 0.30),
        # pa-pa (plosive burst -> /a/)
        (145, 300, 750, 1000, 1150, 0.26, 25, 0.12),
        (145, 300, 750, 1000, 1150, 0.26, 25, 0.30),
        # ba-ba (voiced plosive -> /a/)
        (130, 260, 740, 900, 1150, 0.26, 15, 0.12),
        (130, 260, 740, 900, 1150, 0.26, 15, 0.30),
        # la-la
        (150, 350, 750, 1600, 1150, 0.26, 0, 0.12),
        (150, 350, 750, 1600, 1150, 0.26, 0, 0.30),
        # ho-la
        (140, 500, 500, 880, 880, 0.24, 30, 0.10),
        (148, 350, 750, 1600, 1150, 0.28, 0, 0.25),
    ]
    segments = []
    rng = np.random.default_rng(77)
    for f0, f1a, f1b, f2a, f2b, dur, burst_ms, pause_s in syllables:
        n = int(sr * dur)
        u = np.linspace(0.0, 1.0, n)
        f1 = f1a + (f1b - f1a) * u
        f2 = f2a + (f2b - f2a) * u
        env = np.sin(np.pi * u) ** 0.35
        ph1 = np.cumsum(2.0 * np.pi * f1 / sr)
        ph2 = np.cumsum(2.0 * np.pi * f2 / sr)
        t = np.arange(n, dtype=np.float64) / sr
        sig = env * (
            0.38 * np.sin(2.0 * np.pi * f0 * t)
            + 0.36 * np.sin(ph1)
            + 0.26 * np.sin(ph2)
        )
        if burst_ms > 0:
            nb = min(n, int(sr * burst_ms / 1000.0))
            sig[:nb] += rng.normal(0.0, 0.18, size=nb)
        segments.append(sig.astype(np.float32))
        segments.append(np.zeros(int(sr * pause_s), dtype=np.float32))
    audio = np.concatenate(segments)
    wavfile.write(dest_wav, sr, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))


def fetch_auto_curriculum(
    media_dir: pathlib.Path = pathlib.Path("media"),
    max_clip_sec: int = 45,
) -> pathlib.Path:
    """Auto-fetch 3-4 short, clear-speech clips into `media/` as 16kHz mono WAVs.

    Tries `yt-dlp` + `imageio-ffmpeg` first, falls back to open-access speech URLs,
    and finally to a synthetic multi-formant phonetic corpus if offline.
    """
    media_dir.mkdir(parents=True, exist_ok=True)
    cv_wav = media_dir / "phonetic_cv_syllables.wav"
    if not cv_wav.exists():
        _synthesize_cv_syllables(cv_wav)
        print(f"[Curriculum] Generated crisp CV syllable & vowel track: {cv_wav.name}")

    cached_wavs = sorted(media_dir.glob("*.wav"))
    if len(cached_wavs) >= 3:
        print(f"[Curriculum] Using {len(cached_wavs)} cached 16kHz WAV clips in {media_dir}")
        return media_dir

    fetched = 0

    # 1. Try yt-dlp clear-speech search queries via active Python environment
    for name, query in CURRICULUM_YTDLP_QUERIES:
        dest_wav = media_dir / f"{name}.wav"
        if dest_wav.exists() and dest_wav.stat().st_size > 8000:
            fetched += 1
            continue
        tmp_raw = media_dir / f"_tmp_{name}.m4a"
        try:
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "yt_dlp",
                    "-f",
                    "bestaudio/best",
                    "--match-filter",
                    "duration < 180",
                    "--no-playlist",
                    "--quiet",
                    "--no-warnings",
                    "-o",
                    str(tmp_raw),
                    query,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=35,
            )
            if res.returncode == 0 and tmp_raw.exists():
                if _convert_to_16k_wav(str(tmp_raw), dest_wav, max_sec=max_clip_sec):
                    fetched += 1
                    print(f"[Curriculum] Fetched & cached {dest_wav.name} via yt-dlp")
        except Exception:
            pass
        finally:
            if tmp_raw.exists():
                tmp_raw.unlink(missing_ok=True)

    # 2. Fallback to open-access speech URLs if yt-dlp yielded < 3 clips
    if fetched < 3:
        for name, url in OPEN_SPEECH_FALLBACK_URLS:
            if fetched >= 4:
                break
            dest_wav = media_dir / f"{name}.wav"
            if dest_wav.exists() and dest_wav.stat().st_size > 8000:
                fetched += 1
                continue
            tmp_ogg = media_dir / f"_tmp_{name}.ogg"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "NeuroVocalCore/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp, open(tmp_ogg, "wb") as out:
                    out.write(resp.read())
                if _convert_to_16k_wav(str(tmp_ogg), dest_wav, max_sec=max_clip_sec):
                    fetched += 1
                    print(f"[Curriculum] Fetched & cached {dest_wav.name} via open-speech fallback")
            except Exception:
                pass
            finally:
                if tmp_ogg.exists():
                    tmp_ogg.unlink(missing_ok=True)

    # 3. Guaranteed offline phonetic vowel/formant fallback if network blocked
    if fetched < 3:
        fallback_specs = [
            ("phonetic_vowels_es.wav", [(135, 730, 1090, 0.7), (145, 530, 1840, 0.7), (155, 270, 2290, 0.7), (140, 570, 840, 0.7), (130, 300, 870, 0.7)]),
            ("phonetic_vowels_en.wav", [(125, 660, 1720, 0.65), (135, 390, 1990, 0.65), (145, 730, 1090, 0.65), (130, 440, 1020, 0.65)]),
            ("phonetic_cadence_mix.wav", [(140, 500, 1500, 0.6), (165, 420, 1900, 0.6), (125, 650, 1150, 0.6), (150, 320, 2100, 0.6)]),
        ]
        for fname, seq in fallback_specs:
            dest_wav = media_dir / fname
            if not dest_wav.exists():
                _synthesize_phonetic_fallback(dest_wav, seq)
                print(f"[Curriculum] Synthesized offline phonetic fallback {dest_wav.name}")

    return media_dir
