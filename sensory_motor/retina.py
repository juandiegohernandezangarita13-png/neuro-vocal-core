"""Real-time Neuromorphic Webcam Retina Transducer (64x64 Fovea -> Optic Lobe).

100% pure spiking DSP & classical edge-filtering (ZERO OCR, YOLO, CLIP, or DNNs):
- Non-blocking OpenCV webcam capture (`--camera-device 0`) with synthetic fallback
- Centered 64x64 foveal crop + adaptive local thresholding for crisp text/shapes
- 4 oriented Gabor receptive fields (0, 45, 90, 135 deg) mimicking Drosophila T4/T5 & V1
- ON/OFF temporal luminance contrast (I_t - I_{t-1})
- Calibrated so high-contrast shapes/letters drive `optic_lobe` at 10-35 Hz,
  while a blank wall stays < 3 Hz.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional, Tuple

import numpy as np
import torch

try:
    import cv2
    HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    HAS_CV2 = False


SHADE_CHARS = " .:-=+*#%@"


def _build_gabor_kernels(ksize: int = 7) -> List[np.ndarray]:
    """Create 4 oriented Gabor edge-detector kernels (0, 45, 90, 135 deg)."""
    kernels = []
    thetas = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    if HAS_CV2:
        for th in thetas:
            k = cv2.getGaborKernel(
                (ksize, ksize), sigma=1.6, theta=th, lambd=4.0, gamma=0.5, psi=0.0, ktype=cv2.CV_32F
            )
            k -= k.mean()
            norm = np.sum(np.abs(k))
            if norm > 1e-6:
                k /= norm
            kernels.append(k)
    else:
        for _ in thetas:
            k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
            kernels.append(k)
    return kernels


def render_flashcard(
    text: str,
    size: int = 64,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a high-contrast 64x64 visual flashcard (float32 in [0, 1]) with optional jitter."""
    canvas = np.full((size, size), 255, dtype=np.uint8)
    if HAS_CV2:
        has_tilde = "Ñ" in text
        draw_text = text.replace("Ñ", "N")
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.45 if len(draw_text) == 1 else (0.85 if len(draw_text) <= 2 else (0.62 if len(draw_text) == 3 else 0.50))
        thickness = 3 if len(draw_text) <= 2 else 2
        (tw, th), _ = cv2.getTextSize(draw_text, font, scale, thickness)
        if len(draw_text) > 1 and tw > size - 6:
            scale = max(0.28, scale * (size - 6) / max(1, tw))
            thickness = 1 if scale < 0.38 else thickness
            (tw, th), _ = cv2.getTextSize(draw_text, font, scale, thickness)
        x = max(2, (size - tw) // 2)
        y = min(size - 4, (size + th) // 2 + (3 if has_tilde else 0))
        cv2.putText(canvas, draw_text, (x, y), font, scale, (0,), thickness, cv2.LINE_AA)
        if has_tilde:
            ty = max(4, y - th - 5)
            cv2.line(canvas, (x + 2, ty), (x + max(10, tw // 2), ty), (0,), 2, cv2.LINE_AA)

        if augment:
            r = rng or np.random.default_rng()
            angle = float(r.uniform(-8.0, 8.0))
            zoom = float(r.uniform(0.88, 1.12))
            dx = float(r.uniform(-4.0, 4.0))
            dy = float(r.uniform(-4.0, 4.0))
            mat = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, zoom)
            mat[0, 2] += dx
            mat[1, 2] += dy
            canvas = cv2.warpAffine(
                canvas, mat, (size, size), borderMode=cv2.BORDER_CONSTANT, borderValue=(255,)
            )
    else:
        canvas[16:48, 24:40] = 0
    return canvas.astype(np.float32) / 255.0


class RetinaTransducer:
    """Converts webcam frames or visual flashcards into optic_lobe SNN currents."""

    def __init__(
        self,
        optic_slice: slice,
        device: torch.device,
        fovea_size: int = 64,
        camera_device: int = 0,
        use_camera: bool = True,
        gain: float = 1.45,
    ) -> None:
        self.optic_slice = optic_slice
        self.num_neurons = max(0, optic_slice.stop - optic_slice.start)
        self.device = device
        self.fovea_size = int(fovea_size)
        self.camera_device = int(camera_device)
        self.gain = float(gain)

        self.kernels = _build_gabor_kernels(ksize=7)
        self.prev_fovea = np.zeros((self.fovea_size, self.fovea_size), dtype=np.float32)
        self.last_fovea = np.zeros((self.fovea_size, self.fovea_size), dtype=np.float32)
        self.last_activity = np.zeros((self.fovea_size, self.fovea_size), dtype=np.float32)
        self.camera_name: str = "Synthetic"
        self.camera_active: bool = False

        # Map 64x64 pixels (4096) to optic_lobe neurons
        n_pixels = self.fovea_size * self.fovea_size
        if self.num_neurons > 0:
            self.pixel_map = torch.linspace(
                0, n_pixels - 1, steps=self.num_neurons, device=self.device
            ).long()
        else:
            self.pixel_map = torch.empty(0, dtype=torch.long, device=self.device)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap = None

        if use_camera and HAS_CV2 and self.num_neurons > 0:
            self._start_camera()

    def _start_camera(self) -> None:  # pragma: no cover
        try:
            cap = cv2.VideoCapture(self.camera_device)
            if not cap.isOpened():
                cap.release()
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                return
            self._cap = cap
            self.camera_active = True
            self.camera_name = f"Device {self.camera_device}"
            with self._lock:
                self._latest_frame = frame
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
        except Exception:
            self.camera_active = False
            self.camera_name = "Synthetic"

    def _capture_loop(self) -> None:  # pragma: no cover
        while not self._stop_event.is_set() and self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
            else:
                time.sleep(0.01)

    def reset_state(self) -> None:
        """Clear foveal afterimage and temporal motion buffers between visual fixations."""
        self.prev_fovea.fill(0.0)
        self.last_fovea.fill(0.0)
        self.last_activity.fill(0.0)

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.camera_active = False

    def _preprocess_fovea(self, frame: np.ndarray) -> np.ndarray:
        """Center-crop, resize to 64x64, and apply adaptive local thresholding."""
        if frame.ndim == 3:
            if HAS_CV2:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = np.mean(frame, axis=2)
        else:
            gray = frame

        h, w = gray.shape[:2]
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = gray[y0 : y0 + side, x0 : x0 + side]

        if HAS_CV2:
            if crop.dtype != np.uint8:
                crop_u8 = np.clip(crop * (255.0 if crop.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            else:
                crop_u8 = crop
            resized = cv2.resize(crop_u8, (self.fovea_size, self.fovea_size), interpolation=cv2.INTER_AREA)
            # Adaptive local threshold highlights dark marker ink / text on white paper
            thresh = cv2.adaptiveThreshold(
                resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 8
            )
            return thresh.astype(np.float32) / 255.0

        # Pure NumPy fallback
        arr = crop.astype(np.float32)
        if arr.max() > 1.0:
            arr /= 255.0
        return np.clip(1.0 - arr, 0.0, 1.0)

    def _extract_edge_and_motion(self, fovea: np.ndarray) -> np.ndarray:
        """Compute 4-orientation Gabor edge response + ON/OFF temporal contrast."""
        if HAS_CV2:
            edge_max = np.zeros_like(fovea)
            for k in self.kernels:
                resp = np.abs(cv2.filter2D(fovea, cv2.CV_32F, k))
                edge_max = np.maximum(edge_max, resp)
        else:
            gx = np.abs(np.diff(fovea, axis=1, prepend=fovea[:, :1]))
            gy = np.abs(np.diff(fovea, axis=0, prepend=fovea[:1, :]))
            edge_max = np.clip(gx + gy, 0.0, 1.0)

        temporal = np.abs(fovea - self.prev_fovea)
        self.prev_fovea = 0.75 * self.prev_fovea + 0.25 * fovea
        # Combine spatial edge orientation + temporal luminance change + foveal ink density
        activity = np.clip(0.55 * fovea + 0.85 * edge_max + 0.45 * temporal, 0.0, 1.0)
        return activity.astype(np.float32)

    @torch.no_grad()
    def step(
        self,
        i_ext: torch.Tensor,
        external_frame: Optional[np.ndarray] = None,
        is_preformatted_fovea: bool = False,
    ) -> Tuple[np.ndarray, float]:
        """Process current webcam, POV eye frame, or flashcard and inject currents into `optic_lobe`."""
        if self.num_neurons == 0:
            return self.last_activity, 0.0

        if external_frame is not None:
            if is_preformatted_fovea:
                arr = np.asarray(external_frame, dtype=np.float32)
                if arr.ndim == 3:
                    arr = np.mean(arr, axis=2)
                if arr.size > 0 and float(arr.max()) > 1.0:
                    arr = arr / 255.0
                if arr.shape != (self.fovea_size, self.fovea_size):
                    if arr.size == 0:
                        arr = np.zeros((self.fovea_size, self.fovea_size), dtype=np.float32)
                    elif HAS_CV2:
                        arr = cv2.resize(arr, (self.fovea_size, self.fovea_size), interpolation=cv2.INTER_AREA)
                    else:
                        yi = np.linspace(0, max(0, arr.shape[0] - 1), self.fovea_size).astype(int)
                        xi = np.linspace(0, max(0, arr.shape[1] - 1), self.fovea_size).astype(int)
                        arr = arr[np.ix_(yi, xi)]
                fovea = np.clip(arr, 0.0, 1.0).astype(np.float32)
            else:
                fovea = self._preprocess_fovea(external_frame)
        elif self.camera_active:
            with self._lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None
            fovea = self._preprocess_fovea(frame) if frame is not None else np.zeros_like(self.last_fovea)
        else:
            fovea = np.zeros((self.fovea_size, self.fovea_size), dtype=np.float32)

        self.last_fovea = fovea
        activity = self._extract_edge_and_motion(fovea)
        self.last_activity = activity

        flat = torch.from_numpy(activity.ravel()).to(device=self.device)
        drive = flat[self.pixel_map] * self.gain
        i_ext[self.optic_slice] += drive

        salience = float(np.mean(activity))
        return activity, salience

    def get_ascii_preview(self, width: int = 16, height: int = 8) -> List[str]:
        """Return a compact 16x8 ASCII shade grid of what the fovea currently sees."""
        img = self.last_fovea
        if img.size == 0:
            return [" " * width for _ in range(height)]
        rows = np.array_split(img, height, axis=0)
        lines: List[str] = []
        for r in rows:
            cols = np.array_split(r, width, axis=1)
            chars = []
            for c in cols:
                v = float(np.mean(c))
                idx = int(np.clip(round(v * (len(SHADE_CHARS) - 1)), 0, len(SHADE_CHARS) - 1))
                chars.append(SHADE_CHARS[idx])
            lines.append("".join(chars))
        return lines


def decode_retina_frame_b64(frame_b64: str, size: int = 64) -> np.ndarray:
    """Decode base64 uint8 grayscale bytes (size x size) into normalized float32 [0, 1] image."""
    import base64

    target = max(8, int(size))
    if not frame_b64:
        return np.zeros((target, target), dtype=np.float32)
    raw = np.frombuffer(base64.b64decode(frame_b64), dtype=np.uint8)
    expected = target * target
    if raw.size == expected:
        return (raw.reshape(target, target).astype(np.float32)) / 255.0
    if raw.size > expected:
        return (raw[:expected].reshape(target, target).astype(np.float32)) / 255.0
    padded = np.zeros(expected, dtype=np.float32)
    if raw.size > 0:
        padded[: raw.size] = raw.astype(np.float32) / 255.0
    return padded.reshape(target, target)


def decode_pov_frame_b64(
    b64_str: str,
    width: int = 80,
    height: int = 40,
    target_size: int = 64,
) -> np.ndarray:
    """Decode base64 raw uint8 gray (W*H) or RGB (W*H*3) POV frame and resize to (target_size, target_size)."""
    import base64

    w = max(1, int(width))
    h = max(1, int(height))
    t = max(8, int(target_size))
    if not b64_str:
        return np.zeros((t, t), dtype=np.float32)
    try:
        raw = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    except Exception:
        return np.zeros((t, t), dtype=np.float32)

    px = w * h
    if raw.size >= px * 3:
        rgb = raw[: px * 3].reshape(h, w, 3).astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    elif raw.size >= px:
        gray = raw[:px].reshape(h, w).astype(np.float32)
    else:
        return np.zeros((t, t), dtype=np.float32)

    if gray.shape != (t, t):
        if HAS_CV2:
            gray = cv2.resize(gray, (t, t), interpolation=cv2.INTER_AREA)
        else:
            yi = np.linspace(0, max(0, h - 1), t).astype(int)
            xi = np.linspace(0, max(0, w - 1), t).astype(int)
            gray = gray[np.ix_(yi, xi)]
    return np.clip(gray / 255.0, 0.0, 1.0).astype(np.float32)
