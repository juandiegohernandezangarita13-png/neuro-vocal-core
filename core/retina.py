"""Biomimetic Human Binocular Retina (Fovea vs. Periphery, DoG ON/OFF Ganglion Cells & Saccades).

Pure NumPy neuromorphic visual front-end (zero heavy DNN/CNN dependencies):
- Binocular disparity: slightly offset left & right retinal fields (+/- 2 px horizontal disparity)
- Fovea (central high-resolution 24x24 crop around fixation): fine DoG ON-center / OFF-center cells
- Periphery (coarse 16x16 subsampled wide field): broad DoG + temporal motion |P_t - P_{t-1}| (rods)
- Saccadic reflex: peripheral motion centroid generates a saccade vector redirecting foveal fixation
- Zero firing on flat uniform walls; crisp spiking on text edges, contrast, and motion.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    s = max(0.35, float(sigma))
    radius = max(1, int(np.ceil(2.5 * s)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x * x) / (s * s))
    k /= max(1e-6, float(np.sum(k)))
    return k.astype(np.float32)


def _gaussian_blur_2d(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast separable 2D Gaussian blur on 2D float32 image using reflect padding."""
    k = _gaussian_kernel_1d(sigma)
    r = k.size // 2
    if img.shape[0] < 2 or img.shape[1] < 2 or r == 0:
        return img
    # Horizontal pass
    pad_h = np.pad(img, ((0, 0), (r, r)), mode="edge")
    out_h = np.zeros_like(img, dtype=np.float32)
    for i, w in enumerate(k):
        out_h += w * pad_h[:, i : i + img.shape[1]]
    # Vertical pass
    pad_v = np.pad(out_h, ((r, r), (0, 0)), mode="edge")
    out_v = np.zeros_like(img, dtype=np.float32)
    for i, w in enumerate(k):
        out_v += w * pad_v[i : i + img.shape[0], :]
    return out_v


def _dog_on_off(img: np.ndarray, sigma_c: float, sigma_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Difference-of-Gaussians ganglion cell response: ON-center and OFF-center."""
    c = _gaussian_blur_2d(img, sigma_c)
    s = _gaussian_blur_2d(img, sigma_s)
    diff = c - s
    on_map = np.clip(diff, 0.0, 1.0)
    off_map = np.clip(-diff, 0.0, 1.0)
    return on_map, off_map


def _to_64_luma(frame_img: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame_img, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        else:
            arr = arr[:, :, 0]
    if arr.size == 0:
        return np.zeros((64, 64), dtype=np.float32)
    if float(np.max(arr)) > 1.5:
        arr = arr * (1.0 / 255.0)
    arr = np.clip(arr, 0.0, 1.0)
    h, w = arr.shape
    if h == 64 and w == 64:
        return arr.astype(np.float32)
    yi = np.linspace(0, h - 1, 64).astype(np.int64)
    xi = np.linspace(0, w - 1, 64).astype(np.int64)
    return arr[yi[:, None], xi[None, :]].astype(np.float32)


class BiomimeticBinocularRetina:
    """Binocular foveal/peripheral DoG ON/OFF retina with peripheral motion saccades."""

    def __init__(self, fov_size: int = 24, periph_size: int = 16, disparity_px: int = 2) -> None:
        self.fov_size = int(fov_size)
        self.periph_size = int(periph_size)
        self.disparity_px = int(disparity_px)
        self.fix_x: float = 0.0
        self.fix_y: float = 0.0
        self.saccade_dx: float = 0.0
        self.saccade_dy: float = 0.0
        self.saccade_active: bool = False
        self.prev_periph_l: Optional[np.ndarray] = None
        self.prev_periph_r: Optional[np.ndarray] = None

    def _sample_eye(self, img64: np.ndarray, shift_x: int) -> Tuple[np.ndarray, np.ndarray]:
        eye = np.roll(img64, shift=shift_x, axis=1)
        if shift_x > 0:
            eye[:, :shift_x] = eye[:, shift_x : shift_x + 1]
        elif shift_x < 0:
            eye[:, shift_x:] = eye[:, shift_x - 1 : shift_x]

        half_f = self.fov_size // 2
        cx = int(np.clip(round(32.0 + self.fix_x * 24.0), half_f, 64 - half_f))
        cy = int(np.clip(round(32.0 + self.fix_y * 24.0), half_f, 64 - half_f))
        fovea = eye[cy - half_f : cy + half_f, cx - half_f : cx + half_f]

        step = max(1, 64 // self.periph_size)
        periph = eye.reshape(self.periph_size, step, self.periph_size, step).mean(axis=(1, 3))
        return fovea, periph

    def process_frame(self, frame_img: np.ndarray) -> Dict[str, Any]:
        """Compute foveal DoG ON/OFF, peripheral motion, binocular disparity & saccade vector."""
        img64 = _to_64_luma(frame_img)
        fov_img_l, per_img_l = self._sample_eye(img64, +self.disparity_px)
        fov_img_r, per_img_r = self._sample_eye(img64, -self.disparity_px)

        # Fine Fovea DoG ON-center / OFF-center (eliminates flat areas, crisp edges/text)
        f_on_l, f_off_l = _dog_on_off(fov_img_l, sigma_c=0.8, sigma_s=2.0)
        f_on_r, f_off_r = _dog_on_off(fov_img_r, sigma_c=0.8, sigma_s=2.0)
        fov_vec_l = np.clip(4.5 * (f_on_l + f_off_l), 0.0, 2.0).reshape(-1).astype(np.float32)
        fov_vec_r = np.clip(4.5 * (f_on_r + f_off_r), 0.0, 2.0).reshape(-1).astype(np.float32)

        # Coarse Periphery broad DoG + temporal rod motion |P_t - P_{t-1}|
        p_on_l, p_off_l = _dog_on_off(per_img_l, sigma_c=1.2, sigma_s=2.8)
        p_on_r, p_off_r = _dog_on_off(per_img_r, sigma_c=1.2, sigma_s=2.8)
        mot_l = np.abs(per_img_l - self.prev_periph_l) if self.prev_periph_l is not None else np.zeros_like(per_img_l)
        mot_r = np.abs(per_img_r - self.prev_periph_r) if self.prev_periph_r is not None else np.zeros_like(per_img_r)
        self.prev_periph_l = per_img_l.copy()
        self.prev_periph_r = per_img_r.copy()

        per_vec_l = np.clip(2.8 * (p_on_l + p_off_l) + 3.5 * mot_l, 0.0, 2.0).reshape(-1).astype(np.float32)
        per_vec_r = np.clip(2.8 * (p_on_r + p_off_r) + 3.5 * mot_r, 0.0, 2.0).reshape(-1).astype(np.float32)

        fovea_on = float(min(1.5, 4.5 * 0.5 * (np.mean(f_on_l) + np.mean(f_on_r))))
        fovea_off = float(min(1.5, 4.5 * 0.5 * (np.mean(f_off_l) + np.mean(f_off_r))))
        mot_map = 0.5 * (mot_l + mot_r)
        periph_motion = float(min(1.5, 4.0 * np.mean(mot_map)))
        peak_mot = float(np.max(mot_map)) if mot_map.size > 0 else 0.0

        # Saccadic reflex: redirect foveal fixation toward strong peripheral motion
        if peak_mot > 0.09:
            coords = np.linspace(-0.35, 0.35, self.periph_size, dtype=np.float32)
            w_sum = float(np.sum(mot_map)) + 1e-6
            mx = float(np.sum(mot_map * coords[None, :]) / w_sum)
            my = float(np.sum(mot_map * coords[:, None]) / w_sum)
            self.saccade_dx = float(np.clip(mx - self.fix_x, -0.35, 0.35))
            self.saccade_dy = float(np.clip(my - self.fix_y, -0.35, 0.35))
            self.fix_x = float(np.clip(self.fix_x + 0.55 * self.saccade_dx, -0.35, 0.35))
            self.fix_y = float(np.clip(self.fix_y + 0.55 * self.saccade_dy, -0.35, 0.35))
            self.saccade_active = bool(abs(self.saccade_dx) + abs(self.saccade_dy) > 0.025)
        else:
            self.saccade_dx *= 0.5
            self.saccade_dy *= 0.5
            self.fix_x = float(self.fix_x * 0.85)
            self.fix_y = float(self.fix_y * 0.85)
            self.saccade_active = False

        # Binocular horizontal salience (left hemifield vs right hemifield contrast)
        edge_map = 0.5 * (f_on_l + f_off_l + f_on_r + f_off_r)
        mid = edge_map.shape[1] // 2
        l_sal = float(np.clip(4.0 * np.mean(edge_map[:, :mid]) + 0.3 * np.mean(per_vec_l), 0.0, 1.5))
        r_sal = float(np.clip(4.0 * np.mean(edge_map[:, mid:]) + 0.3 * np.mean(per_vec_r), 0.0, 1.5))
        bias = float(np.clip((r_sal - l_sal) / max(1e-4, l_sal + r_sal + 0.06), -1.0, 1.0))

        return {
            "fov_l": fov_vec_l,
            "fov_r": fov_vec_r,
            "per_l": per_vec_l,
            "per_r": per_vec_r,
            "fovea_on": fovea_on,
            "fovea_off": fovea_off,
            "periphery_motion": periph_motion,
            "fix_x": float(self.fix_x),
            "fix_y": float(self.fix_y),
            "saccade_dx": float(self.saccade_dx),
            "saccade_dy": float(self.saccade_dy),
            "saccade_active": bool(self.saccade_active),
            "left_salience": l_sal,
            "right_salience": r_sal,
            "field_bias": bias,
        }
