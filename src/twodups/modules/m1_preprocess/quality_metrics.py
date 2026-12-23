"""Deterministic, single-frame RGB quality measurements for the first M1 gate."""
from __future__ import annotations

import cv2
import numpy as np


def _histogram(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    # calcHist has float32 bins. Preserve integer counts for very large images.
    if image.size > 2**24:
        values = image.ravel() if mask is None else image[mask != 0]
        return np.bincount(values, minlength=256)
    return cv2.calcHist([image], [0], mask, [256], [0, 256]).ravel().astype(np.int64)


def _quantile(hist: np.ndarray, q: float) -> float:
    """Linear interpolation of order statistics, as in numpy.percentile."""
    counts = hist.cumsum()
    index = (int(counts[-1]) - 1) * q
    lo = int(index)
    left, right = counts.searchsorted([lo, int(np.ceil(index))], side="right")
    return float(left + (right - left) * (index - lo))


def _exposure(hist: np.ndarray, under_lt: int, over_gt: int) -> dict[str, float]:
    count = int(hist.sum())
    return {
        "brightness_mean": float(hist @ _LEVELS) / count,
        "underexposed_fraction": int(hist[:max(0, under_lt)].sum()) / count,
        "overexposed_fraction": int(hist[max(0, over_gt + 1):].sum()) / count,
    }


_LEVELS = np.arange(256, dtype=np.int64)


def measure_exposure(image_rgb: np.ndarray, under_lt: int = 40, over_gt: int = 245) -> dict[str, float]:
    """Compute all inputs to the video gate and M3 from one full-resolution histogram."""
    return _exposure(_histogram(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)), under_lt, over_gt)


def measure(image_rgb: np.ndarray, under_lt: int = 40, over_gt: int = 245) -> dict[str, float]:
    """Full-resolution quality metrics. Noise is a gate heuristic, not sensor calibration."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    smooth = cv2.compare(cv2.magnitude(gx, gy), 20.0, cv2.CMP_LT)
    noise = _histogram(residual, smooth)
    if noise.sum() < 100:
        noise = _histogram(residual)
    hist = _histogram(gray)
    _, std = cv2.meanStdDev(gray)
    # The 4-neighbour Laplacian of uint8 is in [-1020, 1020].
    _, blur_std = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))
    channels = cv2.mean(image_rgb)[:3]
    return {
        **_exposure(hist, under_lt, over_gt),
        "brightness_p10": _quantile(hist, 0.1),
        "contrast_std": float(std[0, 0]),
        "blur_laplacian_variance": float(blur_std[0, 0] ** 2),
        "noise_sigma": _quantile(noise, 0.5) / 0.6745,
        "color_cast_score": (max(channels) - min(channels)) / 255.0,
    }
