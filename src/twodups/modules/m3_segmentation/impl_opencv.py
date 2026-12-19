"""OpenCV color/gradient lane detector with perspective warp and sliding windows."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class OpenCVLaneConfig:
    top_y: float = 0.58
    bottom_y: float = 0.95
    top_half_width: float = 0.08
    bottom_left: float = 0.04
    bottom_right: float = 0.96
    warp_half_width: float = 0.28
    windows: int = 9
    margin_fraction: float = 0.06
    minimum_pixels: int = 80
    minimum_active_windows: int = 4
    white_lightness: int = 150
    white_saturation: int = 120
    yellow_hue_low: int = 12
    yellow_hue_high: int = 42
    yellow_saturation: int = 55
    gradient_floor: float = 24.0


class OpenCVLaneDetector:
    """Per-frame lane proposals. Temporal confidence remains in LaneTracker."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        values = config or {}
        names = OpenCVLaneConfig.__dataclass_fields__
        self.config = OpenCVLaneConfig(**{
            key: value for key, value in values.items() if key in names
        })

    def predict(self, image_rgb: np.ndarray) -> list[dict[str, Any]]:
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("OpenCV detector expects uint8 RGB HWC")
        height, width = image_rgb.shape[:2]
        if min(height, width) < 64:
            raise ValueError("image is too small for OpenCV lane detection")
        cfg = self.config
        src = np.float32([
            [cfg.bottom_left * width, cfg.bottom_y * height],
            [(0.5 - cfg.top_half_width) * width, cfg.top_y * height],
            [(0.5 + cfg.top_half_width) * width, cfg.top_y * height],
            [cfg.bottom_right * width, cfg.bottom_y * height],
        ])
        dst = np.float32([
            [(0.5 - cfg.warp_half_width) * width, height - 1],
            [(0.5 - cfg.warp_half_width) * width, 0],
            [(0.5 + cfg.warp_half_width) * width, 0],
            [(0.5 + cfg.warp_half_width) * width, height - 1],
        ])
        forward = cv2.getPerspectiveTransform(src, dst)
        inverse = cv2.getPerspectiveTransform(dst, src)
        warped = cv2.warpPerspective(image_rgb, forward, (width, height),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)
        mask = self._lane_evidence(warped)
        left = self._fit_side(mask, inverse, width, height, side="left")
        right = self._fit_side(mask, inverse, width, height, side="right")
        return [candidate for candidate in (left, right) if candidate is not None]

    def _lane_evidence(self, image_rgb: np.ndarray) -> np.ndarray:
        cfg = self.config
        hls = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HLS)
        white = cv2.inRange(
            hls, (0, cfg.white_lightness, 0),
            (179, 255, cfg.white_saturation))
        yellow = cv2.inRange(
            hls, (cfg.yellow_hue_low, 70, cfg.yellow_saturation),
            (cfg.yellow_hue_high, 255, 255))
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gradient = (gx >= max(cfg.gradient_floor, float(np.percentile(gx, 82)))).astype(
            np.uint8) * 255
        visible = cv2.inRange(gray, 55, 255)
        evidence = cv2.bitwise_or(white, yellow)
        evidence = cv2.bitwise_or(evidence, cv2.bitwise_and(gradient, visible))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
        evidence = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, kernel, iterations=1)
        return evidence

    def _fit_side(self, mask: np.ndarray, inverse: np.ndarray, width: int,
                  height: int, side: str) -> dict[str, Any] | None:
        cfg = self.config
        mid = width // 2
        bottom = int(0.97 * height)
        top = int(0.48 * height)
        band = mask[top:bottom, :]
        histogram = np.sum(band > 0, axis=0).astype(np.float64)
        half = histogram[:mid] if side == "left" else histogram[mid:]
        if half.size == 0 or float(half.max()) < cfg.minimum_pixels / 3:
            return None
        base_x = int(np.argmax(half)) if side == "left" else mid + int(np.argmax(half))
        nonzero_y, nonzero_x = mask.nonzero()
        window_height = max(1, height // cfg.windows)
        margin = max(12, round(cfg.margin_fraction * width))
        x_current = base_x
        lane_indices: list[np.ndarray] = []
        active = 0
        for window in range(cfg.windows):
            y_low = height - (window + 1) * window_height
            y_high = min(height, height - window * window_height)
            if side == "left":
                x_low, x_high = max(0, x_current - margin), min(mid, x_current + margin)
            else:
                x_low, x_high = max(mid, x_current - margin), min(width, x_current + margin)
            indices = np.flatnonzero(
                (nonzero_y >= y_low) & (nonzero_y < y_high) &
                (nonzero_x >= x_low) & (nonzero_x < x_high))
            if indices.size:
                lane_indices.append(indices)
            if indices.size >= max(8, cfg.minimum_pixels // cfg.windows):
                active += 1
                x_current = int(np.mean(nonzero_x[indices]))
        if not lane_indices or active < cfg.minimum_active_windows:
            return None
        indices = np.concatenate(lane_indices)
        if indices.size < cfg.minimum_pixels:
            return None
        ys = nonzero_y[indices].astype(np.float64)
        xs = nonzero_x[indices].astype(np.float64)
        try:
            coeff = np.polyfit(ys, xs, 2)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return None
        if not np.isfinite(coeff).all() or np.ptp(ys) < 0.30 * height:
            return None
        sample_y = np.linspace(max(0.45 * height, float(ys.min())),
                               min(0.98 * height, float(ys.max())), 31)
        sample_x = np.polyval(coeff, sample_y)
        if (not np.isfinite(sample_x).all() or
                np.any(sample_x < 0) or np.any(sample_x > width - 1)):
            return None
        predicted_x = np.polyval(coeff, ys)
        residual = float(np.median(np.abs(xs - predicted_x)))
        coverage = float(np.clip(np.ptp(ys) / (0.45 * height), 0, 1))
        window_coverage = active / cfg.windows
        fit_quality = float(np.clip(1.0 - residual / max(margin, 1), 0, 1))
        density_quality = float(np.clip(indices.size / (0.10 * width * height), 0, 1))
        score = float(np.clip(0.32 * coverage + 0.30 * window_coverage +
                              0.28 * fit_quality + 0.10 * density_quality, 0, 1))
        bird_points = np.column_stack((sample_x, sample_y)).astype(np.float32)
        source_points = cv2.perspectiveTransform(bird_points[None, :, :], inverse)[0]
        valid = (np.isfinite(source_points).all(axis=1) &
                 (source_points[:, 0] >= 0) & (source_points[:, 0] < width) &
                 (source_points[:, 1] >= 0) & (source_points[:, 1] < height))
        source_points = source_points[valid].astype(np.float64)
        if len(source_points) < 4:
            return None
        return {
            "lane_id": f"opencv_{side}",
            "points": source_points,
            "score": score,
        }
