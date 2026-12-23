"""Measure local emitted light on the selected RGB crop, including colored bloom."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ...contracts import BBox, Detection, SignalState
from ...utils.highlights import white_reduction


def _sky_background(hue: np.ndarray, sat: np.ndarray, val: np.ndarray) -> np.ndarray:
    """Find pale cyan connected to a substantial part of the box perimeter."""
    cyan = (hue >= 86) & (hue <= 106) & (sat >= 32) & (sat <= 150) & (val >= 120)
    border = np.ones_like(cyan)
    border[1:-1, 1:-1] = False
    if np.mean(cyan[border]) < 0.20:
        return np.zeros_like(cyan)
    # The dark housing separates an actual cyan bulb from the sky.
    count, labels = cv2.connectedComponents(cyan.astype(np.uint8), connectivity=8)
    exterior = np.zeros(count, dtype=bool)
    exterior[labels[border]] = True
    exterior[0] = False
    return exterior[labels]


@dataclass(frozen=True)
class SignalReader:
    min_brightness: int = 130
    min_saturation: int = 56
    min_pixels: int = 3
    min_dominance: float = 1.65
    containment: float = 0.70

    def __post_init__(self) -> None:
        if not (
            1 <= self.min_brightness <= 255
            and 1 <= self.min_saturation <= 255
            and self.min_pixels >= 1
            and 1 < self.min_dominance < 10
            and 0.5 < self.containment <= 1
        ):
            raise ValueError("Invalid signal thresholds")

    def suppress_nested(self, objects: list[Detection]) -> list[Detection]:
        """Retain one high-score detection when the bulb and housing both fire."""
        lights = (d for d in objects if d.class_ref.split(".")[-1] == "traffic_light")
        kept: list[BBox] = []
        duplicate = set()
        for det in sorted(lights, key=lambda d: -d.score):
            a = det.bbox
            for b in kept:
                w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
                h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
                smaller = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
                if w * h >= self.containment * smaller:
                    duplicate.add(det.detection_id)
                    break
            else:
                kept.append(a)
        return [d for d in objects if d.detection_id not in duplicate]

    def read(self, rgb: np.ndarray, box: BBox, *, glare_strength: int = 0) -> SignalState:
        roi = rgb[int(box.y1) : math.ceil(box.y2), int(box.x1) : math.ceil(box.x2)]
        h, w = roi.shape[:2]
        if min(w, h) < 4 or w * h < 32:
            return SignalState("unknown", 0.0, "too_small")
        hue, sat, val = cv2.split(cv2.cvtColor(roi, cv2.COLOR_RGB2HSV))
        # Include the colored ring around a white, overexposed center. Dark
        # housing and low-contrast paint are not evidence of an illuminated bulb.
        peak, base = map(float, np.percentile(val, [98, 20]))
        # A close-up saturated lamp can be nearly flat in V. Accept its
        # chromatic halo only when the crop contains a bright white core.
        center = np.s_[h // 5 : h - h // 5, w // 5 : w - w // 5]
        # A neutral white core at V=235 follows the same curve as the pixels.
        core_floor = 235 - int(white_reduction(glare_strength)[235])
        core = (val[center] >= core_floor) & (sat[center] <= 60)
        bloom = np.mean(core) > 0.05 and np.mean((val >= 205) & (sat >= 112)) >= 0.08
        if peak < self.min_brightness or (peak - base < 26 and not bloom):
            return SignalState("unknown", 0.0, "no_bright_spot")
        active = (sat >= self.min_saturation) & (
            val >= max(self.min_brightness, 0.67 * peak, 190 if bloom else base + 18)
        )
        masks = {
            "red": ((hue <= 8) | (hue >= 160)) & (val >= 180) & (sat >= 105),
            "yellow": (hue >= 16) & (hue <= 36) & (val >= 195) & (sat >= 96),
            "green": (hue >= 40) & (hue <= 97) & ~_sky_background(hue, sat, val),
        }
        scores = {}
        for name, mask in masks.items():
            candidate = (active & mask).astype(np.uint8)
            if cv2.countNonZero(candidate) < self.min_pixels:
                continue
            count, labels, stats, centers = cv2.connectedComponentsWithStats(
                candidate, connectivity=8
            )
            best = 0.0
            for i in range(1, count):
                _x, _y, bw, bh, area = stats[i]
                if area < max(self.min_pixels, 0.004 * w * h) or min(bw, bh) < 2:
                    continue
                # Reject bright side trim and elongated reflections.
                cx, cy = centers[i] + 0.5
                transverse = cx / w if h >= w else cy / h
                if not 0.13 <= transverse <= 0.87 or max(bw, bh) > 4 * min(bw, bh):
                    continue
                pixels = labels == i
                if name == "red":
                    # Warm paint and two-tone red/blue signs are frequent
                    # false lights on construction sites.
                    blue = (hue >= 103) & (hue <= 132) & (sat >= 86) & (val >= 100)
                    warm = (hue >= 9) & (hue <= 24) & active
                    if (
                        np.mean(blue) > 0.08
                        or cv2.countNonZero(warm.astype(np.uint8)) > 2 * area
                        or np.mean(sat[pixels]) < 128
                        or np.max(val[pixels]) < 207
                    ):
                        continue
                if name == "yellow":
                    # Housing tends to run along the whole signal, including its edges.
                    if (
                        area > 0.42 * w * h
                        or not 0.19 <= cx / w <= 0.81
                        or not 0.19 <= cy / h <= 0.81
                    ):
                        continue
                    if (h > 1.65 * w and not 0.30 <= cy / h <= 0.70) or (
                        w > 1.65 * h and not 0.30 <= cx / w <= 0.70
                    ):
                        continue
                    if (
                        np.mean(val[pixels]) < 222
                        or np.mean(sat[pixels]) < 150
                        or np.mean(hue[pixels]) < 19
                    ):
                        continue
                strength = np.mean(val[pixels].astype(float) * sat[pixels]) / (255 * 255)
                best = max(best, float(strength * math.sqrt(area) * (1 - abs(transverse - 0.5))))
            if best > 0:
                scores[name] = best
        if not scores:
            return SignalState("unknown", 0.0, "weak_chroma")
        color = max(scores, key=scores.get)
        winner = scores.pop(color)
        if winner < 0.42 or winner < self.min_dominance * max(scores.values(), default=0.0):
            return SignalState("unknown", 0.0, "ambiguous")
        score = winner / (winner + sum(scores.values()) + 0.5)
        return SignalState(color, score, "local_emission")
