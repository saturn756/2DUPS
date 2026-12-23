"""Causal, exposure-driven switching for one video stream at a time."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from statistics import median

import cv2
import numpy as np

from ...utils.highlights import white_reduction


@lru_cache(maxsize=8)
def _gamma_table(gamma: float) -> np.ndarray:
    if not 0.75 <= gamma < 1.0:
        raise ValueError("Video gamma must be in [0.75, 1)")
    return np.rint(255 * (np.arange(256) / 255.) ** gamma).astype(np.uint8)


def gamma_rgb(image: np.ndarray, gamma: float, glare_strength: int = 0) -> np.ndarray:
    """Lift shadows, then compress only the near-white component of highlights."""
    lut = white_reduction(glare_strength)
    result = cv2.LUT(image, _gamma_table(gamma))
    if not glare_strength:
        return result
    red, green, blue = cv2.split(result)
    white = cv2.min(red, green)
    cv2.min(white, blue, white)
    cv2.LUT(white, lut, white)
    # Equal subtraction preserves the channel differences of colored bulbs.
    for channel in (red, green, blue):
        cv2.subtract(channel, white, channel)
    return cv2.merge((red, green, blue), result)


def logged_variant(row: dict, summary: dict) -> str:
    """Old raw logs have no M1 entry. Never guess an enhancement from a detection."""
    if summary.get("m1_policy", "raw") == "raw":
        if row.get("m1", {}).get("variant", "raw") != "raw":
            raise ValueError("Unexpected enhancement in a raw run")
        return "raw"
    if summary["m1_policy"] != "lowlight_gamma" or not 0.75 <= summary["m1_gamma"] < 1:
        raise ValueError("Unknown video enhancement")
    white_reduction(summary.get("m1_glare_strength", 0))
    variant = row["m1"]["variant"]
    if variant not in {"raw", "enhanced"}:
        raise ValueError("Unknown M1 video variant")
    return variant


@dataclass(frozen=True)
class LowLightConfig:
    gamma: float
    dark_below: float
    bright_at: float
    dark_fraction_min: float
    bright_fraction_max: float
    min_ratio: float
    confirm_s: float
    hold_s: float
    max_gap_s: float
    glare_strength: int = 0

    def __post_init__(self):
        _gamma_table(self.gamma)
        white_reduction(self.glare_strength)
        if not (0 < self.dark_below < self.bright_at <= 255
                and 1 < self.min_ratio <= self.bright_at / self.dark_below
                and 0 <= self.bright_fraction_max < self.dark_fraction_min <= 1
                and 0 < self.max_gap_s < self.confirm_s <= self.hold_s < math.inf):
            raise ValueError("Invalid low-light hysteresis or timing")


class LowLightGate:
    """Use source timestamps, never processing speed or an enhanced frame."""
    def __init__(self, config: LowLightConfig):
        self.cfg = config
        self.active = False
        self._pending: float | None = None
        self._last_switch = -math.inf
        self._last_time: float | None = None
        self._last_index = -1
        self._reference: deque[tuple[float, float]] = deque()
        self._baseline: float | None = None

    def update(self, index: int, timestamp: float | None, metrics: dict[str, float],
               overexposed: bool) -> str:
        cfg = self.cfg
        if timestamp is None or not math.isfinite(timestamp):
            self._pending = None
            self._last_time = None
            self._reference.clear()
            return "missing_timestamp_hold"
        if self._last_time is not None and (
                index != self._last_index + 1 or not 0 < timestamp - self._last_time <= cfg.max_gap_s):
            self._pending = None
            self._reference.clear()
        self._last_time, self._last_index = timestamp, index

        mean = metrics["brightness_mean"]
        under = metrics["underexposed_fraction"]
        dark = mean < cfg.dark_below and under >= cfg.dark_fraction_min and not overexposed
        bright = mean >= cfg.bright_at and under <= cfg.bright_fraction_max
        if not self.active and not dark:
            self._reference.append((timestamp, mean))
            while self._reference[0][0] < timestamp - cfg.confirm_s:
                self._reference.popleft()
        elif not self.active and self._reference:
            # Freeze the pre-transition median so the new dark scene cannot
            # dilute its own evidence while the confirmation timer is running.
            # Short interruptions restart confirmation without replacing the
            # last stable reference (e.g. a vehicle headlight in a tunnel).
            if self._baseline is None or timestamp - self._reference[0][0] >= cfg.confirm_s - 1e-9:
                self._baseline = median(value for _, value in self._reference)
            self._reference.clear()

        if dark and self._baseline is None:
            self._baseline = cfg.bright_at  # initial reference for a clip starting in darkness
        request = bright if self.active else dark and mean * cfg.min_ratio <= self._baseline
        if not request:
            self._pending = None
            return "retain_variant"
        if self._pending is None:
            self._pending = timestamp
        if timestamp - self._pending + 1e-9 < cfg.confirm_s:
            return "await_sustained_exposure"
        if timestamp - self._last_switch + 1e-9 < cfg.hold_s:
            return "minimum_hold"
        self.active = not self.active
        self._last_switch, self._pending = timestamp, None
        if not self.active:
            self._baseline = mean
        return "sustained_dark" if self.active else "sustained_bright"
