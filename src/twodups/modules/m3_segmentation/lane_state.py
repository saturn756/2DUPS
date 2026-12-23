"""Causal lane pairing, confidence gates, temporal recovery, and image-plane geometry."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class LaneCandidate:
    lane_id: str
    points: np.ndarray
    score: float

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 2:
            raise ValueError("lane points must be a finite Nx2 array with N >= 2")
        if not np.isfinite(points).all():
            raise ValueError("lane points must be finite")
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("lane score must be within [0, 1]")
        object.__setattr__(self, "points", points)


@dataclass(frozen=True)
class LanePair:
    left: LaneCandidate
    right: LaneCandidate
    quality: float
    coverage: float
    width_px: float


@dataclass
class LaneDecision:
    state: str
    reason: str
    left: LaneCandidate | None = None
    right: LaneCandidate | None = None
    estimated_left: LaneCandidate | None = None
    estimated_right: LaneCandidate | None = None
    pair_quality: float = 0.0
    left_support: float | None = None
    right_support: float | None = None
    left_occlusion: float | None = None
    right_occlusion: float | None = None
    offset_widths: float | None = None
    estimated_offset_widths: float | None = None
    heading_proxy_deg: float | None = None
    curvature_proxy_per_width: float | None = None
    alert: str = "unknown"
    age_s: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    observed_left: LaneCandidate | None = None
    observed_right: LaneCandidate | None = None
    history_left: LaneCandidate | None = None
    history_right: LaneCandidate | None = None


@dataclass
class _TrustedPair:
    left: LaneCandidate
    right: LaneCandidate
    timestamp: float
    quality: float
    left_support: float | None = None
    right_support: float | None = None


@dataclass
class _PendingPair:
    pair: LanePair
    timestamp: float
    frame_index: int


@dataclass(frozen=True)
class LaneTrackerConfig:
    rows: int = 31
    road_y_min: float = 0.60
    road_y_max: float = 0.90
    reference_y: float = 0.80
    minimum_coverage: float = 0.45
    min_width_ratio: float = 0.12
    max_width_ratio: float = 0.75
    min_pair_quality: float = 0.65
    min_pair_margin: float = 0.10
    jump_center_widths: float = 0.20
    jump_width_fraction: float = 0.25
    max_history_s: float = 0.30
    recover_frames: int = 2
    straight_tau_s: float = 0.15
    curve_tau_s: float = 0.07
    curve_threshold_per_width: float = 0.20
    alert_right_widths: float = 0.20
    alert_left_widths: float = -0.20
    alert_clear_widths: float = 0.15
    alert_hold_s: float = 0.30
    alert_clear_s: float = 0.50
    support_drop: float = 0.30
    vehicle_overlap_threshold: float = 0.35
    curve_support_rows: int = 12
    heading_support_rows: int = 6


def _sample_x(candidate: LaneCandidate, ys: np.ndarray) -> np.ndarray:
    points = candidate.points
    order = np.argsort(points[:, 1], kind="stable")
    p = points[order]
    y_unique, first = np.unique(p[:, 1], return_index=True)
    x_unique = p[first, 0]
    out = np.full(ys.shape, np.nan, dtype=np.float64)
    if y_unique.size < 2:
        return out
    inside = (ys >= y_unique[0]) & (ys <= y_unique[-1])
    out[inside] = np.interp(ys[inside], y_unique, x_unique)
    return out


def _candidate_id(candidate: LaneCandidate) -> str:
    return candidate.lane_id


def choose_ego_pair(candidates: Sequence[LaneCandidate], width: int, height: int,
                    config: LaneTrackerConfig = LaneTrackerConfig()) -> tuple[LanePair | None, str, float]:
    """Select the best adjacent pair that encloses the image center on the reference row."""
    if width <= 1 or height <= 1:
        return None, "invalid_image_size", 0.0
    if len(candidates) < 2:
        return None, "insufficient_candidates", 0.0
    ys = np.linspace(config.road_y_min * (height - 1),
                     config.road_y_max * (height - 1), config.rows)
    y0 = config.reference_y * (height - 1)
    x0 = (width - 1) / 2
    sampled = [_sample_x(candidate, ys) for candidate in candidates]
    at_ref = [_sample_x(candidate, np.array([y0]))[0] for candidate in candidates]
    available = [i for i, x in enumerate(at_ref) if math.isfinite(float(x))]
    available.sort(key=lambda i: at_ref[i])
    pairs: list[LanePair] = []
    for pos in range(len(available) - 1):
        li, ri = available[pos], available[pos + 1]
        if not (at_ref[li] <= x0 <= at_ref[ri]):
            continue
        lx, rx = sampled[li], sampled[ri]
        valid = np.isfinite(lx) & np.isfinite(rx)
        if valid.sum() < math.ceil(config.minimum_coverage * config.rows):
            continue
        ordered = rx[valid] > lx[valid]
        order_ratio = float(ordered.mean())
        if order_ratio < 0.90:
            continue
        widths = (rx[valid] - lx[valid])[ordered]
        if widths.size < math.ceil(config.minimum_coverage * config.rows):
            continue
        width_ratio = float(np.median(widths) / width)
        if not config.min_width_ratio <= width_ratio <= config.max_width_ratio:
            continue
        pair_center = (lx[valid][ordered] + rx[valid][ordered]) * 0.5
        center_d = abs(float((x0 - np.median(pair_center)) / np.median(widths)))
        width_score = float(np.mean((widths / width >= config.min_width_ratio) &
                                    (widths / width <= config.max_width_ratio)))
        coverage = float(valid.sum() / config.rows)
        quality = (0.4 * min(candidates[li].score, candidates[ri].score) +
                   0.3 * coverage + 0.2 * width_score + 0.1 * max(0.0, 1 - 2 * center_d))
        pairs.append(LanePair(candidates[li], candidates[ri], quality, coverage,
                              float(np.median(widths))))
    if not pairs:
        return None, "no_centered_geometric_pair", 0.0
    pairs.sort(key=lambda p: p.quality, reverse=True)
    margin = pairs[0].quality - pairs[1].quality if len(pairs) > 1 else 1.0
    if pairs[0].quality < config.min_pair_quality:
        return None, "pair_quality_below_threshold", float(pairs[0].quality)
    if margin < config.min_pair_margin:
        return None, "ambiguous_pair", float(pairs[0].quality)
    return pairs[0], "pair_selected", float(pairs[0].quality)


def lane_geometry(left: LaneCandidate, right: LaneCandidate,
                  width: int, height: int, reference_y: float = 0.80,
                  heading_support_rows: int = 6, curve_support_rows: int = 12
                  ) -> dict[str, float | None]:
    """Compute image-plane offset and heading/curvature proxies from measured lane points."""
    x0 = (width - 1) / 2
    y0 = reference_y * (height - 1)
    lx0 = _sample_x(left, np.array([y0]))[0]
    rx0 = _sample_x(right, np.array([y0]))[0]
    if not (math.isfinite(float(lx0)) and math.isfinite(float(rx0)) and rx0 > lx0):
        return {"offset_widths": None, "heading_proxy_deg": None,
                "curvature_proxy_per_width": None}
    lane_width = float(rx0 - lx0)
    center0 = float((lx0 + rx0) / 2)
    offset = float((x0 - center0) / lane_width)
    ys = np.linspace(round(reference_y - .20, 6) * (height - 1),
                     round(reference_y + .10, 6) * (height - 1), 31)
    lx, rx = _sample_x(left, ys), _sample_x(right, ys)
    valid = np.isfinite(lx) & np.isfinite(rx) & (rx > lx)
    q = (y0 - ys[valid]) / width
    s = ((lx[valid] + rx[valid]) * 0.5 - x0) / width
    heading: float | None = None
    curvature: float | None = None
    if valid.sum() >= heading_support_rows and np.ptp(q) >= 0.08 * height / width:
        degree = 2 if valid.sum() >= curve_support_rows else 1
        try:
            coeff = np.polyfit(q, s, degree)
            slope = float(coeff[-2])
            heading = float(-np.degrees(np.arctan(slope)))
            if degree == 2 and np.isfinite(coeff).all() and np.ptp(q) >= 0.16 * height / width:
                a = float(coeff[0])
                curvature = float(2 * a / (1 + slope * slope) ** 1.5)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    if not math.isfinite(offset):
        offset = None
    return {"offset_widths": offset, "heading_proxy_deg": heading,
            "curvature_proxy_per_width": curvature}


def _support_ratios(image_rgb: np.ndarray, candidates: Sequence[LaneCandidate],
                    reference_y: float = .80) -> dict[str, float]:
    """Share one horizontal derivative over the sampled road band, with a Sobel halo."""
    if not candidates:
        return {}
    height, width = image_rgb.shape[:2]
    start = max(0, round(round(reference_y-.06, 6) * height) - 1)
    stop = min(height, round(round(reference_y+.06, 6) * height) + 2)
    gray = cv2.cvtColor(image_rgb[start:stop], cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    return {c.lane_id: _support_ratio(gx, start, c, width, height, reference_y) for c in candidates}


def _support_ratio(gx: np.ndarray, start: int, lane: LaneCandidate,
                   width: int, height: int, reference_y: float = .80) -> float:
    """Estimate local transverse support without changing a model's detector score."""
    points = lane.points
    local = points[(points[:, 1] >= round(reference_y-.06, 6) * height) &
                   (points[:, 1] <= round(reference_y+.06, 6) * height)]
    if not len(local):
        return 0.0
    radius = max(2, round(width * 12 / 1280))
    hits = 0
    for x, y in local:
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or xi >= width or yi < 0 or yi >= height:
            continue
        lo, hi = max(0, xi - radius), min(width, xi + radius + 1)
        if hi > lo and float(np.max(np.abs(gx[yi - start, lo:hi]))) >= 40.0:
            hits += 1
    return hits / len(local)


def _overlap_ratio(lane: LaneCandidate, boxes: Sequence[tuple[float, float, float, float]],
                   height: int, reference_y: float = .80) -> float | None:
    if not boxes:
        return 0.0
    pts = lane.points[lane.points[:, 1] >= round(reference_y-.06, 6) * height]
    if not len(pts):
        return None
    inside = np.zeros(len(pts), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        inside |= ((pts[:, 0] >= x1) & (pts[:, 0] <= x2) &
                   (pts[:, 1] >= y1) & (pts[:, 1] <= y2))
    return float(inside.mean())


def _pair_jump(new: LanePair, old: _TrustedPair, width: int, height: int,
               config: LaneTrackerConfig, dt: float = 0.10) -> tuple[float, float, bool]:
    ys = np.linspace(round(config.reference_y-.06, 6) * (height - 1),
                     round(config.reference_y+.06, 6) * (height - 1), 9)
    nl, nr = _sample_x(new.left, ys), _sample_x(new.right, ys)
    ol, or_ = _sample_x(old.left, ys), _sample_x(old.right, ys)
    valid = np.isfinite(nl) & np.isfinite(nr) & np.isfinite(ol) & np.isfinite(or_)
    if valid.sum() < 5:
        return math.inf, math.inf, True
    nw, ow = nr[valid] - nl[valid], or_[valid] - ol[valid]
    nc, oc = (nr[valid] + nl[valid]) / 2, (or_[valid] + ol[valid]) / 2
    center_jump = float(np.median(np.abs(nc - oc) / np.maximum(ow, 1.0)))
    width_jump = float(np.median(np.abs(nw / np.maximum(ow, 1.0) - 1)))
    scale = float(np.clip(max(dt, 1e-3) / 0.10, 0.5, 2.0))
    conflict = (center_jump > config.jump_center_widths * scale or
                width_jump > config.jump_width_fraction * scale)
    return center_jump, width_jump, conflict


class LaneTracker:
    """Per-sequence causal state machine. Call once per strictly increasing frame."""

    def __init__(self, config: LaneTrackerConfig = LaneTrackerConfig(),
                 frame_rate: float | None = None) -> None:
        if config.recover_frames != 2 or config.rows < 5 or config.max_history_s <= 0:
            raise ValueError("this implementation requires two-frame recovery and valid geometry settings")
        if frame_rate is not None and (not math.isfinite(frame_rate) or frame_rate <= 0):
            raise ValueError("frame_rate must be positive")
        self.config = config
        self.frame_rate = frame_rate
        self._trusted: _TrustedPair | None = None
        self._pending: _PendingPair | None = None
        self._sequence_id: str | None = None
        self._frame_index: int | None = None
        self._timestamp: float | None = None
        self._last_raw: LanePair | None = None
        self._filtered: tuple[LaneCandidate, LaneCandidate] | None = None
        self._quality_history: deque[tuple[float, float, float, float]] = deque()
        self._alert_side: str | None = None
        self._alert_start: float | None = None
        self._clear_start: float | None = None
        self._curve_history: deque[tuple[float, float]] = deque(maxlen=12)
        self._needs_recovery = False

    @property
    def last_frame_index(self) -> int | None:
        return self._frame_index

    def reset(self, reason: str = "reset") -> None:
        self._trusted = None
        self._pending = None
        self._last_raw = None
        self._filtered = None
        self._quality_history.clear()
        self._alert_side = None
        self._alert_start = None
        self._clear_start = None
        self._curve_history.clear()
        self._needs_recovery = False

    def step(self, *, sequence_id: str, frame_id: str, frame_index: int,
             timestamp: float | None, image_rgb: np.ndarray,
             candidates: Sequence[LaneCandidate],
             quality_report: Any | None = None,
             vehicle_boxes: Sequence[tuple[float, float, float, float]] = (),
             vehicle_data_valid: bool = False) -> LaneDecision:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("LaneTracker requires uint8 RGB HWC frames")
        height, width = image_rgb.shape[:2]
        if width < 2 or height < 2 or not sequence_id or not frame_id or frame_index < 0:
            raise ValueError("invalid frame identity or image size")
        if timestamp is None:
            if self.frame_rate is None:
                return LaneDecision("lost", "timestamp_and_frame_rate_missing")
            timestamp = frame_index / self.frame_rate
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("timestamp must be finite and non-negative")
        reset_reason = None
        if self._sequence_id is not None and sequence_id != self._sequence_id:
            self.reset("sequence_changed")
            reset_reason = "sequence_changed"
        if self._frame_index is not None:
            if frame_index <= self._frame_index:
                raise ValueError("frame_index must strictly increase")
            if timestamp <= (self._timestamp if self._timestamp is not None else -1):
                raise ValueError("timestamp must strictly increase")
            if frame_index != self._frame_index + 1:
                self.reset("frame_gap")
                reset_reason = "frame_gap"
        current_size = (width, height)
        if getattr(self, "_image_size", current_size) != current_size:
            self.reset("image_size_changed")
            reset_reason = "image_size_changed"
        self._image_size = current_size
        self._sequence_id, self._frame_index, self._timestamp = sequence_id, frame_index, timestamp
        return self._step_frame(frame_id=frame_id, timestamp=timestamp, width=width,
                                height=height, image_rgb=image_rgb, candidates=candidates,
                                quality_report=quality_report, vehicle_boxes=vehicle_boxes,
                                vehicle_data_valid=vehicle_data_valid,
                                reset_reason=reset_reason)

    def _step_frame(self, *, frame_id: str, timestamp: float, width: int, height: int,
                    image_rgb: np.ndarray, candidates: Sequence[LaneCandidate],
                    quality_report: Any | None, vehicle_boxes: Sequence[tuple[float, float, float, float]],
                    vehicle_data_valid: bool, reset_reason: str | None) -> LaneDecision:
        cfg = self.config
        if (self._trusted is not None and
                timestamp - self._trusted.timestamp > cfg.max_history_s):
            self._trusted = None
            self._filtered = None
            self._pending = None
            self._needs_recovery = True
            self._update_alert(None, timestamp, False)
        pair, pair_reason, pair_quality = choose_ego_pair(candidates, width, height, cfg)
        support = _support_ratios(image_rgb, candidates, cfg.reference_y)
        overlap = {c.lane_id: _overlap_ratio(c, vehicle_boxes, height, cfg.reference_y) for c in candidates}
        brightness = self._quality_values(quality_report)
        light_jump, support_drop = self._scene_changes(timestamp, brightness, support, pair)
        diagnostics: dict[str, Any] = {
            "candidate_count": len(candidates), "pair_reason": pair_reason,
            "history_write": False, "history_read": False, "light_jump": light_jump,
            "support_drop": support_drop, "vehicle_data_valid": vehicle_data_valid,
            "reset_reason": reset_reason,
        }
        if pair is not None:
            diagnostics.update(left_id=pair.left.lane_id, right_id=pair.right.lane_id,
                               coverage=pair.coverage)
            left_o, right_o = overlap.get(pair.left.lane_id), overlap.get(pair.right.lane_id)
            left_s, right_s = support.get(pair.left.lane_id), support.get(pair.right.lane_id)
            vehicle_occluded = (vehicle_data_valid and
                                ((left_o or 0) >= cfg.vehicle_overlap_threshold or
                                 (right_o or 0) >= cfg.vehicle_overlap_threshold))
            reject_reason = None
            jump = (0.0, 0.0)
            if self._trusted is not None:
                j, d, conflict = _pair_jump(pair, self._trusted, width, height, cfg,
                                           timestamp - self._trusted.timestamp)
                jump = (j, d)
                if conflict:
                    reject_reason = "temporal_geometry_jump"
            left_hidden = (vehicle_data_valid and left_o is not None and
                           left_o >= cfg.vehicle_overlap_threshold and
                           (support_drop or light_jump or (left_s is not None and left_s < 0.10)))
            right_hidden = (vehicle_data_valid and right_o is not None and
                            right_o >= cfg.vehicle_overlap_threshold and
                            (support_drop or light_jump or (right_s is not None and right_s < 0.10)))
            if left_hidden != right_hidden:
                visible = [c for c in candidates
                           if c.lane_id != (pair.left.lane_id if left_hidden else pair.right.lane_id)]
                diagnostics["occluded_side"] = "left" if left_hidden else "right"
                diagnostics["rejection"] = "vehicle_occlusion_with_weak_image_support"
                return self._handle_missing(timestamp, width, height, visible, support, overlap,
                                            "vehicle_occlusion_with_weak_image_support",
                                            diagnostics, vehicle_data_valid)
            if left_hidden and right_hidden:
                reject_reason = "both_sides_occluded"
            elif support_drop and (light_jump or (left_s is not None and right_s is not None
                                                  and min(left_s, right_s) < 0.35)):
                reject_reason = "image_support_dropped"
            diagnostics.update(center_jump_widths=jump[0], width_jump_fraction=jump[1],
                               left_support=left_s, right_support=right_s,
                               left_occlusion=left_o, right_occlusion=right_o,
                               rejection=reject_reason)
            if reject_reason is None:
                return self._accept_pair(pair, timestamp, width, height, diagnostics)
            return self._reject_pair(pair, timestamp, width, height, reject_reason,
                                     left_s, right_s, left_o, right_o, diagnostics)
        if pair_reason in {"ambiguous_pair", "no_centered_geometric_pair",
                           "pair_quality_below_threshold"}:
            self._trusted = None
            self._filtered = None
            self._pending = None
            self._needs_recovery = True
            self._update_alert(None, timestamp, False)
            diagnostics.update(history_read=False, history_write=False,
                               geometry_conflict=True)
            return LaneDecision("lost", pair_reason, alert="unknown",
                                diagnostics=diagnostics)
        return self._handle_missing(timestamp, width, height, candidates, support, overlap,
                                    pair_reason, diagnostics, vehicle_data_valid)

    def _accept_pair(self, pair: LanePair, timestamp: float, width: int, height: int,
                     diagnostics: dict[str, Any]) -> LaneDecision:
        cfg = self.config
        if self._needs_recovery and self._pending is None:
            self._pending = _PendingPair(pair, timestamp, self._frame_index or 0)
            self._last_raw = pair
            return self._recovering(pair, timestamp, "reacquiring_after_degradation", diagnostics)
        if self._pending is not None:
            j, d, conflict = _pair_jump(pair, _TrustedPair(self._pending.pair.left,
                                                           self._pending.pair.right,
                                                           self._pending.timestamp,
                                                           self._pending.pair.quality),
                                        width, height, cfg,
                                        timestamp - self._pending.timestamp)
            diagnostics.update(recovery_center_jump_widths=j,
                               recovery_width_jump_fraction=d)
            if not conflict:
                return self._commit_pair(pair, timestamp, width, height, diagnostics)
            self._pending = _PendingPair(pair, timestamp, self._frame_index or 0)
            self._last_raw = pair
            return self._recovering(pair, timestamp, "recovery_pair_inconsistent", diagnostics)
        if self._trusted is None:
            self._pending = _PendingPair(pair, timestamp, self._frame_index or 0)
            self._last_raw = pair
            return self._recovering(pair, timestamp, "initial_confirmation", diagnostics)
        return self._commit_pair(pair, timestamp, width, height, diagnostics)

    def _commit_pair(self, pair: LanePair, timestamp: float, width: int, height: int,
                     diagnostics: dict[str, Any]) -> LaneDecision:
        dt = 1 / self.frame_rate if self.frame_rate else 0.1
        if self._trusted is not None:
            dt = max(1e-3, timestamp - self._trusted.timestamp)
        raw_geometry = lane_geometry(pair.left, pair.right, width, height,
                                     self.config.reference_y, self.config.heading_support_rows,
                                     self.config.curve_support_rows)
        curvature = raw_geometry["curvature_proxy_per_width"]
        curvature_value = float(curvature) if curvature is not None else 0.0
        self._curve_history.append((timestamp, curvature_value))
        curve = (curvature is not None and len(self._curve_history) >= 2 and
                 self._curve_history[-2][1] * curvature_value > 0 and
                 abs(curvature_value) >= self.config.curve_threshold_per_width)
        tau = self.config.curve_tau_s if curve else self.config.straight_tau_s
        alpha = 1 - math.exp(-dt / tau)
        smoothed_pair = self._smooth_pair(pair, alpha, width, height) if self._filtered else pair
        self._filtered = (smoothed_pair.left, smoothed_pair.right)
        self._trusted = _TrustedPair(pair.left, pair.right, timestamp, pair.quality,
                                    diagnostics.get("left_support"),
                                    diagnostics.get("right_support"))
        self._pending = None
        self._needs_recovery = False
        self._last_raw = pair
        diagnostics.update(history_write=True, smoothing_alpha=alpha, curve_mode=curve,
                           current_pair_quality=pair.quality)
        geometry = lane_geometry(smoothed_pair.left, smoothed_pair.right, width, height,
                                 self.config.reference_y, self.config.heading_support_rows,
                                 self.config.curve_support_rows)
        alert = self._update_alert(geometry["offset_widths"], timestamp, True)
        return LaneDecision("tracked", "current_pair_trusted", left=smoothed_pair.left,
                            right=smoothed_pair.right, pair_quality=pair.quality,
                            offset_widths=geometry["offset_widths"],
                            heading_proxy_deg=geometry["heading_proxy_deg"],
                            curvature_proxy_per_width=geometry["curvature_proxy_per_width"],
                            alert=alert, age_s=0.0, diagnostics=diagnostics,
                            observed_left=pair.left, observed_right=pair.right)

    def _smooth_pair(self, pair: LanePair, alpha: float, width: int, height: int) -> LanePair:
        if self._filtered is None:
            return pair
        ys = np.linspace(self.config.road_y_min * (height - 1),
                         self.config.road_y_max * (height - 1), self.config.rows)
        old_l, old_r = self._filtered
        out = []
        for old, new in ((old_l, pair.left), (old_r, pair.right)):
            ox, nx = _sample_x(old, ys), _sample_x(new, ys)
            both = np.isfinite(ox) & np.isfinite(nx)
            valid_y = ys[both]
            blended = alpha * nx[both] + (1 - alpha) * ox[both]
            out.append(LaneCandidate(new.lane_id, np.column_stack((blended, valid_y)),
                                     new.score))
        lx = _sample_x(out[0], np.array([self.config.reference_y * (height - 1)]))[0]
        rx = _sample_x(out[1], np.array([self.config.reference_y * (height - 1)]))[0]
        lane_width = float(rx - lx) if math.isfinite(float(rx - lx)) else 1.0
        return LanePair(out[0], out[1], pair.quality, pair.coverage, lane_width)

    def _recovering(self, pair: LanePair, timestamp: float, reason: str,
                    diagnostics: dict[str, Any]) -> LaneDecision:
        diagnostics.update(history_write=False, history_read=False,
                           pending_confirmations=1)
        self._update_alert(None, timestamp, False)
        return LaneDecision("recovering", reason, left=pair.left, right=pair.right,
                            pair_quality=pair.quality, alert="unknown", age_s=None,
                            diagnostics=diagnostics,
                            observed_left=pair.left, observed_right=pair.right)

    def _reject_pair(self, pair: LanePair, timestamp: float, width: int, height: int,
                     reason: str, left_support: float | None, right_support: float | None,
                     left_overlap: float | None, right_overlap: float | None,
                     diagnostics: dict[str, Any]) -> LaneDecision:
        if self._trusted is not None:
            self._pending = _PendingPair(pair, timestamp, self._frame_index or 0)
            self._needs_recovery = True
            age = timestamp - self._trusted.timestamp
            if age <= self.config.max_history_s:
                diagnostics.update(history_read=True, history_write=False)
                self._update_alert(None, timestamp, False)
                return LaneDecision("degraded", reason, pair_quality=pair.quality,
                                    left=pair.left, right=pair.right,
                                    left_support=left_support, right_support=right_support,
                                    left_occlusion=left_overlap, right_occlusion=right_overlap,
                                    alert="unknown", age_s=age, diagnostics=diagnostics,
                                    observed_left=pair.left, observed_right=pair.right)
        self._trusted = None
        self._filtered = None
        self._pending = _PendingPair(pair, timestamp, self._frame_index or 0)
        self._needs_recovery = True
        self._update_alert(None, timestamp, False)
        return self._recovering(pair, timestamp, reason, diagnostics)

    def _handle_missing(self, timestamp: float, width: int, height: int,
                        candidates: Sequence[LaneCandidate],
                        support: dict[str, float | None],
                        overlap: dict[str, float | None], reason: str,
                        diagnostics: dict[str, Any],
                        vehicle_data_valid: bool = False) -> LaneDecision:
        cfg = self.config
        age = None if self._trusted is None else timestamp - self._trusted.timestamp
        if self._trusted is not None and age is not None and age <= cfg.max_history_s:
            left, right = self._trusted.left, self._trusted.right
            lx0 = _sample_x(left, np.array([cfg.reference_y * (height - 1)]))[0]
            rx0 = _sample_x(right, np.array([cfg.reference_y * (height - 1)]))[0]
            observed = [c for c in candidates if math.isfinite(
                float(_sample_x(c, np.array([cfg.reference_y * (height - 1)]))[0]))]
            x0 = (width - 1) / 2
            lefts = [c for c in observed if _sample_x(c, np.array([cfg.reference_y * (height - 1)]))[0] < x0]
            rights = [c for c in observed if _sample_x(c, np.array([cfg.reference_y * (height - 1)]))[0] > x0]
            left_obs = max(lefts, key=lambda c: _sample_x(
                c, np.array([cfg.reference_y * (height - 1)]))[0]) if lefts else None
            right_obs = min(rights, key=lambda c: _sample_x(
                c, np.array([cfg.reference_y * (height - 1)]))[0]) if rights else None
            near = left_obs if left_obs is not None else right_obs
            if near is not None and not (left_obs is not None and right_obs is not None):
                is_left = near is left_obs
                current_support = support.get(near.lane_id)
                old_support = self._trusted.left_support if is_left else self._trusted.right_support
                current_overlap = overlap.get(near.lane_id)
                light_jump = bool(diagnostics.get("light_jump", False))
                weak_support = (current_support is not None and old_support is not None and
                                old_support - current_support >= cfg.support_drop)
                hidden = ((vehicle_data_valid and current_overlap is not None and
                           current_overlap >= cfg.vehicle_overlap_threshold and
                           (weak_support or light_jump)) or
                          (light_jump and weak_support))
                if hidden:
                    self._pending = None
                    self._needs_recovery = True
                    self._update_alert(None, timestamp, False)
                    diagnostics.update(history_read=True, history_write=False,
                                       estimate_source=None, side_evidence_rejected=True)
                    return LaneDecision("degraded", "current_side_evidence_obscured",
                                        left_support=current_support if is_left else None,
                                        right_support=current_support if not is_left else None,
                                        left_occlusion=current_overlap if is_left else None,
                                        right_occlusion=current_overlap if not is_left else None,
                                        alert="unknown", age_s=age, diagnostics=diagnostics)
                y0 = cfg.reference_y * (height - 1)
                xnear = _sample_x(near, np.array([y0]))[0]
                old_width = rx0 - lx0
                ys = np.linspace(cfg.road_y_min * (height - 1),
                                 cfg.road_y_max * (height - 1), cfg.rows)
                visible_x = _sample_x(near, ys)
                vis = np.isfinite(visible_x)
                if vis.any() and math.isfinite(float(old_width)) and old_width > 0:
                    if near is left_obs:
                        est_points = np.column_stack((visible_x[vis] + old_width, ys[vis]))
                        est = LaneCandidate("estimated_right", est_points,
                                            min(near.score, self._trusted.quality) *
                                            math.exp(-age / 0.15))
                        estimated_left, estimated_right = near, est
                        estimated_center = (xnear + _sample_x(est, np.array([y0]))[0]) / 2
                    else:
                        est_points = np.column_stack((visible_x[vis] - old_width, ys[vis]))
                        est = LaneCandidate("estimated_left", est_points,
                                            min(near.score, self._trusted.quality) *
                                            math.exp(-age / 0.15))
                        estimated_left, estimated_right = est, near
                        estimated_center = (_sample_x(est, np.array([y0]))[0] + xnear) / 2
                    estimated_offset = float((x0 - estimated_center) / old_width)
                    self._pending = None
                    self._needs_recovery = True
                    self._update_alert(None, timestamp, False)
                    diagnostics.update(history_read=True, history_write=False,
                                       estimate_source="current_single_side_plus_last_trusted_width")
                    return LaneDecision("degraded", "single_side_short_estimate",
                                        estimated_left=estimated_left, estimated_right=estimated_right,
                                        pair_quality=min(near.score, self._trusted.quality) *
                                        math.exp(-age / 0.15),
                                        left_support=support.get(near.lane_id) if near is left_obs else None,
                                        right_support=support.get(near.lane_id) if near is right_obs else None,
                                        left_occlusion=overlap.get(near.lane_id) if near is left_obs else None,
                                        right_occlusion=overlap.get(near.lane_id) if near is right_obs else None,
                                        estimated_offset_widths=estimated_offset,
                                        alert="unknown", age_s=age, diagnostics=diagnostics)
            self._pending = None
            self._needs_recovery = True
            self._update_alert(None, timestamp, False)
            diagnostics.update(history_read=True, history_write=False)
            return LaneDecision("degraded", "both_sides_missing_history_visible",
                                pair_quality=self._trusted.quality * math.exp(-age / 0.15),
                                alert="unknown", age_s=age, diagnostics=diagnostics,
                                history_left=left, history_right=right)
        self._trusted = None
        self._filtered = None
        self._pending = None
        self._needs_recovery = True
        self._update_alert(None, timestamp, False)
        return LaneDecision("lost", reason, alert="unknown", age_s=age,
                            diagnostics=diagnostics)

    def _quality_values(self, report: Any | None) -> tuple[float, float, float]:
        metrics = getattr(report, "metrics", report if isinstance(report, dict) else {}) or {}
        return (float(metrics.get("brightness_mean", math.nan)),
                float(metrics.get("underexposed_fraction", math.nan)),
                float(metrics.get("overexposed_fraction", math.nan)))

    def _scene_changes(self, timestamp: float, current: tuple[float, float, float],
                       support: dict[str, float | None],
                       pair: LanePair | None) -> tuple[bool, bool]:
        recent = [item for item in self._quality_history if 0 <= timestamp - item[0] <= 0.5]
        light_jump = False
        if len(recent) >= 3 and math.isfinite(current[0]):
            median_brightness = float(np.median([item[1] for item in recent]))
            median_under = float(np.median([item[2] for item in recent]))
            median_over = float(np.median([item[3] for item in recent]))
            light_jump = (abs(current[0] - median_brightness) >= 35 or
                          abs(current[1] - median_under) >= 0.15 or
                          abs(current[2] - median_over) >= 0.15)
        support_drop = False
        if pair is not None and self._trusted is not None:
            now_left = support.get(pair.left.lane_id)
            now_right = support.get(pair.right.lane_id)
            old_support = [v for v in (self._trusted.left_support,
                                       self._trusted.right_support) if v is not None]
            current_support = [v for v in (now_left, now_right) if v is not None]
            support_drop = (len(old_support) == 2 and len(current_support) == 2 and
                            min(old_support) - min(current_support) >= self.config.support_drop)
        if math.isfinite(current[0]):
            self._quality_history.append((timestamp, current[0], current[1], current[2]))
        while self._quality_history and timestamp - self._quality_history[0][0] > 0.5:
            self._quality_history.popleft()
        return light_jump, support_drop

    def _update_alert(self, offset: float | None, timestamp: float, valid: bool) -> str:
        cfg = self.config
        if not valid or offset is None or not math.isfinite(offset):
            self._alert_side = None
            self._alert_start = None
            self._clear_start = None
            return "unknown"
        side = "right" if offset >= cfg.alert_right_widths else (
            "left" if offset <= cfg.alert_left_widths else None)
        if self._alert_side is None:
            if side is None:
                return "none"
            self._alert_side = side
            self._alert_start = timestamp
            return "none"
        if side == self._alert_side:
            if self._alert_start is not None and timestamp - self._alert_start >= cfg.alert_hold_s:
                self._clear_start = None
                return self._alert_side
            return "none"
        if side is not None and side != self._alert_side:
            self._alert_side = side
            self._alert_start = timestamp
            self._clear_start = None
            return "none"
        if self._clear_start is None:
            self._clear_start = timestamp
        if timestamp - self._clear_start >= cfg.alert_clear_s:
            self._alert_side = None
            self._alert_start = None
            self._clear_start = None
            return "none"
        return "none"


def lane_tracker_config(mapping: dict[str, Any] | None = None) -> LaneTrackerConfig:
    if not mapping:
        return LaneTrackerConfig()
    allowed = LaneTrackerConfig.__dataclass_fields__.keys()
    values = {key: value for key, value in mapping.items() if key in allowed}
    return LaneTrackerConfig(**values)
