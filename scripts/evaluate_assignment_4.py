"""Evaluate assignment 4 lane extraction against VIL-100 instance masks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_assignment_4 as runner
from twodups.contracts.base import Producer
from twodups.modules.base import ModuleContext
from twodups.modules.m3_segmentation.impl_polarrcnn import model_path
from twodups.modules.m3_segmentation.lane_state import LaneCandidate, lane_geometry
from twodups.modules.m3_segmentation.module import M3Segmentation
from twodups.utils.config import load_module


def _mask_points(mask: np.ndarray, lane_id: int) -> LaneCandidate | None:
    ys, xs = np.where(mask == lane_id)
    if ys.size < 2:
        return None
    points = []
    for y in np.unique(ys):
        points.append((float(np.median(xs[ys == y])), float(y)))
    if len(points) < 2:
        return None
    return LaneCandidate(f"vil100_{lane_id}", np.asarray(points), 1.0)


def _json_lane(annotation: dict[str, Any], lane_id: int) -> LaneCandidate | None:
    for lane in annotation.get("annotations", {}).get("lane", []):
        if int(lane.get("lane_id", -1)) == lane_id:
            points = np.asarray(lane.get("points", []), dtype=np.float64)
            if points.ndim == 2 and points.shape[0] >= 2 and points.shape[1] == 2:
                return LaneCandidate(f"vil100_json_{lane_id}", points, 1.0)
    return None


def _occlusion_slice(annotation: dict[str, Any]) -> str | None:
    lanes = {int(lane.get("lane_id", -1)): lane
             for lane in annotation.get("annotations", {}).get("lane", [])}
    if 1 not in lanes or 2 not in lanes:
        return None
    return "occluded" if any(int(lanes[i].get("occlusion", 0)) == 1 for i in (1, 2)) else "unoccluded"


def _prediction_mask(candidate: dict[str, Any] | LaneCandidate | None,
                     width: int, height: int, thickness: int) -> np.ndarray:
    out = np.zeros((height, width), dtype=np.uint8)
    if candidate is None:
        return out
    points = candidate.points if isinstance(candidate, LaneCandidate) else candidate.get("points")
    if points is None or len(points) < 2:
        return out
    xy = np.rint(np.asarray(points)).astype(np.int32)
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    cv2.polylines(out, [xy.reshape(-1, 1, 2)], False, 1, thickness,
                  lineType=cv2.LINE_8)
    return out


def _iou(pred: np.ndarray, truth: np.ndarray) -> float:
    p, t = pred.astype(bool), truth.astype(bool)
    union = int(np.count_nonzero(p | t))
    return float(np.count_nonzero(p & t) / union) if union else 0.0


class Counts:
    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0
        self.evaluated = 0
        self.iou_sum = 0.0

    def add(self, pred: np.ndarray, gt: np.ndarray, threshold: float) -> float | None:
        p_count, g_count = int(np.count_nonzero(pred)), int(np.count_nonzero(gt))
        if not p_count and not g_count:
            return None
        self.evaluated += 1
        overlap = _iou(pred, gt)
        self.iou_sum += overlap
        if p_count and g_count and overlap >= threshold:
            self.tp += 1
        else:
            if p_count:
                self.fp += 1
            if g_count:
                self.fn += 1
        return overlap

    def summary(self) -> dict[str, Any]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        denom = 2 * self.tp + self.fp + self.fn
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "evaluated_sides": self.evaluated,
            "mean_side_iou": self.iou_sum / self.evaluated if self.evaluated else None,
            "precision": precision, "recall": recall,
            "ego_f1_iou_050": 2 * self.tp / denom if denom else None,
        }


class MetricBucket:
    def __init__(self) -> None:
        self.lanes = Counts()
        self.pair_frames = 0
        self.tracked_pair_frames = 0
        self.bad_trusted_pair_frames = 0
        self.state_counts: Counter[str] = Counter()
        self.offset_errors: list[float] = []
        self.heading_errors: list[float] = []
        self.curvature_errors: list[float] = []
        self.residual_by_sequence: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.latency_ms: list[float] = []

    def summary(self) -> dict[str, Any]:
        pair_coverage = (self.tracked_pair_frames / self.pair_frames
                         if self.pair_frames else None)
        false_trusted = (self.bad_trusted_pair_frames / self.tracked_pair_frames
                         if self.tracked_pair_frames else None)
        jitter_rates = []
        for values in self.residual_by_sequence.values():
            values.sort()
            for (i0, e0), (i1, e1) in zip(values, values[1:]):
                if i1 == i0 + 1:
                    jitter_rates.append((e1 - e0) * 10.0)
        latency = np.asarray(self.latency_ms, dtype=np.float64)
        return {
            **self.lanes.summary(),
            "state_counts": dict(self.state_counts),
            "gt_pair_frames": self.pair_frames,
            "tracked_coverage_on_gt_pairs": pair_coverage,
            "false_trusted_pair_rate": false_trusted,
            "offset_mae_lane_widths": float(np.mean(self.offset_errors))
                if self.offset_errors else None,
            "heading_mae_deg": float(np.mean(self.heading_errors))
                if self.heading_errors else None,
            "curvature_mae_per_width": float(np.mean(self.curvature_errors))
                if self.curvature_errors else None,
            "temporal_residual_rate_variance_per_s2": float(np.var(jitter_rates))
                if jitter_rates else None,
            "temporal_adjacent_pairs": len(jitter_rates),
            "latency_ms_p50": float(np.percentile(latency, 50)) if latency.size else None,
            "latency_ms_p95": float(np.percentile(latency, 95)) if latency.size else None,
            "fps_from_m3_p50": (1000.0 / float(np.percentile(latency, 50))) if latency.size else None,
            "measured_latency_frames": int(latency.size),
        }


def _add_frame(bucket: MetricBucket, sequence_id: str, frame_index: int,
               prediction: Any, gt_mask: np.ndarray, gt_json: dict[str, Any], latency_ms: float,
               width: int, height: int, thickness: int,
               ref_y: float, heading_rows: int, curve_rows: int) -> None:
    decision = prediction.decision
    bucket.state_counts[decision.state] += 1
    gt_left = _json_lane(gt_json, 1) or _mask_points(gt_mask, 1)
    gt_right = _json_lane(gt_json, 2) or _mask_points(gt_mask, 2)
    pred_left = decision.observed_left
    pred_right = decision.observed_right

    gt_left_mask = (gt_mask == 1).astype(np.uint8)
    gt_right_mask = (gt_mask == 2).astype(np.uint8)
    pred_left_mask = _prediction_mask(pred_left, width, height, thickness)
    pred_right_mask = _prediction_mask(pred_right, width, height, thickness)
    left_iou = bucket.lanes.add(pred_left_mask, gt_left_mask, 0.50)
    right_iou = bucket.lanes.add(pred_right_mask, gt_right_mask, 0.50)
    pair_ok = (left_iou is not None and right_iou is not None and
               left_iou >= 0.50 and right_iou >= 0.50)

    gt_geom = None
    if gt_left is not None and gt_right is not None:
        gt_geom = lane_geometry(gt_left, gt_right, width, height, ref_y,
                                heading_rows, curve_rows)
    if gt_geom is not None and gt_geom["offset_widths"] is not None:
        bucket.pair_frames += 1
        if decision.state == "tracked":
            bucket.tracked_pair_frames += 1
            if not pair_ok:
                bucket.bad_trusted_pair_frames += 1
            if decision.offset_widths is not None:
                err = float(decision.offset_widths - gt_geom["offset_widths"])
                bucket.offset_errors.append(abs(err))
                bucket.residual_by_sequence[sequence_id].append((frame_index, err))
            if (decision.heading_proxy_deg is not None and
                    gt_geom["heading_proxy_deg"] is not None):
                bucket.heading_errors.append(abs(
                    float(decision.heading_proxy_deg - gt_geom["heading_proxy_deg"])))
            if (decision.curvature_proxy_per_width is not None and
                    gt_geom["curvature_proxy_per_width"] is not None):
                bucket.curvature_errors.append(abs(
                    float(decision.curvature_proxy_per_width -
                          gt_geom["curvature_proxy_per_width"])))


def _safe_sequence(path: str) -> str:
    rel = Path(path.lstrip("/"))
    if len(rel.parts) != 3 or rel.parts[0] != "JPEGImages":
        raise ValueError(f"unexpected VIL-100 frame path: {path}")
    return rel.parts[1]


SCENARIO_NAMES = {
    "0": "normal", "1": "crowded", "2": "curved_road",
    "3": "damaged_road", "4": "shadows", "5": "road_markings",
    "6": "dazzle_light", "7": "haze", "8": "night", "9": "crossroad",
}


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="VIL-100 root containing JPEGImages, Annotations, and data/")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--list-file", type=Path, default=None,
                        help="Optional sequence-grouped frame list, for a held-out validation subset")
    parser.add_argument("--mode", choices=("A0", "A1", "B0", "B1"), required=True,
                        help="A=OpenCV, B=Polar R-CNN DLA34; 0=single frame, 1=H temporal")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/m3_segmentation.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--min-pair-quality", type=float, default=None)
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    split_file = (args.list_file.expanduser().resolve() if args.list_file else
                  dataset_root / "data" / f"{args.split}.txt")
    if not split_file.is_file():
        parser.error(f"split list not found: {split_file}")
    entries = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    by_sequence: dict[str, list[str]] = defaultdict(list)
    for line in entries:
        by_sequence[_safe_sequence(line)].append(line)
    for seq in by_sequence:
        by_sequence[seq].sort(key=lambda value: int(Path(value).stem))
    if not entries:
        parser.error(f"empty split list: {split_file}")

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = load_module(config_path)
    config["impl"]["detector"] = "opencv" if args.mode[0] == "A" else "polar_rcnn_dla34"
    if args.score_threshold is not None:
        config.setdefault("params", {}).setdefault("model", {})["score_threshold"] = args.score_threshold
    if args.min_pair_quality is not None:
        config.setdefault("params", {}).setdefault("temporal", {})["min_pair_quality"] = args.min_pair_quality
    artifact_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.output.stem)
    config.setdefault("params", {})["artifact_root"] = str(
        ROOT / "outputs" / "assignment-4" / "evaluations" / f"{artifact_tag}_artifacts")
    if args.device:
        config["params"].setdefault("model", {})["device"] = args.device
    module = M3Segmentation(config, config_ref=config_path.relative_to(ROOT).as_posix())
    ctx = ModuleContext(config=config, producer=Producer(
        "scripts.evaluate_assignment_4", config_path.relative_to(ROOT).as_posix()))
    detector_name = config["impl"]["detector"]
    model_hash = None
    if detector_name == "polar_rcnn_dla34":
        import hashlib
        checkpoint = model_path(config["params"]["model"]["checkpoint"])
        model_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    total = MetricBucket()
    per_sequence: dict[str, MetricBucket] = {}
    per_scenario: dict[str, MetricBucket] = {}
    per_occlusion: dict[str, MetricBucket] = {}
    scenario_sequence_counts: Counter[str] = Counter()
    sequence_count = 0
    first_model_ms: float | None = None
    warmup_frames = 0
    for sequence_id, paths in sorted(by_sequence.items()):
        sequence_count += 1
        bucket = MetricBucket()
        per_sequence[sequence_id] = bucket
        scenario_code = sequence_id.split("_", 1)[0]
        scenario_bucket = per_scenario.setdefault(scenario_code, MetricBucket())
        scenario_sequence_counts[scenario_code] += 1
        for frame_index, relative in enumerate(paths):
            rel = Path(relative.lstrip("/"))
            image_path = dataset_root / rel
            mask_path = dataset_root / "Annotations" / rel.relative_to("JPEGImages").with_suffix(".png")
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            gt_mask = np.asarray(Image.open(mask_path))
            json_path = dataset_root / "Json" / rel.relative_to("JPEGImages").parent / (rel.name + ".json")
            gt_json = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
            if image_bgr is None or gt_mask is None or gt_mask.ndim != 2:
                raise OSError(f"failed to load VIL-100 image/mask: {image_path}, {mask_path}")
            if image_bgr.shape[:2] != gt_mask.shape[:2]:
                raise ValueError(f"image/mask size mismatch: {image_path}")
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            frame_id = f"{sequence_id}:{frame_index:06d}"
            variants, images, quality = runner._make_inputs(
                image_path, sequence_id, frame_id, frame_index, rgb)
            started = time.perf_counter()
            result = module.run(
                variants, images, ctx=ctx, frame_index=frame_index,
                timestamp=frame_index / 10.0, single_frame=args.mode.endswith("0"),
                quality_report=quality)
            latency = (time.perf_counter() - started) * 1000.0
            if sequence_count == 1 and frame_index == 0:
                first_model_ms = latency
            if frame_index >= 50:
                total.latency_ms.append(latency)
                bucket.latency_ms.append(latency)
                scenario_bucket.latency_ms.append(latency)
                warmup_frames += 1
            occlusion_slice = _occlusion_slice(gt_json)
            if occlusion_slice is not None:
                occ_bucket = per_occlusion.setdefault(occlusion_slice, MetricBucket())
                if frame_index >= 50:
                    occ_bucket.latency_ms.append(latency)
            else:
                occ_bucket = None
            _add_frame(bucket, sequence_id, frame_index,
                       result.outputs["LaneObservation"], gt_mask, gt_json, latency,
                       width, height, max(1, round(30 * width / 1920)),
                       config["params"]["temporal"]["reference_y"],
                       config["params"]["temporal"]["heading_support_rows"],
                       config["params"]["temporal"]["curve_support_rows"])
            _add_frame(scenario_bucket, sequence_id, frame_index,
                       result.outputs["LaneObservation"], gt_mask, gt_json, latency,
                       width, height, max(1, round(30 * width / 1920)),
                       config["params"]["temporal"]["reference_y"],
                       config["params"]["temporal"]["heading_support_rows"],
                       config["params"]["temporal"]["curve_support_rows"])
            _add_frame(total, sequence_id, frame_index,
                       result.outputs["LaneObservation"], gt_mask, gt_json, latency,
                       width, height, max(1, round(30 * width / 1920)),
                       config["params"]["temporal"]["reference_y"],
                       config["params"]["temporal"]["heading_support_rows"],
                       config["params"]["temporal"]["curve_support_rows"])
            if occ_bucket is not None:
                _add_frame(occ_bucket, sequence_id, frame_index,
                           result.outputs["LaneObservation"], gt_mask, gt_json, latency,
                           width, height, max(1, round(30 * width / 1920)),
                           config["params"]["temporal"]["reference_y"],
                           config["params"]["temporal"]["heading_support_rows"],
                           config["params"]["temporal"]["curve_support_rows"])
            # Keep the official split order and reset tracker naturally on the
            # next sequence, while frame indexes restart at zero.
        print(f"{sequence_id}: {len(paths)} frames", flush=True)

    summary = {
        "dataset": "VIL-100",
        "split": args.split,
        "split_file": str(split_file),
        "test_split_used_for_tuning": False if args.split == "test" else None,
        "sequences": sequence_count,
        "frames": len(entries),
        "mode": args.mode,
        "detector": detector_name,
        "device": getattr(module.detector, "device", "cpu"),
        "checkpoint_sha256": model_hash,
        "score_threshold": config.get("params", {}).get("model", {}).get("score_threshold"),
        "min_pair_quality": config.get("params", {}).get("temporal", {}).get("min_pair_quality"),
        "first_frame_including_model_load_ms": first_model_ms,
        "warmed_latency_skip_frames_per_sequence": 50,
        "latency_frame_count": warmup_frames,
        "overall": total.summary(),
        "per_sequence": {name: bucket.summary() for name, bucket in per_sequence.items()},
        "per_ego_pair_occlusion": {name: bucket.summary() for name, bucket in per_occlusion.items()},
        "per_scenario_code": {code: {
            "scenario_name": SCENARIO_NAMES.get(code, "multi_scenario_code"),
            "sequence_count": scenario_sequence_counts[code],
            **bucket.summary(),
        } for code, bucket in per_scenario.items()},
        "protocol": {
            "lane_ids": {"left_ego": 1, "right_ego": 2},
            "mask_iou_threshold": 0.50,
            "prediction_band_width": "round(30*W/1920) pixels",
            "latency": "M3.run wall time, first 50 frames per sequence excluded from warmed p50/p95",
            "offset_units": "lane widths; image-plane proxy, not meters",
            "scenario_slicing": "sequence prefix code per official VIL-100 naming; multi-digit codes remain composite codes",
        },
    }
    out = args.output.expanduser()
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    run()
