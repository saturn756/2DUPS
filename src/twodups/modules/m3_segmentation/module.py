"""M3 lane observations, aligned I7 and optional shared TwinLiteNet+ road scores."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
import re
from typing import Any, Sequence

import cv2
import numpy as np

from ...contracts.base import Ref, Status
from ...contracts.i2_calibrated_frame import ImageSize
from ...contracts.i3_image_variant import ImageVariantSet, QualityReport
from ...contracts.i5_detection_set import DetectionSet
from ...contracts.i6_track_set import TrackSet
from ...contracts.i7_segmentation_map import SegmentationMap
from ...utils.config import REPO_ROOT, load_module
from ..base import ModuleContext, ModuleRun
from .impl_opencv import OpenCVLaneDetector
from .impl_polarrcnn import PolarRCNNDLA34
from .lane_state import (LaneCandidate, LaneDecision, LaneTracker,
                         choose_ego_pair, lane_geometry, lane_tracker_config)


@dataclass
class LaneObservation:
    sequence_id: str
    frame_id: str
    frame_index: int
    timestamp: float | None
    variant_id: str
    coordinate_space: str
    image_size: ImageSize
    candidates: list[LaneCandidate]
    decision: LaneDecision
    producer_ref: str
    config_ref: str


class M3Segmentation:
    """One frame goes in; current-frame lane observations and I7 go out."""

    NAME = "M3"
    INTERFACE_IN = ("I3", "RGB pixels", "I5 optional", "I6 optional")
    INTERFACE_OUT = ("I7", "SegmentationMap", "LaneObservation")

    def __init__(self, config: dict[str, Any] | None = None, *,
                 detector: Any | None = None,
                 config_ref: str = "configs/m3_segmentation.yaml") -> None:
        self.config = config if config is not None else load_module(REPO_ROOT / config_ref)
        self.config_ref = config_ref
        self.detector = detector
        self._tracker: LaneTracker | None = None
        self._camera_ref = None
        self._active_sequence: str | None = None
        self._active_variant: str | None = None
        self._active_size: tuple[int, int] | None = None
        self.params = self.config.get("params", {})
        detector_name = self.config.get("impl", {}).get("detector", "polar_rcnn_dla34")
        if detector_name not in {"opencv", "polar_rcnn_dla34", "twinliteplus"}:
            raise ValueError(f"unsupported M3 detector: {detector_name}")
        self.detector_name = detector_name
        self.producer_ref = {"opencv": "m3.opencv_lane", "polar_rcnn_dla34": "m3.polar_rcnn_dla34",
                             "twinliteplus": "m3.twinliteplus"}[detector_name]
        self._artifact_root = Path(self.params.get(
            "artifact_root", "outputs/assignment-4/artifacts"))
        if not self._artifact_root.is_absolute():
            self._artifact_root = REPO_ROOT / self._artifact_root
        self._class_schema_ref = self.params.get(
            "class_schema_ref", "configs/m3_segmentation.yaml#params.class_schema_ref")
        self._temporal_config = lane_tracker_config(self.params.get("temporal", {}))
        self._frame_rate = float(self.params.get("default_frame_rate", 10.0))
        if self._frame_rate <= 0:
            raise ValueError("default_frame_rate must be positive")

    def _get_detector(self):
        if self.detector is None:
            if self.detector_name == "opencv":
                self.detector = OpenCVLaneDetector(self.params.get("opencv", {}))
            elif self.detector_name == "twinliteplus":
                from .twin import TwinPredictor
                cfg = self.params["model"]
                self.detector = TwinPredictor(cfg["scale"], cfg["device"], cfg["cuda_graph"],
                                              cfg.get("hazard", False))
            else:
                model_cfg = dict(self.params.get("model", {}))
                self.detector = PolarRCNNDLA34(model_cfg)
        return self.detector

    def detect(self, variants: ImageVariantSet,
               images_rgb: dict[str, np.ndarray], *, shared=None) -> list[LaneCandidate]:
        if not isinstance(variants, ImageVariantSet):
            raise TypeError("M3 expects an ImageVariantSet")
        selected = variants.default_variant
        image = images_rgb.get(selected)
        if image is None:
            raise ValueError(f"I3 selected image pixels are missing: {selected}")
        if selected != "raw":
            variant = variants.get(selected)
            if (self.params.get("source_image_policy") != "raw_or_gamma_rgb"
                    or selected != "enhanced" or variant.parent_variant_id != "raw"
                    or len(variant.operations) != 1 or variant.operations[0].get("name") != "gamma_rgb"):
                raise ValueError("M3 requires raw RGB or an explicitly enabled video gamma variant")
        if image.dtype != np.uint8 or image.shape != (
                variants.image_size.height, variants.image_size.width, 3):
            raise ValueError("M3 RGB pixels do not match I3 image_size")
        detector = self._get_detector()
        if self.detector_name == "twinliteplus":
            from .twin import lane_curves
            maps = detector(image)
            predictions = lane_curves(maps[1], detector.cfg)
            if shared is not None:
                shared["RoadScores"] = maps[::2]
        else:
            predictions = detector.predict(image)
        result = []
        for index, row in enumerate(predictions):
            result.append(LaneCandidate(
                lane_id=str(row.get("lane_id", f"lane_{index}")),
                points=np.asarray(row["points"], dtype=np.float64),
                score=float(row["score"]),
            ))
        return result

    def run(self, *inputs: Any, ctx: ModuleContext,
            frame_index: int | None = None, timestamp: float | None = None,
            single_frame: bool = False, quality_report: QualityReport | None = None,
            detections: DetectionSet | None = None,
            tracks: TrackSet | None = None) -> ModuleRun:
        if len(inputs) != 2 or not isinstance(inputs[0], ImageVariantSet):
            raise TypeError("M3.run expects ImageVariantSet and images_rgb")
        variants, images_rgb = inputs
        if not isinstance(images_rgb, dict):
            raise TypeError("M3.run expects the in-process images_rgb mapping")
        image = images_rgb.get(variants.default_variant)
        if image is None:
            raise ValueError("M3 selected variant pixels are unavailable")
        if image.dtype != np.uint8 or image.shape != (
                variants.image_size.height, variants.image_size.width, 3):
            raise ValueError("M3 RGB pixels do not match I3 image_size")
        if frame_index is None and not single_frame:
            raise ValueError("streaming M3 calls require frame_index")
        frame_index = 0 if frame_index is None else int(frame_index)
        if quality_report is not None and (
                quality_report.sequence_id != variants.sequence_id or
                quality_report.frame_id != variants.frame_id or
                quality_report.selected_variant_id != variants.default_variant):
            raise ValueError("M1 quality report is not aligned with the selected I3 frame")
        candidates: list[LaneCandidate] = []
        error: str | None = None
        shared = {}
        try:
            candidates = self.detect(variants, images_rgb, shared=shared)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        boxes, vehicle_valid = _aligned_vehicle_boxes(
            variants, detections, tracks,
            set(self.params.get("vehicle_class_refs", [
                "bdd100k.car", "bdd100k.truck", "bdd100k.bus",
                "coco.car", "coco.truck", "coco.bus", "vehicle.car"])))
        h, w = image.shape[:2]
        if error is not None:
            decision = LaneDecision("lost", "detector_failed", alert="unknown",
                                    diagnostics={"error": error})
        elif self.params.get("unstructured"):
            self._tracker = None
            decision = LaneDecision("lost", "unstructured", alert="unknown")
        elif single_frame:
            pair, reason, quality = choose_ego_pair(
                candidates, w, h, self._temporal_config)
            if pair is None:
                decision = LaneDecision("lost", reason, alert="unknown",
                                        diagnostics={"pair_quality": quality})
            else:
                geom = lane_geometry(
                    pair.left, pair.right, w, h,
                    self._temporal_config.reference_y,
                    self._temporal_config.heading_support_rows,
                    self._temporal_config.curve_support_rows)
                decision = LaneDecision(
                    "tracked", "single_frame_pair", left=pair.left, right=pair.right,
                    pair_quality=pair.quality, offset_widths=geom["offset_widths"],
                    heading_proxy_deg=geom["heading_proxy_deg"],
                    curvature_proxy_per_width=geom["curvature_proxy_per_width"],
                    alert=_instant_alert(geom["offset_widths"], self._temporal_config),
                    age_s=0.0, diagnostics={"pair_reason": reason, "temporal_disabled": True},
                    observed_left=pair.left, observed_right=pair.right)
        else:
            if timestamp is None and self._frame_rate is None:
                decision = LaneDecision("lost", "timestamp_missing", alert="unknown")
            else:
                if timestamp is None:
                    timestamp = frame_index / self._frame_rate
                if (self._tracker is None or self._active_sequence != variants.sequence_id or
                        self._active_variant != variants.default_variant or
                        self._active_size != (w, h)):
                    self._tracker = LaneTracker(self._temporal_config, self._frame_rate)
                    self._camera_ref = None
                    self._active_sequence = variants.sequence_id
                    self._active_variant = variants.default_variant
                    self._active_size = (w, h)
                if self.detector_name == "twinliteplus" and self._camera_ref is None:
                    # Acquire a supported row above the bonnet, then keep the same
                    # reference for the whole sequence. Never extend a lane under the hood.
                    for ref in (.80, .75, .70, .65, .60, .55):
                        cfg = replace(self._temporal_config, reference_y=ref,
                                      road_y_min=ref-.16, road_y_max=ref+.08)
                        pair, _, _ = choose_ego_pair(candidates, w, h, cfg)
                        if pair is not None:
                            bottom = min(max(pair.left.points[:, 1]), max(pair.right.points[:, 1]))/h
                            ref = round(max(.53, min(.80, bottom-.065)), 3)
                            self._camera_ref = ref
                            self._tracker = LaneTracker(replace(cfg, reference_y=ref,
                                road_y_min=ref-.16, road_y_max=ref+.08), self._frame_rate)
                            break
                decision = self._tracker.step(
                    sequence_id=variants.sequence_id, frame_id=variants.frame_id,
                    frame_index=frame_index, timestamp=timestamp, image_rgb=image,
                    candidates=candidates, quality_report=quality_report,
                    vehicle_boxes=boxes, vehicle_data_valid=vehicle_valid)

                if self.detector_name == "twinliteplus":
                    decision.diagnostics["reference_y"] = self._tracker.config.reference_y
        mask = _render_lane_mask(decision, w, h)
        i7 = _write_i7(mask, variants, self._artifact_root, self._class_schema_ref,
                       self.config_ref, self.producer_ref, decision, error)
        observation = LaneObservation(
            sequence_id=variants.sequence_id, frame_id=variants.frame_id,
            frame_index=frame_index, timestamp=timestamp,
            variant_id=variants.default_variant,
            coordinate_space=variants.coordinate_space,
            image_size=ImageSize(w, h), candidates=candidates, decision=decision,
            producer_ref=self.producer_ref,
            config_ref=self.config_ref)
        degraded = [] if i7.status is Status.OK else [
            decision.reason if error is None else "detector_failed"]
        if error is not None:
            degraded.append(error)
        return ModuleRun(outputs={**shared, "SegmentationMap": i7,
                                  "LaneObservation": observation},
                         degraded=degraded)


def _aligned_vehicle_boxes(variants: ImageVariantSet,
                           detections: DetectionSet | None,
                           tracks: TrackSet | None,
                           vehicle_refs: set[str]
                           ) -> tuple[list[tuple[float, float, float, float]], bool]:
    keys = (variants.sequence_id, variants.frame_id, variants.default_variant,
            variants.coordinate_space)
    if detections is None or detections.status is not Status.OK or (
            detections.sequence_id, detections.frame_id, detections.variant_id,
            detections.coordinate_space) != keys or detections.image_size != variants.image_size:
        return [], False
    selected = [d for d in detections.objects if d.class_ref in vehicle_refs]
    boxes = [(float(d.bbox.x1), float(d.bbox.y1),
              float(d.bbox.x2), float(d.bbox.y2)) for d in selected]
    if tracks is None or tracks.status is not Status.OK or (
            tracks.sequence_id, tracks.frame_id, tracks.variant_id,
            tracks.coordinate_space) != keys:
        return boxes, True
    current_detection_ids = {d.detection_id for d in selected}
    confirmed = [t for t in tracks.tracks
                 if t.class_ref in vehicle_refs and t.current_bbox is not None and
                 t.missed_frames == 0 and t.last_detection_id in current_detection_ids and
                 t.state.value == "tracked"]
    boxes.extend((float(t.current_bbox.x1), float(t.current_bbox.y1),
                  float(t.current_bbox.x2), float(t.current_bbox.y2)) for t in confirmed)
    return boxes, True


def _render_lane_mask(decision: LaneDecision, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    thickness = max(1, round(30 * width / 1920))
    for lane in (decision.observed_left, decision.observed_right):
        if lane is None:
            continue
        points = np.rint(lane.points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        if len(points) >= 2:
            cv2.polylines(mask, [points.reshape(-1, 1, 2)], False, 1, thickness,
                          lineType=cv2.LINE_8)
    return mask


def _write_i7(mask: np.ndarray, variants: ImageVariantSet,
              artifact_root: Path, class_schema_ref: str, config_ref: str,
              producer_ref: str, decision: LaneDecision,
              error: str | None) -> SegmentationMap:
    if error is not None:
        return SegmentationMap(
            sequence_id=variants.sequence_id, frame_id=variants.frame_id,
            variant_id=variants.default_variant,
            coordinate_space=variants.coordinate_space,
            source_size=variants.image_size, map_size=variants.image_size,
            class_map_ref=None, class_schema_ref=class_schema_ref,
            alignment_ref=None, status=Status.FAILED,
            producer_ref=producer_ref, config_ref=config_ref,
            segmentation_missing=True, reason=error)
    identity = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                      f"{variants.sequence_id}_{variants.frame_id}")
    folder = artifact_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", variants.sequence_id)
    target = folder / f"{identity}_lane.png"
    has_prediction = bool(np.any(mask))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder / f"{identity}_lane.tmp.png"
        options = ([cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_NONE]
                   if hasattr(cv2, "IMWRITE_PNG_FILTER") else [])
        if not cv2.imwrite(str(temp), mask, options):
            raise OSError("OpenCV failed to encode the lane mask")
        temp.replace(target)
        checksum = hashlib.sha256(target.read_bytes()).hexdigest()
        class_ref = Ref(uri=target.relative_to(REPO_ROOT).as_posix(),
                        kind="segmentation_map", checksum=f"sha256:{checksum}")
        status = (Status.OK if has_prediction and
                  decision.observed_left is not None and decision.observed_right is not None
                  and decision.state == "tracked" else Status.UNRELIABLE)
        missing = False
        reason = decision.reason if status is not Status.OK else None
    except (cv2.error, OSError, ValueError) as exc:
        class_ref = None
        status = Status.FAILED
        missing = True
        reason = f"mask_write_failed: {type(exc).__name__}: {exc}"
    return SegmentationMap(
        sequence_id=variants.sequence_id, frame_id=variants.frame_id,
        variant_id=variants.default_variant,
        coordinate_space=variants.coordinate_space,
        source_size=variants.image_size, map_size=variants.image_size,
        class_map_ref=class_ref, class_schema_ref=class_schema_ref,
        alignment_ref=None, status=status,
        producer_ref=producer_ref, config_ref=config_ref,
        segmentation_missing=missing, reason=reason)


def _instant_alert(offset: float | None, config) -> str:
    if offset is None:
        return "unknown"
    if offset >= config.alert_right_widths:
        return "right"
    if offset <= config.alert_left_widths:
        return "left"
    return "none"
