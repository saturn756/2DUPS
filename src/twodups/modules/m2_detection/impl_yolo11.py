"""YOLO11 detection adapter: I3 pixels in, current-frame I5 detections out.

No model or checkpoint is downloaded here. Real inference requires an existing
local checkpoint and an optional Ultralytics installation. Tests inject a fake
model so the contract can be checked without either dependency.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from ...contracts.base import BBox, Status
from ...contracts.i3_image_variant import ImageVariantSet
from ...contracts.i5_detection_set import Detection, DetectionSet
from ...utils.config import REPO_ROOT
from .signals import SignalReader


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class YOLO11Detector:
    """M2 detection-only YOLO11 adapter; tracking belongs to M4."""

    def __init__(self, config: dict[str, Any], *, config_ref: str = "configs/m2_detection.yaml",
                 model: Any | None = None, root: Path = REPO_ROOT) -> None:
        if Path(config_ref).is_absolute():
            raise ValueError("config_ref must be repository-relative")
        self.config_ref = config_ref
        self.root = root.resolve()
        detection_impl = config.get("impl", {}).get("detection", {})
        if detection_impl.get("selected") not in {"yolo11n", "yolo11s", "yolo11m"}:
            raise ValueError("M2 detection adapter supports yolo11n, yolo11s and yolo11m")
        self.params = config["params"]["detection"]
        self.signal_reader = SignalReader(**config["params"].get("traffic_light", {}))
        if self.params.get("scope") != "full_frame" or self.params.get("frequency") != "every_frame":
            raise ValueError("M2 first detection pass requires full-frame, every-frame inference")
        self.class_map = {int(key): value for key, value in self.params["class_map"].items()}
        if not self.class_map or any(
            key < 0 or not isinstance(value, dict) or
            not isinstance(value.get("name"), str) or not value["name"] or
            not isinstance(value.get("ref"), str) or not value["ref"]
            for key, value in self.class_map.items()
        ):
            raise ValueError("M2 class_map requires class IDs, names and class refs")
        self.score_threshold = float(self.params["score_threshold"])
        self.nms_iou = float(self.params["nms_iou"])
        self.input_size = int(self.params["input_size"])
        self.max_detections = int(self.params["max_detections"])
        if (not 0 <= self.score_threshold <= 1 or not 0 < self.nms_iou < 1 or
                self.input_size <= 0 or self.max_detections <= 0):
            raise ValueError("Invalid YOLO11 detection thresholds or dimensions")
        self.checkpoint_path = self.params.get("checkpoint_path")
        self.checkpoint_sha256 = self.params.get("checkpoint_sha256")
        if bool(self.checkpoint_path) != bool(self.checkpoint_sha256):
            raise ValueError("checkpoint_path and checkpoint_sha256 must be configured together")
        if self.checkpoint_path is not None and not isinstance(self.checkpoint_path, str):
            raise ValueError("checkpoint_path must be a repository-relative string")
        if self.checkpoint_sha256 is not None and not isinstance(self.checkpoint_sha256, str):
            raise ValueError("checkpoint_sha256 must be a string")
        if self.checkpoint_sha256 is not None and (
            len(self.checkpoint_sha256) != 64 or
            any(char not in "0123456789abcdef" for char in self.checkpoint_sha256)
        ):
            raise ValueError("checkpoint_sha256 must be 64 lowercase hex characters")
        self.engine = self.params.get("engine_precision")
        if self.engine is not None:
            if self.engine not in ("fp16", "fp32") or self.input_size != 960:
                raise ValueError("TensorRT requires fp16/fp32 and input_size=960")
            if not (self.checkpoint_path or "").endswith(".engine"):
                raise ValueError("TensorRT requires a pinned local engine")
            if self.params["device"] not in ("cuda", "cuda:0", "0", 0):
                raise ValueError("Build and run this engine on CUDA device 0")
        elif (self.checkpoint_path or "").endswith(".engine"):
            raise ValueError("Missing TensorRT engine precision")
        self.model = model
        self.class_schema_ref = f"{config_ref}#params.detection.class_map"
        self.producer_ref = "m2.yolo11_detector"

    def _local_checkpoint(self) -> Path:
        if self.checkpoint_path is None:
            raise FileNotFoundError("checkpoint_not_configured")
        relative = Path(self.checkpoint_path)
        if relative.is_absolute() or relative.parts[:1] != ("checkpoints",):
            raise ValueError("checkpoint_path must be relative to repository checkpoints/")
        checkpoint = (self.root / relative).resolve()
        if not checkpoint.is_relative_to(self.root / "checkpoints"):
            raise ValueError("checkpoint_path escapes checkpoints/")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint_missing: {self.checkpoint_path}")
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != self.checkpoint_sha256:
            raise ValueError("checkpoint_sha256_mismatch")
        return checkpoint

    def _get_model(self) -> Any:
        if self.model is not None:
            return self.model
        checkpoint = self._local_checkpoint()  # Check before import: no implicit download.
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics_not_installed") from exc
        if self.engine:
            # Do not let Ultralytics install optional libraries implicitly.
            try:
                import tensorrt as trt
            except ImportError as exc:
                raise RuntimeError("TensorRT 10 is required for this detector") from exc
            with checkpoint.open("rb") as f:
                header_size = int.from_bytes(f.read(4), "little")
                if not 0 < header_size < 65536:
                    raise ValueError("Invalid TensorRT metadata size")
                meta = json.loads(f.read(header_size))
            if (meta.get("precision") != self.engine or meta.get("tensorrt") != trt.__version__
                    or meta.get("imgsz") != [544, 960] or meta.get("batch") != 1):
                raise ValueError("TensorRT engine metadata mismatch, rebuild on the target host")
            self.model = YOLO(str(checkpoint), task="detect")
        else:
            self.model = YOLO(str(checkpoint))
        return self.model

    def _result(self, variants: ImageVariantSet, *, status: Status,
                objects: list[Detection] | None = None, reason: str | None = None) -> DetectionSet:
        return DetectionSet(
            sequence_id=variants.sequence_id, frame_id=variants.frame_id,
            variant_id=variants.default_variant, coordinate_space=variants.coordinate_space,
            image_size=variants.image_size, status=status,
            class_schema_ref=self.class_schema_ref, producer_ref=self.producer_ref,
            config_ref=self.config_ref, objects=objects or [],
            detection_missing=status is not Status.OK, reason=reason,
        )

    def detect(self, variants: ImageVariantSet, images_rgb: Mapping[str, np.ndarray]) -> DetectionSet:
        """Use exactly I3.default_variant; reject invalid carrier pixels."""
        if not isinstance(variants, ImageVariantSet):
            raise TypeError("M2 detection requires ImageVariantSet")
        if variants.default_variant not in images_rgb:
            raise ValueError("Missing pixels for I3.default_variant")
        image = images_rgb[variants.default_variant]
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or
                image.shape != (variants.image_size.height, variants.image_size.width, 3)):
            raise ValueError("M2 requires uint8 RGB pixels matching I3 image_size")
        try:
            if self.engine and image.shape[:2] != (720, 1280):
                raise ValueError("Static TensorRT profile requires 1280x720 RGB")
            model = self._get_model()
            # Ultralytics interprets NumPy arrays as BGR. M2's runtime carrier is RGB.
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            results = model.predict(
                source=image_bgr, conf=self.score_threshold, iou=self.nms_iou,
                imgsz=(544, 960) if self.engine else self.input_size, max_det=self.max_detections,
                classes=sorted(self.class_map), device=self.params["device"],
                verbose=False, stream=False,
            )
            # Reading names before predict loads a second TensorRT context.
            names = model.names
            for class_id, item in self.class_map.items():
                if str(names[class_id]).strip().lower() != item["name"].strip().lower():
                    raise ValueError(f"checkpoint_class_schema_mismatch: {class_id}")
            if len(results) != 1 or tuple(results[0].orig_shape) != image.shape[:2]:
                raise ValueError("YOLO11 result is not aligned with input image")
            boxes = results[0].boxes
            if hasattr(boxes, "cpu"):
                boxes = boxes.cpu()  # Single transfer for coordinates, scores and class IDs.
            xyxy = _array(boxes.xyxy)
            scores = _array(boxes.conf)
            class_ids = _array(boxes.cls)
            if xyxy.ndim != 2 or xyxy.shape[1] != 4 or scores.shape != (len(xyxy),) or class_ids.shape != (len(xyxy),):
                raise ValueError("Invalid YOLO11 boxes shape")
            objects: list[Detection] = []
            operations = variants.get(variants.default_variant).operations
            glare = (operations[0].get("glare_strength", 0)
                     if len(operations) == 1 and operations[0].get("name") == "gamma_rgb" else 0)
            width, height = variants.image_size.width, variants.image_size.height
            for index, (coords, score, raw_class_id) in enumerate(zip(xyxy, scores, class_ids)):
                if not math.isfinite(float(raw_class_id)) or int(raw_class_id) != raw_class_id:
                    raise ValueError("Invalid YOLO11 class ID")
                class_id = int(raw_class_id)
                if class_id not in self.class_map or float(score) < self.score_threshold:
                    continue
                if not np.isfinite(coords).all() or not np.isfinite(score).all():
                    raise ValueError("Non-finite YOLO11 output")
                x1, y1, x2, y2 = (float(value) for value in coords)
                if x1 < -1 or y1 < -1 or x2 > width + 1 or y2 > height + 1:
                    raise ValueError("YOLO11 bbox is outside the source image")
                # A proposal confined to letterbox padding collapses on the image edge.
                # Malformed and zero-area interior boxes must still fail validation.
                if ((x1 == x2 and x1 in (0, width) and 0 <= y1 < y2 <= height)
                        or (y1 == y2 and y1 in (0, height) and 0 <= x1 < x2 <= width)):
                    continue
                bbox = BBox(max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
                label = self.class_map[class_id]["ref"]
                objects.append(Detection(
                    detection_id=f"{variants.frame_id}:det:{index:04d}",
                    class_ref=label, bbox=bbox, score=float(score),
                ))
            objects = self.signal_reader.suppress_nested(objects)
            for obj in objects:
                if obj.class_ref.split(".")[-1] == "traffic_light":
                    obj.signal = self.signal_reader.read(image, obj.bbox, glare_strength=glare)
            return self._result(variants, status=Status.OK, objects=objects)
        except (AttributeError, FileNotFoundError, RuntimeError, ValueError,
                KeyError, OSError, TypeError, IndexError) as exc:
            return self._result(variants, status=Status.FAILED,
                                reason=f"{type(exc).__name__}: {exc}")
