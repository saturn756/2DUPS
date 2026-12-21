"""Polar R-CNN DLA34 inference adapter for source-frame RGB images."""
from __future__ import annotations

import argparse
import importlib
import hashlib
import math
import runpy
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from typing import Any

import cv2
import numpy as np

from ...utils.config import REPO_ROOT, load_module

POLAR_COMMIT = "7cc0c094ebd187992ab475d93baf4a4469ffdddc"
MODEL_DIR = REPO_ROOT / "checkpoints" / "m3_segmentation"


def model_path(path: str | Path) -> Path:
    """Resolve checked-in paths and reuse a pre-migration installation if present."""
    target = REPO_ROOT / Path(path).expanduser()
    if not target.exists() and target.is_relative_to(MODEL_DIR):
        legacy = Path.home() / ".cache" / "2dups" / target.relative_to(MODEL_DIR)
        if legacy.exists():
            return legacy
    return target


class PolarRCNNDLA34:
    """Adapter for the pinned Polar R-CNN DLA34 models."""

    def __init__(self, config: dict[str, Any]) -> None:
        import torch

        self.torch = torch
        self.source_root = model_path(config["source_root"])
        self.checkpoint = model_path(config["checkpoint"])
        self.checkpoint_size = int(config.get("checkpoint_size", 64_651_308))
        self.checkpoint_sha256 = config.get("checkpoint_sha256")
        self.upstream_config = Path(config.get(
            "upstream_config", "polarrcnn_culane_dla34.py")).name
        self.device = str(config.get("device", "auto"))
        self.score_threshold = float(config.get("score_threshold", 0.46))
        self.input_w = int(config.get("input_width", 800))
        self.input_h = int(config.get("input_height", 320))
        self.virtual_w = int(config.get("virtual_width", 1640))
        self.virtual_h = int(config.get("virtual_height", 590))
        self.cut_h = int(config.get("cut_height", 270))
        if not 0 < self.score_threshold < 1 or min(
                self.input_w, self.input_h, self.virtual_w, self.virtual_h) <= 0:
            raise ValueError("invalid Polar R-CNN input or score configuration")
        marker = self.source_root / ".2dups-source-commit"
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != POLAR_COMMIT:
            raise FileNotFoundError(
                f"Polar R-CNN source is missing or not pinned at {POLAR_COMMIT}; "
                "run scripts/setup_lane_model.py")
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Polar R-CNN checkpoint is missing at {self.checkpoint}; "
                "run scripts/setup_lane_model.py")
        if self.checkpoint.stat().st_size != self.checkpoint_size:
            raise RuntimeError(
                f"Polar R-CNN checkpoint has {self.checkpoint.stat().st_size} bytes; "
                f"expected {self.checkpoint_size}")
        sidecar = self.checkpoint.with_suffix(self.checkpoint.suffix + ".sha256")
        if not sidecar.is_file():
            raise FileNotFoundError(
                f"checkpoint SHA-256 record is missing at {sidecar}; "
                "run scripts/setup_lane_model.py")
        sidecar_digest = sidecar.read_text(encoding="utf-8").split()[0]
        expected_digest = self.checkpoint_sha256 or sidecar_digest
        if expected_digest != sidecar_digest:
            raise RuntimeError("configured Polar R-CNN SHA-256 does not match sidecar")
        digest = hashlib.sha256()
        with self.checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_digest:
            raise RuntimeError("Polar R-CNN checkpoint SHA-256 does not match its setup record")
        self.device = self._resolve_device(self.device)
        self.model, self.head = self._load_model()
        # The pinned decoder applies its own score filter before returning lanes.
        # Lower it only when the project threshold asks for more candidates; the
        # public threshold is still applied below in predict().
        self.head.conf_thres = min(float(self.head.conf_thres), self.score_threshold)

    def _resolve_device(self, requested: str) -> str:
        if requested == "auto":
            return "cuda:0" if self.torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not self.torch.cuda.is_available():
            raise RuntimeError(f"device {requested} requested but CUDA is unavailable")
        if requested != "cpu" and not requested.startswith("cuda"):
            raise ValueError("device must be auto, cpu, or cuda[:index]")
        return requested

    def _load_model(self):
        torch = self.torch
        # Upstream imports FastNMS during module loading even in its NMS-free mode.
        # Put a raising stub first so inference never compiles or calls the NMS extension.
        shim = model_path(MODEL_DIR / "nmsfree_shim")
        if not (shim / "FastNMS" / "fastnms.py").is_file():
            raise FileNotFoundError("NMS-free compatibility shim is missing; run model setup")
        sys.path.insert(0, str(self.source_root))
        sys.path.insert(0, str(shim))
        if not self.upstream_config.startswith("polarrcnn_") or not self.upstream_config.endswith(".py"):
            raise ValueError("upstream_config must name a Polar R-CNN dataset config")
        config_file = self.source_root / "Config" / self.upstream_config
        if not config_file.is_file():
            raise FileNotFoundError(f"Polar R-CNN config is missing: {config_file}")
        args = argparse.Namespace(
            cfg=str(config_file), gpu_no=0, weight_path=str(self.checkpoint),
            result_path="", view_path="", is_view=0, is_val=0, test_batch_size=1)
        config_values = runpy.run_path(str(config_file))
        for key, value in config_values.items():
            if not key.startswith("__"):
                setattr(args, key, value)
        model_build = importlib.import_module("Models.build")
        model_config = args
        # The full checkpoint is loaded strictly below; skip a redundant
        # ImageNet DLA download during model construction.
        model_config.pretrained = False
        if model_config.backbone != "dla34" or not model_config.is_nmsfree:
            raise RuntimeError("pinned Polar config must use DLA34 and NMS-free inference")
        model = model_build.build_model(model_config)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()
        head = model.roi_head
        head.pred_lanes_batch = MethodType(_pred_lanes_preserve_confidence, head)
        return model, head

    def predict(self, image_rgb: np.ndarray):
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Polar R-CNN expects uint8 RGB HWC")
        height, width = image_rgb.shape[:2]
        if min(height, width) < 32:
            raise ValueError("image is too small for lane inference")
        top = int(round(self.cut_h * height / self.virtual_h))
        cropped = image_rgb[top:, :, :]
        if cropped.size == 0:
            raise ValueError("cut_height removes the full image")
        resized = cv2.resize(cropped, (self.input_w, self.input_h),
                             interpolation=cv2.INTER_LINEAR)
        tensor = self.torch.from_numpy(
            np.ascontiguousarray(resized.transpose(2, 0, 1))).float().div_(255.0)
        tensor = tensor.unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
            output = self.model(tensor)
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
        result = []
        for index, lane in enumerate(output["lane_list"][0]):
            score = float(lane["conf"])
            if score < self.score_threshold:
                continue
            uv = np.asarray(lane["points"], dtype=np.float64)
            if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) < 2:
                continue
            x = uv[:, 0] * width
            y = top + (uv[:, 1] * self.virtual_h - self.cut_h) * (
                height - top) / self.input_h
            points = np.column_stack((x, y))
            valid = (np.isfinite(points).all(axis=1) & (x >= 0) & (x <= width - 1) &
                     (y >= 0) & (y <= height - 1))
            points = points[valid]
            if len(points) >= 2:
                result.append({
                    "lane_id": f"polar_anchor_{index}",
                    "points": points,
                    "score": score,
                })
        return result


def _pred_lanes_preserve_confidence(self, pred_dict):
    """Mirror the pinned NMS-free decoder while retaining each source anchor score."""
    torch = self.torch if hasattr(self, "torch") else importlib.import_module("torch")
    cls_batch = pred_dict["cls_o2o"] if self.is_nmsfree else pred_dict["cls"]
    end_batch = pred_dict["end_points"]
    offsets = pred_dict["lanereg_xs_offset"]
    base = pred_dict["lanereg_base_car"]
    batch, anchors = base.shape[0], base.shape[1]
    base[..., 0] = base[..., 0] + offsets * self.img_w
    samples = self.coord_transform.cartesian2img(base).view(batch, anchors, -1, 2)
    outputs = []
    for scores, endpoints, points in zip(cls_batch, end_batch, samples):
        keep = scores >= self.conf_thres
        scores, endpoints, points = scores[keep], endpoints[keep], points[keep]
        lanes = []
        for score, endpoint, lane_points in zip(scores, endpoints, points):
            decoded = self.get_lane_point(endpoint.unsqueeze(0), lane_points.unsqueeze(0))
            if not decoded:
                continue
            lane = decoded[0]
            lane["conf"] = float(score.detach().cpu().item())
            lanes.append(lane)
        outputs.append(lanes)
    return outputs


def default_model_config() -> dict[str, Any]:
    return load_module(REPO_ROOT / "configs/m3_segmentation.yaml")["params"]["model"]
