"""Run assignment 4 lane extraction on a still image or a video."""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twodups.contracts.base import CalibrationStatus, Producer, Ref, Status
from twodups.contracts.i2_calibrated_frame import ImageSize
from twodups.contracts.i3_image_variant import ImageVariant, ImageVariantSet, QualityReport
from twodups.modules.m1_preprocess.quality_metrics import measure
from twodups.modules.m3_segmentation.module import LaneObservation, M3Segmentation
from twodups.modules.m3_segmentation.lane_state import LaneCandidate
from twodups.modules.base import ModuleContext
from twodups.utils.config import REPO_ROOT, load_module


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _wire(value: Any) -> Any:
    if isinstance(value, LaneCandidate):
        return {"lane_id": value.lane_id, "score": value.score,
                "points": value.points.tolist()}
    if is_dataclass(value):
        return {f.name: _wire(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_wire(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if hasattr(value, "value") and isinstance(value.value, str):
        return value.value
    return value


def _make_inputs(path: Path, sequence_id: str, frame_id: str, frame_index: int,
                 rgb: np.ndarray):
    height, width = rgb.shape[:2]
    variant = ImageVariant(
        variant_id="raw", kind="raw", media_ref=Ref(uri=str(path)),
        coordinate_space="pixel")
    variants = ImageVariantSet(
        sequence_id=sequence_id, frame_id=frame_id, variants=[variant],
        default_variant="raw", image_size=ImageSize(width, height),
        coordinate_space="pixel", calibration_status=CalibrationStatus.MISSING,
        manifest_ref=None, producer_ref="m0.assignment4_video",
        config_ref="configs/dataset_manifest.yaml")
    quality = QualityReport(
        sequence_id=sequence_id, frame_id=frame_id,
        metrics=measure(rgb), gate_decision="use_raw",
        selected_variant_id="raw", status=Status.OK)
    return variants, {"raw": rgb}, quality


def _line(image: np.ndarray, candidate: LaneCandidate | None, color: tuple[int, int, int],
          thickness: int, dashed: bool = False) -> None:
    if candidate is None or len(candidate.points) < 2:
        return
    points = np.rint(candidate.points).astype(np.int32)
    height, width = image.shape[:2]
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    if not dashed:
        cv2.polylines(image, [points.reshape(-1, 1, 2)], False, color, thickness,
                      lineType=cv2.LINE_AA)
        return
    for idx in range(0, len(points) - 1, 2):
        cv2.line(image, tuple(points[idx]), tuple(points[idx + 1]), color, thickness,
                 lineType=cv2.LINE_AA)


def _overlay(image_rgb: np.ndarray, observation: LaneObservation, frame_index: int) -> np.ndarray:
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    d = observation.decision
    current_color = (60, 220, 60) if d.state == "tracked" else (0, 210, 255)
    _line(image, d.observed_left, current_color, 4)
    _line(image, d.observed_right, current_color, 4)
    if d.state == "tracked":
        _line(image, d.left, (255, 220, 0), 2)
        _line(image, d.right, (255, 220, 0), 2)
    _line(image, d.estimated_left, (0, 135, 255), 4, dashed=True)
    _line(image, d.estimated_right, (0, 135, 255), 4, dashed=True)
    _line(image, d.history_left, (160, 160, 160), 3, dashed=True)
    _line(image, d.history_right, (160, 160, 160), 3, dashed=True)
    offset = "—" if d.offset_widths is None else f"{d.offset_widths:+.3f} lane"
    estimate = ("—" if d.estimated_offset_widths is None
                else f"{d.estimated_offset_widths:+.3f} lane (estimate)")
    heading = "—" if d.heading_proxy_deg is None else f"{d.heading_proxy_deg:+.2f} deg"
    curve = "—" if d.curvature_proxy_per_width is None else f"{d.curvature_proxy_per_width:+.3f} /W"
    rows = [
        f"{observation.sequence_id}  frame {frame_index}",
        f"{'A OpenCV' if observation.producer_ref == 'm3.opencv_lane' else 'B Polar R-CNN DLA34'}  |  {d.state}  |  alert {d.alert}",
        f"offset {offset}  estimated {estimate}",
        f"heading {heading}  curvature {curve}",
        f"reason {d.reason}  age {d.age_s if d.age_s is not None else '—'}",
    ]
    scale = max(0.55, image.shape[1] / 1920)
    for row, text in enumerate(rows):
        cv2.putText(image, text, (24, 34 + row * round(32 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (20, 20, 20),
                    max(3, round(4 * scale)), cv2.LINE_AA)
        cv2.putText(image, text, (24, 34 + row * round(32 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 255),
                    max(1, round(1.4 * scale)), cv2.LINE_AA)
    return image


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=REPO_ROOT / "configs/m3_segmentation.yaml")
    parser.add_argument("--mode", choices=("A0", "A1", "B0", "B1"), default="B1",
                        help="A=OpenCV, B=Polar R-CNN DLA34; 0=framewise, 1=H-layer temporal logic")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    path = args.image or args.video
    path = path.expanduser().resolve()
    if not path.is_file():
        parser.error(f"input does not exist: {path}")
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = load_module(config_path)
    solution = args.mode[0]
    config.setdefault("impl", {})["detector"] = (
        "opencv" if solution == "A" else "polar_rcnn_dla34")
    if args.device:
        config.setdefault("params", {}).setdefault("model", {})["device"] = args.device
    run_id = f"{_safe_id(path.stem)}_{args.mode}_{time.strftime('%Y%m%dT%H%M%S')}"
    output = args.output.expanduser()
    if not output.is_absolute():
        output = REPO_ROOT / output
    if output.suffix.lower() not in {".mp4", ".m4v", ".avi"} and args.video:
        output.mkdir(parents=True, exist_ok=True)
        output = output / f"{run_id}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    config.setdefault("params", {})["artifact_root"] = str(
        REPO_ROOT / "outputs" / "assignment-4" / run_id / "artifacts")
    module = M3Segmentation(config, config_ref=config_path.relative_to(REPO_ROOT).as_posix())
    ctx = ModuleContext(config=config, producer=Producer(
        "scripts.run_assignment_4", config_path.relative_to(REPO_ROOT).as_posix()))
    latencies: list[float] = []
    steady_latencies: list[float] = []
    first_frame_ms: float | None = None
    states: dict[str, int] = {}
    failed_frames = 0
    input_video = None
    writer = None
    event_path = output.with_suffix(output.suffix + ".jsonl")
    event_path.parent.mkdir(parents=True, exist_ok=True)
    frame_index = 0
    fps = 10.0
    try:
        if args.image:
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise OSError(f"could not read image {path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sequence_id = _safe_id(path.stem)
            stamp = 0.0
            frames = [(rgb, stamp)]
        else:
            input_video = cv2.VideoCapture(str(path))
            if not input_video.isOpened():
                raise OSError(f"could not open video {path}")
            fps_read = input_video.get(cv2.CAP_PROP_FPS)
            fps = fps_read if np.isfinite(fps_read) and fps_read > 0 else 10.0
            sequence_id = _safe_id(path.stem)
            frames = None

        with event_path.open("w", encoding="utf-8") as events:
            while True:
                if frames is not None:
                    if frame_index >= len(frames):
                        break
                    rgb, stamp = frames[frame_index]
                else:
                    ok, bgr = input_video.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    stamp_read = input_video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    stamp = (stamp_read if np.isfinite(stamp_read) and
                             stamp_read > (frame_index / fps - 1 / fps) else frame_index / fps)
                frame_id = f"{sequence_id}:{frame_index:06d}"
                variants, images, quality = _make_inputs(path, sequence_id, frame_id,
                                                         frame_index, rgb)
                started = time.perf_counter()
                result = module.run(
                    variants, images, ctx=ctx, frame_index=frame_index,
                    timestamp=stamp, single_frame=args.mode.endswith("0"),
                    quality_report=quality)
                elapsed_ms = (time.perf_counter() - started) * 1000
                latencies.append(elapsed_ms)
                if frame_index == 0:
                    first_frame_ms = elapsed_ms
                else:
                    steady_latencies.append(elapsed_ms)
                observation = result.outputs["LaneObservation"]
                if result.outputs["SegmentationMap"].status is Status.FAILED:
                    failed_frames += 1
                states[observation.decision.state] = states.get(
                    observation.decision.state, 0) + 1
                events.write(json.dumps(_wire(observation), ensure_ascii=False,
                                        allow_nan=False) + "\n")
                if args.image:
                    image_out = _overlay(rgb, observation, frame_index)
                    if not cv2.imwrite(str(output), image_out):
                        raise OSError(f"could not write output {output}")
                else:
                    if writer is None:
                        height, width = rgb.shape[:2]
                        writer = cv2.VideoWriter(
                            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                        if not writer.isOpened():
                            raise OSError(f"could not create video {output}")
                    writer.write(_overlay(rgb, observation, frame_index))
                frame_index += 1
    finally:
        if input_video is not None:
            input_video.release()
        if writer is not None:
            writer.release()

    summary = {
        "run_id": run_id, "mode": args.mode, "input": str(path),
        "output": str(output), "frames": frame_index, "source_fps": fps,
        "failed_frames": failed_frames, "states": states,
        "latency_ms": {
            "first_frame_including_model_load": first_frame_ms,
            "all_frames_p50": float(np.percentile(latencies, 50)) if latencies else None,
            "all_frames_p95": float(np.percentile(latencies, 95)) if latencies else None,
            "after_first_frame_p50": (float(np.percentile(steady_latencies, 50))
                                       if steady_latencies else None),
            "after_first_frame_p95": (float(np.percentile(steady_latencies, 95))
                                       if steady_latencies else None),
        },
        "hardware_device": (getattr(module.detector, "device", "cpu")
                            if module.detector is not None else "not-loaded"),
        "note": "First frame includes detector initialization; after_first_frame excludes it but is not a warmed benchmark.",
    }
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                       allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failed_frames:
        raise SystemExit(f"M3 failed on {failed_frames} frame(s); see the JSONL diagnostics")


if __name__ == "__main__":
    run()
