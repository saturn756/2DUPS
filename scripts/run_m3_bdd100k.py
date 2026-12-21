#!/usr/bin/env python3
"""Run the aligned BDD100K M0 → M1 → M2 → M3 lane feature pipeline."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_assignment_4 import _overlay, _wire
from twodups.contracts import Producer, Status, to_wire
from twodups.data.manifest import load
from twodups.modules.base import ModuleContext
from twodups.modules.m0_data_ingest import M0DataIngest
from twodups.modules.m1_preprocess import M1Preprocess
from twodups.modules.m2_detection import M2Detection
from twodups.modules.m3_segmentation import M3Segmentation
from twodups.pipeline.runner import iter_m0_m1_m2_m3_chain
from twodups.utils.config import load_module


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _fps(sample) -> float:
    video_path = (ROOT / sample.media_ref.uri).resolve()
    with av.open(str(video_path)) as container:
        rate = container.streams.video[0].average_rate
    if rate is None or float(rate) <= 0:
        if sample.fps is None or sample.fps <= 0:
            raise ValueError(f"Video has no usable frame rate: {sample.sample_id}")
        return float(sample.fps)
    return float(rate)


def _run_sample(sample_id: str, *, manifest, preprocess, detector, lane_module,
                lane_context, max_frames: int | None, output_root: Path) -> dict:
    sample = next((item for item in manifest.samples if item.sample_id == sample_id), None)
    if sample is None:
        raise KeyError(f"Unknown BDD100K sample: {sample_id}")
    sample_output = output_root / sample_id
    sample_output.mkdir(parents=True, exist_ok=False)
    fps = _fps(sample)
    lane_video_path = sample_output / "lane_overlay.mp4"
    writer = None
    lane_log = (sample_output / "lane_observations.jsonl").open("w", encoding="utf-8")
    detection_log = (sample_output / "detections.jsonl").open("w", encoding="utf-8")
    i7_log = (sample_output / "segmentation_maps.jsonl").open("w", encoding="utf-8")
    frames = failed = degraded = detected_objects = 0
    states: dict[str, int] = {}
    try:
        for chain in iter_m0_m1_m2_m3_chain(
                M0DataIngest(), manifest, preprocess, detector, lane_module,
                lane_context, sample_id, max_frames=max_frames):
            frame = chain.detection.frame
            observation = chain.observation
            rgb = chain.detection.processed.default_image_rgb
            lane_log.write(json.dumps(_wire(observation), ensure_ascii=False,
                                      allow_nan=False) + "\n")
            detection_log.write(json.dumps(to_wire(chain.detection.detections),
                                           ensure_ascii=False) + "\n")
            i7_log.write(json.dumps(to_wire(chain.segmentation),
                                    ensure_ascii=False) + "\n")
            state = observation.decision.state
            states[state] = states.get(state, 0) + 1
            failed += chain.segmentation.status is Status.FAILED
            degraded += chain.segmentation.status is Status.UNRELIABLE
            detected_objects += len(chain.detection.detections.objects)
            if writer is None:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(lane_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps, (width, height))
                if not writer.isOpened():
                    raise OSError(f"Could not create preview video: {lane_video_path}")
            writer.write(_overlay(rgb, observation, frame.metadata.frame_index))
            frames += 1
            if frames % 100 == 0:
                print(f"{sample_id}: processed={frames}", flush=True)
    finally:
        lane_log.close()
        detection_log.close()
        i7_log.close()
        if writer is not None:
            writer.release()
    if frames == 0:
        raise ValueError(f"No frames decoded for {sample_id}")

    summary = {
        "sample_id": sample_id,
        "source": sample.media_ref.uri,
        "frames": frames,
        "source_fps": fps,
        "m1_variant_policy": preprocess.variant_policy,
        "m2_detections_total": detected_objects,
        "m3_states": states,
        "m3_failed_frames": failed,
        "m3_unreliable_i7_frames": degraded,
        "m3_lane_video": _relative(lane_video_path),
        "m3_observations": _relative(sample_output / "lane_observations.jsonl"),
        "m3_i7_records": _relative(sample_output / "segmentation_maps.jsonl"),
        "m2_i5_records": _relative(sample_output / "detections.jsonl"),
        "m3_artifacts": _relative(output_root / "artifacts" / sample_id),
        "note": ("M1 quality metrics were computed, but this run fixed I3 to raw "
                 "so Polar R-CNN and M2 share the same variant."),
    }
    summary_path = sample_output / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", action="append",
                        help="BDD100K sample to run; repeatable, defaults to all five")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/dataset_manifest.yaml")
    parser.add_argument("--m1-config", type=Path, default=ROOT / "configs/m1_preprocess.yaml")
    parser.add_argument("--m2-config", type=Path,
                        default=ROOT / "configs/m2_detection_bdd100k_yolo11s.yaml")
    parser.add_argument("--m3-config", type=Path, default=ROOT / "configs/m3_segmentation.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Optional per-video limit; default processes each full video")
    parser.add_argument("--output", type=Path, default=None,
                        help="New output directory inside the repository")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    manifest_path = args.manifest.resolve()
    manifest = load(manifest_path)
    if manifest.source != "BDD100K":
        parser.error("The selected manifest must describe BDD100K")
    sample_ids = args.sample_id or list(manifest.splits.get("train", []))
    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        parser.error("Sample IDs must be non-empty and unique")
    known_ids = {sample.sample_id for sample in manifest.samples}
    unknown = sorted(set(sample_ids) - known_ids)
    if unknown:
        parser.error(f"Unknown sample IDs: {', '.join(unknown)}")

    run_name = datetime.now().strftime("run_%Y%m%dT%H%M%S")
    output_root = (args.output or Path("outputs/bdd100k-m3") / run_name)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root = output_root.resolve()
    if not output_root.is_relative_to(ROOT):
        parser.error("Output directory must be inside the repository")
    if output_root.exists():
        parser.error(f"Output directory already exists: {output_root}")
    output_root.mkdir(parents=True)
    (output_root / "artifacts").mkdir()

    # Pin the route decision in an output config. The standard M3 model uses raw
    # RGB, so M2 and M3 must share raw as the selected I3 variant on every frame.
    m1_config = deepcopy(load_module(args.m1_config.resolve()))
    m1_config.setdefault("params", {})["variant_policy"] = "raw"
    m1_config_path = output_root / "m1_preprocess.config.yaml"
    m1_config_path.write_text(yaml.safe_dump(m1_config, allow_unicode=True,
                                             sort_keys=False), encoding="utf-8")
    preprocess = M1Preprocess(m1_config, config_ref=_relative(m1_config_path))

    m2_config = deepcopy(load_module(args.m2_config.resolve()))
    m2_config_path = output_root / "m2_detection.config.yaml"
    m2_config_path.write_text(yaml.safe_dump(m2_config, allow_unicode=True,
                                             sort_keys=False), encoding="utf-8")
    detector = M2Detection(m2_config, config_ref=_relative(m2_config_path))

    m3_config = deepcopy(load_module(args.m3_config.resolve()))
    if args.device != "auto":
        m3_config.setdefault("params", {}).setdefault("model", {})["device"] = args.device
    m3_config.setdefault("params", {})["artifact_root"] = _relative(
        output_root / "artifacts")
    m3_context = ModuleContext(
        config=m3_config,
        producer=Producer("scripts.run_m3_bdd100k", _relative(args.m3_config.resolve())),
        manifest=manifest,
    )
    lane_module = M3Segmentation(
        m3_config, config_ref=_relative(args.m3_config.resolve()))

    run_config = {
        "manifest": _relative(manifest_path),
        "m1_config": _relative(m1_config_path),
        "m2_config": _relative(m2_config_path),
        "m3_config": _relative(args.m3_config.resolve()),
        "m1_variant_policy": "raw",
        "m2_model": m2_config["impl"]["detection"]["selected"],
        "m3_model": m3_config.get("impl", {}).get("detector"),
        "device": args.device,
        "sample_ids": sample_ids,
        "max_frames_per_sample": args.max_frames,
    }
    (output_root / "run.config.yaml").write_text(
        yaml.safe_dump(run_config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    results = []
    for sample_id in sample_ids:
        results.append(_run_sample(
            sample_id, manifest=manifest, preprocess=preprocess, detector=detector,
            lane_module=lane_module, lane_context=m3_context,
            max_frames=args.max_frames, output_root=output_root))
    aggregate = {
        "run_config": _relative(output_root / "run.config.yaml"),
        "samples": results,
        "frames_total": sum(item["frames"] for item in results),
        "m3_failed_frames_total": sum(item["m3_failed_frames"] for item in results),
    }
    (output_root / "summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)
    return 2 if aggregate["m3_failed_frames_total"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
