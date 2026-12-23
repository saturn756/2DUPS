#!/usr/bin/env python3
"""Run video perception through M4, with frame-aligned logs and optional H.264 replay."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twodups.utils.config import REPO_ROOT, load, load_module


def configure_m1(config, policy):
    config["params"].update(variant_policy=policy, save_report=False)
    config["producer_ref"] = f"m1.{policy}"
    config["impl"]["enhancement"]["selected"] = policy
    if policy == "lowlight_gamma":
        config["variant_scope"] = "sequence_with_hysteresis"


def infer(args, manifest, sid, folder, *, on_frame=None):
    """Optionally hand completed BGR pixels to a synchronous display sink."""
    import cv2
    from run_assignment_4 import _wire

    from twodups.contracts import Producer, Status, TrackState, to_wire
    from twodups.data.bdd100k_loader import replay_decoder
    from twodups.modules.base import ModuleContext
    from twodups.modules.m0_data_ingest import M0DataIngest
    from twodups.modules.m1_preprocess import M1Preprocess
    from twodups.modules.m2_detection import M2Detection
    from twodups.modules.m3_segmentation import M3Segmentation
    from twodups.modules.m4_tracking import M4Tracking
    from twodups.pipeline.performance import TimedIngest
    from twodups.pipeline.runner import iter_perception_chain

    cv2.setNumThreads(2)
    folder.mkdir(parents=True, exist_ok=False)
    root = folder.relative_to(REPO_ROOT)
    m1, m2, m3, m4 = [
        load_module(REPO_ROOT / name, args.common)
        for name in (
            "configs/m1_preprocess.yaml",
            args.detection_config,
            args.lane_config,
            args.tracking_config,
        )
    ]
    configure_m1(m1, args.m1_policy)
    if args.m1_policy == "lowlight_gamma":
        m3["params"]["source_image_policy"] = "raw_or_gamma_rgb"
        for cfg in (m1, m2, m3, m4):
            cfg["alignment"]["temporal_variant_policy"] = "sustained_exposure"
    m3["params"]["artifact_root"] = str(root / "masks")
    detection = m2["params"]["detection"]
    display_score = detection["score_threshold"]
    detection["score_threshold"] = m4["params"]["track_low_thresh"]
    detection["input_size"] = args.input_size
    twin = getattr(args, "twin", None)
    if twin:
        from twodups.modules.m3_segmentation.twin import CONFIG as twin_cfg
        spec = load(REPO_ROOT / twin_cfg)
        if getattr(args, "unstructured", False):
            m3["params"]["unstructured"] = True
        m3.update(impl=dict(detector="twinliteplus"), producer_ref="m3.twinliteplus")
        m3["params"].update(input_resolution=[640, 384], scope="drivable_and_lanes",
                            model=dict(scale=twin, device="auto", cuda_graph=False, hazard=args.twin_hazard,
                                       config=twin_cfg, sha256=spec["variants"][twin]["sha256"]))
    if args.lane_cuda_graph:
        m3["params"]["model"]["cuda_graph"] = True
    if args.device is not None:
        detection["device"] = args.device
        m3["params"]["model"]["device"] = args.device
    if m3["params"].get("model", {}).get("cuda_graph"):
        import torch

        if (m3["impl"]["detector"] not in ("polar_rcnn_dla34", "twinliteplus")
                or m3["params"]["model"]["device"] == "cpu" or not torch.cuda.is_available()):
            raise ValueError("Lane CUDA Graph requires Polar R-CNN or TwinLiteNet+ and CUDA")
    refs = [str(root / f"m{i}.yaml") for i in range(1, 5)]
    for ref, cfg in zip(refs, (m1, m2, m3, m4)):
        (REPO_ROOT / ref).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    tracker = M4Tracking(m4, config_ref=refs[3])
    road = None
    if getattr(args, "road_config", None):
        from twodups.modules.m3_segmentation.road import RoadScene
        road = RoadScene(folder, cfg_path=args.road_config, device=args.device or "cuda:0",
                         capture=args.lane_cuda_graph, twin=twin, hazard=getattr(args, "twin_hazard", False),
                         guard=getattr(args, "road_guard", False), unstructured=getattr(args, "unstructured", False))
    m0 = load_module(REPO_ROOT / "configs/m0_data_ingest.yaml", args.common)
    if args.decoder:
        m0["params"]["decoder"] = args.decoder
    requested = m0["params"].get("decoder", "cpu")
    sample = next(s for s in manifest.samples if s.sample_id == sid)
    if requested == "nvdec":
        if manifest.source not in {"CN-Driving", "VIL-100"}:
            raise ValueError("NVDEC is supported only for CN-Driving and VIL-100")
        m0["params"]["decoder"] = replay_decoder(REPO_ROOT, sample.media_ref, requested)
        if m0["params"]["decoder"] != requested:
            print(f"{sid}: using CPU because NVDEC requires 8-bit 4:2:0", file=sys.stderr, flush=True)
    ingest = TimedIngest(args.pace_fps, config=m0) if args.profile else M0DataIngest(m0)
    frames = iter_perception_chain(
        ingest,
        manifest,
        M1Preprocess(m1, config_ref=refs[0]),
        M2Detection(m2, config_ref=refs[1]),
        M3Segmentation(m3, config_ref=refs[2]),
        ModuleContext(m3, Producer(m3["producer_ref"], refs[2]), manifest),
        tracker,
        sid,
        max_frames=args.max_frames,
        vehicle_score=display_score,
        parallel=args.parallel,
    )
    painter = None
    if args.overlay or on_frame is not None:
        from twodups.pipeline.render import make_painter

        strength = m1["params"]["video_lowlight"].get("glare_strength", 0)
        painter = make_painter(manifest, sid, strength if args.m1_policy != "raw" else 0)
    states, colors, seen, raw_colors = Counter(), Counter(), set(), Counter()
    variants, switches = Counter(), []
    previous_variant = None
    count = detected = tracked = failures = 0
    with (folder / "frames.jsonl").open("x", encoding="utf-8") as log:
        for item in frames:
            if args.profile:
                ingest.mark("perceived")
            chain = item.lanes
            step = chain.detection
            meta, det = step.frame.metadata, step.detections
            tracks, seg, lanes = item.tracks, chain.segmentation, chain.observation
            if meta.frame_index != count:
                raise ValueError("Unexpected source frame index")
            quality = step.processed.quality
            selected = quality.selected_variant_id
            variants[selected] += 1
            if previous_variant is not None and previous_variant != selected:
                switches.append({"index": count, "t": meta.timestamp, "from": previous_variant,
                                 "to": selected, "reason": quality.reason})
            previous_variant = selected
            failed = [obj.reason for obj in (det, tracks, seg) if obj.status is Status.FAILED]
            if failed:
                failures += 1
                if failures == 1:
                    print("Module error:", failed, file=sys.stderr, flush=True)
            row = {
                "index": count,
                "t": meta.timestamp,
                "frame": meta.frame_id,
                "quality": quality.quality_flags,
                "m1": {"variant": selected, "exposure": quality.metrics, "reason": quality.reason,
                       "status": quality.status.value, "processing_ms": quality.processing_ms},
                "detection": to_wire(det),
                "tracking": to_wire(tracks),
                "segmentation": to_wire(seg),
                "observation": _wire(lanes),
                "motion": tracker.last_motion,
            }
            labels = None
            if road is not None:
                labels, mapping, row["road_stats"] = road.process(
                    step.processed.default_image_rgb, row, road_scores=chain.module_run.outputs.get("RoadScores"))
                row["road"] = to_wire(mapping)
                if not failed and row["road_stats"].get("damage_error"):
                    failures += 1
                    print("D40 detection failed:", row["road_stats"]["damage_error"], file=sys.stderr)
            if painter is not None:
                if args.profile:
                    ingest.mark("drawing")
                bgr = painter.paint(step.processed.default_image_rgb, row, display_score,
                                    **({"road_labels": labels} if road is not None else {}))
                if args.profile:
                    ingest.mark("rendered")
                if on_frame is not None:
                    on_frame(meta, bgr)
            log.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            )
            count += 1
            states[lanes.decision.state] += 1
            for obj in det.objects:
                if obj.score >= display_score:
                    detected += 1
                    if obj.signal:
                        raw_colors[obj.signal.color] += 1
            for track in tracks.tracks:
                if track.state is TrackState.TRACKED and track.current_bbox is not None:
                    tracked += 1
                    if track.signal:
                        colors[track.signal.color] += 1
                        seen.add(track.track_id)
            if args.profile:
                ingest.completed(meta.frame_index)
            if count % 300 == 0:
                print(sid, count, "frames", dict(colors), flush=True)
    if not count:
        raise RuntimeError("No frames decoded")
    summary = {
        "sample_id": sid,
        "manifest": manifest.manifest_id,
        "media_checksum": sample.media_ref.checksum,
        "lane_config": twin_cfg if twin else args.lane_config,
        "twin": twin,
        "lane_cuda_graph": m3["params"].get("model", {}).get("cuda_graph", False),
        "engine_precision": detection.get("engine_precision"),
        "detector_sha256": detection.get("checkpoint_sha256"),
        "detection_config": args.detection_config,
        "requested_decoder": requested,
        "decoder": m0["params"].get("decoder", "cpu"),
        "frames": count,
        "failed_frames": failures,
        "display_score": display_score,
        "detections": detected,
        "confirmed_tracks_per_frame_sum": tracked,
        "signal_track_ids": len(seen),
        "signal_track_frames": colors,
        "signal_detections": raw_colors,
        "lane_states": states,
        "configs": refs,
        "m1_policy": args.m1_policy,
        "m1_gamma": (m1["params"]["video_lowlight"]["gamma"]
                     if args.m1_policy == "lowlight_gamma" else None),
        "m1_glare_strength": (m1["params"]["video_lowlight"].get("glare_strength", 0)
                              if args.m1_policy == "lowlight_gamma" else 0),
        "m1_variants": variants,
        "m1_switches": switches,
    }
    if road is not None:
        summary.update(road_config=road.cfg_path, road_sha256=road.model_cfg["sha256"],
                       road_settings=road.cfg)
    if args.profile:
        summary["performance"] = {
            "input_size": args.input_size, "parallel": args.parallel, "overlay": painter is not None,
            **ingest.report(folder / "timings.csv"),
        }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--module-config", help="Module to inspect with --dry-run")
    ap.add_argument("--common", default="configs/common.yaml")
    ap.add_argument("--dry-run", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--sample-id", action="append", help="May be supplied more than once")
    group.add_argument("--all", action="store_true", help="Use all samples from the manifest")
    ap.add_argument("--output", type=Path, default=Path("outputs/perception"))
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--input-size", type=int, default=960)
    ap.add_argument("--m1-policy", choices=("raw", "lowlight_gamma"), default="lowlight_gamma",
                    help="Lift shadows and soften white highlights in sustained darkness, or force raw RGB")
    ap.add_argument("--overlay", action="store_true", help="Draw each frame live, before logging. Use --no-video to skip offline encoding.")
    ap.add_argument("--profile", action="store_true", help="Measure per-frame inference and logging times")
    ap.add_argument("--pace-fps", type=float, help="Simulated frame arrivals after warmup, includes queueing")
    ap.add_argument("--parallel", action="store_true", help="Overlap same-frame M4 and M3")
    ap.add_argument("--lane-cuda-graph", action="store_true",
                    help="Capture Polar R-CNN features in FP32 or TwinLiteNet+ in FP16 on CUDA")
    ap.add_argument("--decoder", choices=("cpu", "nvdec"),
                    help="NVDEC uses CUDA 0 for low-delay 8-bit H.264 4:2:0 in CN-Driving or VIL-100. Other chroma formats use CPU.")
    ap.add_argument("--device", help="For example cuda:0 or cpu")
    ap.add_argument("--detection-config", default="configs/m2_detection_bdd100k_yolo11s.yaml")
    ap.add_argument("--lane-config", default="configs/m3_segmentation.yaml")
    ap.add_argument("--road-config", help="Assignment 5 road and hazard model, e.g. configs/assignment_5.yaml")
    ap.add_argument("--twin", choices=("medium", "large"), help="Use one TwinLiteNet+ pass for road and lanes")
    ap.add_argument("--segformer-baseline", action="store_true",
                    help="Benchmark the previous SegFormer-B0 + Polar R-CNN pipeline")
    ap.add_argument("--twin-hazard", action="store_true", help="Enable the experimental shared-encoder pothole head")
    ap.add_argument("--road-guard", action="store_true", help="Enable RDD2022 D40 and sudden exposure protection")
    ap.add_argument("--unstructured", action="store_true", help="Declared off-road input, implies --road-guard")
    ap.add_argument("--tracking-config", default="configs/m4_tracking_stable.yaml")
    video = ap.add_mutually_exclusive_group()
    video.add_argument("--no-video", action="store_true")
    video.add_argument("--render-only", action="store_true", help="Replay a completed run")
    args = ap.parse_args()
    if args.pace_fps is not None:
        if not 1 <= args.pace_fps <= 240:
            ap.error("--pace-fps must be in [1, 240]")
        args.profile = True
    args.road_guard |= args.unstructured
    if args.road_guard and (args.segformer_baseline or args.twin_hazard):
        ap.error("Use the road guard with the standard Twin heads only")
    if args.segformer_baseline and (args.twin or args.twin_hazard):
        ap.error("Choose one segmentation architecture")
    if args.road_guard or args.twin_hazard or args.segformer_baseline or args.twin:
        args.road_config = args.road_config or "configs/assignment_5.yaml"
    if args.road_config and not args.segformer_baseline:
        args.twin = args.twin or load(REPO_ROOT / args.road_config)["default_twin"]
        if args.twin not in ("medium", "large"):
            ap.error("Invalid TwinLiteNet+ scale")
    if args.twin:
        if args.render_only or args.lane_config != "configs/m3_segmentation.yaml":
            ap.error("--twin is for inference and replaces the default lane model")
    if args.lane_cuda_graph and args.device == "cpu":
        ap.error("--lane-cuda-graph requires a CUDA device")
    if args.render_only and (args.profile or args.parallel or args.overlay or args.decoder or args.lane_cuda_graph):
        ap.error("--render-only does not run inference or profiling")
    args.common = REPO_ROOT / args.common
    if args.dry_run:
        if args.road_config:
            cfg = load(REPO_ROOT / args.road_config)
            print("M3 road", args.twin or cfg["model"], cfg["class_schema"])
        for name in (
            [args.module_config]
            if args.module_config
            else [
                "configs/m0_data_ingest.yaml",
                "configs/m1_preprocess.yaml",
                args.detection_config,
                args.lane_config,
                args.tracking_config,
            ]
        ):
            cfg = load_module(REPO_ROOT / name, args.common)
            if cfg["module"] == "M0":
                print("Requested decoder", args.decoder or cfg["params"].get("decoder", "cpu"))
            if cfg["module"] == "M1":
                configure_m1(cfg, args.m1_policy)
            if cfg["module"] == "M3" and args.twin:
                from twodups.modules.m3_segmentation.twin import CONFIG
                print("M3 TwinLiteNet+", load(REPO_ROOT / CONFIG)["variants"][args.twin])
                continue
            if cfg["module"] == "M3" and cfg["impl"]["detector"] == "polar_rcnn_dla34":
                model = cfg["params"]["model"]
                print("Lane model", model["upstream_config"], "CUDA Graph",
                      args.lane_cuda_graph or model.get("cuda_graph", False))
            print(cfg["module"], cfg["name"], cfg["status"], cfg["impl"])
        return 0
    if args.module_config:
        ap.error("--module-config is for --dry-run only")
    if not args.sample_id and not args.all:
        ap.error("choose --sample-id or --all")
    if args.max_frames is not None and args.max_frames < 1 or args.input_size <= 0:
        ap.error("positive frame limit and input size required")
    from twodups.data.manifest import load as load_manifest

    common = load(args.common)
    manifest = load_manifest(REPO_ROOT / common["dataset"]["manifest"])
    ids = [s.sample_id for s in manifest.samples]
    root = (REPO_ROOT / args.output).resolve()
    if not root.is_relative_to(REPO_ROOT / "outputs"):
        ap.error("use an output directory under outputs/")
    jobs = args.sample_id or ids
    if len(set(jobs)) != len(jobs) or not set(jobs) <= set(ids):
        ap.error("unknown or duplicate sample")
    errors = 0
    for sid in jobs:
        folder = root / sid
        if not args.render_only:
            errors += infer(args, manifest, sid, folder)
        if not args.no_video:
            from twodups.pipeline.render import render

            render(manifest, sid, folder)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
