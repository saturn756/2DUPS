"""Frame-aligned M0–M4 orchestration. I4 and scene graphs are outside this path."""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..contracts.i1_dataset_manifest import DatasetManifest
from ..contracts.i5_detection_set import DetectionSet
from ..contracts.i6_track_set import TrackSet
from ..contracts.i7_segmentation_map import SegmentationMap
from ..data.bdd100k_loader import BDD100KVideoLoader, LoadedFrame
from ..modules.base import ModuleContext, ModuleRun
from ..modules.m0_data_ingest.module import M0DataIngest
from ..modules.m1_preprocess.module import M1Preprocess, ProcessedFrame
from ..modules.m2_detection.module import M2Detection
from ..modules.m3_segmentation.module import LaneObservation, M3Segmentation

if TYPE_CHECKING:
    from ..modules.m4_tracking import M4Tracking


@dataclass
class DetectionOnlyResult:
    """One verified I2 → I3 → I5 handoff; pixels stay in ProcessedFrame."""

    frame: LoadedFrame
    processed: ProcessedFrame
    detections: DetectionSet


@dataclass
class LaneChainResult:
    """One aligned M0 → M1 → M2 → M3 frame."""

    detection: DetectionOnlyResult
    segmentation: SegmentationMap
    observation: LaneObservation
    module_run: ModuleRun


def _prepared_frames(
    frames: Iterator[LoadedFrame], preprocess: M1Preprocess, start_frame: int
) -> Iterator[tuple[LoadedFrame, ProcessedFrame]]:
    for frame in frames:
        if frame.metadata.frame_index < start_frame:
            continue
        processed = preprocess.process(frame)
        variants = processed.variants
        if ((variants.sequence_id, variants.frame_id) !=
                (frame.metadata.sequence_id, frame.metadata.frame_id)):
            raise ValueError("M1 I3 frame identity does not match M0 I2")
        if processed.quality.selected_variant_id != variants.default_variant:
            raise ValueError("M1 quality decision does not match I3 default_variant")
        yield frame, processed


def _detect(frame: LoadedFrame, processed: ProcessedFrame, detector: M2Detection) -> DetectionOnlyResult:
    variants = processed.variants
    detections = detector.detect(variants, processed.images_rgb)
    if ((detections.sequence_id, detections.frame_id, detections.variant_id,
         detections.coordinate_space) !=
            (variants.sequence_id, variants.frame_id, variants.default_variant,
             variants.coordinate_space)):
        raise ValueError("M2 I5 is not aligned with I3")
    return DetectionOnlyResult(frame, processed, detections)


def _iter_detection_frames(
    frames: Iterator[LoadedFrame],
    preprocess: M1Preprocess,
    detector: M2Detection,
    *,
    start_frame: int,
) -> Iterator[DetectionOnlyResult]:
    for frame, processed in _prepared_frames(frames, preprocess, start_frame):
        yield _detect(frame, processed, detector)


def iter_detection_chain(
    loader: BDD100KVideoLoader,
    preprocess: M1Preprocess,
    detector: M2Detection,
    sample_id: str,
    *,
    start_frame: int = 0,
    max_frames: int = 1,
) -> Iterator[DetectionOnlyResult]:
    """Run the current verified M0 → M1 → M2 chain."""
    if start_frame < 0 or max_frames <= 0:
        raise ValueError("start_frame must be non-negative and max_frames positive")
    yield from _iter_detection_frames(
        loader.iter_sample(sample_id, max_frames=start_frame + max_frames),
        preprocess, detector, start_frame=start_frame,
    )


def iter_m0_m1_m2_chain(
    ingest: M0DataIngest,
    manifest: DatasetManifest,
    preprocess: M1Preprocess,
    detector: M2Detection,
    sample_id: str,
    *,
    start_frame: int = 0,
    max_frames: int | None = 1,
) -> Iterator[DetectionOnlyResult]:
    """Run the same verified chain through the M0 adapter boundary."""
    if start_frame < 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError("start_frame must be non-negative and max_frames positive")
    yield from _iter_detection_frames(
        ingest.iter_sample(
            manifest, sample_id,
            max_frames=None if max_frames is None else start_frame + max_frames),
        preprocess, detector, start_frame=start_frame,
    )


def iter_m0_m1_m2_m3_chain(
    ingest: M0DataIngest,
    manifest: DatasetManifest,
    preprocess: M1Preprocess,
    detector: M2Detection,
    lane_extractor: M3Segmentation,
    lane_context: ModuleContext,
    sample_id: str,
    *,
    start_frame: int = 0,
    max_frames: int | None = None,
    vehicle_score: float = 0.,
) -> Iterator[LaneChainResult]:
    """Run the aligned BDD100K M0 → M1 → M2 → M3 path frame by frame.

    M2 and M3 consume the same selected I3 variant. Assignment 4 uses raw
    pixels. The joint video entry can also enable exposure-gated RGB gamma.
    """
    if start_frame < 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError("start_frame must be non-negative and max_frames positive")
    for detection_step in iter_m0_m1_m2_chain(
            ingest, manifest, preprocess, detector, sample_id,
            start_frame=start_frame, max_frames=max_frames):
        yield _extract_lanes(detection_step, lane_extractor, lane_context, vehicle_score)


def _extract_lanes(detection_step: DetectionOnlyResult, lane_extractor: M3Segmentation,
                   lane_context: ModuleContext, vehicle_score: float) -> LaneChainResult:
    frame = detection_step.frame
    processed = detection_step.processed
    boxes = detection_step.detections
    if vehicle_score > 0:
        boxes = replace(boxes, objects=[o for o in boxes.objects if o.score >= vehicle_score])
    module_run = lane_extractor.run(
        processed.variants, processed.images_rgb,
        ctx=lane_context,
        frame_index=frame.metadata.frame_index,
        timestamp=frame.metadata.timestamp,
        quality_report=processed.quality,
        detections=boxes,
    )
    segmentation = module_run.outputs.get("SegmentationMap")
    observation = module_run.outputs.get("LaneObservation")
    if not isinstance(segmentation, SegmentationMap) or not isinstance(
            observation, LaneObservation):
        raise TypeError("M3 did not return I7 SegmentationMap and LaneObservation")
    expected = (processed.variants.sequence_id, processed.variants.frame_id,
                processed.variants.default_variant,
                processed.variants.coordinate_space)
    if (segmentation.sequence_id, segmentation.frame_id,
            segmentation.variant_id, segmentation.coordinate_space) != expected:
        raise ValueError("M3 I7 is not aligned with the current I3 frame")
    if (observation.sequence_id, observation.frame_id,
            observation.variant_id, observation.coordinate_space) != expected:
        raise ValueError("M3 LaneObservation is not aligned with the current I3 frame")
    return LaneChainResult(detection_step, segmentation, observation, module_run)


# Compatibility name for callers that used the pre-refactor smoke-test helper.
iter_detection_only = iter_detection_chain


@dataclass
class PerceptionFrame:
    lanes: LaneChainResult
    tracks: TrackSet


def _track(tracker: M4Tracking, detection: DetectionOnlyResult, flow: Future | None) -> TrackSet:
    return tracker.update(
        detection.detections, frame_index=detection.frame.metadata.frame_index,
        image_rgb=detection.processed.default_image_rgb,
        prepared_flow=flow.result() if flow is not None else None,
    )


def iter_perception_chain(
    ingest: M0DataIngest,
    manifest: DatasetManifest,
    preprocess: M1Preprocess,
    detector: M2Detection,
    lane_extractor: M3Segmentation,
    lane_context: ModuleContext,
    tracker: M4Tracking,
    sample_id: str,
    *,
    max_frames: int | None = None,
    vehicle_score: float = .25,
    parallel: bool = False,
) -> Iterator[PerceptionFrame]:
    """Read one frame on demand. Only work on that frame may run concurrently."""
    if not 0 <= vehicle_score <= 1:
        raise ValueError("Invalid vehicle score")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    # Nearest-PTS ground truth matching buffers a second image. Keep it offline.
    frames = ingest.iter_sample(manifest, sample_id, max_frames=max_frames, attach_annotations=False)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracking") if parallel else nullcontext()
    with worker as pool:
        for frame, processed in _prepared_frames(frames, preprocess, 0):
            meta = frame.metadata
            # Flow reads the previous state and I3. It cannot commit anything
            # until I5 provides the moving-object mask and passes alignment.
            flow = (pool.submit(tracker.prepare_motion, processed.variants,
                                processed.default_image_rgb, meta.frame_index)
                    if pool is not None and tracker.use_geometry else None)
            detection = _detect(frame, processed, detector)
            det = detection.detections
            if (detection.processed.variants.default_variant != det.variant_id or
                    meta.image_size != det.image_size):
                raise ValueError("M0–M2 must agree on the selected image variant and source size")
            pending = pool.submit(_track, tracker, detection, flow) if pool is not None else None
            step = _extract_lanes(detection, lane_extractor, lane_context, vehicle_score)
            if not (meta.image_size == det.image_size == step.segmentation.source_size
                    == step.observation.image_size) or step.observation.frame_index != meta.frame_index:
                raise ValueError("M0–M3 source size or frame index mismatch")
            tracks = pending.result() if pending is not None else _track(tracker, detection, None)
            if (tracks.sequence_id, tracks.frame_id, tracks.variant_id, tracks.coordinate_space) != (
                    det.sequence_id, det.frame_id, det.variant_id, det.coordinate_space):
                raise ValueError("I6 does not refer to the current I5")
            source = {obj.detection_id: obj for obj in det.objects}
            seen = set()
            for track in tracks.tracks:
                if track.current_bbox is None:
                    continue
                key = track.last_detection_id
                if track.missed_frames or key not in source or key in seen:
                    raise ValueError("Current I6 track needs a distinct current I5 detection")
                seen.add(key)
                if track.signal and track.signal.color != "unknown":
                    raw = source[key].signal
                    if not raw or raw.color != track.signal.color:
                        raise ValueError("Confirmed color must have matching current evidence")
            yield PerceptionFrame(step, tracks)
