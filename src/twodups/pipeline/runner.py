"""离线链路编排。

主链路：M0 数据接入 → M1 预处理 → M2 检测 → M3 分割 → M4 跟踪
→ M5 集成；E 是贯穿评测层。
对齐规则（见 docs/architecture/02_模块规范.md）：
  · 三条支路必须使用同一 variant_id；
  · 缺失输入只能等待或降级，不得用其它帧或其它版本顶替；
  · M3 消费 pair(t-1, t)，其结果只能用于第 t 帧及之后。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from ..contracts.i5_detection_set import DetectionSet
from ..contracts.i1_dataset_manifest import DatasetManifest
from ..data.bdd100k_loader import BDD100KVideoLoader, LoadedFrame
from ..modules.m0_data_ingest.module import M0DataIngest
from ..modules.m1_preprocess.module import M1Preprocess, ProcessedFrame
from ..modules.m2_detection.module import M2Detection
from ..modules.m3_segmentation.module import LaneObservation, M3Segmentation
from ..contracts.i7_segmentation_map import SegmentationMap
from ..modules.base import ModuleContext, ModuleRun


@dataclass
class RunResult:
    frame_id: str
    scene_graph: Any | None = None          # SceneGraph2D（I8）
    degraded: list[str] = field(default_factory=list)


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


def _iter_detection_frames(
    frames: Iterator[LoadedFrame],
    preprocess: M1Preprocess,
    detector: M2Detection,
    *,
    start_frame: int,
) -> Iterator[DetectionOnlyResult]:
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
        detections = detector.detect(variants, processed.images_rgb)
        if ((detections.sequence_id, detections.frame_id, detections.variant_id,
             detections.coordinate_space) !=
                (variants.sequence_id, variants.frame_id, variants.default_variant,
                 variants.coordinate_space)):
            raise ValueError("M2 I5 is not aligned with I3")
        yield DetectionOnlyResult(frame, processed, detections)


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
) -> Iterator[LaneChainResult]:
    """Run the aligned BDD100K M0 → M1 → M2 → M3 path frame by frame.

    The current Polar R-CNN implementation is trained for raw RGB inputs. A
    caller must configure M1 with ``params.variant_policy: raw`` so I5 and I7
    refer to the same I3 variant.
    """
    if start_frame < 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError("start_frame must be non-negative and max_frames positive")
    for detection_step in iter_m0_m1_m2_chain(
            ingest, manifest, preprocess, detector, sample_id,
            start_frame=start_frame, max_frames=max_frames):
        frame = detection_step.frame
        processed = detection_step.processed
        if processed.variants.default_variant != "raw":
            raise ValueError(
                "M3 Polar R-CNN requires an aligned raw I3 variant; "
                "set M1 params.variant_policy to 'raw'")
        module_run = lane_extractor.run(
            processed.variants, processed.images_rgb,
            ctx=lane_context,
            frame_index=frame.metadata.frame_index,
            timestamp=frame.metadata.timestamp,
            quality_report=processed.quality,
            detections=detection_step.detections,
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
        yield LaneChainResult(detection_step, segmentation, observation, module_run)


# Compatibility name for callers that used the pre-refactor smoke-test helper.
iter_detection_only = iter_detection_chain


def run(config: dict[str, Any]) -> list[RunResult]:
    """完整链路尚未实现；只允许各模块已有的独立入口运行。"""
    raise NotImplementedError(
        "完整 M0–M5 链路未接通；当前可运行 M0→M1→M2 detection chain"
    )
