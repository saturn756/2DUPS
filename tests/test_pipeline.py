"""编排与配置骨架的冒烟测试。"""
from __future__ import annotations

import pathlib
from unittest.mock import Mock

import numpy as np
import pytest

from twodups.contracts import (CalibratedFrame, CalibrationState, CalibrationStatus,
                               DetectionSet, ImageSize, Producer, Ref, Status)
from twodups.data.bdd100k_loader import LoadedFrame
from twodups.data.manifest import load
from twodups.modules import MODULES
from twodups.modules.base import ModuleContext
from twodups.modules.m0_data_ingest import M0DataIngest
from twodups.modules.m1_preprocess import M1Preprocess
from twodups.modules.m3_segmentation import M3Segmentation
from twodups.pipeline.runner import iter_detection_chain, iter_m0_m1_m2_m3_chain
from twodups.utils.config import REPO_ROOT, load_module

CONFIGS = ["m0_data_ingest", "m1_preprocess", "m2_detection",
           "m3_segmentation", "m4_tracking", "m5_integration"]


def test_six_modules_declared() -> None:
    assert MODULES == ("M0", "M1", "M2", "M3", "M4", "M5")


def test_module_declares_interfaces() -> None:
    mod = M0DataIngest(config={})
    assert mod.NAME == "M0"
    assert "I2" in mod.INTERFACE_OUT


@pytest.mark.parametrize("name", CONFIGS)
def test_module_config_loads(name: str) -> None:
    cfg = load_module(REPO_ROOT / "configs" / f"{name}.yaml")
    assert cfg["module"] == f"M{CONFIGS.index(name)}"
    assert "interface_version" in cfg


def test_common_config_has_alignment_policy() -> None:
    cfg = load_module(REPO_ROOT / "configs" / "m0_data_ingest.yaml")
    assert cfg["alignment"]["variant_policy"] == "same_for_all_branches"
    assert cfg["alignment"]["temporal_variant_policy"] == "fixed_per_run"
    assert cfg["alignment"]["allow_future_frames"] is False


def test_detection_only_chain_keeps_i2_i3_i5_aligned(tmp_path: pathlib.Path) -> None:
    class Loader:
        def iter_sample(self, sample_id: str, max_frames: int):
            assert sample_id == "seq"
            assert max_frames == 2
            for index in range(max_frames):
                metadata = CalibratedFrame(
                    sequence_id="seq", frame_id=f"seq:{index:06d}", frame_index=index,
                    image_size=ImageSize(8, 8), media_ref=Ref(f"video.mov#frame={index}"),
                    coordinate_space="pixel",
                    calibration=CalibrationState(CalibrationStatus.MISSING),
                )
                yield LoadedFrame(metadata, np.zeros((8, 8, 3), dtype=np.uint8))

    class Detector:
        def detect(self, variants, images_rgb):
            assert variants.default_variant in images_rgb
            assert images_rgb[variants.default_variant].shape == (8, 8, 3)
            return DetectionSet(
                sequence_id=variants.sequence_id, frame_id=variants.frame_id,
                variant_id=variants.default_variant,
                coordinate_space=variants.coordinate_space, image_size=variants.image_size,
                status=Status.OK, class_schema_ref="test", producer_ref="test.detector",
                config_ref="configs/m2_detection.yaml",
            )

    config = load_module(REPO_ROOT / "configs/m1_preprocess.yaml")
    config["params"]["output_dir"] = str(tmp_path)
    result = list(iter_detection_chain(Loader(), M1Preprocess(config), Detector(),
                                      "seq", start_frame=1, max_frames=1))
    assert len(result) == 1
    assert result[0].frame.metadata.frame_index == 1
    assert result[0].detections.frame_id == result[0].processed.variants.frame_id
    assert result[0].detections.variant_id == result[0].processed.variants.default_variant


def test_lane_chain_keeps_dark_frame_raw_and_reports_missing_lanes(tmp_path, monkeypatch):
    manifest = load(REPO_ROOT / "configs/dataset_manifest.yaml")
    seq = manifest.samples[0].sample_id
    metadata = CalibratedFrame(
        sequence_id=seq, frame_id=f"{seq}:000000", frame_index=0,
        image_size=ImageSize(96, 64), media_ref=Ref("video.mov#frame=0"),
        coordinate_space="pixel", calibration=CalibrationState(CalibrationStatus.MISSING))
    image = np.full((64, 96, 3), 10, dtype=np.uint8)
    ingest = Mock()
    ingest.iter_sample.return_value = [LoadedFrame(metadata, image)]
    m1 = load_module(REPO_ROOT / "configs/m1_preprocess.yaml")
    m1["params"].update(variant_policy="raw", output_dir=str(tmp_path / "quality"))
    detector = Mock()
    detector.detect.return_value = DetectionSet(
        sequence_id=seq, frame_id=metadata.frame_id, variant_id="raw",
        coordinate_space="pixel", image_size=metadata.image_size, status=Status.OK,
        class_schema_ref="test", producer_ref="test.detector", config_ref="configs/m2_detection.yaml")
    config = load_module(REPO_ROOT / "configs/m3_segmentation.yaml")
    monkeypatch.setattr("twodups.modules.m3_segmentation.module.REPO_ROOT", tmp_path)
    lane_detector = Mock()
    lane_detector.predict.return_value = []
    context = ModuleContext(config, Producer("test.lane", config["config_ref"]), manifest)
    step, = iter_m0_m1_m2_m3_chain(
        ingest, manifest, M1Preprocess(m1), detector,
        M3Segmentation(config, detector=lane_detector), context, seq)
    ingest.iter_sample.assert_called_once_with(manifest, seq, max_frames=None)
    assert "low_light" in step.detection.processed.quality.quality_flags
    assert detector.detect.call_args.args[1]["raw"] is image
    assert lane_detector.predict.call_args.args[0] is image
    assert step.segmentation.variant_id == step.observation.variant_id == "raw"
    assert step.segmentation.frame_id == step.observation.frame_id == metadata.frame_id
    assert step.observation.decision.state == "lost"
    assert step.segmentation.status is Status.UNRELIABLE


def test_lane_chain_uses_the_same_enhanced_variant_for_detection_and_lanes(tmp_path, monkeypatch):
    manifest = load(REPO_ROOT / "configs/dataset_manifest.yaml")
    seq = manifest.samples[0].sample_id
    metadata = CalibratedFrame(
        sequence_id=seq, frame_id=f"{seq}:000000", frame_index=0,
        image_size=ImageSize(96, 64), media_ref=Ref("video.mov#frame=0"),
        coordinate_space="pixel", calibration=CalibrationState(CalibrationStatus.MISSING))
    image = np.full((64, 96, 3), 10, dtype=np.uint8)
    ingest = Mock()
    from dataclasses import replace

    frames = [LoadedFrame(replace(metadata, frame_index=i, timestamp=i/10,
                                  frame_id=f"{seq}:{i:06d}"), image) for i in range(21)]
    ingest.iter_sample.return_value = frames
    m1 = load_module(REPO_ROOT / "configs/m1_preprocess.yaml")
    m1["params"].update(variant_policy="lowlight_gamma", save_report=False)
    detector = Mock()
    detector.detect.side_effect = lambda variants, pixels: DetectionSet(
        sequence_id=seq, frame_id=variants.frame_id, variant_id=variants.default_variant,
        coordinate_space="pixel", image_size=metadata.image_size, status=Status.OK,
        class_schema_ref="test", producer_ref="test.detector", config_ref="configs/m2_detection.yaml")
    config = load_module(REPO_ROOT / "configs/m3_segmentation.yaml")
    monkeypatch.setattr("twodups.modules.m3_segmentation.module.REPO_ROOT", tmp_path)
    lane_detector = Mock()
    lane_detector.predict.return_value = []
    context = ModuleContext(config, Producer("test.lane", config["config_ref"]), manifest)
    config["params"]["source_image_policy"] = "raw_or_gamma_rgb"
    module = M3Segmentation(config, detector=lane_detector)
    stream = iter_m0_m1_m2_m3_chain(
        ingest, manifest, M1Preprocess(m1), detector, module, context, seq)
    for _ in range(20):
        assert next(stream).observation.variant_id == "raw"
    old_tracker = module._tracker
    step, = stream
    assert module._tracker is not old_tracker
    selected = step.detection.processed.default_image_rgb
    assert step.detection.processed.variants.default_variant == "enhanced"
    assert detector.detect.call_args.args[1]["enhanced"] is selected
    assert lane_detector.predict.call_args.args[0] is selected
    assert step.segmentation.variant_id == step.observation.variant_id == "enhanced"
    assert not np.array_equal(image, selected)


def test_config_status_does_not_claim_unimplemented_modules_work() -> None:
    expected = {"m0_data_ingest": "partial", "m1_preprocess": "initial_implementation",
                "m2_detection": "partial_detection", "m3_segmentation": "implemented",
                "m4_tracking": "initial_implementation", "m5_integration": "planned"}
    for name, status in expected.items():
        config = load_module(REPO_ROOT / "configs" / f"{name}.yaml")
        assert config["status"] == status
        if status == "planned":
            assert config["producer_ref"] is None


@pytest.mark.parametrize("broken", [None, "other_frame", "stale_id", "stale_color"])
@pytest.mark.parametrize("parallel", [False, True])
def test_perception_chain_binds_current_signal_and_filters_lane_support(broken, parallel):
    from dataclasses import replace
    from types import SimpleNamespace

    from twodups.contracts import BBox, Detection, SignalState, Track, TrackState
    from twodups.pipeline.runner import iter_perception_chain

    identity = dict(
        sequence_id="seq", frame_id="seq:000000", variant_id="raw", coordinate_space="pixel"
    )
    size = ImageSize(100, 60)
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    meta = SimpleNamespace(**identity, frame_index=0, timestamp=0.0, image_size=size)
    ingest = Mock()
    ingest.iter_sample.return_value = [LoadedFrame(meta, image)]
    m1 = Mock()
    m1.process.return_value = SimpleNamespace(
        variants=SimpleNamespace(**identity, default_variant="raw"),
        quality=SimpleNamespace(selected_variant_id="raw"),
        images_rgb={"raw": image},
        default_image_rgb=image,
    )
    box = BBox(1, 2, 10, 20)
    red = SignalState("red", 0.8, "test")
    signal = Detection("lamp", "bdd100k.traffic_light", box, 0.6, red)
    car = Detection("weak", "bdd100k.car", box, 0.15)
    m2 = Mock()
    m2.detect.return_value = DetectionSet(
        **identity,
        image_size=size,
        status=Status.OK,
        class_schema_ref="test",
        producer_ref="test",
        config_ref="test",
        objects=[signal, car],
    )
    from twodups.contracts import SegmentationMap
    from twodups.modules.m3_segmentation.module import LaneObservation

    m3 = Mock()
    mask = Mock(spec=SegmentationMap, **identity, source_size=size)
    obs = Mock(spec=LaneObservation, **identity, frame_index=0, image_size=size)
    m3.run.return_value.outputs = {"SegmentationMap": mask, "LaneObservation": obs}
    m4 = Mock()
    t = Track(
        "track",
        "bdd100k.traffic_light",
        TrackState.TRACKED,
        current_bbox=box,
        last_detection_id="lamp",
        signal=red,
    )
    if broken == "stale_id":
        t = replace(t, last_detection_id="previous")
    if broken == "stale_color":
        t = replace(t, signal=SignalState("green", 0.9, "test"))
    tracks = SimpleNamespace(**identity, tracks=[t])
    if broken == "other_frame":
        tracks.frame_id = "seq:000001"
    m4.update.return_value = tracks
    stream = iter_perception_chain(ingest, Mock(), m1, m2, m3, Mock(), m4, "seq",
                                   parallel=parallel)
    if broken:
        with pytest.raises(ValueError, match="I6|current evidence"):
            next(stream)
        return
    (result,) = stream
    assert ingest.iter_sample.call_args.kwargs["attach_annotations"] is False
    assert result.tracks.tracks[0].signal == red
    assert m3.run.call_args.kwargs["detections"].objects == [signal]
    assert m4.update.call_args.args[0].objects == [signal, car]
    assert m4.update.call_args.kwargs["image_rgb"] is image
