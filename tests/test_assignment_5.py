"""Scheme A must reuse only the current I3 variant and abstain on conflicting evidence."""
import json
import sys

import cv2
import numpy as np
import pytest

from twodups.contracts import CalibrationStatus, ImageSize, ImageVariant, ImageVariantSet, Ref, to_wire
from twodups.modules.m3_segmentation import M3Segmentation
from twodups.modules.m3_segmentation import road, twin
from twodups.utils.config import REPO_ROOT, load, load_module

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from evaluate_assignment_5 import confusion, detection, matches, segmentation

CFG = load(REPO_ROOT / road.CONFIG)
TWIN = load(REPO_ROOT / twin.CONFIG)


@pytest.mark.parametrize("args, expected", [
    ([], "Lane model"),
    (["--road-config", road.CONFIG], "M3 road large"),
    (["--twin", "medium"], "M3 road medium"),
    (["--road-guard"], "M3 road large"),
    (["--unstructured"], "M3 road large"),
    (["--segformer-baseline"], "M3 road " + CFG["model"]),
])
def test_pipeline_profile_defaults(monkeypatch, capsys, args, expected):
    from run_pipeline import main
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--dry-run", *args])
    assert main() == 0
    assert expected in capsys.readouterr().out


def test_twin_hazard_caution_and_alert_are_distinct():
    cfg = {**CFG, **TWIN["fusion"]}
    scores = np.zeros((2, 100, 100), np.float32)
    scores[0] = .98
    scores[1, 20:30, 20:30] = .50
    scores[1, 50:60, 50:56] = .85
    labels, stats = road.fuse(scores, [], (100, 100), cfg)
    assert labels[20, 20] == road.UNKNOWN
    assert labels[45, 45] == road.PIT and labels[44, 45] == road.FREE
    assert stats["pit_pixels"] == (10 + 10) * (6 + 10)


def test_lane_disagreement_only_removes_low_confidence_road():
    lane = dict(state="tracked", observed_left={"points": [[30, 20], [30, 85]]},
                observed_right={"points": [[70, 20], [70, 85]]})
    scores = np.zeros((1, 100, 100), np.float32)
    scores[0, :, :20], scores[0, :, 80:] = .64, .95
    labels, stats = road.fuse(scores, [], (100, 100), CFG, lane=lane)
    assert stats["reasons"] == ["lane_disagreement"]
    assert labels[50, 5] == road.UNKNOWN and labels[50, 90] == road.FREE


def obstacle(x1=30, y1=30, x2=60, y2=60, label="car", score=.25):
    return dict(class_ref="bdd100k."+label, bbox=dict(x1=x1, y1=y1, x2=x2, y2=y2), score=score)


def test_obstacle_veto_hazard_and_weak_evidence():
    maps = np.zeros((2, 100, 100), np.float32)
    maps[0] = .95
    maps[1, 20:40, 20:40] = .96
    maps[1, 9, 9] = .96
    labels, stats = road.fuse(maps, [obstacle(), obstacle(70, 70, 90, 90, "traffic_light"),
                                    obstacle(70, 70, 90, 90, score=.2)], (100, 100), CFG)
    assert stats["conflict_pixels"] == 900
    assert labels[9, 9] == road.UNKNOWN and labels[36, 36] == road.PIT
    assert labels[56, 56] == road.BLOCKED and labels[75, 75] == road.FREE
    assert not np.any(labels[30:60, 30:60] == road.FREE)


@pytest.mark.parametrize("kwargs,reason", [
    (dict(previous=20., brightness=65.), "illumination_jump"),
    (dict(failed=True), "upstream_failed"),
    (dict(lane={"state": "lost"}), "no_lane_pair"),
])
def test_degradation(kwargs, reason):
    scores = np.full((1, 100, 100), .65, np.float32)
    labels, stats = road.fuse(scores, [], (100, 100), CFG, **kwargs)
    assert reason in stats["reasons"] and np.all(labels == road.UNKNOWN)


def test_small_regions_occlusion_and_out_of_frame():
    scores = np.zeros((1, 100, 100), np.float32)
    scores[0, 10:13, 10:13] = 1.
    labels, stats = road.fuse(scores, [obstacle(0, 50, 100, 95)], (100, 100), CFG)
    assert {"occlusion", "weak_road"} <= set(stats["reasons"])
    assert not np.any(labels == road.FREE)
    with pytest.raises(ValueError):
        road.fuse(scores, [obstacle(x2=101)], (100, 100), CFG)
    scores[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        road.fuse(scores, [], (100, 100), CFG)


def stripes():
    ll = np.zeros((360, 640), np.float32)
    cv2.line(ll, (278, 155), (145, 248), 1., 5)
    cv2.line(ll, (362, 155), (495, 248), 1., 5)
    ll[192:201, :] = 0
    return ll


def test_current_lane_centres_stay_within_support():
    curves = twin.lane_curves(stripes(), TWIN)
    assert len(curves) == 2
    for row in curves:
        xy = row["points"]
        assert np.all(np.diff(xy[:, 1]) > 0) and xy[:, 1].max() < 508
    empty = np.zeros_like(stripes())
    empty[245:248, :] = 1
    assert twin.lane_curves(empty, TWIN) == []


def test_one_pass_short_camera_and_missing_frame(tmp_path, monkeypatch):
    import twodups.modules.m3_segmentation.module as mod
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    cfg = load_module(REPO_ROOT / "configs/m3_segmentation.yaml")
    cfg["impl"]["detector"] = "twinliteplus"
    class Fake:
        calls = 0
        cfg = TWIN
        def __call__(self, image):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("no current frame")
            return np.stack([np.full_like(stripes(), .9), stripes()])
    net = Fake()
    module = M3Segmentation(cfg, detector=net)
    v = ImageVariantSet("seq", "seq:0", [ImageVariant("raw", "raw", Ref("demo"))],
                        "raw", ImageSize(1280, 720), "pixel", CalibrationStatus.MISSING)
    pixels = {"raw": np.zeros((720, 1280, 3), np.uint8)}
    result = module.run(v, pixels, ctx=None, frame_index=0)
    assert net.calls == 1 and result.outputs["RoadScores"].shape == (1, 360, 640)
    assert result.outputs["LaneObservation"].decision.diagnostics["reference_y"] < .7
    v.frame_id = "seq:1"
    result = module.run(v, pixels, ctx=None, frame_index=1)
    assert net.calls == 2 and "RoadScores" not in result.outputs
    assert result.outputs["SegmentationMap"].status.value == "failed"


def test_serialized_mask_roundtrip_alignment_and_hash(tmp_path, monkeypatch):
    from shutil import copyfile
    (tmp_path/"configs").mkdir()
    for k in (twin.CONFIG, road.CONFIG):
        copyfile(REPO_ROOT/k, tmp_path/k)
    monkeypatch.setattr(road, "REPO_ROOT", tmp_path)
    output = tmp_path/"outputs"
    output.mkdir()
    scene = road.RoadScene(output, twin="large")
    part = dict(sequence_id="abc", frame_id="f", variant_id="raw", coordinate_space="pixel",
                status="ok", image_size=dict(width=1280, height=720))
    row = dict(frame="f", index=0, m1=dict(variant="raw", exposure={}), detection=dict(part, objects=[]),
               tracking=dict(part), segmentation=dict(part), observation=dict(part, decision={"state": "lost"}))
    image = np.zeros((720, 1280, 3), np.uint8)
    scores = np.full((1, 360, 640), .99, np.float32)
    labels, mapping, stats = scene.process(image, row, road_scores=scores)
    row["road"] = json.loads(json.dumps(to_wire(mapping)))
    assert np.array_equal(road.read_road(row), labels)
    row["tracking"]["frame_id"] = "old"
    with pytest.raises(ValueError, match="aligned"):
        scene.process(image, row, road_scores=scores)
    (tmp_path/mapping.class_map_ref.uri).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        road.read_road(row)


def test_metrics_one_to_one_and_absent_classes():
    truth = [[2, 0, 0, 10, 10]]
    matched, missed = matches([[2, .8, 0, 0, 10, 10], [2, .7, 0, 0, 10, 10]], truth)
    metrics = detection([dict(gt=truth, matches=dict(m=matched))], "m")
    assert not missed and metrics["map50"] == metrics["recall"] == 1 and metrics["precision"] == .5
    assert metrics["classes"]["train"]["ap50"] is None
    assert segmentation(confusion(np.array([1, 0]), np.array([1, 0])))["miou"] == 1


def test_damage_box_alignment_and_nms():
    from twodups.modules.m3_segmentation.damage import decode, CONFIG
    cfg = load(REPO_ROOT / CONFIG)["damage"]
    raw = np.array([[100, 112, 80, 100, .1, .1, .1, .8],
                    [101, 113, 80, 100, .2, .1, .1, .7],
                    [50, 30, 30, 30, .9, .1, .1, .3]])
    assert decode(raw, (720,1280), .5, [0,12], cfg) == [[.8,120.,100.,280.,300.]]
    with pytest.raises(ValueError):
        decode(raw*np.nan, (720,1280), .5, [0,12], cfg)


def test_damage_thresholds_coverage_and_failure():
    guard = load(REPO_ROOT / "configs/assignment_5_guard.yaml")
    cfg = dict(CFG, guard=dict(guard, unstructured=False))
    scores = np.full((1,100,100), .99, np.float32)
    boxes = [[.1,4,4,10,10], [.35,30,30,60,60], [.09,70,70,80,80]]
    labels, stats = road.fuse(scores, [obstacle()], (100,100), cfg, damage_boxes=boxes)
    assert labels[1,1] == road.UNKNOWN and labels[75,75] == road.FREE
    assert labels[27,27] == road.PIT and labels[31,31] == road.PIT
    assert {"possible_damage","pit"} <= set(stats["reasons"])
    for inputs in (dict(damage_failed=True),dict(previous=50.,brightness=82.)):
        labels, _ = road.fuse(scores, [], (100,100), cfg, **inputs)
        assert not np.any(labels == road.FREE)
    labels, _ = road.fuse(scores, [], (100,100), cfg, previous=120., brightness=152.)
    assert (labels == road.FREE).all()


def test_unstructured_inset_and_negative_obstacle_metrics():
    from evaluate_assignment_5_damage import score
    guard = load(REPO_ROOT / "configs/assignment_5_guard.yaml")
    cfg = dict(CFG, guard=dict(guard, unstructured=True))
    scores = np.zeros((1,100,100), np.float32)
    scores[0, 10:90, 10:90] = .99
    scores[0, 20:40, 20:40] = .80
    labels, stats = road.fuse(scores, [], (100,100), cfg)
    assert "unstructured" in stats["reasons"]
    assert labels[11,50] == labels[30,30] == road.UNKNOWN
    assert labels[50,50] == road.FREE
    boxes = [[.4, 10,10,30,30], [.7, 10,10,30,30]]
    m = score([dict(pits=[[10,10,20,20]],rdd=boxes), dict(pits=[],rdd=boxes)],"rdd",.20)
    assert (m["tp"],m["fp"],m["fn"],m["triggered"]) == (1,3,0,1)
