"""Traffic signals are per-object observations, never a global driving command."""

from dataclasses import replace

import pytest

from tests.test_m2_detection import FakeBoxes, FakeModel, _config, _input
from tests.test_m4_tracking import detections
from twodups.contracts import TrackState, to_wire
from twodups.modules.m2_detection import M2Detection
from twodups.modules.m4_tracking import M4Tracking
from twodups.utils.config import REPO_ROOT, load_module


def detect(rgb):
    model = FakeModel(FakeBoxes([[4, 1, 15, 22], [16, 1, 31, 22]], [0.8, 0.86], [9, 11]))
    variants, pixels = _input()
    pixels["raw"][7:13, 7:12] = rgb
    pixels["raw"][6:10, 19:24] = [255, 0, 0]
    return M2Detection(_config(), model=model).detect(variants, pixels)


@pytest.mark.parametrize(
    "rgb, expected",
    [
        ((255, 15, 15), "red"),
        ((255, 186, 4), "yellow"),
        ((12, 230, 90), "green"),
        ((0, 245, 253), "green"),
        ((245, 245, 245), "unknown"),
        ((50, 4, 4), "unknown"),
    ],
)
def test_light_in_original_rgb_box_only(rgb, expected):
    light, sign = to_wire(detect(rgb))["objects"]
    assert light["class_ref"] == "coco.traffic_light"
    assert light["signal"]["color"] == expected
    assert 0 <= light["signal"]["score"] <= 1
    assert sign.get("signal") is None


def stable():
    return M4Tracking(load_module(REPO_ROOT / "configs/m4_tracking_stable.yaml"))


def test_small_signal_does_not_fragment_when_score_fluctuates():
    m = stable()
    history = []
    for i in range(8):
        x = 20 + i % 2 * 2
        row = ("bdd100k.traffic_light", (x, 10, x + 8, 24), 0.27)
        out = m.update(detections(i, [row]), frame_index=i)
        history.append([t.track_id for t in out.tracks if t.current_bbox])
    assert history[0] and all(ids == history[0] for ids in history)
    assert out.tracks[0].state is TrackState.TRACKED


def test_two_lights_change_independently_and_never_recycle_stale_color():
    m = stable()
    red = detect((255, 0, 0)).objects[0].signal
    green = detect((0, 255, 120)).objects[0].signal
    uncertain = detect((130, 130, 130)).objects[0].signal
    ids = []

    def lights(i, left, right):
        a = ("bdd100k.traffic_light", (10, 12, 20, 32), 0.75)
        b = ("bdd100k.traffic_light", (50, 12, 60, 32), 0.79)
        frame = detections(i, [a, b])
        frame.objects = [replace(o, signal=s) for o, s in zip(frame.objects, [left, right])]
        result = m.update(frame, frame_index=i)
        ordered = sorted(result.tracks, key=lambda t: t.current_bbox.x1)
        ids.append([t.track_id for t in ordered])
        return [t.signal.color for t in ordered]

    lights(0, red, green)
    lights(1, red, green)
    assert lights(2, red, green) == ["red", "green"]
    assert lights(3, green, green) == ["unknown", "green"]
    assert lights(4, green, green) == ["green", "green"]
    assert lights(5, uncertain, green) == ["unknown", "green"]
    assert all(pair == ids[0] for pair in ids)
    lost = m.update(detections(6, failed=True), frame_index=6)
    assert all(t.signal is None and t.current_bbox is None for t in lost.tracks)
    assert lights(7, red, green) == ["unknown", "unknown"]


def test_mixed_or_unlit_signal_abstains():
    variants, pixels = _input()
    model = FakeModel(FakeBoxes([[4, 1, 15, 22]], [0.85], [9]))
    det = M2Detection(_config(), model=model)
    img = pixels["raw"]
    img[3:8, 7:12] = [255, 0, 0]
    img[15:20, 7:12] = [0, 255, 0]
    assert det.detect(variants, pixels).objects[0].signal.color == "unknown"
    img[1:22, 4:15] = [233, 167, 16]
    assert det.detect(variants, pixels).objects[0].signal.color == "unknown"


@pytest.mark.parametrize(
    "bulb, expected",
    [
        ((25, 25, 25), "unknown"),
        ((170, 25, 96), "unknown"),
        ((236, 32, 94), "red"),
        ((75, 219, 237), "green"),
    ],
)
def test_cyan_sky_around_a_dark_housing_is_not_a_green_lamp(bulb, expected):
    variants, pixels = _input()
    model = FakeModel(FakeBoxes([[4, 1, 26, 23]], [0.85], [9]))
    img = pixels["raw"]
    img[1:23, 4:26] = [133, 204, 218]
    img[2:22, 9:21] = [25, 25, 25]
    img[5:11, 12:18] = bulb
    result = M2Detection(_config(), model=model).detect(variants, pixels)
    assert result.objects[0].signal.color == expected


def test_invalid_signal_contracts_are_rejected():
    from twodups.contracts import BBox, Detection, SignalState

    with pytest.raises(ValueError):
        SignalState("blue", 0.8, "test")
    with pytest.raises(ValueError):
        SignalState("green", float("nan"), "test")
    with pytest.raises(ValueError):
        Detection(
            "sign",
            "bdd100k.traffic_sign",
            BBox(1, 1, 9, 9),
            0.6,
            signal=SignalState("red", 0.7, "test"),
        )


def test_overexposed_white_core_keeps_saturated_halo():
    variants, pixels = _input()
    model = FakeModel(FakeBoxes([[4, 1, 15, 22]], [0.85], [9]))
    det = M2Detection(_config(), model=model)
    img = pixels["raw"]
    img[1:22, 4:15] = [252, 24, 65]
    img[5:14, 6:13] = [255, 255, 255]
    assert det.detect(variants, pixels).objects[0].signal.color == "red"
    img[1:22, 4:15] = [255, 255, 255]
    assert det.detect(variants, pixels).objects[0].signal.color == "unknown"


@pytest.mark.parametrize("halo, expected", [
    ((232, 22, 54), "red"), ((8, 230, 96), "green"), ((255, 255, 255), "unknown"),
    ((255, 185, 0), "yellow"),
])
def test_night_highlight_compression_and_light_reader_share_the_white_curve(halo, expected):
    from tests.test_m1_preprocess import _frame
    from twodups.modules.m1_preprocess import M1Preprocess

    config = load_module(REPO_ROOT / "configs/m1_preprocess.yaml")
    config["params"].update(variant_policy="lowlight_gamma", save_report=False)
    processor = M1Preprocess(config)
    frame = _frame(_input()[1]["raw"])
    for i in range(21):
        frame.metadata = replace(frame.metadata, frame_index=i, timestamp=i/10)
        processor.process(frame)
    frame.metadata = replace(frame.metadata, frame_index=21, timestamp=2.1)
    # The red and green crops have nearly flat V after compression. The
    # reader must still recognize a white core surrounded by a colored halo.
    if expected == "yellow":
        frame.image_rgb[7:16, 6:13] = halo
        frame.image_rgb[10:13, 8:11] = 255
    else:
        frame.image_rgb[1:22, 4:15] = halo
        frame.image_rgb[5:14, 6:13] = 255
    result = processor.process(frame)
    model = FakeModel(FakeBoxes([[4, 1, 15, 22]], [0.85], [9]))
    det = M2Detection(_config(), model=model).detect(result.variants, result.images_rgb)
    assert model.source[11, 9].tolist() == [231, 231, 231]
    assert det.variant_id == "enhanced"
    assert det.objects[0].signal.color == expected


def test_nested_bulb_and_housing_do_not_create_two_track_ids():
    # A cropped lamp can have modest IoU with the housing but be fully inside it.
    boxes = FakeBoxes(
        [[1, 2, 11, 11], [1, 1, 11, 23], [11, 1, 20, 22], [1, 1, 11, 23]],
        [0.51, 0.62, 0.59, 0.42],
        [9, 9, 9, 2],
    )
    result = M2Detection(_config(), model=FakeModel(boxes)).detect(*_input())
    assert [obj.detection_id[-4:] for obj in result.objects] == ["0001", "0002", "0003"]


def test_tracking_renderer_paints_current_color_only():
    import numpy as np

    from twodups.contracts import SignalState
    from twodups.modules.m4_tracking.render import TrackRenderer

    m = stable()
    for i in range(3):
        frame = detections(i, [("bdd100k.traffic_light", (10, 65, 24, 90), 0.9)])
        frame.objects[0] = replace(frame.objects[0], signal=SignalState("red", 0.9, "test"))
        tracks = m.update(frame, frame_index=i)
    renderer = TrackRenderer()
    raw = np.zeros((100, 100, 3), np.uint8)
    out = renderer.draw(raw, tracks, 2)
    assert out[80, 10].tolist() == [95, 93, 255]
    lost = m.update(detections(3), frame_index=3)
    assert not renderer.draw(raw, lost, 3)[65:].any()
    assert not raw.any()
