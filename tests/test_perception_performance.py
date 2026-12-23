"""Numerical and scheduling invariants for VIL-100 replay and profiling."""
import csv
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from twodups.contracts import DatasetManifest, Ref, Sample
from twodups.data.adapters import build
from twodups.modules.m0_data_ingest import M0DataIngest
from twodups.modules.m1_preprocess.quality_metrics import measure
from twodups.modules.m3_segmentation.lane_state import LaneCandidate, _support_ratios
from twodups.pipeline import performance


@pytest.mark.parametrize("shape", [(6, 7), (42, 62), (239, 317)])
@pytest.mark.parametrize("noise", [2, 100])
def test_quality_statistics_match_full_resolution_reference(shape, noise):
    rng = np.random.default_rng(123)
    image = rng.normal(125, noise, shape + (3,)).clip(0, 255).astype(np.uint8)
    image[0, :4] = np.array([39, 40, 245, 246])[:, None]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1)
    smooth = residual[cv2.magnitude(gx, gy) < 20.0]
    if smooth.size < 100:
        smooth = residual.ravel()
    result = measure(image)
    assert result == pytest.approx({
        "brightness_mean": gray.mean(),
        "brightness_p10": np.percentile(gray, 10),
        "contrast_std": gray.std(),
        "underexposed_fraction": (gray < 40).mean(),
        "overexposed_fraction": (gray > 245).mean(),
        "noise_sigma": np.median(smooth) / 0.6745,
        "blur_laplacian_variance": cv2.Laplacian(gray, cv2.CV_64F).var(),
        "color_cast_score": np.ptp(image.mean(axis=(0, 1))) / 255.0,
    })


def test_road_band_preserves_sobel_neighbors_and_both_boundaries():
    image = np.zeros((100, 80, 3), np.uint8)
    image[73, 10:] = 255
    image[87, 10:] = 255
    left = LaneCandidate("left", np.array([[10, 74], [10, 80], [10, 86]]), 1.0)
    right = LaneCandidate("right", np.array([[70, 74], [70, 86]]), 1.0)
    assert _support_ratios(image, [left, right]) == {"left": 2 / 3, "right": 0.0}
    assert _support_ratios(image, []) == {}


def test_replay_requires_vil_video_and_consistent_rate(tmp_path):
    clip = tmp_path / "sample.mp4"
    with av.open(str(clip), "w") as out:
        st = out.add_stream("mpeg4", rate=10)
        st.width, st.height = 96, 64
        for i in range(3):
            f = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 40, np.uint8), format="rgb24")
            for packet in st.encode(f):
                out.mux(packet)
        for packet in st.encode():
            out.mux(packet)
    sample = Sample("s", "s", Ref("sample.mp4", "video"), fps=10)
    manifest = DatasetManifest("test", "1", "VIL-100", "test", [sample], {"preview": ["s"]})
    assert build(manifest, root=tmp_path).name == "vil100_video"
    frames = list(M0DataIngest().iter_sample(manifest, "s", root=tmp_path))
    assert [f.metadata.timestamp for f in frames] == pytest.approx([0, 0.1, 0.2])
    sample.annotation_ref = Ref("not_bdd.json")
    with pytest.raises(ValueError, match="without box annotations"):
        M0DataIngest().adapter(manifest, root=tmp_path)
    sample.annotation_ref = None
    sample.fps = 30
    with pytest.raises(ValueError, match="10 fps"):
        M0DataIngest().adapter(manifest, root=tmp_path)


def test_profile_counts_waiting_and_excludes_warmup(tmp_path, monkeypatch):
    ticks = iter([1.0, 1.05, 1.07, 1.10])
    monkeypatch.setattr(performance, "perf_counter", lambda: next(ticks))
    p = performance.TimedIngest()
    p.warmup = 1
    for i, start in enumerate([0.0, 0.99, 1.02, 1.04]):
        p.starts[i] = start
        p.completed(i)
    path = tmp_path / "frames.csv"
    report = p.report(path)
    assert report["fps"] == pytest.approx(30)
    assert report["latency_p95_ms"] == pytest.approx(60)
    assert report["latency_within_budget"]["25"] == 0
    assert len(list(csv.DictReader(path.read_text().splitlines()))) == 4


def test_slow_processing_keeps_original_release_time(monkeypatch):
    frames = [SimpleNamespace(metadata=SimpleNamespace(frame_index=i)) for i in range(3)]
    monkeypatch.setattr(M0DataIngest, "iter_sample", lambda *args, **kwargs: iter(frames))
    ticks = iter([1., 1., 1., 2., 2., 2.04, 2.05, 3., 3., 3., 3.01, 4., 4., 4.])
    monkeypatch.setattr(performance, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(performance, "sleep", lambda _: None)
    p = performance.TimedIngest(25)
    p.warmup = 1
    assert list(p.iter_sample()) == frames
    assert p.starts == pytest.approx({0: 1., 1: 2.04, 2: 2.08})


def test_latency_ends_at_render_but_later_arrivals_keep_their_deadlines(monkeypatch):
    ticks = iter([1.028, 1.065, 1.085, 1.087])
    monkeypatch.setattr(performance, "perf_counter", lambda: next(ticks))
    timer = performance.TimedIngest(25)
    for i in range(2):
        timer.starts[i] = 1 + .04 * i
        timer.mark("rendered")
        timer.completed(i)
    assert timer.rows[0][2] == pytest.approx(28)
    assert timer.rows[1][2] == pytest.approx(45)
    assert timer.rows[1][1] == pytest.approx(57)
    assert timer.rows[0][-1] == 1.065


def test_deadline_recovery_and_unfinished_tail():
    result = performance.deadline_stats([45, 52, 20, 38, 46], 25)
    assert result["on_time"] == .4
    assert result["longest_late_run"] == 2
    assert result["max_recovery_ms"] == pytest.approx(60)
    assert result["unrecovered_tail"] == 1


def test_m0_never_advances_beyond_frame_limit(monkeypatch):
    from twodups.data.bdd100k_loader import VideoLoader

    sample = Sample("s", "s", Ref("test.mp4", "video"), fps=30)
    manifest = DatasetManifest("test", "1", "CN-Driving", "test", [sample], {"holdout": ["s"]})
    reader = build(manifest)
    assert isinstance(reader, VideoLoader)
    assert not reader.validate(manifest)
    steps = []

    def decode(video):
        for i in range(3):
            steps.append(i)
            yield av.VideoFrame.from_ndarray(np.full((12, 24, 3), i, np.uint8), format="rgb24")

    stream = reader._decode(SimpleNamespace(decode=decode), sample, 30., 2)
    assert next(stream).metadata.frame_index == 0
    assert steps == [0]
    assert next(stream).metadata.frame_index == 1
    with pytest.raises(StopIteration):
        next(stream)
    assert steps == [0, 1]
    sample.fps = 0
    assert reader.validate(manifest)


def test_overlay_shows_classes_and_lights_without_printing_ids(monkeypatch):
    from twodups.pipeline import render

    labels = []
    monkeypatch.setattr(render, "glyph", lambda *args: np.ones((15, 32, 1), np.uint16))
    monkeypatch.setattr(render, "txt", lambda im, label, *args: labels.append(label))
    tracks = [
        dict(track_id=f"s:track:{i}", class_ref=cls, state="tracked", last_detection_id=str(i),
             current_bbox=dict(x1=x, y1=150, x2=x + size, y2=150 + size), missed_frames=0,
             signal={"color": "red"} if cls == "traffic_light" else None)
        for i, x, cls, size in [(3219, 100, "car", 80), (8200, 300, "traffic_light", 16),
                                (9305, 500, "person", 32)]
    ]
    painter = render.Painter("s")
    im = np.zeros((720, 1280, 3), np.uint8)
    counts, n = painter.annotate(im, {"detections": [], "tracks": tracks})
    assert n == 3 and counts["red"] == 1
    assert sorted(labels) == sorted(["汽车", "红灯"])
    assert set(painter.prev) == {t["track_id"] for t in tracks}


def test_text_cache_preserves_integer_blending(monkeypatch):
    from twodups.pipeline import render

    mask = np.arange(256, dtype=np.uint16).reshape(16, 16, 1)
    monkeypatch.setattr(render, "glyph", lambda *args: mask)
    before = np.random.default_rng(5).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    actual = before.copy()
    render.txt(actual, "cache_test", 0, 8)
    expected = (before * (255 - mask) + np.array(render.WHITE, np.uint16) * mask + 127) // 255
    np.testing.assert_array_equal(actual, expected)
    render.ink.cache_clear()


def test_flow_is_read_only_until_current_mask_and_rejects_stale_input():
    from twodups.modules.m4_tracking.motion import MotionCompensator
    from twodups.contracts import BBox

    a = np.random.default_rng(9).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    b = np.roll(a, 4, axis=1)
    ref, live = MotionCompensator(), MotionCompensator()
    for motion in (ref, live):
        motion.update(a, [])
    last, points = live.previous, live.points
    flow = live.prepare(b)
    assert flow is not None and live.previous is last and live.points is points
    boxes = [BBox(20, 50, 170, 200)]
    with pytest.raises(ValueError, match="different frame"):
        live.update(a, boxes, flow)
    m, report = live.update(b, boxes, flow)
    expected, stats = ref.update(b, boxes)
    np.testing.assert_array_equal(m, expected)
    assert report == stats
    with pytest.raises(ValueError, match="different frame"):
        live.update(b, boxes, flow)


def test_overlay_stops_at_crossing_and_keeps_near_geometry():
    from twodups.pipeline.render import visible_segments

    left = np.array([[610, 300], [430, 600]])
    right = np.array([[430, 300], [610, 600]])
    (_, a), (_, b) = visible_segments([left, right], 530)
    assert 450 < a[0, 1] < 470
    assert np.all(a[:, 0] < b[:, 0])
    assert a[-1, 1] < 530
    _, alone = next(visible_segments([left], 530))
    assert alone[0].tolist() == [610, 300]
    assert list(visible_segments([], 530)) == []


def test_vil_splits_do_not_share_a_road():
    import runpy
    from pathlib import Path

    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/prepare_vil100_replay.py"))
    def roads(split):
        return {name.split("_")[1] for name, _ in module[split].values()}

    assert roads("CLIPS").isdisjoint(roads("HOLDOUT"))
    assert len(roads("HOLDOUT")) == 8


def test_batched_polar_decoder_preserves_prefix_endpoints_scores_and_order():
    import torch
    from twodups.modules.m3_segmentation.impl_polarrcnn import _pred_lanes_preserve_confidence

    head = SimpleNamespace(torch=torch, is_nmsfree=True, conf_thres=.5, img_w=100, img_h=10,
                           ori_img_h=20, cut_height=10, num_offsets=5, num_strips=4,
                           coord_transform=SimpleNamespace(cartesian2img=lambda x: x))
    source = torch.tensor([[2., 0], [.5, 1], [30., 2], [50., 3], [80., 4]]).repeat(1, 3, 1, 1)
    inputs = {"cls_o2o": torch.tensor([[.5, .1, .9]]),
              "end_points": torch.tensor([[[.5, 1.], [.5, 1.], [.5, .75]]]),
              "lanereg_base_car": source, "lanereg_xs_offset": torch.zeros((1, 3, 5))}
    (lanes,) = _pred_lanes_preserve_confidence(head, inputs)
    assert [lane["conf"] for lane in lanes] == pytest.approx([.5, .9])
    np.testing.assert_allclose(lanes[0]["points"], [[.5, .65], [.3, .6], [.005, .55]])
    np.testing.assert_allclose(lanes[1]["points"], [[.3, .6], [.005, .55]])


def test_timing_summary_censors_tails_at_clip_boundaries(tmp_path, monkeypatch):
    import json
    import runpy
    from pathlib import Path

    aggregate = runpy.run_path(str(Path(__file__).parents[1] / "scripts/summarize_realtime.py"))
    folders = [tmp_path / f"run{i}" for i in range(2)]
    for folder in folders:
        folder.mkdir()
        t = performance.TimedIngest(25)
        t.warmup = 0
        for i in range(2):
            start = i * .04
            t.starts[i] = start
            actual = max(start, .051 if i else 0)
            t.marks.update(decode=actual, decoded=actual, perceived=actual, drawing=actual, rendered=start + .05)
            monkeypatch.setattr(performance, "perf_counter", lambda: start + .051)
            t.completed(i)
        info = dict(sample_id="s", manifest="m", m1_policy="raw", display_score=.25, frames=2,
                    failed_frames=0, performance=dict(overlay=True, input_size=960,
                                                     **t.report(folder / "timings.csv")))
        (folder / "summary.json").write_text(json.dumps(info))
    result = aggregate["clip_stats"](folders)
    assert result["sample"] == "s"
    assert aggregate["aggregate"]([[folder] for folder in folders])["sample"] == "ALL"
    assert result["longest_late_run"] == 2
    assert result["runs_ending_late"] == 2
    assert result["max_recovery_ms"] is None


@pytest.mark.parametrize("fmt, expected", [("yuv420p", "nvdec"), ("yuvj420p", "nvdec"),
                                          ("yuvj444p", "cpu"), ("yuv420p10le", "cpu")])
def test_decoder_selects_before_first_packet(tmp_path, monkeypatch, fmt, expected):
    from contextlib import nullcontext
    from twodups.data.bdd100k_loader import replay_decoder

    path = tmp_path / "sample.mp4"
    path.touch()
    ref = Ref(path.name, "video")
    context = SimpleNamespace(name="h264", pix_fmt=fmt)
    stream = SimpleNamespace(codec_context=context, has_b_frames=False)
    container = SimpleNamespace(streams=SimpleNamespace(video=[stream]))
    monkeypatch.setattr(av, "open", lambda path: nullcontext(container))
    assert replay_decoder(tmp_path, ref, "nvdec") == expected
    stream.has_b_frames = True
    with pytest.raises(ValueError, match="without B"):
        replay_decoder(tmp_path, ref, "nvdec")
    assert replay_decoder(tmp_path, ref, "cpu") == "cpu"


def test_nvdec_rejects_delayed_or_misaligned_frames_without_reading_ahead():
    from twodups.data.bdd100k_loader import _nvdec_frames

    state = SimpleNamespace(name="h264", is_hwaccel=True)
    stream = SimpleNamespace(codec_context=state, has_b_frames=False)
    frame = av.VideoFrame(8, 8, "nv12")
    frame.pts = 10
    packet = SimpleNamespace(pts=10, size=50, decode=lambda: [frame])
    reads = []

    def demux(**kwargs):
        reads.append("current")
        yield packet
        raise AssertionError("decoder tried to obtain future evidence")

    container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), demux=demux)
    frames = _nvdec_frames(container)
    assert not reads
    planar = next(frames)
    assert planar.format.name == "yuv420p" and planar.pts == 10
    assert reads == ["current"]
    for objects in ([], [frame, frame], [SimpleNamespace(pts=11)]):
        packet.decode = lambda: objects
        with pytest.raises(ValueError, match="one current picture"):
            next(_nvdec_frames(container))
    state.is_hwaccel = False
    with pytest.raises(RuntimeError, match="unavailable"):
        next(_nvdec_frames(container))


@pytest.mark.parametrize("solid", [True, False])
def test_batched_corner_strokes_match_separate_strokes(solid):
    from twodups.pipeline import render

    for size in (3, 5, 10, 19, 20, 27, 29, 54, 55, 80):
        x, y, r, b = 4, 4, size + 4, size + 14
        a = np.full((100, 100, 3), 100, np.uint8)
        other = a.copy()
        c = render.WHITE
        if solid:
            if size > 28:
                cv2.rectangle(a, (x, y), (r, b), render.DARK, 3, cv2.LINE_AA)
            cv2.rectangle(a, (x, y), (r, b), c, 2 if size > 28 else 1, cv2.LINE_AA)
        q = min(14, max(3, int(size * .23)))
        for u, dx in ((x, 1), (r, -1)):
            for v, dy in ((y, 1), (b, -1)):
                stroke = np.array([(u + dx*q, v), (u, v), (u, v + dy*q)], np.int32)
                if not solid:
                    cv2.polylines(a, [stroke], False, render.DARK, 3, cv2.LINE_AA)
                cv2.polylines(a, [stroke], False, c, (3 if size >= 55 else 2) if solid else 1,
                              cv2.LINE_AA)
        render.bbox(other, (x, y, r, b), c, solid)
        np.testing.assert_array_equal(a, other)
