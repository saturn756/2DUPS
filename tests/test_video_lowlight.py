"""The video gate is causal and independent of the replay and inference rates."""
from dataclasses import replace

import numpy as np
import pytest

from twodups.modules.m1_preprocess import M1Preprocess
from twodups.modules.m1_preprocess.lowlight import (
    LowLightConfig, LowLightGate, gamma_rgb, logged_variant,
)
from twodups.modules.m1_preprocess.quality_metrics import measure, measure_exposure
from twodups.utils.config import REPO_ROOT, load_module
from tests.test_m1_preprocess import _frame


@pytest.fixture
def config():
    cfg = load_module(REPO_ROOT / "configs/m1_preprocess.yaml")
    cfg["params"].update(variant_policy="lowlight_gamma", save_report=False)
    return cfg


def switch_events(config, samples, fps=10):
    gate = LowLightGate(LowLightConfig(**config["params"]["video_lowlight"]))
    events = []
    for i, value in enumerate(samples):
        mean, under, glare = value if isinstance(value, tuple) else (value, float(value < 40), False)
        before = gate.active
        event = gate.update(i, i/fps, {"brightness_mean": mean, "underexposed_fraction": under}, glare)
        if gate.active != before:
            events.append((i/fps, event))
    return events


@pytest.mark.parametrize("fps", [10, 25, 30])
def test_switches_require_two_seconds_and_five_second_hold(config, fps):
    # Before 3 s the image was dark for less than 2 s. At 5.1 s the
    # recovery evidence is sufficient but the minimum dwell has not elapsed.
    values = [120]*fps + [20]*(2*fps+1) + [110]*(6*fps)
    assert switch_events(config, values, fps) == [(3, "sustained_dark"), (8, "sustained_bright")]


@pytest.mark.parametrize("fps", [10, 25, 30])
def test_short_events_do_not_accumulate_in_either_direction(config, fps):
    flash = [110]*(2*fps-1)
    shadow = [15]*(2*fps-1)
    assert switch_events(config, ([120] + shadow)*8, fps) == []
    assert switch_events(config, [15]*(3*fps) + (flash + [15])*8, fps) == [(2, "sustained_dark")]


def test_weak_change_threshold_chatter_and_highlights(config):
    # No factor-two change, even though dark pixels cover the whole frame.
    assert switch_events(config, [50]*30 + [35]*100) == []
    assert switch_events(config, [120]*30 + [39, 41]*100) == []
    assert switch_events(config, [120]*30 + [(30, .91, True)]*50) == []
    assert switch_events(config, [120]*30 + [(39, .44, False)]*50) == []
    # Local headlights leave a large dark area. A brief interruption must
    # restart the timer but not redefine the stable pre-tunnel reference.
    values = [120]*30 + [30]*19 + [49] + [30]*30 + [(90, .65, True)]*80 + [79]*40
    assert switch_events(config, values) == [(7, "sustained_dark")]


def test_timestamps_and_frame_gaps_cannot_fabricate_elapsed_darkness(config):
    gate = LowLightGate(LowLightConfig(**config["params"]["video_lowlight"]))
    metrics = {"brightness_mean": 10., "underexposed_fraction": .95}
    for i, t in [(0, 0), (1, 5), (2, None), (3, 8), (4, 8.5), (5, 9), (6, 9.5),
                 (8, 10), (9, 10.5), (10, 11), (11, 11.5)]:
        gate.update(i, t, metrics, False)
        assert not gate.active
    assert gate.update(12, 12, metrics, False) == "sustained_dark"


def test_video_only_measures_exposure_and_does_not_feed_back_enhanced_pixels(config, monkeypatch):
    pixels = np.full((64, 96, 3), 34, np.uint8)
    frame = _frame(pixels)
    original = pixels.copy()
    preprocess = M1Preprocess(config)
    monkeypatch.setattr("twodups.modules.m1_preprocess.module.measure", lambda *args: pytest.fail())
    for i in range(45):
        frame.metadata = replace(frame.metadata, frame_index=i, timestamp=i/10, frame_id=f"s:{i}")
        out = preprocess.process(frame)
        assert out.quality.metrics == {"brightness_mean": 34., "underexposed_fraction": 1.,
                                       "overexposed_fraction": 0.}
        assert out.report_path is None
        assert out.variants.default_variant == ("raw" if i < 20 else "enhanced")
    np.testing.assert_array_equal(out.default_image_rgb, gamma_rgb(original, .9))
    assert out.default_image_rgb.mean() > 40
    np.testing.assert_array_equal(pixels, original)
    frame.metadata = replace(frame.metadata, sequence_id="next", frame_index=0, timestamp=0.)
    assert preprocess.process(frame).variants.default_variant == "raw"


def test_video_gamma_failure_disables_retries_for_this_sequence(config, monkeypatch):
    preprocess = M1Preprocess(config)
    frame = _frame(np.full((32, 48, 3), 12, np.uint8))
    attempts = []

    def fail(*args):
        attempts.append(1)
        raise ValueError("bad LUT")

    monkeypatch.setattr("twodups.modules.m1_preprocess.module.gamma_rgb", fail)
    for i in range(70):
        frame.metadata = replace(frame.metadata, frame_index=i, timestamp=i/10)
        out = preprocess.process(frame)
        assert out.variants.default_variant == "raw"
        if i >= 20:
            assert out.quality.status.value == "unreliable"
    assert len(attempts) == 1


def test_exposure_histogram_matches_full_metrics_and_boundaries():
    image = np.random.default_rng(3).integers(0, 256, size=(71, 99, 3), dtype=np.uint8)
    image[0, :4] = np.array([39, 40, 245, 246])[:, None]
    full = measure(image)
    video = measure_exposure(image)
    assert video == {k: full[k] for k in video}
    assert measure_exposure(image[:1, :4]) == {
        "brightness_mean": 142.5, "underexposed_fraction": .25, "overexposed_fraction": .25}


def test_raw_replay_compatibility_and_mixed_variants_rejected():
    assert logged_variant({}, {}) == "raw"
    with pytest.raises(ValueError):
        logged_variant({"m1": {"variant": "enhanced"}}, {"m1_policy": "raw"})
    with pytest.raises(ValueError):
        logged_variant({"m1": {"variant": "unknown"}}, {"m1_policy": "lowlight_gamma", "m1_gamma": .9})


def test_glare_only_reduces_near_white_highlights_and_preserves_hue():
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    ramp_out = gamma_rgb(ramp, .9, 36)
    assert np.diff(ramp_out[:, :, 0].astype(int).ravel()).min() >= 0
    assert ramp_out[-1, -1].tolist() == [219, 219, 219]
    rgb = np.array([[[22, 22, 22], [125, 125, 125], [252, 24, 65], [0, 245, 253],
                     [255, 184, 12], [248, 223, 202]]], dtype=np.uint8)
    lifted = gamma_rgb(rgb, .9)
    reduced = gamma_rgb(rgb, .9, 36)
    np.testing.assert_array_equal(lifted, gamma_rgb(rgb, .9, 0))
    np.testing.assert_array_equal(lifted[:, :-1], reduced[:, :-1])
    reduction = lifted[0, -1] - reduced[0, -1]
    assert reduction[0] > 0 and (reduction == reduction[0]).all()


@pytest.mark.parametrize("bad", [-1, 51, .5, True])
def test_invalid_highlight_strength_rejected(config, bad):
    config["params"]["video_lowlight"]["glare_strength"] = bad
    with pytest.raises(ValueError, match="glare_strength"):
        M1Preprocess(config)
    with pytest.raises(ValueError, match="glare_strength"):
        logged_variant({"m1": {"variant": "enhanced"}},
                       {"m1_policy": "lowlight_gamma", "m1_gamma": .9, "m1_glare_strength": bad})


def test_headlights_share_one_gate_and_log_an_exact_replay(config):
    processor = M1Preprocess(config)
    image = np.full((64, 96, 3), 20, np.uint8)
    frame = _frame(image)
    for i in range(100):
        image[3:10, 5:14] = 255 if i % 2 else 80
        frame.metadata = replace(frame.metadata, frame_index=i, timestamp=i / 10)
        out = processor.process(frame)
        if i < 20:
            assert out.default_image_rgb is image
            continue
        variant = out.variants.get("enhanced")
        assert variant.media_ref.kind == "gamma_rgb_source"
        assert variant.operations == [{"name": "gamma_rgb", "gamma": .9, "glare_strength": 24}]
        params = out.quality.operations[-1]["params"]
        np.testing.assert_array_equal(gamma_rgb(image, **params), out.default_image_rgb)
        if i % 2:
            assert out.default_image_rgb[3, 5, 0] == 231
            assert image[3, 5, 0] == 255
