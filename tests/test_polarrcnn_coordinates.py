"""Coordinate checks for the pinned Polar R-CNN decoder, without GPU or weights."""
import numpy as np
import pytest

from twodups.modules.m3_segmentation.impl_polarrcnn import _source_points
from twodups.utils.config import REPO_ROOT, load_module


@pytest.mark.parametrize("filename", ["m3_segmentation.yaml", "m3_segmentation_llamas.yaml"])
@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080)])
def test_decoder_crop_round_trip(filename, width, height):
    model = load_module(REPO_ROOT / "configs" / filename)["params"]["model"]
    canvas, cut = model["virtual_height"], model["cut_height"]
    top = round(height * cut / canvas)
    pixels = np.array([[0, top], [width / 2, (top + height) / 2], [width - 1, height - 1]])
    resized = (pixels - [0, top]) * [model["input_width"] / width,
                                     model["input_height"] / (height - top)]
    # Mirror the pinned upstream get_lane_point, which returns normalized full-image y.
    uv = np.column_stack((resized[:, 0] / model["input_width"],
                          (resized[:, 1] * (canvas - cut) / model["input_height"] + cut) / canvas))
    np.testing.assert_allclose(_source_points(uv, width, height, top, canvas, cut), pixels)
