"""Hardware-independent checks for the CUDA and CPU replay options."""
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

from twodups.modules.m3_segmentation.impl_polarrcnn import PolarRCNNDLA34
from twodups.utils.config import REPO_ROOT


def script(name):
    return runpy.run_path(str(REPO_ROOT / "scripts" / f"{name}.py"))


def test_joint_default_and_cuda_flag(monkeypatch, capsys):
    run = script("run_pipeline")["main"]
    monkeypatch.setattr(sys, "argv", ["run_pipeline", "--dry-run"])
    assert run() == 0
    assert "polarrcnn_culane_dla34.py CUDA Graph False" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["run_pipeline", "--dry-run", "--lane-cuda-graph"])
    assert run() == 0
    assert "polarrcnn_culane_dla34.py CUDA Graph True" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["run_pipeline", "--lane-cuda-graph", "--device", "cpu"])
    with pytest.raises(SystemExit):
        run()


def test_graph_copies_current_input_before_each_replay():
    model = object.__new__(PolarRCNNDLA34)
    events = []
    model._input = SimpleNamespace(copy_=lambda x: events.append(x))
    model._graph = SimpleNamespace(replay=lambda: events.append("run"))
    model._captured = ("feat", "rpn")
    model.head = lambda a, b: events.append((a, b))
    model._forward(100)
    model._forward(101)
    assert events == [100, "run", ("feat", "rpn"), 101, "run", ("feat", "rpn")]
    model._graph = None
    model.model = Mock(return_value=123)
    assert model._forward(102) == 123
    model.model.assert_called_once_with(102)


def test_matching_is_one_to_one_and_class_aware():
    match = script("compare_perception")["match"]
    box = dict(class_ref="car", bbox=dict(x1=0, y1=2, x2=4, y2=5))
    other = dict(box, class_ref="person")
    assert match([box], [other], "bbox") == []
    assert match([box], [box, box], "bbox") == [(box, box)]
    assert match([], [box], "bbox") == []


def test_sliced_copy_preserves_rgb_and_pts(tmp_path: Path):
    replay = script("prepare_china_replay")
    source, target = tmp_path / "source.mp4", tmp_path / "copy.mp4"
    rng = np.random.default_rng(23)
    with av.open(str(source), "w") as container:
        stream = container.add_stream("libx264", rate=5, options={"bf": "0"})
        stream.width, stream.height, stream.pix_fmt = 256, 144, "yuvj444p"
        for i in range(4):
            image = rng.integers(0, 256, (144, 256, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    replay["make_sliced_copy"](source, target)
    assert len(list(replay["_fingerprints"](target))) == 4
    with pytest.raises(FileExistsError):
        replay["make_sliced_copy"](source, target)
