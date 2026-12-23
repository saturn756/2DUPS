"""Build a local, batch-one TensorRT detector for the joint 720p pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.utils.config import REPO_ROOT, load
from twodups.modules.m2_detection.impl_yolo11 import YOLO11Detector


def build(dest: Path, precision: str) -> None:
    import torch
    import onnx
    import tensorrt as trt
    from ultralytics import YOLO

    config = load(REPO_ROOT / "configs/m2_detection_bdd100k_yolo11s.yaml")
    params = config["params"]["detection"]
    checkpoint = YOLO11Detector(config, config_ref="build")._local_checkpoint()
    if not torch.cuda.is_available() or trt.__version__.split(".")[0] != "10":
        raise RuntimeError("Use TensorRT 10 and the target CUDA device")
    # 1280x720 resized to width 960, then letterboxed to the next stride of 32.
    height, width = 544, 960
    net = YOLO(str(checkpoint)).model.cpu().float().eval().fuse(verbose=False)
    head = net.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    tensor = torch.zeros(1, 3, height, width)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp) / "model.onnx"
        net(tensor)
        torch.onnx.export(net, tensor, str(path), input_names=["images"], output_names=["output0"],
                          opset_version=17, dynamo=False)
        onnx.checker.check_model(str(path))
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(path.read_bytes()):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        cfg.builder_optimization_level = 2
        cfg.clear_flag(trt.BuilderFlag.TF32)
        if precision == "fp16":
            cfg.set_flag(trt.BuilderFlag.FP16)
        plan = builder.build_serialized_network(network, cfg)
        if plan is None:
            raise RuntimeError("TensorRT build failed")
    metadata = dict(stride=32, task="detect", batch=1, imgsz=[height, width], names=net.names,
                    args={"nms": False, "dynamic": False}, precision=precision,
                    checkpoint_sha256=params["checkpoint_sha256"], tensorrt=trt.__version__,
                    gpu=torch.cuda.get_device_name(0))
    meta = json.dumps(metadata).encode("utf-8")
    dest.mkdir(parents=True, exist_ok=False)
    engine = dest / "yolo11s.engine"
    with engine.open("xb") as f:
        f.write(len(meta).to_bytes(4, "little"))
        f.write(meta)
        f.write(plan)
    params.update(input_size=960, checkpoint_path=engine.relative_to(REPO_ROOT).as_posix(),
                  checkpoint_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),
                  engine_precision=precision)
    (dest / "detector.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                       encoding="utf-8")
    print((dest / "detector.yaml").relative_to(REPO_ROOT), params["checkpoint_sha256"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True, help="New directory under checkpoints/")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    args = ap.parse_args()
    destination = (REPO_ROOT / args.output).resolve()
    if not destination.is_relative_to(REPO_ROOT / "checkpoints") or destination.exists():
        ap.error("use a new directory under checkpoints/")
    build(destination, args.precision)
