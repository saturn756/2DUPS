"""One-frame D40 pothole boxes. Grid coordinates are never carried across frames."""
import cv2
import numpy as np

from ...utils.config import REPO_ROOT
from .twin import verified_bytes

CONFIG = "configs/assignment_5_guard.yaml"


def decode(raw, shape, scale, offset, cfg):
    """Undo letterboxing and retain class 3 (D40) only, in source xyxy pixels."""
    h, w = shape
    if raw.ndim != 2 or raw.shape[1] != 8 or not np.isfinite(raw).all():
        raise ValueError("Invalid RDD output")
    use = (raw[:, 7] >= cfg["floor"]) & (raw[:, 4:].argmax(axis=1) == 3)
    p = raw[use]
    if len(p) == 0:
        return []
    lo = (p[:, :2] - p[:, 2:4] * .5 - offset) / scale
    hi = (p[:, :2] + p[:, 2:4] * .5 - offset) / scale
    lo = np.clip(lo, 0, [w, h])
    hi = np.clip(hi, 0, [w, h])
    keep = np.all(hi > lo, axis=1)
    lo, hi, scores = lo[keep], hi[keep], p[keep, 7]
    if not len(scores):
        return []
    ids = cv2.dnn.NMSBoxes(np.column_stack((lo, hi-lo)).tolist(), scores.tolist(),
                           0., cfg["nms_iou"])
    return [[float(scores[i]), *lo[i].tolist(), *hi[i].tolist()]
            for i in np.asarray(ids).ravel()]


class DamageDetector:
    def __init__(self, cfg, device="cuda:0", capture=False):
        import torch
        from safetensors.torch import load
        from ultralytics.nn.tasks import DetectionModel, yaml_model_load

        self.torch = torch
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        spec = yaml_model_load("yolov8n.yaml")
        spec["nc"] = 4
        net = DetectionModel(spec, verbose=False)
        net.load_state_dict(load(verified_bytes(REPO_ROOT / cfg["model"], cfg["sha256"])), strict=True)
        with torch.no_grad():
            self.net = net.float().eval().fuse(verbose=False).to(self.device, dtype=self.dtype)
        self.graph = None
        if capture:
            if self.device.type != "cuda":
                raise ValueError("RDD capture requires CUDA")
            with torch.cuda.device(self.device), torch.inference_mode():
                self.buf = torch.zeros((384, 640, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self.forward(self.buf)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.result = self.forward(self.buf)

    def forward(self, buf):
        x = buf.permute(2, 0, 1)[None].contiguous().to(self.dtype) / 255.
        return self.net(x)[0][0].T.float()

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected RGB data")
        scale = self.cfg["input"] / max(w, h)
        x, y = round(w * scale), round(h * scale)
        dw, dh = (-x) % 32, (-y) % 32
        data = cv2.copyMakeBorder(cv2.resize(rgb, (x, y)), dh//2, dh-dh//2, dw//2, dw-dw//2,
                                  cv2.BORDER_CONSTANT, value=(114, 114, 114))
        with self.torch.inference_mode():
            inp = self.torch.from_numpy(data)
            if self.graph is None:
                result = self.forward(inp.to(self.device))
            else:
                if inp.shape != self.buf.shape:
                    raise ValueError("Unexpected RDD CUDA Graph input size")
                self.buf.copy_(inp)
                self.graph.replay()
                result = self.result
            output = result.cpu().numpy()
        return decode(output, (h, w), scale, [dw//2, dh//2], self.cfg)
