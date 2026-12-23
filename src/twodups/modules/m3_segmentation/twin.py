"""TwinLiteNet+ on the selected 720p I3 image. Both heads share a single forward pass."""
import hashlib
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np

from ...utils.config import REPO_ROOT, load

CONFIG = "configs/assignment_5_twin.yaml"


def verified_bytes(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"TwinLiteNet+ checksum mismatch: {path}")
    return payload


def build(cfg, scale):
    import io
    import torch

    folder = REPO_ROOT / cfg["root"]
    # Isolate the upstream absolute 'model' import from the other perception models.
    config = ModuleType("twin_config")
    net = ModuleType("twin_net")
    for name, module in (("model/config.py", config), ("model/model.py", net)):
        src = verified_bytes(folder / name, cfg["files"][name]).decode("utf-8")
        if module is net:
            net.cfg = config
            src = src.replace("from model import config as cfg", "")
        exec(compile(src, str(folder / name), "exec"), module.__dict__)
    model = net.TwinLiteNetPlus(SimpleNamespace(config=scale))
    row = cfg["variants"][scale]
    weights = verified_bytes(folder / row["file"], row["sha256"])
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def hazard_head(scale):
    from torch import nn
    return nn.Sequential(
        nn.Conv2d({"medium": 64, "large": 128}[scale], 48, 1, bias=False),
        nn.BatchNorm2d(48), nn.SiLU(),
        nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
        nn.Conv2d(48, 24, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
        nn.Conv2d(24, 1, 1))


class TwinPredictor:
    def __init__(self, scale, device="auto", capture=False, hazard=False):
        import torch
        self.torch = torch
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.cfg = load(REPO_ROOT / CONFIG)
        self.model = build(self.cfg, scale).to(self.device, dtype=self.dtype)
        self.hazard = None
        if hazard:
            import io
            manifest = load(REPO_ROOT / self.cfg["root"] / f"{scale}-hazard/head.yaml")
            if (manifest["scale"] != scale or
                    manifest["encoder"] != self.cfg["variants"][scale]["sha256"]):
                raise ValueError("Wrong hazard head for this TwinLiteNet+ encoder")
            data = verified_bytes(REPO_ROOT / manifest["path"], manifest["sha256"])
            self.hazard = hazard_head(scale)
            self.hazard.load_state_dict(torch.load(io.BytesIO(data), weights_only=True, map_location="cpu"))
            self.hazard.eval().to(self.device, dtype=self.dtype)
        self.graph = None
        if capture:
            if self.device.type != "cuda":
                raise ValueError("TwinLiteNet+ graph requires CUDA")
            with torch.cuda.device(self.device), torch.inference_mode():
                self.buffer = torch.zeros((360, 640, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self.forward(self.buffer)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.forward(self.buffer)

    def forward(self, buf):
        x = buf.permute(2, 0, 1)[None].contiguous().to(self.dtype)
        x = self.torch.nn.functional.pad(x, (0, 0, 12, 12), value=114.) / 255.
        m = self.model
        encoded, p1, p2 = m.encoder(x)
        features = m.conv_caam(m.caam(encoded))
        da = m.out_da(m.up_2_da(m.up_1_da(features, p2), p1))
        ll = m.out_ll(m.up_2_ll(m.up_1_ll(features, p2), p1))
        logits = self.torch.cat((da, ll), 0)[:, :, 12:372].float()
        maps = (logits[:, 1] - logits[:, 0]).sigmoid()
        if self.hazard is not None:
            risk = self.torch.nn.functional.interpolate(self.hazard(encoded).float(),
                (384, 640), mode="bilinear", align_corners=False)[0, :, 12:372].sigmoid()
            maps = self.torch.cat((maps, risk))
        return maps

    def __call__(self, rgb):
        if rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
            raise ValueError("TwinLiteNet+ needs an aligned 720p RGB image")
        with self.torch.inference_mode():
            x = self.torch.from_numpy(cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA))
            if self.graph is None:
                out = self.forward(x.to(self.device))
            else:
                self.buffer.copy_(x)
                self.graph.replay()
                out = self.output
            scores = out.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite TwinLiteNet+ output")
        return scores


def lane_curves(prob, cfg):
    """Link stripe centres bottom-up. Fit only within current-frame support."""
    h, w = prob.shape
    step = 3
    mask = prob[h-2:int(.30*h):-step] >= cfg["lane_threshold"]
    # Extract all binary runs in one pass, including those touching the frame edge.
    rr, xx = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    starts, ends = xx[::2], xx[1::2]
    keep = (ends - starts >= 2) & (ends - starts <= 36)
    stripes = zip((h-2-rr[::2][keep]*step).tolist(),
                  ((starts[keep]+ends[keep]-1)*.5).tolist())
    paths = []
    for y, x in stripes:
        best, match = 1., None
        for p in paths:
            last_y, last_x = p[-1]
            gap = last_y - y
            if gap <= 0 or gap > cfg["max_gap"]:
                continue
            if len(p) == 1:
                err = abs(x-last_x) / 12 if gap == step else 2
            else:
                y1, x1 = p[-min(len(p), 7)]
                slope = (last_x-x1)/(last_y-y1)
                err = abs(x-last_x+slope*gap)/(6+.36*gap) + .007*gap
            if err < best:
                best, match = err, p
        if match is not None:
            match.append((y, x))
        elif len(paths) < 72:
            paths.append([(y, x)])
    curves = []
    for p in paths:
        span = p[0][0] - p[-1][0]
        if len(p) < 9 or span < cfg["min_span"] or p[0][0] < .54*h:
            continue
        ys, xs = np.asarray(p, np.float64).T
        if abs(xs[0] - xs[-1]) > 3.6*span:
            continue
        u = (ys-ys.mean())/span
        design = np.column_stack((np.ones_like(u), u, u*u))[:, :3 if span >= 65 else 2]
        coef = np.linalg.lstsq(design, xs, rcond=None)[0]
        fit = design @ coef
        residual = float(np.mean(np.abs(xs-fit)))
        if residual > 4.5 or (len(coef) == 3 and abs(coef[2]) > .95*span):
            continue
        pts = np.column_stack((np.clip(fit, 0, w-1), ys))[::-1] * 2 + .5
        score = float(prob[ys.astype(int), np.rint(xs).astype(int)].mean())
        curves.append(dict(lane_id=f"twin_{len(curves)}", points=pts, score=score))
    return curves
