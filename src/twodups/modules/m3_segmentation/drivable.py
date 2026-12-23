"""YOLOPv2 drivable-area branch. Keep existing M2 and Assignment 4 lane outputs."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .road_net import verified
from ...utils.config import REPO_ROOT


class Drivable:
    def __init__(self, cfg, device="cuda:0", capture=False):
        self.device = torch.device(device)
        self.width = cfg["width"]
        self.height = self.width * 9 // 16
        self.padding = (-self.height % 32) // 2
        if self.width % 32 or self.width <= 0:
            raise ValueError("Specify a positive multiple of 32")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        path = verified(REPO_ROOT / cfg["checkpoint"], cfg["sha256"])
        self.model = torch.jit.load(str(path), map_location=self.device).eval().to(dtype=self.dtype)
        self.graph = None
        if capture:
            self.capture()

    def predict(self, x):
        x = x.permute(2, 0, 1)[None].contiguous().to(dtype=self.dtype) / 255.
        p = self.padding
        x = F.pad(x, (0, 0, p, p), value=114 / 255.) if p else x
        _, area, _ = self.model(x)
        area = area[0, :, p:p+self.height, :].float()
        # The released trace applies sigmoid to each channel. Argmax is the official decision.
        return area[1] / (area[0] + area[1]).clamp_min(1e-6)

    @torch.inference_mode()
    def capture(self):
        if self.device.type != "cuda":
            raise ValueError("Drivable CUDA Graph requires CUDA")
        with torch.cuda.device(self.device):
            self.buf = torch.zeros((self.height, self.width, 3), device=self.device, dtype=torch.uint8)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self.predict(self.buf)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.out = self.predict(self.buf)

    @torch.inference_mode()
    def __call__(self, rgb):
        if rgb.shape[:2] != (720, 1280):
            raise ValueError("Driving camera profile requires a 1280x720 source")
        x = torch.from_numpy(cv2.resize(rgb, (self.width, self.height)))
        if self.graph is None:
            out = self.predict(x.to(self.device))
        else:
            self.buf.copy_(x)
            self.graph.replay()
            out = self.out
        return out.cpu().numpy()
