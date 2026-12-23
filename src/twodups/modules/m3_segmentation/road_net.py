"""Assignment 5. Cityscapes SegFormer-B0 with a second, independent hazard logit."""
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...utils.config import REPO_ROOT

INIT = REPO_ROOT / "checkpoints/assignment-5/cityscapes"
CONFIG_SHA = "649ba4afbaa11ee730b14ad5e31bd50f2e2d5be661a291e31a91512510dba8d9"
INIT_SHA = "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c"


def verified(path, sha):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Wrong SHA-256 for {path}")
    return path


class RoadNet(nn.Module):
    """Combine the original nineteen logits into road vs rest and add a pothole head."""
    def __init__(self, *, initial=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        config = SegformerConfig.from_json_file(verified(INIT / "config.json", CONFIG_SHA))
        self.net = SegformerForSemanticSegmentation(config)
        if initial:
            state = torch.load(verified(INIT / "pytorch_model.bin", INIT_SHA),
                               weights_only=True, map_location="cpu")
            self.net.load_state_dict(state, strict=True)
        old = self.net.decode_head.classifier
        head = nn.Conv2d(old.in_channels, 20, 1)
        with torch.no_grad():
            head.weight[:19].copy_(old.weight)
            head.bias[:19].copy_(old.bias)
            head.weight[19:].zero_()
            head.bias[19:].fill_(-4.)
        self.net.decode_head.classifier = head
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, x):
        # NHWC uint8 RGB, model input always uses the selected I3 pixels.
        x = (x.permute(0, 3, 1, 2).float() / 255. - self.mean) / self.std
        z = self.net(x.contiguous()).logits.float()
        return torch.stack((z[:, 0] - torch.logsumexp(z[:, 1:19], dim=1), z[:, 19]), dim=1)


class RoadPredictor:
    def __init__(self, cfg, *, device="cuda:0", baseline=False, capture=False):
        self.size = tuple(cfg["size"])
        self.device = torch.device(device)
        self.model = RoadNet(initial=baseline)
        if not baseline:
            path = verified(REPO_ROOT / cfg["checkpoint"], cfg["sha256"])
            self.model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.model.eval().to(self.device)
        self.graph = None
        if capture:
            self.capture()

    def _infer(self, x):
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            logits = self.model(x)
        return F.interpolate(logits, size=self.size[::-1], mode="bilinear",
                             align_corners=False)[0].sigmoid()

    @torch.inference_mode()
    def capture(self):
        if self.device.type != "cuda":
            raise ValueError("Road CUDA Graph requires CUDA")
        with torch.cuda.device(self.device):
            self.buf = torch.zeros((1, *self.size[::-1], 3), device=self.device, dtype=torch.uint8)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._infer(self.buf)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.out = self._infer(self.buf)

    @torch.inference_mode()
    def __call__(self, rgb):
        resized = cv2.resize(rgb, self.size, interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).unsqueeze(0)
        if self.graph is None:
            out = self._infer(tensor.to(self.device))
        else:
            self.buf.copy_(tensor)
            self.graph.replay()
            out = self.out
        return out.cpu().numpy()
