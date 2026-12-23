"""Fit a local negative-obstacle branch only. Never update the two released task heads."""
import argparse
import hashlib
import json
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from train_assignment_5 import pits, records, road_pair, REPO_ROOT, loss
from twodups.modules.m3_segmentation.twin import CONFIG, build, hazard_head
from twodups.utils.config import load


def data(split):
    values = []
    for _, rgb, masks in pits("valid" if split == "val" else split):
        gt = np.maximum.reduce(masks) if masks else np.zeros(rgb.shape[:2], np.uint8)
        values.append((cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA),
                       cv2.resize(gt, (160, 90), interpolation=cv2.INTER_NEAREST)))
    streets = [cv2.resize(road_pair(row)[0], (640, 360), interpolation=cv2.INTER_AREA)
               for row in records(split)]
    return values, streets


@torch.no_grad()
def features(net, samples):
    out = []
    for i in range(0, len(samples), 8):
        rgb = torch.from_numpy(np.stack(samples[i:i+8])).cuda().permute(0, 3, 1, 2).float()
        x = F.pad(rgb, (0, 0, 12, 12), value=114.) / 255.
        out.append(net.encoder(x)[0].half())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", required=True, choices=["medium", "large"])
    args = ap.parse_args()
    random.seed(5026)
    torch.manual_seed(5026)
    np.random.seed(5026)
    cv2.setNumThreads(1)
    cfg = load(REPO_ROOT / CONFIG)
    folder = REPO_ROOT / cfg["root"] / (args.scale + "-hazard")
    folder.mkdir(exist_ok=False)
    net = build(cfg, args.scale).eval().cuda()
    head = hazard_head(args.scale).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    potholes, streets = data("train")
    valid, unlabelled = data("val")
    x = features(net, [i for i, _ in potholes] + streets)
    y = torch.from_numpy(np.stack([g for _, g in potholes])).float().cuda()
    vx = features(net, [i for i, _ in valid] + unlabelled)
    vy = torch.from_numpy(np.stack([g for _, g in valid])).bool().cuda()
    def output(batch):
        return F.interpolate(head(batch.float()), (96, 160), mode="bilinear",
                             align_corners=False)[:, 0, 3:93]
    best = -1.
    history = []
    for epoch in range(1, 36):
        head.train()
        a, b = torch.randperm(len(y)), torch.randperm(len(streets))+len(y)
        for j in range(0, len(y), 4):
            z = output(x[torch.cat([a[j:j+4], b[3*j:3*j+12]])])
            # Weak regularization only. BDD100K has no negative-obstacle annotations.
            error = loss(z[:4], y[a[j:j+4]], 4.) + .50 * F.softplus(z[4:]).mean()
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            z = torch.cat([output(vx[i:i+8]) for i in range(0, len(vx), 8)]).sigmoid()
            pred = z[:len(vy)] >= .50
            iou = float((pred & vy).sum() / (pred | vy).sum().clamp_min(1))
            rate = float(((z[len(vy):] >= .50).sum((1, 2)) > 4).float().mean())
            criterion = iou - .3 * rate
            history.append(dict(epoch=epoch, val_iou=iou, street_trigger=rate))
            if criterion > best:
                best = criterion
                dest = folder / "head.pt"
                torch.save(head.state_dict(), dest)
                (folder / "head.yaml").write_text(yaml.safe_dump(dict(
                    scale=args.scale, epoch=epoch, encoder=cfg["variants"][args.scale]["sha256"],
                    path=str(dest.relative_to(REPO_ROOT)), sha256=hashlib.sha256(dest.read_bytes()).hexdigest())))
                print(args.scale, history[-1], flush=True)
    (folder / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
