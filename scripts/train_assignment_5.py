"""Adapt the Cityscapes segmentation decoder on road and hazard masks."""
import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.modules.m3_segmentation.road_net import RoadNet, verified
from twodups.utils.config import REPO_ROOT

DATA = REPO_ROOT / "data/raw/assignment-5"
SIZE = (384, 224)


def records(split):
    return [row for row in json.loads((DATA / "index.json").read_text()) if row["split"] == split]


def road_pair(row):
    path = DATA / row["id"]
    image = cv2.imread(str(verified(path.with_suffix(".jpg"), row["image_sha256"])))
    mask = cv2.imread(str(verified(path.with_suffix(".png"), row["mask_sha256"])), 0)
    if mask.shape != image.shape[:2] or mask.max() > 2:
        raise ValueError(row["id"])
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (mask < 2).astype(np.uint8)


def pits(split):
    with zipfile.ZipFile(DATA / (split + ".zip")) as archive:
        labels = json.loads(archive.read("_annotations.coco.json"))
        for row in labels["images"]:
            image = cv2.imdecode(np.frombuffer(archive.read(row["file_name"]), np.uint8), 1)
            if image.shape[:2] != (row["height"], row["width"]):
                raise ValueError("Pothole image mismatch")
            masks = []
            for item in labels["annotations"]:
                if item["image_id"] == row["id"]:
                    mask = np.zeros(image.shape[:2], np.uint8)
                    cv2.fillPoly(mask, [np.array(p).reshape(-1, 2).round().astype(np.int32)
                                        for p in item["segmentation"]], 1)
                    masks.append(mask)
            yield row["file_name"], cv2.cvtColor(image, cv2.COLOR_BGR2RGB), masks


def load_split(split):
    def resize(image, label):
        return (cv2.resize(image, SIZE), cv2.resize(label, SIZE, interpolation=cv2.INTER_NEAREST))
    roads = [resize(*road_pair(row)) for row in records(split)]
    hazards = [resize(img, np.maximum.reduce(masks) if masks else np.zeros(img.shape[:2], np.uint8))
               for _, img, masks in pits("valid" if split == "val" else split)]
    return roads, hazards


def batch(rows, device, augment=False):
    x, y = (np.stack(v) for v in zip(*rows))
    if augment:
        flip = np.random.rand(len(x)) < .5
        x[flip], y[flip] = x[flip, :, ::-1], y[flip, :, ::-1]
        x = np.clip(x * np.random.uniform(.65, 1.22, (len(x), 1, 1, 1)), 0, 255).astype(np.uint8)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).float().to(device)


def loss(logit, truth, weight):
    p = logit.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logit, truth, pos_weight=logit.new_tensor(weight))
    dice = 1 - (2 * (p * truth).sum() + 1) / (p.sum() + truth.sum() + 1)
    return bce + dice


@torch.inference_mode()
def validation(net, val, device):
    net.eval()
    scores = []
    for i, data in enumerate(val):
        preds, labels = [], []
        for j in range(0, len(data), 8):
            x, y = batch(data[j:j + 8], device)
            z = F.interpolate(net(x), y.shape[-2:], mode="bilinear", align_corners=False)
            preds.append(z[:, i].sigmoid() >= (.5 if i == 0 else .35))
            labels.append(y.bool())
        a, b = torch.cat(preds), torch.cat(labels)
        scores.append(float((a & b).sum() / (a | b).sum().clamp_min(1)))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="checkpoints/assignment-5/adapted")
    args = parser.parse_args()
    out = (REPO_ROOT / args.output).resolve()
    if not out.is_relative_to(REPO_ROOT / "checkpoints") or args.epochs < 1:
        parser.error("Choose a new checkpoints subdirectory and positive epochs")
    out.mkdir(exist_ok=False, parents=True)
    seed = 5026
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    roads, hazards = load_split("train")
    val = load_split("val")
    net = RoadNet().to(args.device)
    net.net.segformer.requires_grad_(False)
    head = net.net.decode_head
    opt = torch.optim.AdamW([{"params": [p for n, p in head.named_parameters()
                                         if not n.startswith("classifier")], "lr": .00035},
                             {"params": head.classifier.parameters(), "lr": .002}], weight_decay=.01)
    history = [{"epoch": 0, "val_iou": validation(net, val, args.device)}]
    print(history[0], flush=True)
    best = -1
    path = out / "road.pt"
    for epoch in range(1, args.epochs + 1):
        net.eval()
        head.train()
        # Retain the pretrained running statistics across the two domains.
        head.batch_norm.eval()
        random.shuffle(roads)
        random.shuffle(hazards)
        losses = []
        for i in range(0, len(roads), 6):
            x, y = batch(roads[i:i + 6] + hazards[i//3:i//3 + 2], args.device, True)
            opt.zero_grad(set_to_none=True)
            z = F.interpolate(net(x), y.shape[-2:], mode="bilinear", align_corners=False)
            # Only pothole images supervise positive holes. Weak regularization on normal streets.
            total = (loss(z[:6, 0], y[:6], 1.) + .5 * loss(z[6:, 1], y[6:], 5.)
                     + .20 * F.softplus(z[:6, 1]).mean())
            total.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
            opt.step()
            losses.append(total.item())
        quality = validation(net, val, args.device)
        score = quality[0] + .25 * quality[1]
        history.append(dict(epoch=epoch, loss=np.mean(losses), val_iou=quality, score=score))
        if score > best:
            best = score
            torch.save(net.state_dict(), path)
            (out / "road.yaml").write_text(yaml.safe_dump(dict(
                size=list(SIZE), checkpoint=str(path.relative_to(REPO_ROOT)), epoch=epoch,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(history[-1], flush=True)


if __name__ == "__main__":
    main()
