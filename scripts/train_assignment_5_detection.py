"""Adapt a pinned YOLO11s detection head. Preserve the full ten-class schema for video."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import yaml

from prepare_assignment_5 import ROOT, DATA, CLASSES, digest
from train_assignment_5 import records

os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO
from twodups.modules.m2_detection.impl_yolo11 import YOLO11Detector


def prepare(directory):
    original = DATA / "samples.json"
    if digest(original) != "1e8853904e2926c434557bb90a36b1638ac03ebb77adfc21f04d821a6a998a09":
        raise ValueError("Wrong BDD annotations")
    rows = {Path(x["filepath"]).stem: x for x in json.loads(original.read_text())["samples"]}
    lookup = CLASSES + ["traffic light", "traffic sign"]
    for split in ["train", "val"]:
        images, labels = [directory / s / split for s in ("images", "labels")]
        for folder in [images, labels]:
            folder.mkdir(parents=True, exist_ok=True)
        for record in records(split):
            key = record["id"]
            source = DATA / (key + ".jpg")
            if digest(source) != record["image_sha256"]:
                raise ValueError(key)
            shutil.copyfile(source, images / source.name)
            lines = []
            for obj in rows[key]["detections"]["detections"]:
                if obj["label"] not in lookup:
                    continue
                x, y, w, h = obj["bounding_box"]
                x0, y0, x1, y1 = max(0, x), max(0, y), min(1, x + w), min(1, y + h)
                if x0 < x1 and y0 < y1:
                    lines.append(f"{lookup.index(obj['label'])} {(x0+x1)/2} {(y0+y1)/2} {x1-x0} {y1-y0}")
            (labels / (key + ".txt")).write_text("\n".join(lines))
    path = directory / "objects.yaml"
    path.write_text(yaml.safe_dump(dict(path=str(directory), train="images/train", val="images/val",
                                          names=["person", "rider", "car", "truck", "bus", "train",
                                                 "motor", "bike", "traffic light", "traffic sign"])))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--name", default="det-tune")
    args = parser.parse_args()
    if not args.name.isidentifier() and not args.name.replace("-", "_").isidentifier():
        parser.error("use a short name")
    output = ROOT / "checkpoints/assignment-5" / args.name
    if output.exists():
        raise FileExistsError(output)
    cfg = yaml.safe_load((ROOT / "configs/m2_detection_bdd100k_yolo11s.yaml").read_text())
    data = prepare(ROOT / "data/processed/assignment-5")
    model = YOLO(str(YOLO11Detector(cfg)._local_checkpoint()))
    model.train(data=str(data), project=str(output.parent), name=args.name, epochs=args.epochs,
                device=0, workers=0, batch=4, imgsz=640, optimizer="AdamW", lr0=.00015,
                freeze=23, amp=False, plots=False, mosaic=0., seed=5026, exist_ok=False,
                close_mosaic=0, warmup_epochs=.5, save=True, verbose=False)
    weight = output / "weights/best.pt"
    cfg["params"]["detection"].update(checkpoint_path=str(weight.relative_to(ROOT)),
                                       checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
    (output / "detector.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
