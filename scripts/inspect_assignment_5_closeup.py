"""Close-up still photographs only. Do not infer a safe driving corridor from a patch of pavement."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from train_assignment_5 import pits, REPO_ROOT
from evaluate_assignment_5 import confusion, segmentation
from twodups.modules.m3_segmentation import damage, road, twin
from twodups.utils.config import load


def inspect(image, model):
    # Close-up inputs have no reliable camera horizon. Unobserved surface stays unknown.
    rgb = np.ascontiguousarray(image)
    h,w = rgb.shape[:2]
    pred = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=640, conf=.25,
                         iou=.5, retina_masks=True, verbose=False)[0]
    core = np.zeros((h,w),np.uint8)
    if pred.masks is not None:
        core = pred.masks.data.amax(0).cpu().numpy().astype(np.uint8)
        if core.shape != (h,w):
            raise ValueError("Unaligned close-up mask")
    expanded = cv2.dilate(core, np.ones((11,11),np.uint8))
    labels = np.where(expanded, road.PIT, road.UNKNOWN).astype(np.uint8)
    return core, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",choices=("valid","test"))
    mode.add_argument("--image",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    from ultralytics import YOLO
    cfg = load(REPO_ROOT/damage.CONFIG)["segmentation_comparison"]
    twin.verified_bytes(REPO_ROOT/cfg["model"],cfg["sha256"])
    model = YOLO(str(REPO_ROOT/cfg["model"]),task="segment")
    args.output.mkdir(exist_ok=False,parents=True)
    if args.image:
        raw = cv2.imread(str(args.image))
        if raw is None:
            raise ValueError("Unreadable image")
        data = [(args.image.name,cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),None)]
    else:
        data = pits(args.split)
    rows = []
    for i,(name,rgb,truths) in enumerate(data,1):
        core, labels = inspect(rgb,model)
        bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        left = bgr.copy()
        road.tint_road(bgr,labels)
        rec = dict(file=name, warning_pixels=int((labels==road.PIT).sum()),
                   free_pixels=int((labels==road.FREE).sum()))
        if truths is not None:
            gt = np.maximum.reduce(truths) if truths else np.zeros_like(core)
            rec.update(core=confusion(core,gt), expanded=confusion(labels==road.PIT,gt))
            left[gt>0] = left[gt>0]*.5 + np.array([20,95,116])
        if not cv2.imwrite(str(args.output/f"mask-{i:02d}.png"),labels):
            raise OSError("Cannot write labels")
        if not cv2.imwrite(str(args.output/f"inspection-{i:02d}.jpg"),np.hstack([left,bgr])):
            raise OSError("Cannot write panel")
        rows.append(rec)
    result = {k:segmentation(np.sum([r[k] for r in rows],axis=0)) for k in
              (["core","expanded"] if args.split else [])}
    print(result)
    (args.output/"inspection.json").write_text(json.dumps(dict(metrics=result,rows=rows),indent=2))


if __name__ == "__main__":
    main()
