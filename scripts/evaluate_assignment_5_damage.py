"""Compare three D40 proposal sources on RDD2022 China MotorBike (boxes only)."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.modules.m3_segmentation import damage, twin
from twodups.modules.m3_segmentation.road import component_mask
from twodups.utils.config import REPO_ROOT, load

DATA = REPO_ROOT / "data/raw/assignment-5/rdd"
INDEX = REPO_ROOT / "configs/datasets/assignment-5-rdd.json"


def score(rows, method, threshold, iou=.50):
    tp = fp = gt = n_neg = false_frames = 0
    for row in rows:
        boxes = list(row["pits"])
        gt += len(boxes)
        pred = [b for b in row[method] if b[0] >= threshold]
        if not boxes:
            n_neg += 1
            false_frames += int(bool(pred))
        for _, x, y, x2, y2 in sorted(pred, reverse=True):
            values = []
            for a, b, w, h in boxes:
                area = max(0, min(x2,a+w)-max(x,a)) * max(0,min(y2,b+h)-max(y,b))
                values.append(area / max(1e-8, (x2-x)*(y2-y)+w*h-area))
            if max(values, default=0.) >= iou:
                boxes.pop(int(np.argmax(values)))
                tp += 1
            else:
                fp += 1
    return dict(tp=tp, fp=fp, fn=gt-tp, gt=gt, precision=tp/max(1,tp+fp), recall=tp/max(1,gt),
                f2=5*tp/max(1,4*gt+tp+fp), negative_images=n_neg, triggered=false_frames,
                negative_rate=false_frames/max(1,n_neg))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    cfg = load(REPO_ROOT / damage.CONFIG)
    c = cfg["segmentation_comparison"]
    twin.verified_bytes(REPO_ROOT/c["model"], c["sha256"])
    seg = YOLO(str(REPO_ROOT/c["model"]), task="segment")
    rdd = damage.DamageDetector(cfg["damage"])
    net = twin.TwinPredictor("large", hazard=True)
    def mask_boxes(img):
        out = seg.predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), conf=.05, imgsz=640, iou=.5,
                          device=0, half=True, verbose=False)[0].boxes
        return out.data[:, [4,0,1,2,3]].cpu().tolist()
    def shared_boxes(img):
        scores = net(cv2.resize(img, (1280,720)))[2]
        m = component_mask(scores, .50, 60, 5)
        n, idx, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        h,w = img.shape[:2]
        return [[float(scores[idx==k].max()), float(x*w/640), float(y*h/360),
                 float((x+a)*w/640), float((y+b)*h/360)]
                for k,(x,y,a,b,_) in enumerate(stats[1:],1)]
    methods = dict(rdd=rdd, yolo_seg=mask_boxes, shared=shared_boxes)
    rows = []
    elapsed = {k: [] for k in methods}
    for rec in json.loads(INDEX.read_text()):
        if rec["file"].split("/")[2] != args.split:
            continue
        name = Path(rec["file"]).name
        buf = twin.verified_bytes(DATA/name, rec["sha256"])
        img = cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
        assert list(img.shape[1::-1]) == rec["size"]
        rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        row = dict(file=name, pits=rec["pits"])
        for key,fn in methods.items():
            start = perf_counter()
            row[key] = fn(rgb)
            elapsed[key].append((perf_counter()-start)*1000)
        rows.append(row)
    summary = {}
    for k in methods:
        thresholds = [.50] if k=="shared" else [.05,.10,.15,.20,.25,.35,.50]
        table = {str(t):score(rows,k,t) for t in thresholds}
        summary[k] = dict(p50_ms=float(np.median(elapsed[k][10:])), scores=table,
                          relaxed={str(t):score(rows,k,t,.30) for t in thresholds})
        print(k, summary[k]["p50_ms"], [(t,q["tp"],q["fp"],round(q["f2"],3),q["triggered"])
                                      for t,q in table.items()])
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/(args.split+".json")).open("x") as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
