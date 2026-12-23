"""Audit the released D40 guard against fixed I5 detections and independent masks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from train_assignment_5 import records, road_pair, pits, REPO_ROOT
from evaluate_assignment_5 import confusion, segmentation, scale, NAMES
from twodups.modules.m3_segmentation import damage, road, twin
from twodups.utils.config import load


def boxes(row):
    return [dict(score=.25,class_ref=NAMES[c],bbox=dict(x1=x,y1=y,x2=u,y2=v))
            for c,x,y,u,v in row["boxes"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline",type=Path,default=Path("outputs/twin-eval/test/records.json"))
    ap.add_argument("--output",type=Path,default=Path("outputs/h5-static"))
    args = ap.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    cv2.setNumThreads(2)
    guard = load(REPO_ROOT / damage.CONFIG)
    cfg = dict(load(REPO_ROOT / road.CONFIG), **load(REPO_ROOT / twin.CONFIG)["fusion"])
    cfg["guard"] = dict(guard,unstructured=False)
    detector = damage.DamageDetector(guard["damage"])
    model = twin.TwinPredictor("large",capture=True)
    prev = {r["id"]: r for r in json.loads(args.baseline.read_text())}
    rows = []
    for row in records("test"):
        rgb, gt = road_pair(row)
        sid = row["id"]
        det = boxes(prev[sid])
        scores = model(rgb)[:1]
        d40 = detector(rgb)
        a,_ = road.fuse(scores,det,(1280,720),cfg)
        b,stats = road.fuse(scores,det,(1280,720),cfg,damage_boxes=d40)
        if np.any((b == road.FREE) & (a != road.FREE)):
            raise AssertionError("D40 added road")
        counts = {}
        for key,pred in [("before",a),("after",b)]:
            counts[key] = confusion(scale(pred==road.FREE,(1280,720)),gt)
        rows.append(dict(id=sid,counts=counts,boxes=d40,reasons=stats["reasons"],
                         identical=counts["before"]==prev[sid]["counts"]["fused"]))
    result = {k:segmentation(np.sum([r["counts"][k] for r in rows],axis=0))
              for k in ["before","after"]}
    result.update(matches=sum(r["identical"] for r in rows),
                  alert_images=sum("pit" in r["reasons"] for r in rows),
                  caution_images=sum("possible_damage" in r["reasons"] for r in rows))
    hazard = []
    for i,(name,rgb,masks) in enumerate(pits("test"),1):
        size = rgb.shape[1],rgb.shape[0]
        gt = np.maximum.reduce(masks).astype(bool)
        scores = model(cv2.resize(rgb,(1280,720)))[:1]
        d40 = detector(rgb)
        before,_ = road.fuse(scores,[],size,cfg)
        after,stats = road.fuse(scores,[],size,cfg,damage_boxes=d40)
        a,b = [scale(m,size) for m in (before,after)]
        hazard.append(dict(file=name,gt=int(gt.sum()),before=int(((a==road.FREE)&gt).sum()),
                           after=int(((b==road.FREE)&gt).sum()),alerts=int(((b==road.PIT)&gt).sum()),
                           reasons=stats["reasons"],boxes=d40))
        raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        label = raw.copy()
        label[gt] = label[gt]*.5 + np.array([20,95,116])
        left,right = raw.copy(),raw.copy()
        road.tint_road(left,a)
        road.tint_road(right,b)
        if not cv2.imwrite(str(args.output/f"pit-{i:02d}.jpg"),np.hstack([label,left,right])):
            raise OSError("Image write failed")
    result["pit_pixels"] = {key:sum(v[key] for v in hazard) for key in ("gt","before","after","alerts")}
    print(result)
    (args.output/"guard.json").write_text(json.dumps(dict(metrics=result, bdd=rows, pits=hazard),
                                                    indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
