"""Compare raw drivable masks at fixed thresholds on held-out validation and domestic views."""
from pathlib import Path
import time
import json

import av
import cv2
import numpy as np

from train_assignment_5 import records, road_pair, REPO_ROOT
from evaluate_assignment_5 import segmentation, confusion, scale
from twodups.modules.m3_segmentation.drivable import Drivable
from twodups.modules.m3_segmentation.road_net import RoadPredictor
from twodups.utils.config import load


def compare():
    out = REPO_ROOT / "outputs/road-audit"
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    cfg = load(REPO_ROOT / "configs/assignment_5_drivable.yaml")
    b0 = load(REPO_ROOT / load(REPO_ROOT / "configs/assignment_5.yaml")["model"])
    tests = [road_pair(row) for row in records("val")]
    panels = {}
    ids = "urban coach passing cross jq249 jq264 jq267 jq309 dj12304 dj13708 dj14948 dj16722"
    for sid in ids.split():
        dataset = "cn-roads" if sid[:2] in ("dj", "jq") else "cn-extra30"
        with av.open(str(REPO_ROOT / f"data/processed/{dataset}/{sid}.mp4")) as stream:
            for index, frame in enumerate(stream.decode(video=0)):
                if index in (47, 90, 185):
                    panels[f"{sid}-{index}"] = [frame.to_ndarray(format="rgb24")]
                if index == 185:
                    break
    results = {}
    names = ["source"]
    for key, init, kw in (("B0 384", RoadPredictor, b0), ("B0 768", RoadPredictor, dict(b0, size=[768, 448])),
                          ("YOLOPv2 640", Drivable, cfg), ("YOLOPv2 960", Drivable, dict(cfg, width=960)),
                          ("YOLOPv2 1280", Drivable, dict(cfg, width=1280))):
        model = init(kw, capture=True)
        def mask(rgb):
            scores = model(rgb)
            return scale((scores[0] if scores.ndim == 3 else scores) > .5, (1280, 720))
        names.append(key)
        counts, times = [], []
        for rgb, gt in tests:
            start = time.perf_counter()
            pred = mask(rgb)
            times.append(time.perf_counter()-start)
            counts.append(confusion(pred, gt))
        results[key] = dict(**segmentation(np.sum(counts, axis=0)), median_ms=np.median(times[3:])*1000)
        print(key, results[key], flush=True)
        for v in panels.values():
            m = mask(v[0])
            pic = v[0].copy()
            tinted = cv2.addWeighted(pic, .5, np.full_like(pic, (10, 198, 240)), .5, 0)
            cv2.copyTo(tinted, m, pic)
            v.append(pic)
        del model
    for sid, pics in panels.items():
        items = []
        for rgb, label in zip(pics, names):
            tile = cv2.cvtColor(cv2.resize(rgb, (608, 342), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
            cv2.rectangle(tile, (0, 0), (608, 30), (33, 29, 21), -1)
            cv2.putText(tile, label + "    /    " + sid, (10, 21), 0, .55, (255, 244, 229), 1, cv2.LINE_AA)
            items.append(tile)
        cv2.imwrite(str(out / (sid + ".jpg")), np.vstack([np.hstack(items[i:i+2]) for i in (0, 2, 4)]))
    (out / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    compare()
