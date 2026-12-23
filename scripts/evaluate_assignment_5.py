"""Audit the two Assignment 5 heads on the fixed holdout, with optional target engine."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.contracts import Status, to_wire
from twodups.modules.m2_detection.impl_yolo11 import YOLO11Detector
from twodups.modules.m3_segmentation.road import (
    CONFIG, BLOCKED, FREE, PIT, component_mask, free_candidate, fuse, tint_road,
)
from twodups.utils.config import REPO_ROOT, load

NAMES = ("person", "rider", "car", "truck", "bus", "train", "motor", "bike")
THRESHOLDS = (.3, .5, .7, .85)


def ratio(a, b):
    return float(a / b) if b else 0.


def confusion(pred, gt):
    gt, pred = gt.astype(bool), pred.astype(bool)
    return np.bincount((gt.astype(np.uint8) * 2 + pred).ravel(), minlength=4).tolist()


def segmentation(counts):
    tn, fp, fn, tp = map(int, counts)
    road = ratio(tp, fp + fn + tp)
    return dict(acc=ratio(tn + tp, tn + fp + fn + tp), road_iou=road,
                miou=(road + ratio(tn, tn + fp + fn)) / 2, dice=ratio(2*tp, 2*tp + fp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                fpr=ratio(fp, fp + tn), tp=tp, fp=fp, tn=tn, fn=fn)


def matches(preds, gt):
    """Each prediction is [class, score, x1, y1, x2, y2]. GT omits score."""
    unmatched = set(range(len(gt)))
    found, accepted = [], set()
    for cid, score, x, y, r, b in sorted(preds, key=lambda a: -a[1]):
        best, choice = 0., None
        for i in sorted(unmatched):
            label, a, d, e, f = gt[i]
            if cid != label:
                continue
            inter = max(0, min(e, r) - max(a, x)) * max(0, min(f, b) - max(d, y))
            iou = ratio(inter, (r-x)*(b-y) + (e-a)*(f-d) - inter)
            if iou > best:
                best, choice = iou, i
        hit = best >= .5
        if hit:
            unmatched.remove(choice)
            if score >= .25:
                accepted.add(choice)
        found.append((cid, score, hit))
    return found, [g for i, g in enumerate(gt) if i not in accepted]


def detection(rows, key):
    totals = Counter(g[0] for row in rows for g in row["gt"])
    groups = defaultdict(list)
    for row in rows:
        for cid, score, hit in row["matches"][key]:
            groups[cid].append((score, hit))
    result = {}
    tp = n = 0
    aps = []
    for cid, name in enumerate(NAMES):
        group = sorted(groups[cid], key=lambda a: -a[0])
        present = sum(score >= .25 for score, _ in group)
        t = sum(hit for _, hit in group[:present])
        tp += t
        n += present
        ap = None
        if totals[cid]:
            hits = np.cumsum([hit for _, hit in group])
            recall = hits / totals[cid]
            precision = hits / np.arange(1, len(group)+1)
            envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.]
            ap = float(envelope[np.searchsorted(recall, np.linspace(0, 1, 101))].mean())
            aps.append(ap)
        result[name] = dict(gt=totals[cid], predicted=present, tp=t, ap50=ap)
    truth = sum(totals.values())
    return dict(gt=truth, predicted=n, tp=tp, precision=ratio(tp, n), recall=ratio(tp, truth),
                map50=ratio(sum(aps), len(aps)), classes=result)


def summarize(rows, det_keys):
    metrics = {k: segmentation(np.sum([r["counts"][k] for r in rows], axis=0))
               for k in rows[0]["counts"]}
    conflicts = {k: sum(r["conflicts"][k] for r in rows) for k in rows[0]["conflicts"]}
    return dict(n=len(rows), segmentation=metrics, conflicts=conflicts,
                detection={key: detection(rows, key) for key in det_keys},
                pit_alerts={str(th): sum(r["alerts"][str(th)] for r in rows) for th in THRESHOLDS})


def scale(mask, size):
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)


def box_image(image, boxes, color):
    for label, *coords in boxes:
        x, y, r, b = np.rint(coords).astype(int)
        cv2.rectangle(image, (x, y), (r, b), color, 3, cv2.LINE_AA)
        if r-x > 50:
            cv2.putText(image, NAMES[label], (x, max(y-6, 22)), 0, .66, color, 2, cv2.LINE_AA)


def blend(bgr, mask, color):
    bgr[mask] = (bgr[mask] * .32 + np.asarray(color) * .68).astype(np.uint8)


def plate(path, images, captions, title):
    faces = []
    for pic, caption in zip(images, captions):
        face = cv2.resize(pic, (640, 360), interpolation=cv2.INTER_AREA)
        face = cv2.copyMakeBorder(face, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 31, 24))
        cv2.putText(face, caption, (16, 25), 0, .59, (239, 240, 245), 1, cv2.LINE_AA)
        faces.append(face)
    board = np.vstack([np.hstack(faces[:2]), np.hstack(faces[2:])])
    board = cv2.copyMakeBorder(board, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 21, 17))
    cv2.putText(board, title, (15, 30), 0, .68, (222, 210, 78), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), board):
        raise OSError(path)


def evaluate_image(row, rgb, gt, predictions, reference, model, cfg, key, out, twins=None):
    h, w = gt.shape
    size = w, h
    truth = [[c, max(0, x*w), max(0, y*h), min(w, (x+a)*w), min(h, (y+b)*h)]
             for c, x, y, a, b in row["boxes"]]
    result = {k: row[k] for k in ("id", "weather", "scene", "timeofday")}
    vehicles = sum(c in (2, 3, 4, 6) for c, *_ in truth)
    result.update(gt=truth, traffic="0-4" if vehicles < 5 else "5-11" if vehicles < 12 else "12+",
                  matches={}, vehicles=vehicles)
    for name, objs in predictions.items():
        pred = [[NAMES.index(o["class_ref"].split(".")[-1]), o["score"],
                 *(o["bbox"][k] for k in ("x1", "y1", "x2", "y2"))] for o in objs]
        result["matches"][name], missed = matches(pred, truth)
        if name == key:
            result.update(misses=missed, boxes=[[c, *b] for c, s, *b in pred if s >= .25])
    base = scale(reference(rgb)[0] >= .5, size)
    scores = model(rgb)
    extras = {"cityscapes": confusion(base, gt)}
    if twins:
        base = scale(scores[0] >= .5, size)
        extras["segformer"] = confusion(base, gt)
        for name, net in twins.items():
            maps = net(rgb)
            extras[name] = confusion(scale(maps[0] >= .5, size), gt)
            if name == cfg["scale"]:
                scores = maps[:1]
                ablation = fuse(maps[::2], predictions[key], size, cfg)[0]
                extras["with_hazard"] = confusion(scale(ablation == FREE, size), gt)
                hazard = maps[2]
    else:
        hazard = scores[1]
    raw = scale(scores[0] >= cfg["road_threshold"], size)
    clean = scale(free_candidate(scores[0], cfg), size)
    grid, stats = fuse(scores, predictions[key], size, cfg)
    labels = scale(grid, size)
    # Recompute veto without the higher-priority hazard class for a clean ablation.
    veto = scale(fuse(scores[:1], predictions[key], size, cfg)[0] == BLOCKED, size).astype(bool)
    conflict = (clean == 1) & veto
    if np.any(veto & (labels == FREE)):
        raise AssertionError("Obstacle passed as free")
    result["conflicts"] = dict(pixels=int(conflict.sum()), correct=int((conflict & (gt == 0)).sum()),
                               cost=int((conflict & (gt == 1)).sum()), remaining=int((veto & (labels == FREE)).sum()))
    result["alerts"] = {str(t): bool(component_mask(hazard, t, cfg["pit_area"], 0).any())
                        for t in THRESHOLDS}
    result["stats"] = stats
    result["counts"] = {name: confusion(pred, gt) for name, pred in (
        ("raw", raw), ("smoothed", clean),
        ("veto", (clean == 1) & ~veto), ("fused", labels == FREE))}
    result["counts"].update(extras)
    original = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gt_img, base_img, out_img, errors = [original.copy() for _ in range(4)]
    blend(gt_img, gt == 1, (158, 174, 29))
    box_image(gt_img, truth, (255, 235, 187))
    blend(base_img, base == 1, (158, 174, 29))
    tint_road(out_img, labels)
    box_image(out_img, result["boxes"], (152, 249, 88))
    blend(errors, (gt == 1) & (labels != FREE), (255, 137, 0))
    blend(errors, (gt == 0) & (labels == FREE), (0, 41, 255))
    blend(errors, conflict, (255, 0, 255))
    box_image(errors, result["misses"], (0, 220, 255))
    plate(out / (row["id"] + ".jpg"), [gt_img, base_img, out_img, errors],
          ["01   Ground truth  /  road and obstacles",
           "02   SegFormer-B0  /  road only" if twins else "02   Cityscapes  /  road only",
           "03   Fusion  /  cyan road, green boxes",
           "04   Red FP   Blue FN   Pink veto   Yellow missed box"],
          "   /   ".join([row[k] for k in ("id", "scene", "timeofday", "weather")]))
    return result


def hazards(model, cfg, split, out):
    from train_assignment_5 import pits
    rows = []
    for name, rgb, masks in pits("valid" if split == "val" else "test"):
        size = rgb.shape[1], rgb.shape[0]
        scores = model(rgb)
        gt = np.maximum.reduce(masks) if masks else np.zeros(rgb.shape[:2], np.uint8)
        rec = dict(id=name, n=len(masks), thresholds={})
        for t in THRESHOLDS:
            pred = scale(component_mask(scores[1], t, cfg["pit_area"], cfg["pit_margin"]), size)
            n, indices = cv2.connectedComponents(pred)
            pairs = []
            for i, truth in enumerate(masks):
                for j in range(1, n):
                    a = indices == j
                    iou = ratio((a & (truth == 1)).sum(), (a | (truth == 1)).sum())
                    pairs.append((iou, i, j))
            seen, used = set(), set()
            for iou, i, j in sorted(pairs, reverse=True):
                if iou >= .30 and i not in seen and j not in used:
                    seen.add(i)
                    used.add(j)
            rec["thresholds"][str(t)] = dict(counts=confusion(pred, gt), hit=len(seen),
                                             proposed=n-1, best=max(pairs, default=(0,))[0])
        grid, _ = fuse(scores, [], size, cfg)
        lab = scale(grid, size)
        rec["free_in_pit"] = int(((lab == FREE) & (gt == 1)).sum())
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        truth_img, predicted, errors = [img.copy() for _ in range(3)]
        blend(truth_img, gt == 1, (18, 192, 240))
        tint_road(predicted, lab)
        blend(errors, (gt == 1) & (lab != PIT), (255, 137, 0))
        blend(errors, (gt == 0) & (lab == PIT), (0, 41, 255))
        # Preserve the source aspect ratio in the comparison panel.
        def pad(picture):
            h, w = picture.shape[:2]
            dst = np.zeros((max(h, round(w*9/16)), max(w, round(h*16/9)), 3), np.uint8)
            x, y = (dst.shape[1]-w)//2, (dst.shape[0]-h)//2
            dst[y:y+h, x:x+w] = picture
            return dst
        panel = "pit-%02d.jpg" % (len(rows)+1)
        plate(out / panel, list(map(pad, [img, truth_img, predicted, errors])),
              ["01   Source", "02   Ground truth  /  yellow pothole", "03   Prediction  /  orange hazard",
               "04   Red false positive   Blue missed pothole"], "Negative obstacle   /   " + name[:60])
        rec["plate"] = panel
        rows.append(rec)
    total = {}
    for t in THRESHOLDS:
        vals = [r["thresholds"][str(t)] for r in rows]
        total[str(t)] = dict(**segmentation(np.sum([v["counts"] for v in vals], axis=0)),
                             gt=sum(r["n"] for r in rows), hits=sum(v["hit"] for v in vals),
                             proposals=sum(v["proposed"] for v in vals))
    return dict(data=rows, overall=total, free_in_pit=sum(r["free_in_pit"] for r in rows))


def main():
    from train_assignment_5 import records, road_pair, DATA
    from run_assignment_4 import _make_inputs
    from twodups.modules.m3_segmentation.road_net import RoadPredictor
    from twodups.modules.m3_segmentation.impl_polarrcnn import PolarRCNNDLA34, default_model_config
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--engine-config", help="Also evaluate the target FP16 engine and fuse its detections")
    ap.add_argument("--output", default="outputs/assignment-5/evaluation")
    ap.add_argument("--road-config", default=CONFIG)
    ap.add_argument("--twin", choices=["medium", "large"])
    args = ap.parse_args()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    cv2.setNumThreads(2)
    cfg = load(REPO_ROOT / args.road_config)
    out = (REPO_ROOT / args.output / args.split).resolve()
    if not out.is_relative_to(REPO_ROOT / "outputs"):
        ap.error("Use a new subdirectory of outputs/")
    out.mkdir(parents=True, exist_ok=False)
    model_cfg = load(REPO_ROOT / cfg["model"])
    reference = RoadPredictor(model_cfg, baseline=True)
    model = RoadPredictor(model_cfg)
    detectors = {}
    original = "configs/m2_detection_bdd100k_yolo11s.yaml"
    adapted = "checkpoints/assignment-5/det-tune/detector.yaml"
    variants = [("bdd640", original, 640), ("bdd960", original, 960), ("tuned960", adapted, 960)]
    if args.engine_config:
        variants.append(("fp16", args.engine_config, 960))
    key = "fp16" if args.engine_config else "bdd960"
    for name, path, size in variants:
        det_cfg = load(REPO_ROOT / path)
        det_cfg["params"]["detection"].update(score_threshold=.001, input_size=size)
        detectors[name] = YOLO11Detector(det_cfg, config_ref=path)
    def count(net):
        return sum(p.numel() for p in net.parameters())
    params = dict(road=count(model.model), yolo=count(detectors["bdd960"]._get_model().model),
                  lane=count(PolarRCNNDLA34(default_model_config()).model))
    twins = {}
    pit_model = model
    if args.twin:
        from twodups.modules.m3_segmentation.twin import TwinPredictor, CONFIG as TWIN
        spec = load(REPO_ROOT / TWIN)
        cfg.update(model=TWIN, scale=args.twin, **spec["fusion"])
        twins = {k: TwinPredictor(k, capture=True, hazard=(k == args.twin))
                 for k in ("medium", "large")}
        params.update({k: count(v.model) for k, v in twins.items()})
        params["hazard"] = count(twins[args.twin].hazard)
        model_cfg = dict(spec=spec, hazard=load(REPO_ROOT / spec["root"] / (args.twin+"-hazard/head.yaml")))
        def pit_model(rgb):
            return twins[args.twin](cv2.resize(rgb, (1280, 720)))[::2]
    rows = []
    for i, row in enumerate(records(args.split)):
        rgb, gt = road_pair(row)
        inputs = _make_inputs((DATA / (row["id"] + ".jpg")).relative_to(REPO_ROOT), row["id"], row["id"], i, rgb)
        predictions = {}
        for name, detector in detectors.items():
            det = detector.detect(*inputs[:2])
            if det.status != Status.OK:
                raise RuntimeError(det.reason)
            predictions[name] = [obj for obj in to_wire(det)["objects"]
                                 if obj["class_ref"].split(".")[-1] in NAMES]
        rows.append(evaluate_image(row, rgb, gt, predictions, reference, model, cfg, key, out, twins))
    slices = {}
    for dim in ("timeofday", "weather", "scene", "traffic"):
        slices[dim] = {v: summarize([r for r in rows if r[dim] == v], [key])
                       for v in sorted({r[dim] for r in rows})}
    result = dict(split=args.split, detector=key, parameters=params, overall=summarize(rows, list(detectors)),
                  slices=slices, hazards=hazards(pit_model, cfg, args.split, out), road_config=cfg,
                  road_model=model_cfg, detector_sha256={k: d.checkpoint_sha256 for k, d in detectors.items()})
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "records.json").write_text(json.dumps(rows, allow_nan=False))
    print(args.split, len(rows), params, flush=True)
    for k, v in result["overall"]["detection"].items():
        print(k, v["precision"], v["recall"], v["map50"])


if __name__ == "__main__":
    main()
