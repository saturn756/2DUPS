"""Evaluate observed ego boundaries on VIL-100 replays, by road and side."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_assignment_4 import Counts, _prediction_mask
from prepare_vil100_replay import CLIPS, HOLDOUT, crop, sequence_files


def visible_match(candidate, target):
    """Diagnostic only. Match half the annotated rows within 16 px at 720p."""
    ys = np.flatnonzero(target.any(axis=1))
    if not len(ys) or candidate is None:
        return False
    xy = np.asarray(candidate["points"])
    xy = xy[np.argsort(xy[:, 1])]
    x = np.interp(ys, xy[:, 1], xy[:, 0], left=np.nan, right=np.nan)
    rows = target[ys]
    center = (rows.argmax(1) + rows.shape[1] - 1 - rows[:, ::-1].argmax(1)) / 2
    return bool(np.count_nonzero(np.abs(x - center) <= 16) * 2 >= len(ys))


def evaluate(run: Path, root: Path, sid: str) -> dict:
    name, _ = (CLIPS | HOLDOUT)[sid]
    images = sequence_files(root / "JPEGImages" / name)
    counts = Counts()
    empty = false_pairs = pairs = no_gt = 0
    hits = predicted = labeled = false_empty = 0
    gaps, gap = [], 0
    jumps = 0
    previous = {}
    with (run / sid / "frames.jsonl").open() as log:
        for i, (path, line) in enumerate(zip(images, log, strict=True)):
            row = json.loads(line)
            if row["index"] != i or row["observation"]["sequence_id"] != sid:
                raise ValueError(f"Frame identity mismatch for {sid} at {i}")
            with Image.open(root / "Annotations" / name / (path.stem + ".png")) as im:
                labels = cv2.resize(crop(np.asarray(im), sid), (1280, 720),
                                    interpolation=cv2.INTER_NEAREST)
            dec = row["observation"]["decision"]
            visible = [labels == label for label in (1, 2)]
            no_gt += int(not any(a.any() for a in visible))
            scores = []
            for key, target in zip(("observed_left", "observed_right"), visible):
                pred = _prediction_mask(dec[key], 1280, 720, 20)
                scores.append(counts.add(pred, target, .5))
                hits += int(visible_match(dec[key], target))
                predicted += int(dec[key] is not None)
                labeled += int(target.any())
                false_empty += int(dec[key] is not None and not target.any())
                # Report sudden shifts without classifying them as errors on turns.
                x = np.nan
                if dec[key] is not None:
                    xy = np.asarray(dec[key]["points"])
                    xy = xy[np.argsort(xy[:, 1])]
                    x = np.interp(500, xy[:, 1], xy[:, 0], left=np.nan, right=np.nan)
                if abs(x - previous.get(key, np.nan)) > 60:
                    jumps += 1
                previous[key] = x
            if not all(a.any() for a in visible):
                gap = 0
            elif any(score is None or score < .5 for score in scores):
                gap += 1
            elif gap:
                gaps.append(gap)
                gap = 0
            empty += int(not any(dec[k] for k in ("observed_left", "observed_right")))
            if dec["state"] == "tracked":
                pairs += 1
                false_pairs += int(any(s is None or s < .5 for s in scores))
    return {"sample": sid, "no_label": no_gt, "no_observation": empty, "tracked": pairs,
            "tracked_below_threshold": false_pairs, "no_label_predictions": false_empty,
            "row_hits": hits, "predicted_sides": predicted, "labeled_sides": labeled,
            "jumps_60px": jumps, "longest_recovered_gap_frames": max(gaps, default=None),
            "unrecovered_tail": gap, **counts.summary()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--dataset-root", type=Path, default=Path("data/raw/assignment-4/VIL100"))
    args = ap.parse_args()
    roads = [s for s in (CLIPS | HOLDOUT) if (args.run / s).is_dir()]
    if not roads:
        ap.error("no VIL-100 samples in run")
    results = [evaluate(args.run, args.dataset_root, s) for s in roads]
    tp, fp, fn = (sum(r[k] for r in results) for k in ("tp", "fp", "fn"))
    hits, pred, gt = (sum(r[k] for r in results) for k in ("row_hits", "predicted_sides", "labeled_sides"))
    print(json.dumps({"roads": results, "visible_row_f1": 2 * hits / (pred + gt) if pred + gt else None, "tp": tp, "fp": fp, "fn": fn,
                      "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}, indent=2))


if __name__ == "__main__":
    main()
