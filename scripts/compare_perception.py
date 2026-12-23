"""Compare aligned replays for output drift. The reference is not ground truth."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def match(reference, trial, key):
    """Maximize same-class matches at IoU >= 0.5, then total overlap."""
    if not reference or not trial:
        return []

    def data(rows):
        return np.array([[obj[key][k] for k in ("x1", "y1", "x2", "y2")] for obj in rows])

    a, b = data(reference)[:, None], data(trial)[None, :]
    sides = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    intersection = np.maximum(0, sides).prod(axis=-1)
    union = ((a[..., 2:] - a[..., :2]).prod(axis=-1) +
             (b[..., 2:] - b[..., :2]).prod(axis=-1) - intersection)
    iou = intersection / union
    same = np.equal.outer([o["class_ref"] for o in reference], [o["class_ref"] for o in trial])
    valid = same & (iou >= 0.5)
    i, j = linear_sum_assignment(np.where(valid, iou + min(iou.shape), 0), maximize=True)
    return [(reference[x], trial[y]) for x, y in zip(i, j) if valid[x, y]]


def compare_clip(first, second):
    inputs = [json.loads((folder / "summary.json").read_text()) for folder in (first, second)]
    for key in ("sample_id", "media_checksum", "frames", "display_score"):
        if inputs[0][key] != inputs[1][key]:
            raise ValueError(f"{first.name} mismatched {key}")
    if any(r["failed_frames"] for r in inputs):
        raise ValueError(f"failed frames in {first.name}")
    cutoff = inputs[0]["display_score"]
    counts = Counter()
    previous = {}
    with (first / "frames.jsonl").open() as a, (second / "frames.jsonl").open() as b:
        for idx, (x, y) in enumerate(zip(a, b, strict=True)):
            rows = [json.loads(x), json.loads(y)]
            if (any(rows[0][k] != rows[1][k] for k in ("index", "frame", "t"))
                    or rows[0]["index"] != idx or rows[0]["m1"]["variant"] != rows[1]["m1"]["variant"]):
                raise ValueError(f"{first.name} misaligned frame {idx}")
            counts["frames"] += 1
            det = [[o for o in row["detection"]["objects"] if o["score"] >= cutoff] for row in rows]
            tracks = [[o for o in row["tracking"]["tracks"] if o["state"] == "tracked"] for row in rows]
            for side, boxes, active in zip(("base", "trial"), det, tracks):
                counts[f"{side}_boxes"] += len(boxes)
                counts[f"{side}_tracks"] += len(active)
                counts[f"{side}_colors"] += sum(bool(t["signal"] and t["signal"]["color"] != "unknown")
                                               for t in active)
            counts["matched_boxes"] += len(match(*det, "bbox"))
            current = {}
            for src, dst in match(*tracks, "current_bbox"):
                counts["matched_tracks"] += 1
                old, new = src["track_id"], dst["track_id"]
                if old in previous:
                    counts["consecutive_pairs"] += 1
                    counts["id_changes"] += previous[old] != new
                current[old] = new
                left, right = [(t["signal"] or {}).get("color", "unknown") for t in (src, dst)]
                if "unknown" not in (left, right):
                    counts["both_colored"] += 1
                    counts["color_conflicts"] += left != right
            previous = current
            for key in ("state", "alert"):
                counts[f"lane_{key}_changes"] += (rows[0]["observation"]["decision"][key] !=
                                                  rows[1]["observation"]["decision"][key])
    if counts["frames"] != inputs[0]["frames"]:
        raise ValueError(f"{first.name} incomplete log")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("trial", type=Path)
    args = ap.parse_args()
    clips = [{p.parent.name for p in root.glob("*/summary.json")} for root in (args.reference, args.trial)]
    if not clips[0] or clips[0] != clips[1]:
        ap.error("both directories must contain the same clips")
    total = Counter()
    results = {}
    for name in sorted(clips[0]):
        results[name] = compare_clip(args.reference / name, args.trial / name)
        total.update(results[name])
    print(json.dumps({"total": total, "clips": results}, indent=2))


if __name__ == "__main__":
    main()
