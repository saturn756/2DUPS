"""Audit M0–M4 output alignment and the sparse BDD100K traffic-light labels.

One labeled timestamp per clip is a diagnostic, not a dense accuracy benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twodups.data.manifest import load
from twodups.modules.m1_preprocess.lowlight import logged_variant
from twodups.utils.config import REPO_ROOT


def overlap(a, b):
    def area(box):
        return (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])

    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    return ix * iy / (area(a) + area(b) - ix * iy)


def compare(row, annotation, cutoff):
    """Greedy one-to-one pairing by detection score at IoU 0.50."""
    labels = [o for o in annotation["objects"] if o["category"] == "traffic light" and "box2d" in o]
    available = set(range(len(labels)))
    predictions = [o for o in row["detection"]["objects"] if o["signal"] and o["score"] >= cutoff]
    matches = []
    for obj in sorted(predictions, key=lambda o: -o["score"]):
        if not available:
            break
        iou, i = max((overlap(obj["bbox"], labels[i]["box2d"]), i) for i in available)
        if iou < 0.5:
            continue
        available.remove(i)
        matches.append(
            {
                "iou": round(iou, 4),
                "label": labels[i]["attributes"].get("trafficLightColor"),
                "prediction": obj["signal"]["color"],
                "detection_id": obj["detection_id"],
            }
        )
    return {
        "index": row["index"],
        "timestamp": row["t"],
        "labels": len(labels),
        "predictions": len(predictions),
        "matches": matches,
    }


def audit(folder, sample):
    summary = json.loads((folder / "summary.json").read_text())
    if sample.sample_id != summary["sample_id"]:
        raise ValueError("Wrong sample")
    annotations = (
        json.loads((REPO_ROOT / sample.annotation_ref.uri).read_text())["frames"]
        if sample.annotation_ref is not None else []
    )
    nearest = {}
    previous = {}
    colors = Counter()
    counts = Counter(frames_with_confirmed_color=0, frames_with_signal_track=0, masks=0)
    unique = set()
    variants, switches = Counter(), []
    previous_variant = None
    current_time = -1.0
    with (folder / "frames.jsonl").open() as log:
        for i, line in enumerate(log):
            row = json.loads(line)
            variant = logged_variant(row, summary)
            variants[variant] += 1
            if previous_variant is not None and previous_variant != variant:
                if row["tracking"]["association"]["reason"] != "variant_switch" or row["motion"]["used"]:
                    raise ValueError(f"Tracking reused the previous image variant at {i}")
                switches.append({"index": i, "t": row["t"], "from": previous_variant,
                                 "to": variant, "reason": row["m1"]["reason"]})
            previous_variant = variant
            identity = (sample.sequence_id, f"{sample.sequence_id}:{i:06d}", variant, "pixel")
            if (row["index"], row["frame"]) != (i, identity[1]) or row["t"] <= current_time:
                raise ValueError(f"Out-of-order frame {i}")
            current_time = row["t"]
            for key in ("detection", "tracking", "segmentation", "observation"):
                if (
                    tuple(
                        row[key][k]
                        for k in ("sequence_id", "frame_id", "variant_id", "coordinate_space")
                    )
                    != identity
                ):
                    raise ValueError(f"{key} alignment mismatch at {i}")
            if summary.get("road_config") or "road" in row:
                from twodups.modules.m3_segmentation.road import read_road
                labels = read_road(row)
                if summary.get("road_settings", {}).get("guard"):
                    from twodups.modules.m3_segmentation.road import damage_masks, FREE, PIT
                    stats = row["road_stats"]
                    h, w = labels.shape
                    grid = labels[::2, ::2]
                    danger, weak = damage_masks(stats["damage_boxes"], (w,h), grid.shape,
                                                summary["road_settings"]["guard"]["damage"])
                    if ((grid[danger] != PIT).any() or (grid[weak] == FREE).any() or
                            (grid == FREE).sum() != stats["free_pixels"] or
                            ({"damage_failed","illumination_jump","upstream_failed","weak_road"}
                             & set(stats["reasons"]) and stats["free_pixels"])):
                        raise ValueError(f"Road protection mismatch at {i}")
                if (row["road"]["source_size"] != row["segmentation"]["source_size"]
                        or row["road"]["config_ref"] != summary["road_config"]
                        or bool(row["road_stats"]["reasons"]) != (row["road"]["status"] == "unreliable")):
                    raise ValueError(f"Road I7 mismatch at {i}")
                counts["road_masks"] += 1
            seg = row["segmentation"]
            ref = seg["class_map_ref"]
            if ref is not None:
                digest = hashlib.sha256((REPO_ROOT / ref["uri"]).read_bytes()).hexdigest()
                if "sha256:" + digest != ref["checksum"]:
                    raise ValueError(f"Mask checksum mismatch at {i}")
                counts["masks"] += 1
            if (row.get("road_stats", {}).get("damage_error") or
                    any(row[k]["status"] == "failed" for k in ("detection", "tracking", "segmentation"))):
                counts["failed_frames"] += 1
            objects = {o["detection_id"]: o for o in row["detection"]["objects"]}
            if len(objects) != len(row["detection"]["objects"]):
                raise ValueError(f"Duplicate detection IDs at {i}")
            current = {}
            seen = set()
            for t in row["tracking"]["tracks"]:
                did = t["last_detection_id"]
                if t["current_bbox"] is None:
                    if t["signal"] is not None:
                        raise ValueError(f"Stale color at {i}")
                    continue
                if t["missed_frames"] or did not in objects or did in seen:
                    raise ValueError(f"Bad detection link at {i}")
                seen.add(did)
                if t["state"] != "tracked" or not t["signal"]:
                    continue
                key = t["track_id"]
                color = t["signal"]["color"]
                if color != "unknown" and color != objects[did]["signal"]["color"]:
                    raise ValueError(f"Stale color at {i}")
                current[key] = color
                unique.add(key)
                colors[color] += 1
                if key in previous:
                    counts["adjacent_signal_track_pairs"] += 1
                    if color != previous[key] and "unknown" not in (color, previous[key]):
                        counts["direct_color_flips"] += 1
            previous = current
            counts["frames"] += 1
            if current:
                counts["frames_with_signal_track"] += 1
            if any(c != "unknown" for c in current.values()):
                counts["frames_with_confirmed_color"] += 1
            for j, ann in enumerate(annotations):
                delta = abs(current_time - ann["timestamp"] / 1000.0)
                if delta <= 0.05 and (j not in nearest or delta < nearest[j][0]):
                    nearest[j] = delta, compare(row, ann, summary["display_score"])
    if (
        counts["frames"] != summary["frames"]
        or variants != Counter(summary.get("m1_variants", variants))
        or switches != summary.get("m1_switches", [])
        or colors != Counter(summary["signal_track_frames"])
        or len(unique) != summary["signal_track_ids"]
        or counts["failed_frames"] != summary["failed_frames"]
    ):
        raise ValueError("Summary mismatch")
    return {
        "sample_id": sample.sample_id,
        "m1_variants": variants,
        "m1_switches": switches,
        **counts,
        "failed_frames": counts["failed_frames"],
        "direct_color_flips": counts["direct_color_flips"],
        "signal_ids": len(unique),
        "track_frames": colors,
        "sparse_labels": [value for _, value in nearest.values()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/perception"))
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.yaml"))
    args = parser.parse_args()
    manifest = load(REPO_ROOT / args.manifest)
    samples = {s.sample_id: s for s in manifest.samples}
    rows = [
        audit(REPO_ROOT / args.output / sid, samples[sid]) for sid in (args.sample_id or samples)
    ]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(any(row["failed_frames"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
