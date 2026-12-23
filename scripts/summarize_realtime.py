"""Pool repeated runs without joining late runs across independent sequences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.pipeline.performance import deadline_stats


def clip_stats(folders):
    """Require identical inputs and settings across repeats of one clip."""
    return aggregate([folders])


def aggregate(groups):
    """Combine per-frame latencies, never consecutive misses across clips."""
    settings = None
    rows, starts, runs = [], [], []
    decoders = set()
    lengths = []
    for folders in groups:
        identity = None
        for folder in folders:
            info = json.loads((folder / "summary.json").read_text())
            p = info["performance"]
            decoder = info.get("decoder", "cpu")
            decoders.add(decoder)
            if not p.get("overlay") or not p["pace_fps"] or info["failed_frames"]:
                raise ValueError(f"{folder} needs a successful paced overlay run")
            cfg = (p["pace_fps"], p["warmup"], p["input_size"], p.get("parallel"),
                   info["m1_policy"], info["display_score"], info.get("m1_gamma"),
                   info.get("m1_glare_strength"), info.get("lane_config"), info.get("detection_config"),
                   info.get("road_config"), info.get("road_sha256"), info.get("road_settings"),
                   info.get("lane_cuda_graph", False), info.get("engine_precision"), info.get("detector_sha256"))
            if settings is not None and cfg != settings:
                raise ValueError(f"Inconsistent pipeline configuration in {folder}")
            settings = cfg
            key = (info["manifest"], info["sample_id"], info["frames"], decoder,
                   info.get("media_checksum"), info.get("requested_decoder"))
            if identity is not None and identity != key:
                raise ValueError(f"Inconsistent settings or sample length in {folder}")
            identity = key
            with (folder / "timings.csv").open() as f:
                data = list(csv.DictReader(f))
            if len(data) != info["frames"] or len(data) <= p["warmup"]:
                raise ValueError(f"Missing timings or empty measurement for {folder}")
            for i, r in enumerate(data):
                stages = [float(r[k + "_s"]) for k in ("arrival", "decode", "decoded", "perceived",
                                                         "drawing", "rendered", "archived")]
                if int(r["index"]) != i or not np.all(np.isfinite(stages)) or min(np.diff(stages)) < -1e-6:
                    raise ValueError(f"Invalid timestamps for {folder} at {i}")
                if i > p["warmup"]:
                    delta = stages[0] - float(data[i-1]["arrival_s"])
                    if abs(delta - 1 / p["pace_fps"]) > 1e-6:
                        raise ValueError(f"Arrival clock changed for {folder} at {i}")
                if i and stages[1] < float(data[i - 1]["archived_s"]) - 1e-6:
                    raise ValueError(f"Decode began before previous archive in {folder} at {i}")
                latency = float(r["latency_ms"])
                if not np.isfinite(latency) or abs(latency - 1000 * (stages[-2] - stages[0])) > 1e-4:
                    raise ValueError(f"Invalid overlay latency for {folder} at {i}")
            measured = data[p["warmup"]:]
            starts.append(p["first_ms"])
            rows.extend(measured)
            runs.append(deadline_stats([float(r["latency_ms"]) for r in measured], p["pace_fps"]))
        lengths.append(info["frames"])
    result = deadline_stats([float(r["latency_ms"]) for r in rows], p["pace_fps"])
    result["longest_late_run"] = max(r["longest_late_run"] for r in runs)
    result["max_recovery_ms"] = max((r["max_recovery_ms"] for r in runs
                                     if r["max_recovery_ms"] is not None), default=None)
    result["unrecovered_tail"] = max(r["unrecovered_tail"] for r in runs)
    result["runs_ending_late"] = sum(r["unrecovered_tail"] > 0 for r in runs)
    result["worst_run_on_time"] = min(r["on_time"] for r in runs)
    for name, end, begin in (("queue", "decode", "arrival"), ("decode", "decoded", "decode"),
                             ("perception", "perceived", "decoded"), ("wire", "drawing", "perceived"),
                             ("draw", "rendered", "drawing"), ("log", "archived", "rendered"),
                             ("service", "rendered", "decode")):
        result[name + "_ms"] = float(1000 * np.mean([float(r[end+"_s"]) - float(r[begin+"_s"])
                                                      for r in rows]))
    return dict(sample=info["sample_id"] if len(groups) == 1 else "ALL",
                decoder="+".join(sorted(decoders)), clips=len(groups),
                repeats=len(folders), frames_per_run=sum(lengths),
                measured=len(rows), first_max_ms=max(starts), pace_fps=p["pace_fps"], **result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--by-source", action="store_true",
                    help="Group registered domestic clips by collection and actual decoder")
    args = ap.parse_args()
    if len(set(r.resolve() for r in args.runs)) != len(args.runs):
        ap.error("duplicate run")
    names = [{f.parent.name for f in r.glob("*/summary.json")} for r in args.runs]
    if not names[0] or any(s != names[0] for s in names):
        ap.error("run folders must contain identical nonempty sample lists")
    grouped = {}
    for sid in sorted(names[0]):
        folders = [r / sid for r in args.runs]
        label = sid
        if args.by_source:
            info = json.loads((folders[0] / "summary.json").read_text())
            label = info["manifest"]
            if label == "cn-roads-v1":
                label = {"jq": "Jiqing", "dj": "DrivingDojo"}[sid[:2]]
            label += "/" + info.get("decoder", "cpu")
        grouped.setdefault(label, []).append(folders)
    stats = [dict(aggregate(groups), sample=key) for key, groups in grouped.items()]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(stats[0]))
    writer.writeheader()
    writer.writerows(stats)


if __name__ == "__main__":
    main()
