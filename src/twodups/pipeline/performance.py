"""Causal arrival-to-pixel measurements on one monotonic clock."""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter, sleep
from typing import Iterator

import numpy as np

from ..data.bdd100k_loader import LoadedFrame
from ..modules.m0_data_ingest import M0DataIngest


def deadline_stats(latencies, fps=30):
    """An unfinished late run has no observed recovery. Report it separately."""
    values = np.asarray(latencies, dtype=float)
    budget = 1000 / fps
    longest = run = 0
    recoveries = []
    for i, late in enumerate(values > budget):
        if late:
            run += 1
            longest = max(longest, run)
        elif run:
            recoveries.append(run * budget + values[i] - budget)
            run = 0
    return {
        "latency_p50_ms": float(np.percentile(values, 50)),
        "latency_p95_ms": float(np.percentile(values, 95)),
        "latency_p99_ms": float(np.percentile(values, 99)),
        "latency_max_ms": float(values.max()),
        "on_time": float(np.mean(values <= budget)),
        "longest_late_run": longest,
        "max_recovery_ms": float(max(recoveries)) if recoveries else None,
        "unrecovered_tail": run,
    }


class TimedIngest(M0DataIngest):
    """One instance per clip. Both clocks include CPU, GPU and file I/O waits."""

    warmup = 10

    def __init__(self, pace_fps: float | None = None, *, config: dict | None = None) -> None:
        super().__init__(config)
        if pace_fps is not None and not 1 <= pace_fps <= 240:
            raise ValueError("pace_fps must be in [1, 240]")
        self.pace_fps = pace_fps
        self.previous: float | None = None
        self.starts: dict[int, float] = {}
        self.rows: list[tuple] = []
        self.marks: dict[str, float] = {}

    def mark(self, stage: str) -> None:
        self.marks[stage] = perf_counter()

    def iter_sample(self, *args, **kwargs) -> Iterator[LoadedFrame]:
        frames = iter(super().iter_sample(*args, **kwargs))
        release = None
        index = 0
        while True:
            start = perf_counter()
            if self.pace_fps and index >= self.warmup:
                # Keep deadlines absolute. A slow frame must not reset the clock.
                if release is None:
                    release = start + 1 / self.pace_fps
                start = release + (index - self.warmup) / self.pace_fps
                wait = start - perf_counter()
                if wait > 0:
                    sleep(wait)
            self.marks.clear()
            self.mark("decode")
            frame = next(frames, None)
            if frame is None:
                return
            self.mark("decoded")
            self.starts[frame.metadata.frame_index] = start
            index += 1
            yield frame

    def completed(self, index: int) -> None:
        archived = perf_counter()
        end = self.marks.get("rendered", archived)
        start = self.starts.pop(index)
        interval = end - (self.previous if self.previous is not None else start)
        self.rows.append((index, 1000 * interval, 1000 * (end - start), start,
                          *(self.marks.get(k) for k in ("decode", "decoded", "perceived", "drawing", "rendered")),
                          archived))
        self.previous = end

    def report(self, path: Path) -> dict:
        warmup = self.warmup
        with path.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("index", "interval_ms", "latency_ms", "arrival_s", "decode_s", "decoded_s",
                             "perceived_s", "drawing_s", "rendered_s", "archived_s"))
            writer.writerows(self.rows)
        if not self.rows:
            raise ValueError("Cannot time an empty clip")
        result = {"pace_fps": self.pace_fps, "first_ms": self.rows[0][2], "warmup": warmup, "measured": max(0, len(self.rows) - warmup)}
        if result["measured"]:
            _, intervals, latencies = np.asarray(self.rows[warmup:], dtype=float)[:, :3].T
            # The first paced interval starts at the last unpaced completion.
            # Exclude that boundary from throughput, keep its full latency.
            if self.pace_fps and len(intervals) > 1:
                intervals = intervals[1:]
            result.update(
                fps=float(1000 / intervals.mean()),
                interval_p95_ms=float(np.percentile(intervals, 95)),
                **deadline_stats(latencies, self.pace_fps or 30),
                latency_within_budget={
                    str(rate): float(np.mean(latencies <= 1000 / rate)) for rate in (10, 25, 30)
                },
            )
        return result
