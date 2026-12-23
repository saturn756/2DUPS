"""Causal replay of 720p road videos. Draw only current lane measurements and boxes."""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..modules.m0_data_ingest import M0DataIngest
from ..modules.m1_preprocess.lowlight import gamma_rgb, logged_variant
from ..utils.config import REPO_ROOT

W, H = 1280, 720
AA = cv.LINE_AA
CY = (251, 226, 62)
GREEN = (121, 249, 79)
AMBER = (60, 194, 255)
WHITE = (250, 251, 246)
PALE = (221, 215, 205)
DARK = (29, 21, 7)
cn = "/usr/share/fonts/opentype/noto/NotoSansCJK-"


@lru_cache(None)
def font(size, bold):
    if not Path(cn + "Regular.ttc").exists():
        raise FileNotFoundError(
            "Install fonts-noto-cjk and fonts-dejavu-core or run with --no-video"
        )
    if bold == 2:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", size)
    return ImageFont.truetype(cn + ("Bold" if bold else "Regular") + ".ttc", size, index=2)


@lru_cache(4500)
def glyph(s, size, bold):
    f = font(size, bold)
    w = math.ceil(f.getlength(s))
    im = Image.new("L", (w + 2, 2 * size + 6))
    ImageDraw.Draw(im).text((1, size + 2), s, font=f, fill=255, anchor="lm")
    a = np.asarray(im)
    yy, xx = np.nonzero(a)
    if not len(xx):
        return np.zeros((1, w, 1), np.uint16)
    return a[yy.min() : yy.max() + 1, :, None].astype(np.uint16)


@lru_cache(384)
def ink(s, size, bold, color):
    a = glyph(s, size, bold)
    return np.repeat(255 - a, 3, axis=2), np.array(color, np.uint16) * a + 127


def txt(im, s, x, y, sz=16, color=WHITE, bold=1, align="l"):
    a, foreground = ink(s, sz, bold, color)
    h, w = a.shape[:2]
    x = int(x) - (w // 2 if align == "c" else w if align == "r" else 0)
    y = int(y) - h // 2
    patch = im[y : y + h, x : x + w]
    if patch.shape[:2] != (h, w):
        return
    patch[:] = (patch * a + foreground) // 255


def line(im, p, q, c, t=1):
    cv.line(im, p, q, c, t, AA)


def square(im, x, y, c):
    cv.rectangle(im, (x, y - 6), (x + 16, y + 6), c, 2, AA)


def lane_measurements(im, row, floor):
    if not row["candidate_lines"]:
        return []
    # Display filtering only. Never extend model output beyond its current frame.
    top_limit = 280
    hsv = cv.cvtColor(im[top_limit:floor], cv.COLOR_BGR2HSV)
    val = cv.cvtColor(im[top_limit:floor], cv.COLOR_BGR2GRAY).astype(np.int16)
    visible = np.ones_like(val, dtype=bool)
    for obj in row["detections"]:
        x1, y1, x2, y2 = boxval(obj["bbox"]).round().astype(int)
        if (
            obj["class_ref"].split(".")[-1] not in ("traffic_light", "traffic_sign")
            and y2 >= top_limit
        ):
            visible[max(0, y1 - top_limit - 3) : y2 - top_limit + 3, max(x1 - 4, 0) : x2 + 4] = (
                False
            )
    out = []
    for line_data in row["candidate_lines"]:
        p = np.asarray(line_data["points"], float)
        p = p[np.argsort(p[:, 1])]
        y0 = max(top_limit, math.ceil(p[0, 1]))
        y1 = min(floor - 1, math.floor(p[-1, 1]))
        if y1 - y0 < 56 or line_data["score"] < 0.48:
            continue
        yy = np.arange(y0, y1 + 1, 2)
        xx = np.interp(yy, p[:, 1], p[:, 0])
        if abs(xx[-1] - xx[0]) > 4.8 * (y1 - y0):
            continue
        y = (yy - top_limit)[:, None]
        x = np.rint(xx[:, None]).astype(int) + np.arange(-14, 15)
        # Compare the stripe with the pavement on both sides.
        slope = np.minimum(np.abs(np.gradient(xx, yy)), 4)
        delta = np.rint(np.clip((yy - y0) * 0.12 + 10 + slope * 3, 13, 46)).astype(int)[:, None]
        valid = (x >= delta) & (x < W - delta)
        x = np.clip(x, delta, W - 1 - delta)
        a = val[y, x]
        b = val[y, x - delta]
        c = val[y, x + delta]
        hue, sat, _ = hsv[y, x].transpose(2, 0, 1)
        white = (sat < 75) & (a >= 85)
        yellow = (hue >= 11) & (hue <= 38) & (sat >= 72) & (a > 94)
        support = (
            (white | yellow)
            & visible[y, x]
            & valid
            & (a >= np.maximum(b, c) + 14)
            & (2 * a - b - c >= 49)
        )
        good = support.sum(axis=1) >= 3
        good &= np.convolve(good.astype(int), np.ones(4, dtype=int), "same") >= 3
        n = int(good.sum())
        if n and yy[good][-1] > 0.72 * floor and yy[good][-1] - yy[good][0] >= 6:
            out.append((p, n))
    return out


def comparable(p, q):
    lo = max(p[0, 1], q[0, 1])
    hi = min(p[-1, 1], q[-1, 1])
    if hi - lo < 42:
        return False
    y = np.linspace(lo, hi, 8)
    dx = np.abs(np.interp(y, p[:, 1], p[:, 0]) - np.interp(y, q[:, 1], q[:, 0]))
    return np.median(dx) < 23 and np.max(dx) < 65


def visible_segments(lines, floor):
    """Stop at the first crossing seen from the car, preserving measured near ends."""
    segments = []
    for p in lines:
        yy = np.arange(max(290, math.ceil(p[0, 1])), min(floor - 1, math.floor(p[-1, 1])) + 1)
        xx = np.interp(yy, p[:, 1], p[:, 0])
        segments.append((yy, xx))
    starts = [0] * len(lines)
    for i, (y, x) in enumerate(segments):
        if not len(y):
            continue
        for j in range(i):
            v, u = segments[j]
            if not len(v):
                continue
            top, bottom = max(y[0], v[0]), min(y[-1], v[-1])
            if bottom <= top:
                continue
            dx = x[top-y[0]:bottom-y[0]+1] - u[top-v[0]:bottom-v[0]+1]
            # The paint has a six-pixel outline. End both strokes before they touch.
            wrong = np.flatnonzero(dx <= 6 if dx[-1] >= 0 else dx >= -6)
            if len(wrong):
                cut = top + wrong[-1] + 1
                starts[i] = max(starts[i], cut - y[0])
                starts[j] = max(starts[j], cut - v[0])
    for p, (y, x), first in zip(lines, segments, starts):
        if len(y) - first >= 12:
            yield p, np.rint(np.column_stack((x[first::2], y[first::2]))).astype(np.int32)


class LaneDisplay:
    def __init__(self, floor, min_history=1):
        self.min_history = min_history
        self.floor = floor
        self.recent = deque(maxlen=5)

    def paint(self, im, row):
        evidence = lane_measurements(im, row, self.floor)
        accepted = []
        for p, n in sorted(evidence, key=lambda z: -z[1]):
            if n < 3 or any(comparable(p, k) for k in accepted):
                continue
            count = sum(
                any(comparable(p, q) and hits >= 5 for q, hits, *_ in frame)
                for frame in self.recent
            )
            # Require consecutive support before drawing a new line. Preserve
            # weak current detections only with strong recent image evidence.
            if not (
                (n >= 7 and count >= min(2, len(self.recent)))
                or (n >= 3 and count >= 3)
                or (n >= 22 and count >= 1)
            ):
                continue
            if count < min(self.min_history, len(self.recent)):
                continue
            accepted.append(p)
        shown = []
        for p, q in visible_segments(accepted, self.floor):
            cv.polylines(im, [q], False, (26, 68, 16), 6, AA)
            cv.polylines(im, [q], False, GREEN, 4, AA)
            shown.append(p)
        self.recent.append(evidence)
        return shown


def boxval(b):
    return np.array([b[k] for k in ("x1", "y1", "x2", "y2")])


def bbox(im, a, c, solid):
    x, y, r, b = a
    w = r - x
    h = b - y
    size = min(w, h)
    if size < 3:
        return
    if solid:
        if size > 28:
            cv.rectangle(im, (x, y), (r, b), DARK, 3, AA)
        cv.rectangle(im, (x, y), (r, b), c, 2 if size > 28 else 1, AA)
    q = min(14, max(3, int(size * 0.23)))
    corners = np.array([
        [(x + q, y), (x, y), (x, y + q)],
        [(x + q, b), (x, b), (x, b - q)],
        [(r - q, y), (r, y), (r, y + q)],
        [(r - q, b), (r, b), (r, b - q)],
    ], np.int32)
    if not solid and size < 20:
        # Adjacent corners can overlap. Preserve the original antialias order.
        for points in corners:
            cv.polylines(im, [points], False, DARK, 3, AA)
            cv.polylines(im, [points], False, c, 1, AA)
        return
    if not solid:
        cv.polylines(im, corners, False, DARK, 3, AA)
    cv.polylines(im, corners, False, c, (3 if size >= 55 else 2) if solid else 1, AA)


names = {
    "car": "汽车",
    "bus": "客车",
    "truck": "卡车",
    "person": "行人",
    "rider": "骑手",
    "bike": "自行车",
    "motor": "摩托车",
    "traffic_light": "信号灯",
    "traffic_sign": "标志牌",
    "train": "列车",
}


def collision(a, b, m=0):
    return a[2] + m > b[0] and b[2] + m > a[0] and a[3] + m > b[1] and b[3] + m > a[1]


# Colors are BGR, the source passed to M2 stays RGB.
SIGNALS = {
    "red": ("红灯", (95, 93, 255)),
    "yellow": ("黄灯", (40, 211, 255)),
    "green": ("绿灯", (141, 239, 58)),
    "unknown": ("待定", (193, 193, 193)),
}
SCENES = {
    "881": "高速公路",
    "331": "城市施工",
    "359": "夜间街道",
    "793": "夜间路口",
    "954": "夜间街区",
}


class Painter:
    def __init__(self, sid, *, glare_strength=0):
        self.tint = np.full((56, W, 3), DARK, np.uint8)
        self.prev = {}
        self.place = {}
        self.variant = None
        self.glare_strength = glare_strength
        self.scene = SCENES.get(sid[:3], "道路感知")
        # Keep the hood out of the display ROI, not the model input.
        self.lanes = LaneDisplay(565, 3) if sid.startswith("331") else LaneDisplay(619)
        self.stats = Counter()

    def annotate(self, im, row):
        solid = [
            t
            for t in row["tracks"]
            if t["state"] == "tracked" and t["current_bbox"] and not t["missed_frames"]
        ]
        used = {t["last_detection_id"] for t in solid}
        for o in row["detections"]:
            if o["detection_id"] not in used:
                bbox(im, tuple(boxval(o["bbox"]).round().astype(int)), WHITE, False)
        current, objects, counts = {}, [], Counter()
        for t in solid:
            key = t["track_id"]
            cls = t["class_ref"].split(".")[-1]
            light = cls == "traffic_light"
            color = CY
            state = None
            if light:
                state = t["signal"]["color"]
                color = SIGNALS[state][1]
                counts[state] += 1
            a = boxval(t["current_bbox"])
            old = self.prev.get(key)
            if old is not None and not light:
                size = a[2:] - a[:2]
                ratio = size / (old[2:] - old[:2])
                shift = np.linalg.norm(a[:2] + a[2:] - old[:2] - old[2:]) / 2
                if shift < 0.35 * np.linalg.norm(size) and np.all((ratio > 0.7) & (ratio < 1.4)):
                    a = 0.65 * a + 0.35 * old
            current[key] = a
            if light:
                a = a + [-3, -3, 3, 3]
            bb = tuple(map(int, np.clip(a.round(), [0, 0, 0, 0], [W - 1, H - 1, W - 1, H - 1])))
            x, y, r, b = bb
            size = max(r - x, b - y)
            if min(r - x, b - y) < 4:
                continue
            bbox(im, bb, color, True)
            # Use track IDs only for smoothing and stable label placement.
            if light:
                if state == "unknown":
                    continue
                label, priority = SIGNALS[state][0], 0
            elif size >= 42:
                label = names.get(cls, cls)
                priority = 2 if cls == "traffic_sign" else 1
            else:
                continue
            objects.append((priority, key not in self.place, -size, key, bb, color, label))
        self.prev = current
        labels, places = [], {}
        obstacles = [item[4] for item in objects]
        for priority, _, _, key, bb, color, text in sorted(objects):
            x, y, r, b = bb
            sz = 15 if priority == 0 else 14
            w, h = glyph(text, sz, 1).shape[1] + 12, sz + 9
            left = (x + r - w) // 2 if r - x < w else x
            positions = [
                (left, y - h - 4),
                (left, b + 4),
                (r - w, y - h - 4),
                (r + 5, (y + b - h) // 2),
                (x - w - 5, (y + b - h) // 2),
            ]
            for loc in sorted(range(len(positions)), key=lambda j: j != self.place.get(key)):
                u, v = positions[loc]
                u = max(3, min(u, W - w - 3))
                rect = (u, v, u + w, v + h)
                if v < 61 or v + h > H - 45:
                    continue
                if any(collision(rect, l, 3) for l in labels) or any(
                    collision(rect, ob, 1) for ob in obstacles
                ):
                    continue
                labels.append(rect)
                places[key] = loc
                cv.rectangle(im, (u, v), (u + w, v + h), DARK, -1)
                cv.rectangle(im, (u, v), (u + w, v + h), color, 1, AA)
                txt(im, text, u + w // 2, v + h // 2, sz, WHITE, 1, "c")
                break
        self.place = places
        return counts, len(solid)

    def paint(self, raw, record, cutoff, total=None, road_labels=None):
        if raw.shape != (H, W, 3):
            raise ValueError("Overlay expects 1280x720 RGB frames")
        selected = record["detection"]["variant_id"]
        if selected != self.variant:
            self.lanes.recent.clear()
            self.prev.clear()
            self.place.clear()
            self.variant = selected
        obs = record["observation"]
        row = {
            "detections": [o for o in record["detection"]["objects"] if o["score"] >= cutoff],
            "tracks": record["tracking"]["tracks"],
            "candidate_lines": [] if obs["decision"].get("reason") == "unstructured" else obs["candidates"],
        }
        im = cv.cvtColor(raw, cv.COLOR_RGB2BGR)
        shown = self.lanes.paint(im, row)
        self.stats[len(shown)] += 1
        for obj in row["detections"]:
            if obj["class_ref"].split(".")[-1] in ("traffic_light", "traffic_sign"):
                continue
            x, y, r, b = boxval(obj["bbox"]).round().astype(int)
            if b > 275 and r > x and b > y:
                cv.cvtColor(raw[y:b, x:r], cv.COLOR_RGB2BGR, dst=im[y:b, x:r])
        if "road" in record:
            from ..modules.m3_segmentation.road import read_road, tint_road
            tint_road(im, read_road(record) if road_labels is None else road_labels)
        counts, n = self.annotate(im, row)
        for area in (im[:56], im[-44:]):
            cv.addWeighted(area, 0.14, self.tint[:len(area)], 0.86, 0, area)
        line(im, (25, 39), (33, 17), CY, 3)
        line(im, (54, 39), (46, 17), CY, 3)
        line(im, (39, 38), (39, 32), WHITE, 2)
        line(im, (39, 25), (39, 19), WHITE, 2)
        txt(im, "2DUPS", 65, 28, 23)
        txt(im, self.scene, 177, 28, 20)
        txt(im, "信号灯", 322, 28, 17, PALE)
        for j, (state, (name, color)) in enumerate(SIGNALS.items()):
            x = 407 + j * 105
            cv.circle(im, (x, 28), 6, color, -1, AA)
            txt(im, name, x + 14, 28, 16, color)
            txt(im, str(counts[state]), x + 56, 28, 19, WHITE, 2)
        txt(im, "跟踪", 855, 28, 17, PALE)
        txt(im, str(n), 905, 28, 21, CY, 2)
        txt(im, "自车道", 1016, 28, 17, PALE)
        decision = obs["decision"]
        status, color = {
            "tracked": ("双线稳定", GREEN),
            "recovering": ("恢复确认", AMBER),
            "degraded": ("短时降级", AMBER),
            "lost": ("未锁定", PALE),
        }[decision["state"]]
        visible_pair = all(
            decision[side]
            and any(np.array_equal(decision[side]["points"], points) for points in shown)
            for side in ("observed_left", "observed_right")
        )
        if decision["state"] == "tracked" and not visible_pair:
            status, color = "标线不足", PALE
        txt(im, status, 1090, 28, 19, color)
        y = H - 23
        square(im, 25, y, WHITE)
        txt(im, "检测", 51, y, 16)
        square(im, 115, y, CY)
        txt(im, "目标跟踪", 142, y, 16)
        line(im, (231, y), (255, y), GREEN, 4)
        txt(im, "车道线检测", 267, y, 16)
        if record["detection"]["status"] != "ok" or record["tracking"]["status"] != "ok":
            txt(im, "检测或跟踪失败", 426, y, 16, AMBER)
        elif record["segmentation"]["status"] == "failed":
            txt(im, "车道模块失败", 426, y, 16, AMBER)
        elif selected == "enhanced":
            label = "夜间提亮 · 减眩光" if self.glare_strength else "夜间提亮"
            txt(im, label, 426, y, 16, CY)
        else:
            txt(im, "灯色按目标分别确认", 426, y, 15, PALE, 0)
        offset = decision["offset_widths"]
        if "road" in record:
            reasons = record["road_stats"]["reasons"]
            square(im, 674, y, (240, 200, 75))
            txt(im, "可行驶区", 701, y, 16)
            warnings = {"upstream_failed": "输入失效", "damage_failed": "坑洞检测失效",
                        "illumination_jump": "光照突变",
                        "pit": "疑似坑洞", "occlusion": "大面积遮挡", "weak_road": "路面不清",
                        "possible_damage": "路面待核实", "unstructured": "非结构化道路",
                        "lane_disagreement": "车道冲突", "no_lane_pair": "双线待确认"}
            warning = next((v for k, v in warnings.items() if k in reasons), "")
            txt(im, warning or "正常", 840, y, 16, AMBER if warning else GREEN)
        elif decision["state"] == "tracked" and visible_pair and offset is not None:
            txt(im, f"偏移  {offset:+.2f}  车道宽", 740, y, 16, PALE)
        txt(im, f"F {record['index']:04d}    {record['t']:05.2f} s", W - 24, y, 16, WHITE, 2, "r")
        if total is not None:
            cv.rectangle(im, (0, H - 3), (int(W * (record["index"] + 1) / total), H - 1), CY, -1)
        return im


def make_painter(manifest, sid, glare_strength):
    sample = next(s for s in manifest.samples if s.sample_id == sid)
    painter = Painter(sid, glare_strength=glare_strength)
    if manifest.source in {"VIL-100", "CN-Driving"}:
        # Keep the dashboard out of the visualization, leaving M3 unchanged.
        painter.scene = sample.slice_tags[-1] if sample.slice_tags else "国内道路"
        # Per-camera visible road bounds in the normalized 720p image.
        # Low-mounted 960x480 cameras have no dashboard at row 480.
        floors = {
            "truck": 590, "curve": 675, "rush": 675, "night": 675,
            "trees": 510, "dense": 450, "pass": 450, "solo": 675,
            "overpass": 675, "sweep": 675, "haze": 640,
        }
        painter.lanes.floor = floors.get(sid, 550 if manifest.source == "CN-Driving" else 480)
    return painter


def render(manifest, sid, folder):
    """Replay stored predictions with the original M0 orientation and frame order."""
    cv.setNumThreads(2)
    summary = json.loads((folder / "summary.json").read_text())
    if (summary["manifest"], summary["sample_id"]) != (manifest.manifest_id, sid):
        raise ValueError("Manifest or sample mismatch")
    sample = next(s for s in manifest.samples if s.sample_id == sid)
    with av.open(str(REPO_ROOT / sample.media_ref.uri)) as src:
        fps = src.streams.video[0].average_rate
    total = summary["frames"]
    painter = make_painter(manifest, sid, summary.get("m1_glare_strength", 0))
    target = folder / "perception.mp4"
    temp = folder / "perception.partial.mp4"
    frames = M0DataIngest().iter_sample(manifest, sid, max_frames=total, attach_annotations=False)
    with (
        (folder / "frames.jsonl").open() as log,
        av.open(str(temp), "w", options={"movflags": "+faststart"}) as out,
    ):
        if manifest.source == "VIL-100":
            out.metadata["comment"] = (
                f"VIL-100 {sample.slice_tags[:1]}, Yujun Zhang et al. (ICCV 2021). "
                "https://github.com/yujun0-0/MMA-Net/tree/main/dataset "
                "CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/ "
                "Adapted for 720p perception replay with 2DUPS overlays."
            )
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height = W, H
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "19", "preset": "fast", "threads": "4", "g": "60"}
        count = 0
        for raw, entry in zip(frames, log, strict=True):
            row = json.loads(entry)
            m = raw.metadata
            if (row["index"], row["frame"], row["t"]) != (count, m.frame_id, m.timestamp):
                raise ValueError("Logged frame mismatch")
            selected = logged_variant(row, summary)
            for branch in ("detection", "tracking", "segmentation", "observation"):
                obj = row[branch]
                if (
                    obj["sequence_id"],
                    obj["frame_id"],
                    obj["variant_id"],
                    obj["coordinate_space"],
                ) != (m.sequence_id, m.frame_id, selected, m.coordinate_space):
                    raise ValueError(f"{branch} alignment failure")
            pixels = (gamma_rgb(raw.image_rgb, summary["m1_gamma"], summary.get("m1_glare_strength", 0))
                      if selected == "enhanced" else raw.image_rgb)
            im = painter.paint(pixels, row, summary["display_score"], total)
            for packet in stream.encode(av.VideoFrame.from_ndarray(im, format="bgr24")):
                out.mux(packet)
            count += 1
        if count != total:
            raise ValueError("Truncated input")
        for packet in stream.encode():
            out.mux(packet)
    temp.replace(target)
    print(
        f"{sid}: rendered {count} frames to {target.name}, lane line counts {dict(painter.stats)}",
        flush=True,
    )
