"""Assignment 5: current-frame obstacle veto and explicit abstention on weak evidence."""
import hashlib

import cv2
import numpy as np

from ...contracts import ImageSize, Ref, SegmentationMap, Status
from ...utils.config import REPO_ROOT, load

CONFIG = "configs/assignment_5.yaml"
BACKGROUND, FREE, BLOCKED, PIT, UNKNOWN = range(5)


def clean(mask, area):
    _, idx, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= area
    keep[0] = False
    return keep[idx]


def component_mask(prob, threshold, area, margin):
    core = clean(prob >= threshold, area)
    if margin and core.any():
        k = 2 * margin + 1
        core = cv2.dilate(core.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    return core


def free_candidate(prob, cfg):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = (cv2.GaussianBlur(prob, (5, 5), 0) >= cfg["road_threshold"]).astype(np.uint8)
    return clean(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cfg["min_area"])


def damage_masks(boxes, size, shape, spec):
    """Convert same-frame D40 boxes to two disjoint masks at the fusion resolution."""
    width, height = size
    h, w = shape
    danger = np.zeros(shape, bool)
    uncertain = np.zeros(shape, bool)
    for score, x1, y1, x2, y2 in boxes:
        if not (0 <= score <= 1 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Invalid D40 detection")
        if score < spec["uncertain"]:
            continue
        target = danger if score >= spec["warning"] else uncertain
        m = spec["margin"]
        target[max(0,int(y1*h/height)-m):int(np.ceil(y2*h/height))+m,
               max(0,int(x1*w/width)-m):int(np.ceil(x2*w/width))+m] = True
    return danger, uncertain & ~danger


def fuse(scores, objects, size, cfg, *, lane=None, brightness=None, previous=None, failed=False,
         damage_boxes=(), damage_failed=False):
    """Size is the source (width, height). Fuse at model resolution, never extend by history."""
    width, height = size
    if (scores.ndim != 3 or scores.shape[0] not in (1, 2) or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1):
        raise ValueError("Expected road and optional hazard probabilities")
    road = scores[0]
    pit = scores[1] if len(scores) == 2 else None
    h, w = road.shape
    mask = free_candidate(road, cfg)
    blocked = np.zeros_like(mask)
    for obj in objects:
        if (obj["score"] < cfg["object_threshold"] or
                obj["class_ref"].split(".")[-1] not in cfg["obstacles"]):
            continue
        b = obj["bbox"]
        x1, y1, x2, y2 = [b[k] for k in ("x1", "y1", "x2", "y2")]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Obstacle outside the aligned frame")
        blocked[int(y1*h/height):int(np.ceil(y2*h/height)),
                int(x1*w/width):int(np.ceil(x2*w/width))] = True
    danger = np.zeros_like(mask) if pit is None else component_mask(
        pit, cfg["pit_threshold"], cfg["pit_area"], cfg["pit_margin"])
    reasons = []
    guard = cfg.get("guard")
    weak = None
    if guard:
        strong, weak = damage_masks(damage_boxes, size, mask.shape, guard["damage"])
        danger |= strong
        weak &= mask & ~blocked
        if damage_failed:
            reasons.append("damage_failed")
        if weak.any():
            reasons.append("possible_damage")
        if guard["unstructured"]:
            reasons.append("unstructured")
    if failed:
        reasons.append("upstream_failed")
    if brightness is not None and previous is not None:
        delta = abs(brightness - previous)
        if (delta >= cfg["brightness_jump"] or
                (guard and delta >= guard["exposure"]["jump"] and
                 max(brightness, previous) >= guard["exposure"]["ratio"] * max(1, min(brightness, previous)))):
            reasons.append("illumination_jump")
    if blocked[h//2:].mean() >= cfg["occlusion_fraction"]:
        reasons.append("occlusion")
    if mask.mean() < cfg["min_support"]:
        reasons.append("weak_road")
    if lane is not None:
        if lane["state"] != "tracked" or not all(lane.get("observed_" + k) for k in ("left", "right")):
            reasons.append("no_lane_pair")
        else:
            corridor = np.zeros((h, w), np.uint8)
            edges = []
            for name in ("observed_left", "observed_right"):
                xy = np.asarray(lane[name]["points"]) * [w/width, h/height]
                edges.append(xy[xy[:, 1].argsort()])
            polygon = np.vstack((edges[0], edges[1][::-1])).round().astype(np.int32)
            cv2.fillPoly(corridor, [polygon], 1)
            visible = (corridor != 0) & ~blocked
            if visible.any() and mask[visible].mean() < cfg["lane_conflict_threshold"]:
                reasons.append("lane_disagreement")
    if danger.any():
        reasons.append("pit")
    out = np.zeros((h, w), np.uint8)
    out[mask] = FREE
    if reasons:
        out[mask & (road < cfg["caution_threshold"])] = UNKNOWN
    if guard:
        out[weak] = UNKNOWN
        if guard["unstructured"]:
            # An explicit off-road context cannot infer a corridor from lane absence.
            k = 2 * guard["terrain"]["inset"] + 1
            inner = cv2.erode(mask.astype(np.uint8), np.ones((k,k),np.uint8))
            out[mask & ((inner == 0) | (road < guard["terrain"]["confidence"]))] = UNKNOWN
    if failed or damage_failed or "illumination_jump" in reasons or "weak_road" in reasons:
        out[mask] = UNKNOWN
    # Isolated evidence is too weak for an alert, but cannot be labelled free.
    if pit is not None:
        out[(pit >= cfg.get("pit_uncertain", cfg["pit_threshold"])) & ~danger] = UNKNOWN
    out[blocked] = BLOCKED
    out[danger] = PIT
    return out, dict(reasons=reasons, conflict_pixels=int((mask & blocked).sum()),
                     pit_pixels=int(danger.sum()), candidate_pixels=int(mask.sum()),
                     free_pixels=int((out == FREE).sum()), grid=[w, h])


def tint_road(bgr, labels):
    """Tint the free area only, and outline negative obstacle alerts in orange."""
    if labels.shape != bgr.shape[:2]:
        raise ValueError("Road mask and pixels are not aligned")
    palette = np.array([[0, 0, 0], [62, 42, 0], [0, 0, 0], [0, 53, 123],
                        [0, 12, 22]], np.uint8)
    cv2.add(bgr, (62, 42, 0, 0), dst=bgr, mask=cv2.inRange(labels, FREE, FREE))
    for value in (PIT, UNKNOWN):
        m = cv2.inRange(labels, value, value)
        if cv2.countNonZero(m):
            cv2.add(bgr, tuple(map(int, palette[value])) + (0,), dst=bgr, mask=m)
            if value == PIT:
                contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(bgr, contours, -1, (24, 115, 255), 2, cv2.LINE_AA)


class RoadScene:
    def __init__(self, folder, *, cfg_path=CONFIG, device="cuda:0", capture=False, twin=None,
                 hazard=False, guard=False, unstructured=False):
        self.cfg_path = cfg_path
        self.cfg = load(REPO_ROOT / cfg_path)
        self.damage = None
        if guard:
            from .damage import CONFIG as DAMAGE_CONFIG, DamageDetector
            opts = load(REPO_ROOT / DAMAGE_CONFIG)
            self.cfg["guard"] = dict(unstructured=unstructured, **{
                k: opts[k] for k in ("damage", "exposure", "terrain")})
            self.damage = DamageDetector(opts["damage"], device, capture)
        if twin:
            from .twin import CONFIG as TWIN_CONFIG
            spec = load(REPO_ROOT / TWIN_CONFIG)
            self.cfg.update(model=TWIN_CONFIG, scale=twin, negative_obstacle_head=hazard,
                            **spec["fusion"])
            if hazard:
                self.cfg["hazard_model"] = load(REPO_ROOT / spec["root"] / f"{twin}-hazard/head.yaml")
            self.model_cfg = spec["variants"][twin]
            self.predict = None
        else:
            from .road_net import RoadPredictor
            self.model_cfg = load(REPO_ROOT / self.cfg["model"])
            self.predict = RoadPredictor(self.model_cfg, device=device, capture=capture)
        self.folder = folder / "road"
        self.folder.mkdir(exist_ok=False)
        self.previous = None

    def process(self, image, row, *, road_scores=None):
        det = row["detection"]
        sid, frame, variant = det["sequence_id"], row["frame"], row["m1"]["variant"]
        h, w = image.shape[:2]
        for k in ("detection", "tracking", "segmentation", "observation"):
            part = row[k]
            if (part["sequence_id"], part["frame_id"], part["variant_id"], part["coordinate_space"]) != (
                    sid, frame, variant, "pixel"):
                raise ValueError("Road fusion requires aligned I3, I5, I6 and Assignment 4 data")
            # I6 carries frame identity, not an image size.
            if k != "tracking" and part.get("image_size", part.get("source_size")) != {"width": w, "height": h}:
                raise ValueError("Road fusion size mismatch")
        brightness = row["m1"]["exposure"].get("brightness_mean")
        prev = self.previous
        continuous = prev is not None and prev[:3] == (sid, row["index"] - 1, variant)
        self.previous = (sid, row["index"], variant, brightness)
        failed = any(row[k]["status"] == "failed" for k in ("detection", "tracking", "segmentation"))
        if self.predict is None:
            n = 2 if self.cfg["negative_obstacle_head"] else 1
            if road_scores is None and failed:
                road_scores = np.zeros((n, 360, 640), np.float32)
            if road_scores is None or road_scores.shape != (n, 360, 640):
                raise ValueError("TwinLiteNet+ road scores missing or misaligned")
            scores = road_scores
        else:
            scores = self.predict(image)
        boxes, error = [], None
        if self.damage is not None:
            try:
                boxes = self.damage(image)
            except (ValueError, RuntimeError, cv2.error) as exc:
                error = str(exc) or type(exc).__name__
        grid, stats = fuse(scores, det["objects"], (w, h), self.cfg,
                           damage_boxes=boxes, damage_failed=error is not None,
                           lane=row["observation"]["decision"], brightness=brightness,
                           previous=prev[3] if continuous else None, failed=failed)
        if self.damage is not None:
            stats.update(damage_boxes=boxes, damage_error=error)
        labels = cv2.resize(grid, (w, h), interpolation=cv2.INTER_NEAREST)
        target = self.folder / f"{row['index']:06d}.png"
        params = []
        if hasattr(cv2, "IMWRITE_PNG_FILTER"):
            params = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY,
                      cv2.IMWRITE_PNG_STRATEGY_RLE, cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_NONE]
        success, encoded = cv2.imencode(".png", labels, params)
        if not success:
            raise OSError("Road mask encoding failed")
        with target.open("xb") as f:
            f.write(encoded)
        ref = Ref(target.relative_to(REPO_ROOT).as_posix(), "segmentation_map",
                  "sha256:" + hashlib.sha256(encoded).hexdigest())
        size = ImageSize(w, h)
        status = Status.UNRELIABLE if stats["reasons"] else Status.OK
        mapping = SegmentationMap(sid, frame, variant, "pixel", size, size, ref,
                                  self.cfg_path + "#class_schema", None, status,
                                  "m3.road_scene", self.cfg_path, reason=",".join(stats["reasons"]) or None)
        return labels, mapping, stats


def read_road(row):
    obj = row["road"]
    if (obj["frame_id"] != row["frame"] or obj["variant_id"] != row["m1"]["variant"]
            or obj["sequence_id"] != row["detection"]["sequence_id"] or obj["coordinate_space"] != "pixel"):
        raise ValueError("Misaligned road mask")
    ref = obj["class_map_ref"]
    path = (REPO_ROOT / ref["uri"]).resolve()
    if not path.is_relative_to(REPO_ROOT / "outputs"):
        raise ValueError("Road mask outside outputs")
    buf = path.read_bytes()
    if "sha256:" + hashlib.sha256(buf).hexdigest() != ref["checksum"]:
        raise ValueError("Road mask checksum mismatch")
    mask = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    size = obj["source_size"]
    if (mask is None or mask.shape != (size["height"], size["width"]) or mask.dtype != np.uint8
            or mask.max() > UNKNOWN or obj["map_size"] != size):
        raise ValueError("Invalid road classes or geometry")
    return mask
