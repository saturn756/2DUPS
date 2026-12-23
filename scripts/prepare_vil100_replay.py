"""Build development or held-out 720p, 10 Hz H.264 replays from an existing VIL-100 JPEGImages folder."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import av
import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.contracts import DatasetManifest, Ref, Sample
from twodups.data.manifest import dump
from twodups.utils.config import REPO_ROOT, load

# IDs and crops refer to the dataset frames before resizing. No temporal edits.
CLIPS = {
    "city": ("4_Road027_Trim011_frames", "林荫主路"),
    "truck": ("9_Road028_Trim005_frames", "跟车过路口"),
    "junction": ("1269_Road022_Trim002_frames", "傍晚路口"),
    "dense": ("125_Road018_Trim007_frames", "拥挤车流"),
    "curve": ("25_Road015_Trim006_frames", "匝道弯道"),
    "pass": ("1_Road017_Trim002_frames", "货车并行"),
    "trees": ("1_Road010_Trim002_frames", "多车道高速"),
    "night": ("8_Road033_Trim004_frames", "夜间高速"),
    "turn": ("9_Road026_Trim002_frames", "路口转弯"),
    "rush": ("1_Road014_Trim001_frames", "高速车流"),
}


HOLDOUT = {
    "solo": ("0_Road029_Trim001_frames", "日间少车直道"),
    "overpass": ("0_Road031_Trim001_frames", "日间高速跟车"),
    "sweep": ("2_Road036_Trim003_frames", "高速缓弯"),
    "sunset": ("1269_Road023_Trim003_frames", "傍晚逆光路口"),
    "bridge": ("1_Road001_Trim006_frames", "车流过桥"),
    "hills": ("1_Road013_Trim004_frames", "山区高速"),
    "dazzle": ("6_Road024_Trim001_frames", "夕阳排队"),
    "haze": ("7_Road005_Trim001_frames", "雾天城市路口"),
}


def crop(image, sid):
    """Apply the identical source-space crop to RGB frames and label maps."""
    h, w = image.shape[:2]
    if sid == "truck" and (h, w) == (1080, 1920):
        return image[144:864, 304:1584]
    if sid == "night" and (h, w) == (474, 960):
        return image[:, 59:901]
    if sid in HOLDOUT and (h, w) == (480, 960):
        return image[:, 53:906]
    if sid in {"truck", "night"} or (h, w) not in {(1080, 1920), (720, 1280), (378, 672)}:
        raise ValueError(f"Unexpected size for {sid}: {w}x{h}")
    return image


def sequence_files(folder: Path) -> list[Path]:
    files = sorted(folder.glob("*.jpg"))
    if len(files) != 100 or any(int(f.stem) != int(files[0].stem) + 3*i for i, f in enumerate(files)):
        raise ValueError(f"Expected 100 consecutive VIL-100 frames at stride 3 in {folder}")
    return files


def encode(files: list[Path], target: Path, sid: str) -> None:
    with av.open(str(target), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
        stream.options = {"crf": "15", "threads": "5", "preset": "veryfast", "bf": "0"}
        for f in files:
            image = cv2.imread(str(f))
            if image is None:
                raise ValueError(f"Cannot decode {f}")
            image = crop(image, sid)
            frame = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/assignment-4/VIL100"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/vil100-cn"))
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    scenes = HOLDOUT if args.holdout else CLIPS
    dest = (REPO_ROOT / args.output).resolve()
    if not dest.is_relative_to(REPO_ROOT / "data/processed"):
        parser.error("choose a new directory under data/processed/")
    root = REPO_ROOT / args.dataset_root / "JPEGImages"
    clips = {sid: sequence_files(root / name) for sid, (name, _) in scenes.items()}
    dest.mkdir(parents=True, exist_ok=False)
    manifest = DatasetManifest("vil100-cn-holdout" if args.holdout else "vil100-cn-10", "1", "VIL-100", "CC BY-NC-SA 4.0",
                               splits={"preview": list(scenes)},
                               config_ref=str((dest / "manifest.yaml").relative_to(REPO_ROOT)))
    for sid, frames in clips.items():
        path = dest / f"{sid}.mp4"
        encode(frames, path, sid)
        checksum = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        media = Ref(str(path.relative_to(REPO_ROOT)), "video", checksum)
        manifest.samples.append(Sample(sid, sid, media, slice_tags=list(scenes[sid]), fps=10))
        print(sid, frames[0].parent.name, checksum, flush=True)
    dump(manifest, dest / "manifest.yaml")
    common = load(REPO_ROOT / "configs/common.yaml")
    common["dataset"].update(name=manifest.source, manifest=manifest.config_ref)
    (dest / "common.yaml").write_text(yaml.safe_dump(common, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
