"""Index verified 720p clips. Preserve capture time, never interpolate frames."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import av
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.contracts import DatasetManifest, Ref, Sample
from twodups.data.manifest import dump
from twodups.utils.config import REPO_ROOT, load

# Labels come from inspection of unannotated frames, independent of detector output.
# Jiqing clips are the first 300 frames of the named MOV. Dojo IDs are source
# sequence identifiers, with each supplied JPEG used exactly once in numeric order.
SCENES = {
    "jq249": ("IMG_0249.MOV", 300, "高速跟车"),
    "jq252": ("IMG_0252.MOV", 300, "高速直道"),
    "jq260": ("IMG_0260.MOV", 300, "分流与桥影"),
    "jq264": ("IMG_0264.MOV", 300, "高速缓弯"),
    "jq267": ("IMG_0267.MOV", 300, "隧道出口逆光"),
    "jq305": ("IMG_0305.MOV", 300, "山间高速"),
    "jq309": ("IMG_0309.MOV", 300, "驶入隧道"),
    "dj11882": ("080456_s20-396_1698982201.0_1698982221.0", 90, "非机动车过街"),
    "dj12304": ("185507_s20-243_1671796035.0_1671796061.0", 130, "夜间灯控路口"),
    "dj12928": ("190801_s20-411_1700569625.0_1700569645.0", 99, "夜间城市直道"),
    "dj13432": ("084809_s20-199_1686015349.0_1686015360.0", 54, "日间路口转向"),
    "dj13708": ("063711_s20-446_1706227302.0_1706227322.0", 99, "城市车流与行人"),
    "dj14948": ("161503_s20-190_1706615315.0_1706615335.0", 99, "夜市人车混行"),
    "dj15428": ("134330_s20-183_1702455272.0_1702455289.0", 84, "林荫路口"),
    "dj16722": ("094935_s20-466_1680591862.0_1680591882.0", 99, "雨天跟车"),
}


def validate_clip(path, sid, expected):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        allowed = (30, 30000 / 1001) if sid.startswith("jq") else (5,)
        if stream.has_b_frames:
            raise ValueError(f"Use a low-delay encode without B frames for {sid}")
        if fps not in allowed:
            raise ValueError(f"Unexpected rate {fps} for {sid}")
        count = 0
        for i, frame in enumerate(container.decode(stream)):
            if (frame.width, frame.height) != (1280, 720) or abs(frame.time * fps - i) > .01:
                raise ValueError(f"Unexpected dimensions or timestamp at {sid} frame {i}")
            count += 1
        if count != expected:
            raise ValueError(f"Expected {expected} frames for {sid}, got {count}")
    return fps


def _fingerprints(path):
    """Audit the one-packet/one-frame contract and exact input to M1."""
    with av.open(str(path)) as container:
        convert = av.video.reformatter.VideoReformatter()
        for packet in container.demux(video=0):
            if not packet.size:
                continue
            frames = packet.decode()
            if packet.pts is None or len(frames) != 1 or frames[0].pts != packet.pts:
                raise ValueError("Each sliced replay packet must return its own picture")
            frame = frames[0]
            rgb = convert.reformat(frame, format="rgb24").to_ndarray()
            yield frame.pts * frame.time_base, hashlib.sha256(rgb.tobytes()).digest()


def make_sliced_copy(source, destination):
    """Offline variant for 4:4:4 cameras. SLICE threads work within one picture."""
    if destination.exists():
        raise FileExistsError(destination)
    with av.open(str(source)) as reader:
        original = reader.streams.video[0]
        if original.pix_fmt != "yuvj444p" or original.has_b_frames:
            raise ValueError("Expected low-delay full-range 4:4:4 input")
        with av.open(str(destination), "w") as writer:
            stream = writer.add_stream("libx264", rate=original.average_rate, options={
                "preset": "ultrafast", "qp": "0", "tune": "zerolatency",
                "x264-params": "slices=8:threads=4:bframes=0:scenecut=0",
            })
            stream.width, stream.height = original.width, original.height
            stream.pix_fmt, stream.time_base = original.pix_fmt, original.time_base
            for frame in reader.decode(video=0):
                for packet in stream.encode(frame):
                    writer.mux(packet)
            for packet in stream.encode():
                writer.mux(packet)
    if list(_fingerprints(source)) != list(_fingerprints(destination)):
        raise ValueError("Slicing changed RGB pixels or timestamps")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--media", type=Path, default=Path("data/processed/cn-roads"))
    ap.add_argument("--sliced-output", type=Path,
                    help="New directory for an alternate manifest and lossless, sliced dj15428")
    args = ap.parse_args()
    media_root = (REPO_ROOT / args.media).resolve()
    dest = (REPO_ROOT / (args.sliced_output or args.media)).resolve()
    if not all(p.is_relative_to(REPO_ROOT / "data/processed") for p in (media_root, dest)):
        ap.error("place normalized videos under data/processed/")
    if args.sliced_output:
        dest.mkdir(parents=True, exist_ok=False)
    ref = (dest / "manifest.yaml").relative_to(REPO_ROOT)
    manifest = DatasetManifest("cn-roads-v1", "1", "CN-Driving", "See individual source terms",
                               splits={"holdout": list(SCENES)}, config_ref=str(ref))
    for sid, (source, count, title) in SCENES.items():
        path = media_root / f"{sid}.mp4"
        if args.sliced_output and sid == "dj15428":
            validate_clip(path, sid, count)
            make_sliced_copy(path, dest / path.name)
            path = dest / path.name
        fps = validate_clip(path, sid, count)
        media = Ref(str(path.relative_to(REPO_ROOT)), "video",
                    "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
        manifest.samples.append(Sample(sid, sid, media, slice_tags=[source, title], fps=fps))
    dump(manifest, dest / "manifest.yaml")
    common = load(REPO_ROOT / "configs/common.yaml")
    common["dataset"].update(name=manifest.source, manifest=str(ref))
    (dest / "common.yaml").write_text(yaml.safe_dump(common, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
