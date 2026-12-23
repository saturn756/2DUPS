"""Rebuild the four supplementary driving replays from pinned source clips."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import av
import yaml

from prepare_assignment_5 import ROOT, digest, fetch

sys.path.insert(0, str(ROOT / "src"))
from twodups.contracts import DatasetManifest, Ref, Sample
from twodups.data.manifest import dump
from twodups.utils.config import load


def validate(path, row):
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        if stream.has_b_frames or stream.average_rate != row["fps"]:
            raise ValueError(f"Unexpected frame rate or delayed frames in {path}")
        n = 0
        for i, frame in enumerate(reader.decode(stream)):
            if (frame.width, frame.height) != (1280, 720) or abs(frame.time * row["fps"] - i) > .01:
                raise ValueError(f"Unexpected dimensions or timestamp in {path}")
            n += 1
        if n != row["count"]:
            raise ValueError(f"Expected {row['count']} frames in {path}")


def normalize(src, target, row):
    rate = str(row["fps"])
    filters = row["filters"] + ",settb=1/" + rate + ",setpts=N"
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / target.name
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-ss", str(row["offset"]),
                        "-i", str(src), "-an", "-vf", filters, "-fps_mode", "cfr", "-r", rate,
                        "-frames:v", str(row["count"]), "-pix_fmt", "yuv420p", "-c:v", "libx264",
                        "-preset", "fast", "-crf", "16", "-bf", "0", "-movflags", "+faststart",
                        str(tmp)], check=True)
        validate(tmp, row)
        tmp.rename(target)


def main():
    rows = json.loads((ROOT / "configs/datasets/cn-extra30.json").read_text())
    folder = ROOT / "data/processed/cn-extra30"
    folder.mkdir(parents=True, exist_ok=True)
    ref = str((folder / "manifest.yaml").relative_to(ROOT))
    manifest = DatasetManifest("cn-extra30", "1", "CN-Driving",
                               "Independent video samples for local research. See sources.json.",
                               config_ref=ref, splits={"holdout": [r["sid"] for r in rows]})
    source_log = folder / "sources.json"
    previous = {r["sid"]: r for r in json.loads(source_log.read_text())} if source_log.exists() else {}
    for row in rows:
        sid = row["sid"]
        path = folder / (sid + ".mp4")
        if not path.exists():
            src = ROOT / "data/raw/cn-extra30" / path.name
            fetch(row["source"], src, row["raw_sha256"])
            normalize(src, path, row)
        else:
            validate(path, row)
            old = previous.get(sid, row)
            if old["raw_sha256"] != row["raw_sha256"] or digest(path) != old["checksum"]:
                raise ValueError(f"Unverified local clip {path}")
        checksum = digest(path)
        if checksum != row["checksum"]:
            print(f"{sid}: encoding differs from reference. Keep this run separate.")
        row["checksum"] = checksum
        media = Ref(str(path.relative_to(ROOT)), "video", "sha256:" + checksum)
        manifest.samples.append(Sample(sid, sid, media, slice_tags=[row["scene"]], fps=float(row["fps"])))
    dump(manifest, folder / "manifest.yaml")
    common = load(ROOT / "configs/common.yaml")
    common["dataset"].update(name=manifest.source, manifest=ref)
    (folder / "common.yaml").write_text(yaml.safe_dump(common, allow_unicode=True))
    source_log.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(ref)


if __name__ == "__main__":
    main()
