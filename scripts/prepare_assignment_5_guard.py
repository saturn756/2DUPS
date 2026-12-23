"""Verify/download the RDD2022-China split, road damage weights and ORFD example RGB."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import yaml

from prepare_assignment_5 import ROOT, DATA, fetch, digest

sys.path.insert(0, str(ROOT / "src"))
from twodups.contracts import DatasetManifest, Ref, Sample
from twodups.data.manifest import dump
from twodups.utils.config import load

RDD = "https://huggingface.co/datasets/dronefreak/RDD2022/resolve/992911b855dc45b5be66a6efcd11b9a04f660ed0/"
ORFD = "https://raw.githubusercontent.com/chaytonmin/Off-Road-Freespace-Detection/50e63d24836198e8fb5af707e521f414104b4876/doc/"
CLIPS = [
    ("乡间窄路", 36, "6f28d9d80cb8d0882e8d458040040a214e3d670702c7f352a22e6a0745c6a919"),
    ("乡间土路", 41, "cbfc3ef24e350966f6c7dc736678e8dccb451ac6e3a282571a71b8d0518b9b0d"),
    ("林地小路", 41, "29dfb848095ee0a76a4b2be32a92fbf94412df25d95e8c2e38bd02cf1c617f94"),
]


def prepare_orfd():
    import av
    from PIL import Image, ImageSequence
    dest = ROOT / "data/processed/orfd"
    dest.mkdir(exist_ok=True, parents=True)
    ref = str((dest / "manifest.yaml").relative_to(ROOT))
    manifest = DatasetManifest("orfd-examples", "1", "CN-Driving", "ORFD project examples, RGB only",
                               config_ref=ref, splits={"holdout": []})
    for i,(scene, count, sha) in enumerate(CLIPS, 1):
        src = DATA / "orfd" / f"demo{i}.gif"
        fetch(ORFD + src.name, src, sha)
        sid = f"orfd{i}"
        output = dest / (sid+".mp4")
        with Image.open(src) as gif, av.open(str(output), "w") as out:
            if gif.size != (960, 180) or gif.n_frames != count:
                raise ValueError("Unexpected ORFD panel layout")
            stream = out.add_stream("libx264", rate=10)
            stream.width,stream.height,stream.pix_fmt = 1280,720,"yuv420p"
            stream.options = dict(crf="15",preset="fast",bf="0",threads="2")
            # Left third only. No predicted masks or depth maps are inputs.
            for frame in ImageSequence.Iterator(gif):
                rgb = frame.convert("RGB").crop((0,0,320,180)).resize((1280,720), Image.Resampling.BICUBIC)
                for packet in stream.encode(av.VideoFrame.from_image(rgb)):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        media = Ref(str(output.relative_to(ROOT)),"video","sha256:"+digest(output))
        manifest.samples.append(Sample(sid,sid,media,slice_tags=["ORFD",scene],fps=10.))
        manifest.splits["holdout"].append(sid)
    dump(manifest,dest/"manifest.yaml")
    common = load(ROOT/"configs/common.yaml")
    common["dataset"].update(name=manifest.source,manifest=ref)
    (dest/"common.yaml").write_text(yaml.safe_dump(common,allow_unicode=True))


def fetch_rdd(rec):
    path = rec["file"]
    fetch(RDD + path, DATA/"rdd"/Path(path).name, rec["sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments",action="store_true",help="Also fetch the comparison weights and datasets")
    args = ap.parse_args()
    detector = load(ROOT / "configs/m2_detection_bdd100k_yolo11s.yaml")["params"]["detection"]
    fetch("https://huggingface.co/dronefreak/bdd100k-yolo11s/resolve/"
          "1efdf83e6711df20fdd34e40976a1ac7a0d1f256/best.pt",
          ROOT / detector["checkpoint_path"], detector["checkpoint_sha256"])
    cfg = load(ROOT/"configs/assignment_5_guard.yaml")
    for key in (["damage", "segmentation_comparison"] if args.experiments else ["damage"]):
        obj = cfg[key]
        fetch(obj["url"],ROOT/obj["model"],obj["sha256"])
    if args.experiments:
        prepare_orfd()
        rows = json.loads((ROOT/"configs/datasets/assignment-5-rdd.json").read_text())
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch_rdd, rows))
        print("Verified RDD images",len(rows))


if __name__ == "__main__":
    main()
