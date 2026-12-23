"""Download pinned coursework data, using disjoint image groups for adaptation and audit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import random
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/assignment-5"
INIT = ROOT / "checkpoints/assignment-5/cityscapes"
BASE = "https://huggingface.co/"
BDD = BASE + "datasets/dgural/bdd100k/resolve/c2e7f266756bcd07b87f1a45a35937c8eac20241/"
POT = BASE + "datasets/keremberke/pothole-segmentation/resolve/2f3f894574938ff122f1f8d6be289897c337c37c/data/"
SEG = BASE + "nvidia/segformer-b0-finetuned-cityscapes-1024-1024/resolve/21b3847fae21ddee674abd31129307b6a1235bd9/"
CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--max-time", "120", "--retry", "3", "-o", str(tmp), url], check=True)
        if expected and digest(tmp) != expected:
            raise ValueError(f"Invalid download {path}")
        tmp.replace(path)
    if expected and digest(path) != expected:
        raise ValueError(f"Checksum failed for {path}")


def select(samples):
    groups = set()
    selected = []
    random.Random(5026).shuffle(samples)
    for item in samples:
        key = Path(item["filepath"]).stem
        group = key.split("-")[0]
        if group in groups or not item.get("drivable") or not item.get("detections"):
            continue
        groups.add(group)
        boxes = [[CLASSES.index(obj["label"]), *obj["bounding_box"]]
                 for obj in item["detections"]["detections"] if obj["label"] in CLASSES]
        record = {k: item[k]["label"] for k in ("weather", "scene", "timeofday")}
        record.update(id=key, boxes=boxes, split="train" if len(selected) < 240 else
                      "val" if len(selected) < 288 else "test")
        selected.append(record)
        if len(selected) == 384:
            return selected
    raise ValueError("Insufficient distinct groups")


def download_pair(row):
    key = row["id"]
    for name, sub, ext in (("image", "data", "jpg"), ("mask", "fields/drivable", "png")):
        dest = DATA / (key + "." + ext)
        fetch(BDD + sub + "/" + dest.name, dest)
        row[name + "_sha256"] = digest(dest)
    return row


def main():
    fetch(BDD + "samples.json", DATA / "samples.json",
          "1e8853904e2926c434557bb90a36b1638ac03ebb77adfc21f04d821a6a998a09")
    for split, checksum in {
        "train": "2d6f8d27ccaff5ed1d3b97b1d8fc3ef3d99dedee860bdbd8b0d5658871dee2f7",
        "valid": "85a1cef607029b91b86fb506af9541f609cb347d81ff95f00253a5cf967b769d",
        "test": "0e172692af7847283bbb6e627be3a270c481e32373376013f272f9070e2f54c9",
    }.items():
        fetch(POT + split + ".zip", DATA / (split + ".zip"), checksum)
    for file, checksum in {
        "config.json": "649ba4afbaa11ee730b14ad5e31bd50f2e2d5be661a291e31a91512510dba8d9",
        "pytorch_model.bin": "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c",
    }.items():
        fetch(SEG + file, INIT / file, checksum)
    records = select(json.loads((DATA / "samples.json").read_text())["samples"])
    (DATA / "selection.json").write_text(json.dumps(records))
    with ThreadPoolExecutor(8) as workers:
        for i, row in enumerate(workers.map(download_pair, records)):
            if (i + 1) % 24 == 0:
                print(i + 1, row["split"], flush=True)
    (DATA / "index.json").write_text(json.dumps(records, separators=(",", ":")))


if __name__ == "__main__":
    main()
