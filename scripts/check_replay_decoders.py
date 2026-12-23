"""Compare current-frame decoder output to CPU on identical registered videos."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twodups.data.bdd100k_loader import replay_decoder
from twodups.data.manifest import load
from twodups.modules.m0_data_ingest import M0DataIngest
from twodups.utils.config import REPO_ROOT


def compare(manifest, sample):
    selected = replay_decoder(REPO_ROOT, sample.media_ref, "nvdec")
    software = M0DataIngest()
    other = M0DataIngest({"params": {"decoder": selected}})
    sid = sample.sample_id
    left, right = (m.iter_sample(manifest, sid, attach_annotations=False) for m in (software, other))
    digest = hashlib.sha256()
    count = 0
    for a, b in zip(left, right, strict=True):
        if a.metadata != b.metadata or not np.array_equal(a.image_rgb, b.image_rgb):
            raise ValueError(f"{sid}: decoder mismatch at frame {count}")
        digest.update(a.image_rgb)
        count += 1
    if not count:
        raise ValueError(f"{sid}: no frames")
    return {"sample": sid, "frames": count, "decoder": selected,
            "hardware_compared": selected == "nvdec", "rgb_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.manifests:
        manifest = load(REPO_ROOT / path)
        for sample in manifest.samples:
            print(json.dumps(compare(manifest, sample)), flush=True)


if __name__ == "__main__":
    main()
