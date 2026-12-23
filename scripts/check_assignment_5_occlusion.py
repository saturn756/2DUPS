"""Reproduce the frame-53 coverage ablation for the urban road example."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twodups.data.manifest import load
from twodups.modules.m0_data_ingest import M0DataIngest
from twodups.modules.m3_segmentation import twin, road
from twodups.utils.config import REPO_ROOT


def main():
    root = REPO_ROOT / "outputs/guard-final/dj13708"
    info = json.loads((root/"summary.json").read_text())
    row = json.loads((root/"frames.jsonl").read_text().splitlines()[53])
    assert row["m1"]["variant"] == "raw" and "occlusion" in row["road_stats"]["reasons"]
    manifest = load(REPO_ROOT/"data/processed/cn-roads/manifest.yaml")
    loader = M0DataIngest({"params":{"decoder":info["decoder"]}})
    rgb = next(frame.image_rgb for frame in loader.iter_sample(manifest, "dj13708", max_frames=54,
               attach_annotations=False) if frame.metadata.frame_index == 53)
    cfg = info["road_settings"]
    net = twin.TwinPredictor(info["twin"],capture=info["lane_cuda_graph"])
    scores = net(rgb)[:1]
    candidate = road.free_candidate(scores[0],cfg)
    veto, _ = road.fuse(scores,row["detection"]["objects"],(1280,720),dict(cfg,occlusion_fraction=1.01))
    final = road.read_road(row)[::2,::2]
    counts = [int(candidate.sum()),int((veto==road.FREE).sum()),int((final==road.FREE).sum())]
    s = row["road_stats"]
    if counts != [s["candidate_pixels"],s["candidate_pixels"]-s["conflict_pixels"],s["free_pixels"]]:
        raise ValueError("Ablation differs from stored prediction")
    pictures = []
    for text,mask in zip(["Candidate","Object veto","Final"],[candidate.astype(np.uint8),veto,final]):
        image = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        road.tint_road(image,cv2.resize(mask,(1280,720),interpolation=cv2.INTER_NEAREST))
        panel = cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(panel,40,0,0,0,cv2.BORDER_CONSTANT,value=(52,39,12))
        cv2.putText(panel, f"{text}   /   {counts[len(pictures)]:,}",(18,27),0,.7,(238,239,221),1,cv2.LINE_AA)
        pictures.append(panel)
    if not cv2.imwrite(str(root/"occlusion.jpg"),np.hstack(pictures)):
        raise OSError("Could not save ablation")
    print(counts)


if __name__ == "__main__":
    main()
