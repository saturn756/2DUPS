"""Select one of the implemented M0 readers explicitly."""
from __future__ import annotations

from pathlib import Path

from ..bdd100k_loader import VideoLoader
from .base import DatasetAdapter
from .bdd100k import BDD100KAdapter
from .kitti_road import KittiRoadAdapter
from ...contracts.i1_dataset_manifest import DatasetManifest
from ...utils.config import REPO_ROOT


class VIL100VideoAdapter(VideoLoader):
    """VIL-100 clips assembled at 10 fps. Do not parse lane labels as BDD boxes."""

    name = "vil100_video"
    source = "VIL-100"

    def validate(self, manifest: DatasetManifest) -> list[str]:
        return [
            f"{s.sample_id} requires a 10 fps video without box annotations"
            for s in manifest.samples
            if s.media_ref.kind != "video" or s.fps != 10 or s.annotation_ref is not None
        ]


class RoadVideoAdapter(VideoLoader):
    """Unlabelled Chinese road video with the source time base."""

    name = "road_video"
    source = "CN-Driving"

    def validate(self, manifest: DatasetManifest) -> list[str]:
        return [
            f"{s.sample_id} requires a positive frame rate and an unannotated video"
            for s in manifest.samples
            if s.media_ref.kind != "video" or not (s.fps and 0 < s.fps <= 240)
            or s.annotation_ref is not None
        ]


def build(manifest: DatasetManifest, *, root: str | Path = REPO_ROOT,
          decoder: str = "cpu") -> DatasetAdapter:
    if decoder != "cpu" and manifest.source not in {"CN-Driving", "VIL-100"}:
        raise ValueError("NVDEC is enabled only for low-delay CN-Driving and VIL-100 clips")
    if manifest.source == "BDD100K":
        return BDD100KAdapter(manifest, root=root)
    if manifest.source == "VIL-100":
        return VIL100VideoAdapter(manifest, root=root, decoder=decoder)
    if manifest.source == "CN-Driving":
        return RoadVideoAdapter(manifest, root=root, decoder=decoder)
    if manifest.source == "KITTI_ROAD":
        return KittiRoadAdapter(manifest, root=root)
    raise ValueError(f"No M0 adapter is available for {manifest.source!r}")
