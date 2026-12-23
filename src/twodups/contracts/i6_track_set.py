"""I6 TrackSet: M4 cross-frame identities on the current image plane."""
from __future__ import annotations

from dataclasses import dataclass, field

from .i5_detection_set import SignalState
from .base import BBox, Ref, Status, TrackState


@dataclass
class Track:
    track_id: str
    class_ref: str
    state: TrackState
    current_bbox: BBox | None = None
    confidence: float | None = None
    age: int = 0
    missed_frames: int = 0
    last_detection_id: str | None = None
    history_ref: Ref | None = None
    signal: SignalState | None = None

    def __post_init__(self) -> None:
        if self.signal is not None and (
                not isinstance(self.signal, SignalState) or self.class_ref.split(".")[-1] != "traffic_light"
                or self.current_bbox is None or self.missed_frames or not self.last_detection_id
                or self.state not in (TrackState.NEW, TrackState.TRACKED)
                or (self.state is TrackState.NEW and self.signal.color != "unknown")):
            raise ValueError("Signal requires a matching current light track")
        if self.state is TrackState.LOST and self.current_bbox is not None:
            raise ValueError("Lost track cannot present a stale bbox as current")


@dataclass
class Association:
    method: str
    motion_compensation_used: bool
    match_result_ref: Ref | None = None
    reason: str | None = None


@dataclass
class TrackSet:
    """unreliable 轨迹不得单独作为冲突/相邻关系判据；是否启用几何补偿要可读出。"""

    INTERFACE = "I6"

    sequence_id: str
    frame_id: str
    variant_id: str
    coordinate_space: str
    status: Status
    association: Association
    producer_ref: str
    config_ref: str
    tracks: list[Track] = field(default_factory=list)
    detection_missing: bool = False
    reason: str | None = None
    schema_version: str = "1.0"
