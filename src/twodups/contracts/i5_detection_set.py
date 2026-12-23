"""I5 DetectionSet: current-frame detection output."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from .base import BBox, Status
from .i2_calibrated_frame import ImageSize


@dataclass(frozen=True)
class SignalState:
    """Color evidence for one traffic light. Score is not a calibrated probability."""

    color: str
    score: float
    reason: str

    def __post_init__(self) -> None:
        if self.color not in {"red", "yellow", "green", "unknown"} or not self.reason:
            raise ValueError("Invalid signal color or reason")
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("Invalid signal score")
        if (self.color == "unknown") != (self.score == 0):
            raise ValueError("Only unknown signals have zero support")


@dataclass
class Detection:
    detection_id: str
    class_ref: str                             # 必须能在类别模式中解析
    bbox: BBox
    score: float
    signal: SignalState | None = None

    def __post_init__(self) -> None:
        if self.signal is not None and (not isinstance(self.signal, SignalState) or
                                        self.class_ref.split(".")[-1] != "traffic_light"):
            raise ValueError("Only a traffic light can have signal evidence")
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("Detection score must be within [0, 1]")


@dataclass
class DetectionSet:
    """检测为空也要给出空集合与状态，区分“确实没有目标”与“检测失败”。"""

    INTERFACE = "I5"

    sequence_id: str
    frame_id: str
    variant_id: str
    coordinate_space: str
    image_size: ImageSize
    status: Status
    class_schema_ref: str
    producer_ref: str
    config_ref: str
    objects: list[Detection] = field(default_factory=list)
    detection_missing: bool = False
    reason: str | None = None
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if self.status is Status.OK and self.detection_missing:
            raise ValueError("OK detection cannot be marked missing")
        if self.status is not Status.OK and self.objects:
            raise ValueError("Failed detection cannot masquerade as current objects")
