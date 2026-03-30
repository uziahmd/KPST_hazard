"""Typed schemas for records and predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class ClipRecord:
    segment_id: str
    task_id: str
    video_id: str
    segment_start_sec: float
    segment_end_sec: float
    video_path: str | None = None


@dataclass(slots=True)
class PredictionResult:
    segment_id: str
    model_name: str
    pred_hazard_label: str = ""
    pred_hazard_present: str = ""
    pred_zone_relation: str = ""
    pred_object_state: str = ""
    pred_object_direction: str = ""
    raw_response: str = ""
    parse_ok: bool = False
    inference_time_sec: float | None = None
    error_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
