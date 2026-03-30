"""Shared path-resolution utilities from repeated notebook helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .constants import ROI_EXTENSIONS, VIDEO_EXTENSIONS


def resolve_video_path(record: Mapping[str, object], base_dir: str) -> Path:
    if "video_path" in record and record.get("video_path"):
        raw = str(record.get("video_path", "")).strip()
        if raw:
            p = Path(raw)
            if p.exists():
                return p
            joined = Path(base_dir) / raw
            if joined.exists():
                return joined

    video_id = str(record["video_id"]).strip()
    for ext in VIDEO_EXTENSIONS:
        candidate = Path(base_dir) / f"{video_id}{ext}"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not find video file for {video_id} under {base_dir}")


def resolve_roi_image_path(record: Mapping[str, object], base_dir: str) -> Path:
    if not base_dir:
        raise FileNotFoundError("ROI base dir is empty")

    video_id = str(record["video_id"]).strip()
    for ext in ROI_EXTENSIONS:
        candidate = Path(base_dir) / f"{video_id}_ROI{ext}"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not find ROI image for {video_id} under {base_dir}")
