"""YAML-backed runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class GenerationConfig:
    max_new_tokens: int = 768
    do_sample: bool = False
    temperature: float = 0.0


@dataclass(slots=True)
class BenchmarkConfig:
    model_name: str
    model_id: str
    manifest_path: str
    video_base_dir: str
    roi_base_dir: str | None = None
    output_csv_path: str = "results/predictions.csv"
    prompt_version: str = "v2"
    use_roi_image: bool = False
    num_frames: int = 12
    clip_seconds: float | None = None
    resize_max_side: int = 512
    save_every: int = 10
    print_model_output: bool = True
    generation: GenerationConfig = field(default_factory=GenerationConfig)


def _parse_generation(payload: dict[str, Any]) -> GenerationConfig:
    return GenerationConfig(
        max_new_tokens=int(payload.get("max_new_tokens", 768)),
        do_sample=bool(payload.get("do_sample", False)),
        temperature=float(payload.get("temperature", 0.0)),
    )


def load_config(path: str | Path) -> BenchmarkConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return BenchmarkConfig(
        model_name=str(raw["model_name"]),
        model_id=str(raw["model_id"]),
        manifest_path=str(raw["manifest_path"]),
        video_base_dir=str(raw["video_base_dir"]),
        roi_base_dir=raw.get("roi_base_dir"),
        output_csv_path=str(raw.get("output_csv_path", "results/predictions.csv")),
        prompt_version=str(raw.get("prompt_version", "v2")),
        use_roi_image=bool(raw.get("use_roi_image", False)),
        num_frames=int(raw.get("num_frames", 12)),
        clip_seconds=float(raw["clip_seconds"]) if raw.get("clip_seconds") is not None else None,
        resize_max_side=int(raw.get("resize_max_side", 512)),
        save_every=max(1, int(raw.get("save_every", 10))),
        print_model_output=bool(raw.get("print_model_output", True)),
        generation=_parse_generation(raw.get("generation", {})),
    )
