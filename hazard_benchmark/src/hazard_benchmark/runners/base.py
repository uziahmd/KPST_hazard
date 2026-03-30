"""Runner interface for model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from hazard_benchmark.config import BenchmarkConfig


class BaseRunner(ABC):
    media_mode = "video_clip_path"

    def __init__(self, config: BenchmarkConfig):
        self.config = config

    @abstractmethod
    def run(self, prompt_text: str, media: dict[str, Any]) -> str:
        """Run a single inference and return raw generated text."""

    def close(self) -> None:
        return None
