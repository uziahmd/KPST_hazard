"""Runner registry by model name."""

from __future__ import annotations

from .base import BaseRunner
from .gemma3 import Gemma3Runner
from .qwen35 import Qwen35Runner
from .smolvlm2 import SmolVLM2Runner

RUNNER_REGISTRY: dict[str, type[BaseRunner]] = {
    "qwen35": Qwen35Runner,
    "smolvlm2": SmolVLM2Runner,
    "gemma3": Gemma3Runner,
}


def create_runner(model_name: str, config) -> BaseRunner:
    key = model_name.strip().lower()
    if key not in RUNNER_REGISTRY:
        known = ", ".join(sorted(RUNNER_REGISTRY))
        raise KeyError(f"Unknown model_name={model_name}. Expected one of: {known}")
    return RUNNER_REGISTRY[key](config)
