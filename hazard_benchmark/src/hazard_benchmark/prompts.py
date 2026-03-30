"""Prompt selector and public prompt-building API."""

from __future__ import annotations

from typing import Callable, Mapping

from .prompt_versions import build_prompt_v2, build_prompt_v3, build_prompt_v4

PromptBuilder = Callable[[Mapping[str, object], bool], str]

PROMPT_BUILDERS: dict[str, PromptBuilder] = {
    "v2": build_prompt_v2,
    "v3": build_prompt_v3,
    "v4": build_prompt_v4,
}

SUPPORTED_PROMPT_VERSIONS = tuple(PROMPT_BUILDERS.keys())


def get_prompt_builder(prompt_version: str) -> PromptBuilder:
    key = prompt_version.strip().lower()
    if key not in PROMPT_BUILDERS:
        raise ValueError(
            f"Unsupported prompt_version: {prompt_version}. "
            f"Choose from: {', '.join(SUPPORTED_PROMPT_VERSIONS)}"
        )
    return PROMPT_BUILDERS[key]


def build_benchmark_prompt(
    row: Mapping[str, object],
    prompt_version: str = "v2",
    use_roi_reference: bool = False,
) -> str:
    builder = get_prompt_builder(prompt_version)
    return builder(row, use_roi_reference)
