"""Shared rendering helpers for prompt versions."""

from __future__ import annotations

import json
from textwrap import dedent
from typing import Mapping


def render_allowed_values(fields: list[tuple[str, list[str]]]) -> str:
    return "\n".join(f"- {name}: [{', '.join(values)}]" for name, values in fields)


def render_json_template(fields: list[tuple[str, list[str]]]) -> str:
    return json.dumps({name: "..." for name, _ in fields}, indent=2)


def render_evidence_example(example: Mapping[str, object]) -> str:
    evidence = example["evidence"]
    return dedent(
        f"""
        {example['title']}
        Evidence:
        - Scene: {evidence['scene']}
        - Checks: {evidence['checks']}
        - Conclusion: {evidence['conclusion']}

        JSON:
        {json.dumps(example['json'], indent=2)}
        """
    ).strip()


def render_json_only_template(fields: list[tuple[str, list[str]]]) -> str:
    template = {"evidence": "..."}
    for field_name, _ in fields:
        template[field_name] = "..."
    return json.dumps(template, indent=2)


def render_json_only_allowed(fields: list[tuple[str, list[str]]]) -> str:
    lines = ["- evidence: [one short evidence sentence based only on visible facts]"]
    lines.extend(f"- {name}: [{', '.join(values)}]" for name, values in fields)
    return "\n".join(lines)


def render_json_only_example(example: Mapping[str, object]) -> str:
    return dedent(
        f"""
        {example['title']}
        {json.dumps(example['json'], indent=2)}
        """
    ).strip()
