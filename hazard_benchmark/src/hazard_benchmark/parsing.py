"""Response cleanup, JSON extraction, parsing, and notebook-parity normalization."""

from __future__ import annotations

import ast
import json
import re
from typing import Any


def strip_thinking_and_fences(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_first_json_object(text: str) -> str | None:
    s = strip_thinking_and_fences(text)
    marker = s.find("JSON Output:")
    if marker != -1:
        s = s[marker + len("JSON Output:") :].strip()

    start = s.find("{")
    if start == -1:
        return None

    depth = 0
    for idx in range(start, len(s)):
        ch = s[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : idx + 1]
    return None


def parse_model_json(text: str) -> dict[str, Any]:
    raw = extract_first_json_object(text)
    if raw is None:
        raise ValueError("No JSON object found in model response")

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return _unwrap_prediction_object(parsed)
    except Exception:
        pass

    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return _unwrap_prediction_object(parsed)
    except Exception:
        pass

    raise ValueError(f"Could not parse JSON from response:\n{text[:1500]}")


def _unwrap_prediction_object(obj: dict[str, Any]) -> dict[str, Any]:
    """Handle variant response wrappers used across prompt styles.

    v2/v3 outputs can occasionally be wrapped as:
    {"Evidence": ..., "JSON": {...}} or {"evidence": ..., "json": {...}}
    while v4 is typically a flat JSON object.
    """
    for key in ("JSON", "json"):
        nested = obj.get(key)
        if isinstance(nested, dict):
            return nested
    return obj


def normalize_prediction_fields(obj: dict[str, Any]) -> dict[str, str]:
    """Notebook-parity normalization: only trim/coerce to strings, no synonym mapping."""

    def norm(value: Any) -> str:
        return "" if value is None else str(value).strip()

    return {
        "hazard_label": norm(obj.get("hazard_label", "")),
        "hazard_present": norm(obj.get("hazard_present", "")),
        "zone_relation": norm(obj.get("zone_relation", "")),
        "object_state": norm(obj.get("object_state", "")),
        "object_direction": norm(obj.get("object_direction", "")),
    }
