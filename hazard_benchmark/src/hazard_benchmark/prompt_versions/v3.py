"""Prompt v3 implementation copied from notebook wording."""

from __future__ import annotations

import json
from textwrap import dedent
from typing import Mapping

# Minimal task config: keep only what the model truly needs.
TASK_CONFIG_MIN = {
    "A1_robot_zone_intrusion": {
        "name": "Robot Zone Intrusion",
        "rule": "Hazard only if a worker is inside the machine workspace AND the robot/machine is moving.",
        "fields": [
            ("hazard_label", ["unsafe_machine_proximity", "no_hazard"]),
            ("hazard_present", ["yes", "no"]),
            ("zone_relation", ["outside", "inside"]),
            ("object_state", ["stationary", "moving"]),
        ],
        "decision": [
            "Set zone_relation as inside or outside.",
            "Set object_state as stationary or moving.",
            "Set hazard_present=yes only if zone_relation=inside and object_state=moving.",
            "Otherwise set hazard_present=no and hazard_label=no_hazard.",
        ],
    },
    "B1_forklift_entry_hazard": {
        "name": "Forklift Entry Hazard",
        "rule": "Hazard only if a forklift is present, inside the workspace, moving, and moving toward the entry path.",
        "fields": [
            ("hazard_label", ["unsafe_forklift_approach", "no_hazard"]),
            ("hazard_present", ["yes", "no"]),
            ("zone_relation", ["outside", "inside", "no_forklift"]),
            ("object_state", ["stationary", "moving", "no_forklift"]),
            ("object_direction", ["towards_entry", "away_from_entry", "no_forklift"]),
        ],
        "decision": [
            "If no forklift is visible, use no_forklift for zone_relation, object_state, and object_direction.",
            "Otherwise set zone_relation as inside or outside.",
            "Set object_state as stationary or moving.",
            "Set object_direction as towards_entry or away_from_entry.",
            "Set hazard_present=yes only if zone_relation=inside and object_state=moving and object_direction=towards_entry.",
            "Otherwise set hazard_present=no and hazard_label=no_hazard.",
        ],
    },
}


def _allowed_values_text(fields: list[tuple[str, list[str]]]) -> str:
    return "\n".join(
        f"- {name}: [{', '.join(values)}]"
        for name, values in fields
    )


def _json_template(fields: list[tuple[str, list[str]]]) -> str:
    return json.dumps({name: "..." for name, _ in fields}, indent=2)


def build_prompt_v3(row: Mapping[str, object], use_roi_reference: bool = False) -> str:
    del use_roi_reference  # Notebook v3 has no ROI variant text.
    task_id = str(row["task_id"]).strip()
    cfg = TASK_CONFIG_MIN[task_id]
    fields = cfg["fields"]

    decision_text = "\n".join(
        f"{i+1}. {step}" for i, step in enumerate(cfg["decision"])
    )

    return dedent(
        f"""
    You are an industrial safety monitoring analyst.

    Use only visible evidence from the video or frames.
    Do not guess. If a required hazard condition is unclear, choose no hazard.

    Task: {cfg['name']}

    Rule:
    {cfg['rule']}

    Decision order:
    {decision_text}

    Allowed values:
    {_allowed_values_text(fields)}

    Output exactly in this format:

    Evidence:
    - Scene: ...
    - Checks: ...
    - Conclusion: ...

    JSON:
    {_json_template(fields)}

    Requirements:
    - Use only the allowed values.
    - Do not add extra keys.
    - Do not omit keys.
    - Output valid JSON.
    - Output nothing after the JSON.

    Now analyze the provided video and return the result.
    """
    ).strip()
