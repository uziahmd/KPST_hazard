"""Prompt v2 implementation copied from notebook wording."""

from __future__ import annotations

import json
from textwrap import dedent
from typing import Mapping

COMMON_POLICY = dedent(
    """
You are an industrial safety monitoring analyst.

Use only visible evidence from the video or frames.
Do not infer unseen motion, intent, or object presence unless they are clearly observable.
Ignore irrelevant background activity unless it directly affects the hazard rule.
Do NOT mark hazard present unless the hazard conditions are clearly satisfied.

Return exactly two top-level sections in this order:
1. Evidence
2. JSON
"""
).strip()

TASK_CONFIG = {
    "A1_robot_zone_intrusion": {
        "task_name": "Robot Zone Intrusion",
        "target_object": "robot arm or machine",
        "hazard_definition": (
            "Hazard is present only when BOTH of the following are true: "
            "(1) a worker is inside the machine workspace,"
            "(2) Workspace is the enclosed area around the robot/machine, and"
            "(3) the robot/machine is visibly moving or clearly active."
        ),
        "safe_definition": (
            "No hazard if the worker is outside the workspace, "
            "or the worker is inside but the robot/machine is stationary or idle."
        ),
        "decision_steps": [
            "Determine whether a worker is inside or outside the machine workspace.",
            "Determine whether the robot/machine is stationary or moving.",
            "Set hazard_present = yes only if zone_relation = inside AND object_state = moving.",
            "Otherwise set hazard_present = no and hazard_label = no_hazard.",
        ],
        "fields": [
            ("hazard_label", ["unsafe_machine_proximity", "no_hazard"]),
            ("hazard_present", ["yes", "no"]),
            ("zone_relation", ["outside", "inside"]),
            ("object_state", ["stationary", "moving"]),
        ],
        "examples": [
            {
                "title": "Positive example",
                "evidence": {
                    "scene": "An industrial cell contains a robot arm and a worker standing inside the marked machine workspace.",
                    "checks": "The worker is inside the machine workspace, so zone_relation = inside. The robot arm is visibly moving, so object_state = moving. Both required hazard conditions are satisfied.",
                    "conclusion": "Unsafe machine proximity hazard present.",
                },
                "json": {
                    "hazard_label": "unsafe_machine_proximity",
                    "hazard_present": "yes",
                    "zone_relation": "inside",
                    "object_state": "moving",
                },
            },
            {
                "title": "Negative example",
                "evidence": {
                    "scene": "A worker is inside the machine workspace, but the robot arm appears stopped with no visible motion.",
                    "checks": "The worker is inside the machine workspace, so zone_relation = inside. The robot arm is not visibly moving, so object_state = stationary. Because the machine is not moving, the hazard rule is not satisfied.",
                    "conclusion": "No hazard.",
                },
                "json": {
                    "hazard_label": "no_hazard",
                    "hazard_present": "no",
                    "zone_relation": "inside",
                    "object_state": "stationary",
                },
            },
        ],
    },
    "B1_forklift_entry_hazard": {
        "task_name": "Forklift Entry Hazard",
        "target_object": "forklift",
        "hazard_definition": (
            "Hazard is present only when ALL of the following are true: "
            "(1) a forklift is present, "
            "(2) the forklift is inside the relevant workspace, "
            "(3) the forklift is moving, and "
            "(4) it is moving toward the warehouse entrance or protected entry path."
        ),
        "safe_definition": (
            "No hazard if the forklift is absent, outside the workspace, stationary, "
            "or moving away from the entrance/protected entry path."
        ),
        "decision_steps": [
            "Determine whether a forklift is visible at all.",
            "If no forklift is visible, use no_forklift for zone_relation, object_state, and object_direction.",
            "If a forklift is visible, determine whether it is inside or outside the relevant workspace.",
            "Workspace is the area directly infront of the enterance."
            "Determine whether it is stationary or moving.",
            "Determine whether its direction is towards_entry or away_from_entry.",
            "Set hazard_present = yes only if zone_relation = inside AND object_state = moving AND object_direction = towards_entry.",
            "Otherwise set hazard_present = no and hazard_label = no_hazard.",
        ],
        "fields": [
            ("hazard_label", ["unsafe_forklift_approach", "no_hazard"]),
            ("hazard_present", ["yes", "no"]),
            ("zone_relation", ["outside", "inside", "no_forklift"]),
            ("object_state", ["stationary", "moving", "no_forklift"]),
            ("object_direction", ["towards_entry", "away_from_entry", "no_forklift"]),
        ],
        "examples": [
            {
                "title": "Positive example",
                "evidence": {
                    "scene": "A forklift is visible within the relevant warehouse workspace and is advancing toward the protected entry path.",
                    "checks": "A forklift is present. It is inside the relevant workspace, so zone_relation = inside. It is visibly moving, so object_state = moving. Its motion is toward the protected entry path, so object_direction = towards_entry. All hazard conditions are satisfied.",
                    "conclusion": "Unsafe forklift approach hazard present.",
                },
                "json": {
                    "hazard_label": "unsafe_forklift_approach",
                    "hazard_present": "yes",
                    "zone_relation": "inside",
                    "object_state": "moving",
                    "object_direction": "towards_entry",
                },
            },
            {
                "title": "Negative example",
                "evidence": {
                    "scene": "A forklift is visible inside the relevant workspace, but it is moving away from the warehouse entrance.",
                    "checks": "A forklift is present. It is inside the relevant workspace, so zone_relation = inside. It is visibly moving, so object_state = moving. Its direction is away from the entrance, so object_direction = away_from_entry. Because the direction condition is not satisfied, hazard is not present.",
                    "conclusion": "No hazard.",
                },
                "json": {
                    "hazard_label": "no_hazard",
                    "hazard_present": "no",
                    "zone_relation": "inside",
                    "object_state": "moving",
                    "object_direction": "away_from_entry",
                },
            },
        ],
    },
}


def _render_allowed_values(fields: list[tuple[str, list[str]]]) -> str:
    lines = []
    for field_name, allowed_values in fields:
        joined = ", ".join(allowed_values)
        lines.append(f"- {field_name}: [{joined}]")
    return "\n".join(lines)


def _render_json_template(fields: list[tuple[str, list[str]]]) -> str:
    template_obj = {field_name: "..." for field_name, _ in fields}
    return json.dumps(template_obj, indent=2)


def _render_example(example: Mapping[str, object]) -> str:
    example_json = json.dumps(example["json"], indent=2)
    evidence = example["evidence"]
    return dedent(
        f"""
    {example['title']}
    Evidence:
    - Scene: {evidence['scene']}
    - Checks: {evidence['checks']}
    - Conclusion: {evidence['conclusion']}

    JSON:
    {example_json}
    """
    ).strip()


def build_prompt_v2(row: Mapping[str, object], use_roi_reference: bool = False) -> str:
    task_id = str(row["task_id"]).strip()

    if task_id not in TASK_CONFIG:
        raise KeyError(f"Unknown task_id: {task_id}")

    cfg = TASK_CONFIG[task_id]
    fields = cfg["fields"]

    prompt = dedent(
        f"""
    {COMMON_POLICY}

    Task Name: {cfg['task_name']}
    Target object: {cfg['target_object']}

    Hazard rule:
    {cfg['hazard_definition']}

    Non-hazard rule:
    {cfg['safe_definition']}

    Decision order:
    """
    ).strip()

    for i, step in enumerate(cfg["decision_steps"], start=1):
        prompt += f"\n{i}. {step}"

    if use_roi_reference:
        prompt += dedent(
            """

    Reference image: the first image is an ROI guide showing the relevant workspace / entry region. Use it only to identify the spatial region of interest. Make the final hazard decision from the video clip, especially visible motion and position over time.
    """
        )

    prompt += dedent(
        f"""

    Allowed values:
    {_render_allowed_values(fields)}

    Output requirements:
    - Output exactly two top-level sections named Evidence and JSON.
    - In Evidence, provide exactly three bullet lines:
      - Scene: brief observable description only
      - Checks: field-by-field reasoning tied to visible evidence
      - Conclusion: short final verdict
    - In JSON, output exactly one valid JSON object.
    - Use only the allowed values listed above.
    - Do not add extra keys.
    - Do not omit required keys.
    - Do not use markdown code fences.
    - Do not include any text after the JSON object.

    Required output shape:

    Evidence:
    - Scene: ...
    - Checks: ...
    - Conclusion: ...

    JSON:
    {_render_json_template(fields)}

    Examples:
    """
    )

    prompt += "\n\n".join(_render_example(ex) for ex in cfg["examples"])
    prompt += "\n\nNow analyze the provided video and return the result."

    return prompt
