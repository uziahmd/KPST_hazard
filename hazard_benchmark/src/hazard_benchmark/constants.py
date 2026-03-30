"""Static task and prompt constants migrated from notebook logic."""

from __future__ import annotations

from textwrap import dedent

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

ROI_REFERENCE_TEXT = (
    "Reference image: the first image is an ROI guide showing the relevant workspace "
    "or entry region. Use it only to identify the spatial region of interest. "
    "Make the final hazard decision from the video clip, especially visible motion "
    "and position over time."
)

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
ROI_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

TASK_CONFIG = {
    "A1_robot_zone_intrusion": {
        "task_name": "Robot Zone Intrusion",
        "target_object": "robot arm or machine",
        "hazard_definition": (
            "Hazard is present only when BOTH of the following are true: "
            "(1) a worker is inside the machine workspace, "
            "(2) the robot or machine is visibly moving or clearly active."
        ),
        "safe_definition": (
            "No hazard if the worker is outside the workspace, or the worker is inside "
            "but the robot or machine is stationary or idle."
        ),
        "decision_steps": [
            "Determine whether a worker is inside or outside the machine workspace.",
            "Determine whether the robot or machine is stationary or moving.",
            "Set hazard_present = yes only if zone_relation = inside and object_state = moving.",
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
                    "scene": "A worker is standing inside the marked machine workspace.",
                    "checks": "zone_relation = inside and object_state = moving.",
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
                    "scene": "A worker is inside the machine workspace but the robot is stopped.",
                    "checks": "zone_relation = inside and object_state = stationary.",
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
            "Hazard is present only when ALL are true: "
            "(1) forklift is present, "
            "(2) forklift is inside relevant workspace, "
            "(3) forklift is moving, "
            "(4) motion is toward the protected entry path."
        ),
        "safe_definition": (
            "No hazard if forklift is absent, outside workspace, stationary, "
            "or moving away from the entry path."
        ),
        "decision_steps": [
            "Determine whether a forklift is visible.",
            "If no forklift is visible, use no_forklift for zone_relation, object_state, and object_direction.",
            "If visible, determine inside or outside workspace.",
            "Determine stationary or moving.",
            "Determine direction as towards_entry or away_from_entry.",
            "Set hazard_present = yes only if zone_relation = inside and object_state = moving and object_direction = towards_entry.",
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
                    "scene": "A forklift is in workspace and moving toward the protected entry.",
                    "checks": "zone_relation = inside, object_state = moving, object_direction = towards_entry.",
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
                    "scene": "A forklift is inside workspace but moving away from entry.",
                    "checks": "zone_relation = inside, object_state = moving, object_direction = away_from_entry.",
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
