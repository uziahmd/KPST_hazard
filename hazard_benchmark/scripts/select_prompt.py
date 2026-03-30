#!/usr/bin/env python3
"""Select and render one prompt version by task and options."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hazard_benchmark.prompts import build_benchmark_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Render one benchmark prompt by version")
    parser.add_argument("--prompt-version", required=True, choices=["v2", "v3", "v4"])
    parser.add_argument(
        "--task-id",
        required=True,
        choices=["A1_robot_zone_intrusion", "B1_forklift_entry_hazard"],
    )
    parser.add_argument("--use-roi", action="store_true", help="Include ROI-reference guidance")
    args = parser.parse_args()

    row = {"task_id": args.task_id}
    prompt = build_benchmark_prompt(
        row=row,
        prompt_version=args.prompt_version,
        use_roi_reference=args.use_roi,
    )
    print(prompt)


if __name__ == "__main__":
    main()
