#!/usr/bin/env python3
"""Generate prompt snapshot fixtures for parity tests."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hazard_benchmark.prompts import build_benchmark_prompt

TASKS = ["A1_robot_zone_intrusion", "B1_forklift_entry_hazard"]
SNAPSHOTS = [
    ("v2", False),
    ("v2", True),
    ("v3", False),
    ("v4", False),
    ("v4", True),
]


def main() -> None:
    fixtures_dir = PROJECT_ROOT / "tests" / "fixtures" / "prompts"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    for task_id in TASKS:
        row = {"task_id": task_id}
        for version, use_roi in SNAPSHOTS:
            text = build_benchmark_prompt(
                row=row,
                prompt_version=version,
                use_roi_reference=use_roi,
            )
            roi_tag = "roi" if use_roi else "no_roi"
            out_name = f"{version}__{task_id}__{roi_tag}.txt"
            (fixtures_dir / out_name).write_text(text, encoding="utf-8")

    print(f"Wrote fixtures to {fixtures_dir}")


if __name__ == "__main__":
    main()
