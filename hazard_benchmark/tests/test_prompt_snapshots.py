from pathlib import Path

from hazard_benchmark.prompts import build_benchmark_prompt


TASKS = ["A1_robot_zone_intrusion", "B1_forklift_entry_hazard"]
SNAPSHOTS = [
    ("v2", False),
    ("v2", True),
    ("v3", False),
    ("v4", False),
    ("v4", True),
]


def test_prompt_snapshots_match_fixtures():
    fixtures_dir = Path(__file__).parent / "fixtures" / "prompts"

    for task_id in TASKS:
        row = {"task_id": task_id}
        for version, use_roi in SNAPSHOTS:
            actual = build_benchmark_prompt(
                row=row,
                prompt_version=version,
                use_roi_reference=use_roi,
            )
            roi_tag = "roi" if use_roi else "no_roi"
            fixture_path = fixtures_dir / f"{version}__{task_id}__{roi_tag}.txt"
            expected = fixture_path.read_text(encoding="utf-8")
            assert actual == expected, (
                f"Prompt snapshot mismatch for {fixture_path.name}. "
                "If this change is intentional, regenerate fixtures with "
                "scripts/generate_prompt_snapshots.py"
            )
