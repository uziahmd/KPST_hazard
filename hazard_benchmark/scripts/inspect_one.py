#!/usr/bin/env python3
"""Run one manifest sample for quick inspection."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hazard_benchmark.config import load_config
from hazard_benchmark.pipeline import load_manifest
from hazard_benchmark.prompts import build_benchmark_prompt
from hazard_benchmark.runners.registry import create_runner


KNOWN_MODEL_CONFIGS = {
    "qwen35": "configs/qwen35.yaml",
    "smolvlm2": "configs/smolvlm2.yaml",
    "gemma3": "configs/gemma3.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect one benchmark row")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--index", type=int, default=0, help="Manifest row index")
    parser.add_argument(
        "--model",
        default="current",
        choices=["current", "qwen35", "smolvlm2", "gemma3"],
        help="Model to run for this inspection",
    )
    parser.add_argument(
        "--prompt-version",
        default="current",
        choices=["current", "v2", "v3", "v4"],
        help="Prompt version override",
    )
    parser.add_argument(
        "--use-roi",
        default="current",
        choices=["current", "true", "false"],
        help="ROI image usage override",
    )
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    config = load_config(args.config)
    if args.model != "current":
        config = load_config(project_root / KNOWN_MODEL_CONFIGS[args.model])

    prompt_version = config.prompt_version if args.prompt_version == "current" else args.prompt_version
    if args.use_roi == "current":
        use_roi_image = config.use_roi_image
    else:
        use_roi_image = args.use_roi == "true"

    config = replace(config, prompt_version=prompt_version, use_roi_image=use_roi_image)
    manifest = load_manifest(config.manifest_path)
    row = manifest.iloc[args.index].to_dict()

    prompt = build_benchmark_prompt(
        row,
        prompt_version=config.prompt_version,
        use_roi_reference=config.use_roi_image,
    )
    print("Prompt preview:\n")
    print(prompt[:1500])

    runner = create_runner(config.model_name, config)
    from hazard_benchmark.pipeline import BenchmarkPipeline

    pipeline = BenchmarkPipeline(config=config, runner=runner)
    result = pipeline.run_single(row=row, tmp_dir=Path("_tmp_hazard_benchmark_inspect"))
    runner.close()
    print("\nResult:")
    print(result.to_dict())


if __name__ == "__main__":
    main()
