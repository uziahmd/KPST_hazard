#!/usr/bin/env python3
"""Run full manifest inference from a YAML config."""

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
from hazard_benchmark.pipeline import BenchmarkPipeline
from hazard_benchmark.prompts import SUPPORTED_PROMPT_VERSIONS
from hazard_benchmark.runners.registry import create_runner


KNOWN_MODEL_CONFIGS = {
    "qwen35": "configs/qwen35.yaml",
    "smolvlm2": "configs/smolvlm2.yaml",
    "gemma3": "configs/gemma3.yaml",
}


def _parse_choice_list(raw: str, current_value: str, all_values: list[str]) -> list[str]:
    value = raw.strip().lower()
    if value == "current":
        return [current_value]
    if value == "all":
        return all_values
    out = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not out:
        raise ValueError("Empty selection list")
    unknown = [item for item in out if item not in all_values]
    if unknown:
        raise ValueError(f"Unknown values: {', '.join(unknown)}. Expected one of: {', '.join(all_values)}")
    return out


def _build_output_path(base_output: str, model_name: str, prompt_version: str, use_roi: bool, sweep: bool) -> str:
    if not sweep:
        return base_output
    base = Path(base_output)
    suffix = "roi" if use_roi else "no_roi"
    return str(base.with_name(f"{base.stem}__{model_name}__{prompt_version}__{suffix}{base.suffix}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run industrial hazard benchmark inference")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--models",
        default="current",
        help="Model selection: current | all | comma list from {qwen35,smolvlm2,gemma3}",
    )
    parser.add_argument(
        "--prompts",
        default="current",
        help="Prompt selection: current | all | comma list from {v2,v3,v4}",
    )
    parser.add_argument(
        "--roi",
        default="current",
        choices=["current", "true", "false", "both"],
        help="ROI mode selection for sweep runs",
    )
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    base_config = load_config(args.config)

    model_names = _parse_choice_list(
        args.models,
        current_value=base_config.model_name.lower(),
        all_values=list(KNOWN_MODEL_CONFIGS.keys()),
    )
    prompt_versions = _parse_choice_list(
        args.prompts,
        current_value=base_config.prompt_version.lower(),
        all_values=list(SUPPORTED_PROMPT_VERSIONS),
    )

    if args.roi == "current":
        roi_values = [base_config.use_roi_image]
    elif args.roi == "both":
        roi_values = [False, True]
    else:
        roi_values = [args.roi == "true"]

    total_runs = len(model_names) * len(prompt_versions) * len(roi_values)
    sweep = total_runs > 1
    run_index = 0
    for model_name in model_names:
        model_cfg_path = project_root / KNOWN_MODEL_CONFIGS[model_name]
        model_config = load_config(model_cfg_path)
        for prompt_version in prompt_versions:
            for use_roi_image in roi_values:
                run_index += 1
                config = replace(
                    model_config,
                    prompt_version=prompt_version,
                    use_roi_image=use_roi_image,
                    output_csv_path=_build_output_path(
                        model_config.output_csv_path,
                        model_name=model_name,
                        prompt_version=prompt_version,
                        use_roi=use_roi_image,
                        sweep=sweep,
                    ),
                )
                print(
                    f"[{run_index}/{total_runs}] model={config.model_name} "
                    f"prompt={config.prompt_version} roi={config.use_roi_image}"
                )
                runner = create_runner(config.model_name, config)
                pipeline = BenchmarkPipeline(config=config, runner=runner)
                results = pipeline.run_and_save()
                ok = sum(1 for r in results if r.parse_ok)
                print(
                    f"Done. parse_ok={ok}/{len(results)} output={config.output_csv_path}"
                )
                runner.close()


if __name__ == "__main__":
    main()
