# Hazard Benchmark Usage Guide

This guide covers all runtime inputs, CLI variations, ROI modes, output file behavior, and common run patterns.

## 1. Quick Start

From project root:

```bash
cd /home/kpst/hazard/hazard_benchmark
```

Using your venv:

```bash
/home/kpst/hazard/.venv/bin/python -m pip install -r requirements.txt
/home/kpst/hazard/.venv/bin/python -m pip install -e .
```

Basic run (single config):

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py --config configs/qwen35.yaml
```

## 2. Main Inference CLI

Script:

- scripts/run_inference.py

Required argument:

- --config PATH

Supported optional arguments:

- --models current | all | comma-list
- --prompts current | all | comma-list
- --roi current | true | false | both

Valid model names for comma-list:

- qwen35
- smolvlm2
- gemma3

Valid prompt versions for comma-list:

- v2
- v3
- v4

## 3. How Selection Works

The script first reads the config given in --config. That file provides defaults for "current" selections.

Rules:

- models=current: run only config.model_name from the selected config file.
- models=all: run all registered models and load each model's own config yaml.
- prompts=current: run only config.prompt_version.
- prompts=all: run v2, v3, v4.
- roi=current: run only config.use_roi_image.
- roi=both: run false and true.

## 4. ROI Modes (Important)

ROI controls two things:

1. Media input behavior

- use_roi_image=false: no ROI image sent to model.
- use_roi_image=true: ROI image is loaded from roi_base_dir and included in model input.

2. Prompt text behavior

- v2: ROI sentence is added when ROI mode is true.
- v4: ROI sentence is added when ROI mode is true.
- v3: ROI sentence is intentionally not added (v3 builder ignores ROI prompt text toggle).

So ROI=true still affects media for all versions, but the extra ROI sentence is only injected for v2/v4.

## 5. Output File Naming

Output behavior depends on how many combinations are run.

Single combination:

- Uses output_csv_path exactly from the model config.

Multiple combinations (sweep mode):

- Auto-suffixed output path:

```text
<base_stem>__<model>__<prompt>__<roi|no_roi>.csv
```

Example:

```text
results/benchmark_predictions_qwen35__gemma3__v4__roi.csv
```

This guarantees separate files per variation.

## 6. Periodic Saves and Output Printing

Config keys in each model yaml:

- save_every: integer >= 1
- print_model_output: true/false

Behavior:

- Every save_every rows, current predictions are checkpoint-saved.
- Each row also saves at end of run.
- If print_model_output=true, raw model output is printed for each segment.

## 7. Full Command Matrix Examples

One model, one prompt, one ROI mode:

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py \
  --config configs/qwen35.yaml \
  --models current \
  --prompts current \
  --roi current
```

One model, all prompts, ROI off:

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py \
  --config configs/qwen35.yaml \
  --models current \
  --prompts all \
  --roi false
```

One model, all prompts, both ROI modes:

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py \
  --config configs/qwen35.yaml \
  --models current \
  --prompts all \
  --roi both
```

All models, one prompt, ROI on:

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py \
  --config configs/qwen35.yaml \
  --models all \
  --prompts v4 \
  --roi true
```

All models, all prompts, both ROI modes:

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py \
  --config configs/qwen35.yaml \
  --models all \
  --prompts all \
  --roi both
```

Select explicit subset lists:

```bash
/home/kpst/hazard/.venv/bin/python scripts/run_inference.py \
  --config configs/qwen35.yaml \
  --models qwen35,gemma3 \
  --prompts v2,v4 \
  --roi both
```

## 8. Inspect-One CLI

Script:

- scripts/inspect_one.py

Arguments:

- --config PATH (required)
- --index N (default 0)
- --model current|qwen35|smolvlm2|gemma3
- --prompt-version current|v2|v3|v4
- --use-roi current|true|false

Examples:

```bash
/home/kpst/hazard/.venv/bin/python scripts/inspect_one.py \
  --config configs/qwen35.yaml \
  --index 0
```

```bash
/home/kpst/hazard/.venv/bin/python scripts/inspect_one.py \
  --config configs/qwen35.yaml \
  --index 25 \
  --model gemma3 \
  --prompt-version v4 \
  --use-roi true
```

## 9. Prompt Rendering CLI

Script:

- scripts/select_prompt.py

Arguments:

- --prompt-version v2|v3|v4
- --task-id A1_robot_zone_intrusion|B1_forklift_entry_hazard
- --use-roi (flag)

Examples:

```bash
/home/kpst/hazard/.venv/bin/python scripts/select_prompt.py \
  --prompt-version v2 \
  --task-id A1_robot_zone_intrusion
```

```bash
/home/kpst/hazard/.venv/bin/python scripts/select_prompt.py \
  --prompt-version v4 \
  --task-id B1_forklift_entry_hazard \
  --use-roi
```

## 10. Config Fields Reference

Model config files:

- configs/qwen35.yaml
- configs/smolvlm2.yaml
- configs/gemma3.yaml

Fields:

- model_name: registry key used by runner factory.
- model_id: Hugging Face model id.
- manifest_path: JSONL file path.
- video_base_dir: base directory for videos.
- roi_base_dir: base directory for ROI images.
- output_csv_path: base output file path.
- prompt_version: v2|v3|v4 default for current mode.
- use_roi_image: default ROI toggle for current mode.
- num_frames: sampling frame count for applicable media modes.
- clip_seconds: optional cap from segment start.
- resize_max_side: max frame side for applicable samplers.
- save_every: checkpoint frequency.
- print_model_output: print raw model outputs per segment.
- generation.max_new_tokens
- generation.do_sample
- generation.temperature

## 11. Manifest Expectations

Works with gt.jsonl (verified).

Required-by-runtime columns:

- task_id
- video_id and/or video_path resolution to a real file
- segment_start_sec
- segment_end_sec

Recommended:

- segment_id (used in output and logging)

## 12. Common Pitfalls

- Using --roi true without valid roi_base_dir and ROI image files causes file-not-found errors.
- In sweep mode, outputs are auto-renamed per combination; check results directory for suffixed files.
- v3 prompt text does not add ROI sentence even when ROI=true (media still includes ROI image if enabled).
- Running from a different cwd can break relative manifest/media paths in config.

## 13. Sanity Checks

Run tests:

```bash
/home/kpst/hazard/.venv/bin/python -m pytest -q
```

Check prompt snapshot parity:

```bash
/home/kpst/hazard/.venv/bin/python -m pytest -q tests/test_prompt_snapshots.py
```
