# Hazard Benchmark

Refactor of the notebook workflow into a testable Python package for industrial hazard video benchmarking.

## Detailed usage

For full CLI input coverage, ROI behavior, sweep output naming, and variation examples, see:

- docs/USAGE.md

## Tasks

- A1_robot_zone_intrusion
- B1_forklift_entry_hazard

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Run inference

```bash
python scripts/run_inference.py --config configs/qwen35.yaml
python scripts/run_inference.py --config configs/smolvlm2.yaml
python scripts/run_inference.py --config configs/gemma3.yaml
```

Run one or all prompts on one or all models:

```bash
# One model, one prompt (defaults from config)
python scripts/run_inference.py --config configs/qwen35.yaml --models current --prompts current

# One model, all prompts
python scripts/run_inference.py --config configs/qwen35.yaml --models current --prompts all

# All models, one prompt
python scripts/run_inference.py --config configs/qwen35.yaml --models all --prompts v4

# All models, all prompts, both ROI modes
python scripts/run_inference.py --config configs/qwen35.yaml --models all --prompts all --roi both
```

## Inspect one sample

```bash
python scripts/inspect_one.py --config configs/qwen35.yaml --index 0
python scripts/inspect_one.py --config configs/qwen35.yaml --index 0 --model gemma3 --prompt-version v3 --use-roi true
```

Render or edit a specific prompt version:

```bash
python scripts/select_prompt.py --prompt-version v2 --task-id A1_robot_zone_intrusion
python scripts/select_prompt.py --prompt-version v4 --task-id B1_forklift_entry_hazard --use-roi
```

Prompt modules live in:

- src/hazard_benchmark/prompt_versions/v2.py
- src/hazard_benchmark/prompt_versions/v3.py
- src/hazard_benchmark/prompt_versions/v4.py

## Run tests

```bash
pytest -q
```

Prompt parity snapshots:

```bash
# Regenerate frozen prompt fixtures intentionally after prompt edits
python scripts/generate_prompt_snapshots.py

# Verify exact prompt text parity against fixtures
pytest -q tests/test_prompt_snapshots.py
```

## Migration notes

- Prompt policy and task definitions were centralized into one prompt builder.
- JSON extraction and parse handling were consolidated into one parser module.
- Video and ROI path lookup logic was unified from repeated notebook helpers.
- Frame sampling and ffmpeg clip extraction were moved to shared video utilities.
- Per-model sections were reduced to adapter runners for model load, input format, and generation.
