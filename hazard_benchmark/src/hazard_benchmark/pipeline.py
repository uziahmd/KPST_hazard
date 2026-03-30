"""Benchmark pipeline to load manifest, run model, parse output, and save results."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from .config import BenchmarkConfig
from .parsing import normalize_prediction_fields, parse_model_json
from .path_utils import resolve_roi_image_path, resolve_video_path
from .prompts import build_benchmark_prompt
from .results import write_predictions_csv
from .schemas import PredictionResult
from .video_utils import extract_video_clip_array, ffmpeg_extract_clip, sample_frames_from_video


def load_manifest(manifest_path: str) -> pd.DataFrame:
    return pd.read_json(manifest_path, lines=True)


class BenchmarkPipeline:
    def __init__(self, config: BenchmarkConfig, runner):
        self.config = config
        self.runner = runner

    def _build_media(self, row: dict[str, Any], tmp_dir: Path) -> tuple[dict[str, Any], list[Path]]:
        temp_paths: list[Path] = []
        video_path = resolve_video_path(row, self.config.video_base_dir)

        roi_image = None
        if self.config.use_roi_image:
            if not self.config.roi_base_dir:
                raise ValueError("use_roi_image=True requires roi_base_dir")
            roi_path = resolve_roi_image_path(row, self.config.roi_base_dir)
            roi_image = Image.open(roi_path).convert("RGB")

        start_sec = float(row["segment_start_sec"])
        end_sec = float(row["segment_end_sec"])
        if self.config.clip_seconds is not None:
            end_sec = min(end_sec, start_sec + self.config.clip_seconds)

        media_mode = getattr(self.runner, "media_mode", "video_clip_path")
        if media_mode == "video_clip_path":
            tmp_dir.mkdir(parents=True, exist_ok=True)
            clip_path = tmp_dir / f"{row['segment_id']}.mp4"
            ffmpeg_extract_clip(video_path, start_sec, end_sec, clip_path)
            temp_paths.append(clip_path)
            return {"clip_path": clip_path, "roi_image": roi_image}, temp_paths

        if media_mode == "video_array":
            video_array = extract_video_clip_array(
                video_path=video_path,
                start_sec=start_sec,
                end_sec=end_sec,
                num_frames=self.config.num_frames,
                max_side=self.config.resize_max_side,
            )
            return {"video_array": video_array, "roi_image": roi_image}, temp_paths

        if media_mode == "multi_image_frames":
            tmp_dir.mkdir(parents=True, exist_ok=True)
            clip_path = tmp_dir / f"{row['segment_id']}.mp4"
            ffmpeg_extract_clip(video_path, start_sec, end_sec, clip_path)
            temp_paths.append(clip_path)
            frames = sample_frames_from_video(clip_path, self.config.num_frames)
            return {"frames": frames, "roi_image": roi_image}, temp_paths

        raise ValueError(f"Unsupported runner media_mode: {media_mode}")

    def run_single(self, row: dict[str, Any], tmp_dir: Path) -> PredictionResult:
        result = PredictionResult(
            segment_id=str(row.get("segment_id", "")),
            model_name=self.config.model_name,
        )
        temp_paths: list[Path] = []
        try:
            prompt = build_benchmark_prompt(
                row,
                prompt_version=self.config.prompt_version,
                use_roi_reference=self.config.use_roi_image,
            )
            media, temp_paths = self._build_media(row, tmp_dir=tmp_dir)
            t0 = time.time()
            raw_text = self.runner.run(prompt, media)
            latency = time.time() - t0

            if self.config.print_model_output:
                segment_id = str(row.get("segment_id", ""))
                print(f"\n[segment_id={segment_id}] MODEL OUTPUT START")
                print(raw_text)
                print(f"[segment_id={segment_id}] MODEL OUTPUT END\n")

            parsed = parse_model_json(raw_text)
            norm = normalize_prediction_fields(parsed)

            result.pred_hazard_label = norm["hazard_label"]
            result.pred_hazard_present = norm["hazard_present"]
            result.pred_zone_relation = norm["zone_relation"]
            result.pred_object_state = norm["object_state"]
            result.pred_object_direction = norm["object_direction"]
            result.raw_response = raw_text
            result.inference_time_sec = latency
            result.parse_ok = True
        except Exception as exc:
            result.error_type = f"{type(exc).__name__}: {exc}"
        finally:
            for path in temp_paths:
                if path.exists():
                    path.unlink(missing_ok=True)
        return result

    def run_manifest(self) -> list[PredictionResult]:
        manifest = load_manifest(self.config.manifest_path)
        tmp_dir = Path("_tmp_hazard_benchmark")
        outputs: list[PredictionResult] = []
        total = len(manifest)
        for idx, row in manifest.iterrows():
            outputs.append(self.run_single(row.to_dict(), tmp_dir=tmp_dir))

            processed = idx + 1
            if processed % self.config.save_every == 0 or processed == total:
                write_predictions_csv(outputs, self.config.output_csv_path)
                print(
                    f"Checkpoint saved: {processed}/{total} -> {self.config.output_csv_path}"
                )
        return outputs

    def run_and_save(self) -> list[PredictionResult]:
        outputs = self.run_manifest()
        write_predictions_csv(outputs, self.config.output_csv_path)
        return outputs
