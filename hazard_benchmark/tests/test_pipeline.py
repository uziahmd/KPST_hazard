from pathlib import Path

from hazard_benchmark.config import BenchmarkConfig, GenerationConfig
from hazard_benchmark.pipeline import BenchmarkPipeline


class FakeRunner:
    media_mode = "video_array"

    def run(self, prompt_text, media):
        return (
            '{"hazard_label": "no_hazard", "hazard_present": "no", '
            '"zone_relation": "outside", "object_state": "stationary", '
            '"object_direction": "no_forklift"}'
        )


def test_pipeline_smoke(monkeypatch, tmp_path: Path):
    config = BenchmarkConfig(
        model_name="fake",
        model_id="fake-id",
        manifest_path="unused",
        video_base_dir="unused",
        output_csv_path=str(tmp_path / "out.csv"),
        prompt_version="v2",
        use_roi_image=False,
        num_frames=4,
        resize_max_side=64,
        generation=GenerationConfig(),
    )

    def fake_build_media(self, row, tmp_dir):
        return {"video_array": "fake-video", "roi_image": None}, []

    monkeypatch.setattr(BenchmarkPipeline, "_build_media", fake_build_media)

    pipeline = BenchmarkPipeline(config=config, runner=FakeRunner())
    row = {
        "segment_id": "seg-1",
        "task_id": "A1_robot_zone_intrusion",
        "video_id": "vid-1",
        "segment_start_sec": 0.0,
        "segment_end_sec": 5.0,
    }

    result = pipeline.run_single(row, tmp_dir=tmp_path)
    assert result.parse_ok is True
    assert result.pred_hazard_label == "no_hazard"
    assert result.pred_hazard_present == "no"
