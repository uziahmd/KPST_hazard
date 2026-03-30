from pathlib import Path

from hazard_benchmark.path_utils import resolve_roi_image_path, resolve_video_path


def test_resolve_video_path_prefers_existing(tmp_path: Path):
    videos = tmp_path / "videos"
    videos.mkdir()
    sample = videos / "abc.mp4"
    sample.write_bytes(b"x")

    row = {"video_id": "abc"}
    resolved = resolve_video_path(row, str(videos))
    assert resolved == sample


def test_resolve_roi_path(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    sample = images / "abc_ROI.png"
    sample.write_bytes(b"x")

    row = {"video_id": "abc"}
    resolved = resolve_roi_image_path(row, str(images))
    assert resolved == sample
