"""Video clip extraction and frame sampling utilities."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def sec_to_mmss(seconds: float) -> str:
    sec = int(round(float(seconds)))
    return f"{sec // 60}:{sec % 60:02d}"


def resize_frame_keep_aspect(frame_rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_rgb
    scale = max_side / float(longest)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def ffmpeg_extract_clip(src_path: str | Path, start_sec: float, end_sec: float, out_path: str | Path) -> Path:
    duration = max(0.1, float(end_sec) - float(start_sec))
    output = Path(out_path)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{float(start_sec):.3f}",
        "-i",
        str(src_path),
        "-t",
        f"{duration:.3f}",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg clip extraction failed:\n{proc.stderr[:2000]}")
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("Extracted clip file is missing or empty")
    return output


def extract_video_clip_array(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    num_frames: int,
    max_side: int,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = min(total_frames - 1, int(round(end_sec * fps)))
    if end_frame < start_frame:
        end_frame = start_frame

    sample_indices = np.linspace(start_frame, end_frame, num=num_frames, dtype=int)
    frames: list[np.ndarray] = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(resize_frame_keep_aspect(frame_rgb, max_side=max_side))

    cap.release()

    if not frames:
        raise RuntimeError(
            f"No frames extracted for video={video_path}, start_sec={start_sec}, end_sec={end_sec}"
        )

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return np.stack(frames, axis=0)


def sample_frames_from_video(video_path: str | Path, num_frames: int, resize_to: tuple[int, int] = (512, 512)) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    frame_indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    frames: list[Image.Image] = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize(resize_to, Image.Resampling.LANCZOS)
        frames.append(img)

    cap.release()

    if not frames:
        raise RuntimeError(f"Failed to sample any frames from: {video_path}")
    return frames
