import numpy as np

from hazard_benchmark.video_utils import resize_frame_keep_aspect, sec_to_mmss


def test_sec_to_mmss():
    assert sec_to_mmss(61.2) == "1:01"


def test_resize_frame_keep_aspect():
    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    resized = resize_frame_keep_aspect(frame, max_side=200)
    assert max(resized.shape[0], resized.shape[1]) == 200
