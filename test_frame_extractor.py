"""Unit tests for Stage 1 classification and Stage 2 FrameExtractor."""

from __future__ import annotations

import numpy as np
import pytest

from modules.frame_extractor import FrameExtractor
from modules.video_acquisition import classify_source


def test_classify_source_variants() -> None:
    assert classify_source(0) == (0, "webcam", True)
    assert classify_source("1") == (1, "webcam", True)
    assert classify_source("rtsp://192.168.1.10:554/stream") == (
        "rtsp://192.168.1.10:554/stream",
        "rtsp",
        True,
    )
    assert classify_source("samples/lecture.mp4") == ("samples/lecture.mp4", "file", False)


def test_frame_extractor_recorded_stride() -> None:
    extractor = FrameExtractor(target_fps=5.0, source_fps=30.0, is_live=False)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    sampled = []
    for idx in range(60):
        item = extractor.accept(idx, frame)
        if item is not None:
            sampled.append(item)

    assert len(sampled) == 10
    assert [s.source_frame_index for s in sampled] == [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]
    assert sampled[1].timestamp_sec == pytest.approx(0.2)


def test_frame_extractor_live_wall_clock() -> None:
    extractor = FrameExtractor(target_fps=2.0, source_fps=30.0, is_live=True)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    timestamps = [0.0, 0.2, 0.4, 0.55, 0.8, 1.1]
    sampled = []
    for idx, t in enumerate(timestamps):
        item = extractor.accept(idx, frame, wall_time=t)
        if item is not None:
            sampled.append(item)

    assert len(sampled) == 3
    assert [s.timestamp_sec for s in sampled] == pytest.approx([0.0, 0.55, 1.1])
