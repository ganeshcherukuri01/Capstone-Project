"""Unit tests for Stage 3: FramePreprocessor."""

from __future__ import annotations

import numpy as np
import pytest

from config import PreprocessConfig
from modules.preprocessing import FramePreprocessor


def test_preprocessor_shapes_and_normalization() -> None:
    cfg = PreprocessConfig(
        resize_width=640,
        resize_height=360,
        gaussian_kernel_size=(3, 3),
        clahe_clip_limit=2.0,
        normalize_output=True,
    )
    preprocessor = FramePreprocessor(config=cfg, keep_aspect_ratio=True)
    dummy = np.random.randint(0, 255, size=(720, 1280, 3), dtype=np.uint8)

    result = preprocessor.process(dummy)

    assert result.resized_bgr.shape == (360, 640, 3)
    assert result.enhanced_bgr.shape == (360, 640, 3)
    assert result.gray_clahe.shape == (360, 640)
    assert result.normalized is not None
    assert result.normalized.dtype == np.float32
    assert 0.0 <= float(result.normalized.min()) <= float(result.normalized.max()) <= 1.0
    assert result.scale_x == pytest.approx(0.5)
    assert result.scale_y == pytest.approx(0.5)


def test_preprocessor_rejects_invalid_kernel() -> None:
    cfg = PreprocessConfig(gaussian_kernel_size=(4, 4))
    with pytest.raises(ValueError):
        FramePreprocessor(config=cfg)


def test_preprocessor_rejects_empty_frame() -> None:
    preprocessor = FramePreprocessor()
    with pytest.raises(ValueError):
        preprocessor.process(np.array([], dtype=np.uint8))
