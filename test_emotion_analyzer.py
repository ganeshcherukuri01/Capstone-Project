"""Unit tests for Stage 5B: EmotionAnalyzer."""

from __future__ import annotations

import numpy as np
import pytest

from modules.emotion_analyzer import EmotionAnalyzer


def _build_synthetic_landmarks(smile_lift_px: float = 0.0) -> np.ndarray:
    pts = np.zeros((478, 3), dtype=np.float32)
    # Inter-ocular corners (33, 263) separated by 100 px
    pts[33, :2] = [100.0, 100.0]
    pts[263, :2] = [200.0, 100.0]
    # Eyes
    pts[159, :2] = [115.0, 95.0]
    pts[145, :2] = [115.0, 105.0]
    pts[386, :2] = [185.0, 95.0]
    pts[374, :2] = [185.0, 105.0]
    # Brows
    pts[105, :2] = [115.0, 78.0]
    pts[334, :2] = [185.0, 78.0]
    pts[55, :2] = [138.0, 82.0]
    pts[285, :2] = [162.0, 82.0]
    # Nose & chin
    pts[1, :2] = [150.0, 130.0]
    pts[152, :2] = [150.0, 195.0]
    # Mouth
    pts[13, :2] = [150.0, 155.0]
    pts[14, :2] = [150.0, 158.0]
    pts[61, :2] = [125.0, 156.5 - smile_lift_px]
    pts[291, :2] = [175.0, 156.5 - smile_lift_px]
    return pts


def test_emotion_analyzer_happy_vs_sad_vs_none() -> None:
    analyzer = EmotionAnalyzer()

    happy_lms = _build_synthetic_landmarks(smile_lift_px=12.0)
    happy_lms[61, 0] = 115.0
    happy_lms[291, 0] = 185.0
    pred_happy = analyzer.predict(
        happy_lms,
        ear=0.30,
        blendshapes={"mouthSmileLeft": 0.85, "mouthSmileRight": 0.85},
    )
    assert pred_happy.emotion == "happy"
    assert 0.0 <= pred_happy.engagement_score <= 1.0

    sad_lms = _build_synthetic_landmarks(smile_lift_px=-10.0)
    pred_sad = analyzer.predict(
        sad_lms,
        ear=0.19,
        blendshapes={"mouthFrownLeft": 0.80, "mouthFrownRight": 0.80},
    )
    assert pred_sad.emotion == "sad"

    pred_none = analyzer.predict(None)
    assert pred_none.emotion in {"happy", "neutral", "sad", "focused"}
    assert sum(pred_none.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
