"""Pipeline Stage 5B: Facial landmark-based emotion classification & engagement scoring."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np

from config import EmotionConfig, PathConfig


logger = logging.getLogger("classroom_cv.emotion_analyzer")


@dataclass(frozen=True)
class EmotionPrediction:
    """Emotion classification output and engagement score for a face."""

    emotion: str  # One of: happy, neutral, sad, focused
    confidence: float
    probabilities: Dict[str, float]
    engagement_score: float
    features: np.ndarray


def extract_emotion_landmark_features(
    landmarks_px: np.ndarray,
    ear: float = 0.28,
) -> np.ndarray:
    """Compute 7 scale-invariant geometric facial expression features from landmarks.

    Features (normalized by inter-ocular distance between landmarks 33 and 263):
      0: mouth_width_ratio
      1: mouth_open_ratio
      2: smile_lift_ratio (positive when mouth corners lift upward)
      3: brow_height_ratio
      4: brow_furrow_ratio
      5: eye_openness (EAR)
      6: jaw_drop_ratio
    """
    if landmarks_px is None or landmarks_px.shape[0] < 390:
        return np.array([0.45, 0.05, 0.0, 0.22, 0.25, ear, 0.60], dtype=np.float32)

    pts = landmarks_px[:, :2]
    left_eye_outer = pts[33]
    right_eye_outer = pts[263]
    iod = max(1.0, float(np.linalg.norm(right_eye_outer - left_eye_outer)))

    mouth_left = pts[61]
    mouth_right = pts[291]
    upper_lip = pts[13]
    lower_lip = pts[14]
    nose_tip = pts[1]
    chin = pts[152]

    left_brow = pts[105]
    right_brow = pts[334]
    left_brow_inner = pts[55]
    right_brow_inner = pts[285]
    left_eye_center = 0.5 * (pts[159] + pts[145])
    right_eye_center = 0.5 * (pts[386] + pts[374])

    mouth_width_ratio = float(np.linalg.norm(mouth_right - mouth_left)) / iod
    mouth_open_ratio = float(np.linalg.norm(lower_lip - upper_lip)) / iod

    # In image coordinates, smaller y is higher on the face.
    lip_mid_y = 0.5 * (upper_lip[1] + lower_lip[1])
    corners_mid_y = 0.5 * (mouth_left[1] + mouth_right[1])
    smile_lift_ratio = float(lip_mid_y - corners_mid_y) / iod

    brow_height_left = float(left_eye_center[1] - left_brow[1]) / iod
    brow_height_right = float(right_eye_center[1] - right_brow[1]) / iod
    brow_height_ratio = 0.5 * (brow_height_left + brow_height_right)

    brow_furrow_ratio = float(np.linalg.norm(right_brow_inner - left_brow_inner)) / iod
    jaw_drop_ratio = float(np.linalg.norm(chin - nose_tip)) / iod

    return np.array(
        [
            mouth_width_ratio,
            mouth_open_ratio,
            smile_lift_ratio,
            brow_height_ratio,
            brow_furrow_ratio,
            float(ear),
            jaw_drop_ratio,
        ],
        dtype=np.float32,
    )


class EmotionAnalyzer:
    """Classify facial expression into (happy, neutral, sad, focused) from landmarks."""

    def __init__(
        self,
        config: Optional[EmotionConfig] = None,
        model_path: Optional[Path] = None,
    ) -> None:
        self.config = config or EmotionConfig()
        self.model_path = model_path or PathConfig().emotion_model_path
        self._model = None

        if self.model_path.exists():
            try:
                self._model = joblib.load(self.model_path)
                logger.info("Loaded emotion classifier from %s", self.model_path)
            except Exception as exc:
                logger.warning("Failed to load emotion model (%s); using landmark heuristics.", exc)
                self._model = None

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)

    def _heuristic_probabilities(
        self,
        features: np.ndarray,
        blendshapes: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Compute calibrated probabilities for happy, neutral, sad, and focused."""
        (
            mouth_width,
            mouth_open,
            smile_lift,
            brow_height,
            brow_furrow,
            ear,
            _,
        ) = [float(x) for x in features]

        bs = blendshapes or {}
        bs_smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        bs_frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
        bs_brow_down = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))

        # Happy: wide mouth, lifted corners, or strong MediaPipe smile blendshape
        happy_score = (
            2.5 * max(0.0, smile_lift + 0.01) * 10.0
            + 2.0 * max(0.0, mouth_width - 0.46) * 5.0
            + 3.5 * bs_smile
        )

        # Focused: steady eyes open, slightly lowered/concentrated brows, closed relaxed mouth
        focused_score = (
            1.8
            + 2.0 * max(0.0, ear - 0.23) * 8.0
            + 1.5 * max(0.0, 0.27 - brow_furrow) * 8.0
            + 1.5 * bs_brow_down
            - 2.0 * max(0.0, mouth_open - 0.12) * 5.0
        )

        # Sad: dropped mouth corners, lower brow/eye energy, or frown blendshape
        sad_score = (
            2.2 * max(0.0, -smile_lift - 0.01) * 10.0
            + 1.5 * max(0.0, 0.22 - brow_height) * 6.0
            + 1.2 * max(0.0, 0.23 - ear) * 8.0
            + 3.0 * bs_frown
        )

        # Neutral: baseline balanced state when neither smiling nor frowning
        neutral_score = (
            2.0
            - 1.2 * abs(smile_lift) * 10.0
            - 1.5 * bs_smile
            - 1.5 * bs_frown
        )

        logits = np.array(
            [happy_score, neutral_score, sad_score, focused_score], dtype=np.float64
        )
        probs = self._softmax(logits)
        return {
            "happy": float(probs[0]),
            "neutral": float(probs[1]),
            "sad": float(probs[2]),
            "focused": float(probs[3]),
        }

    def predict(
        self,
        landmarks_px: Optional[np.ndarray],
        ear: float = 0.28,
        blendshapes: Optional[Dict[str, float]] = None,
    ) -> EmotionPrediction:
        """Predict emotion class and engagement score from facial landmarks."""
        if landmarks_px is None:
            probs = {"happy": 0.10, "neutral": 0.60, "sad": 0.10, "focused": 0.20}
            features = extract_emotion_landmark_features(None, ear=ear)  # type: ignore[arg-type]
        else:
            features = extract_emotion_landmark_features(landmarks_px, ear=ear)
            if self._model is not None:
                raw_probs = self._model.predict_proba(features.reshape(1, -1))[0]
                classes = list(self._model.classes_)
                probs = {str(c): float(p) for c, p in zip(classes, raw_probs)}
                for cls_name in self.config.classes:
                    probs.setdefault(cls_name, 0.0)
            else:
                probs = self._heuristic_probabilities(features, blendshapes=blendshapes)

        best_emotion = max(self.config.classes, key=lambda c: probs.get(c, 0.0))
        confidence = float(probs.get(best_emotion, 0.0))
        engagement = sum(
            probs.get(cls_name, 0.0) * self.config.engagement_weights.get(cls_name, 0.5)
            for cls_name in self.config.classes
        )
        engagement = float(np.clip(engagement, 0.0, 1.0))

        return EmotionPrediction(
            emotion=best_emotion,
            confidence=confidence,
            probabilities=probs,
            engagement_score=engagement,
            features=features,
        )
