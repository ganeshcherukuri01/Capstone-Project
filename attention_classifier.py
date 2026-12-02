"""Pipeline Stage 7: Random Forest attention classifier and temporal window aggregation."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import ClassifierConfig, PathConfig
from modules.emotion_analyzer import EmotionPrediction
from modules.head_pose_gaze import HeadPoseGazeResult


logger = logging.getLogger("classroom_cv.attention_classifier")

ATTENTION_FEATURE_NAMES: Tuple[str, ...] = (
    "abs_yaw_deg",
    "abs_pitch_deg",
    "abs_roll_deg",
    "gaze_x",
    "gaze_y",
    "gaze_deviation",
    "ear",
    "ear_below_threshold_ratio",
    "is_drowsy_eye",
    "emotion_engagement_score",
    "prob_happy",
    "prob_neutral",
    "prob_sad",
    "prob_focused",
)


@dataclass(frozen=True)
class AttentionPrediction:
    """Frame-level attention classification output."""

    state: str  # engaged, distracted, drowsy, idle
    confidence: float
    probabilities: Dict[str, float]
    features: np.ndarray


@dataclass(frozen=True)
class FrameObservation:
    """Single frame-level observation buffered for temporal aggregation."""

    timestamp_sec: float
    student_id: str
    student_name: str
    track_id: int
    prediction: AttentionPrediction
    emotion: str
    engagement_score: float
    ear: float
    abs_yaw_deg: float
    abs_pitch_deg: float
    gaze_deviation: float


@dataclass(frozen=True)
class WindowSummary:
    """Aggregated attention and behavior metrics for a student over a time window."""

    window_index: int
    window_start_sec: float
    window_end_sec: float
    timestamp_iso: str
    student_id: str
    student_name: str
    track_id: int
    sample_count: int
    attention_state: str
    attention_confidence: float
    dominant_emotion: str
    mean_engagement_score: float
    mean_ear: float
    mean_abs_yaw: float
    mean_abs_pitch: float
    mean_gaze_deviation: float
    state_probabilities: Dict[str, float]


def build_feature_vector(
    pose_gaze: HeadPoseGazeResult,
    emotion: EmotionPrediction,
) -> np.ndarray:
    """Assemble the 14-element feature vector consumed by the Random Forest classifier."""
    probs = emotion.probabilities
    return np.array(
        [
            abs(float(pose_gaze.yaw_deg)),
            abs(float(pose_gaze.pitch_deg)),
            abs(float(pose_gaze.roll_deg)),
            float(pose_gaze.gaze_x),
            float(pose_gaze.gaze_y),
            float(pose_gaze.gaze_deviation),
            float(pose_gaze.ear),
            float(pose_gaze.ear_below_threshold_ratio),
            1.0 if pose_gaze.is_drowsy_eye else 0.0,
            float(emotion.engagement_score),
            float(probs.get("happy", 0.0)),
            float(probs.get("neutral", 0.0)),
            float(probs.get("sad", 0.0)),
            float(probs.get("focused", 0.0)),
        ],
        dtype=np.float32,
    )


class AttentionClassifier:
    """Scikit-learn Random Forest classifier for classroom attention states."""

    def __init__(
        self,
        config: Optional[ClassifierConfig] = None,
        model_path: Optional[Path] = None,
    ) -> None:
        self.config = config or ClassifierConfig()
        self.model_path = model_path or PathConfig().attention_rf_path
        self._model: Optional[RandomForestClassifier] = None
        self.load()

    @property
    def is_trained(self) -> bool:
        """Return True if a trained Random Forest model is loaded."""
        return self._model is not None

    def load(self) -> bool:
        """Load serialized Random Forest model from disk if present."""
        if not self.model_path.exists():
            logger.info(
                "Attention RF model not found at %s; using rule-based fallback.",
                self.model_path,
            )
            self._model = None
            return False

        try:
            loaded = joblib.load(self.model_path)
            if isinstance(loaded, dict) and "model" in loaded:
                self._model = loaded["model"]
            else:
                self._model = loaded
            if hasattr(self._model, "n_jobs"):
                # Single-thread inference avoids joblib pool overhead on 1-row predictions.
                self._model.n_jobs = 1
            logger.info("Loaded Random Forest attention classifier from %s", self.model_path)
            return True
        except Exception as exc:
            logger.warning("Failed to load attention RF model (%s); using fallback.", exc)
            self._model = None
            return False

    def train(
        self,
        X: np.ndarray,
        y: Sequence[str],
    ) -> RandomForestClassifier:
        """Train a RandomForestClassifier on feature matrix X and state labels y."""
        clf = RandomForestClassifier(
            n_estimators=int(self.config.n_estimators),
            max_depth=int(self.config.max_depth),
            random_state=int(self.config.random_state),
            class_weight="balanced_subsample",
            n_jobs=-1,
        )
        clf.fit(X, np.asarray(y))
        clf.n_jobs = 1
        self._model = clf
        return clf

    def save(self) -> None:
        """Save the trained Random Forest model and metadata to disk."""
        if self._model is None:
            raise RuntimeError("No trained Random Forest model to save.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self._model,
            "feature_names": ATTENTION_FEATURE_NAMES,
            "classes": tuple(self._model.classes_),
        }
        joblib.dump(payload, self.model_path)
        logger.info("Saved Random Forest attention classifier to %s", self.model_path)

    def _heuristic_predict(self, features: np.ndarray) -> Dict[str, float]:
        """Fallback deterministic probability scoring when RF model is unavailable."""
        (
            abs_yaw,
            abs_pitch,
            _,
            _,
            _,
            gaze_dev,
            ear,
            ear_below_ratio,
            is_drowsy_eye,
            engagement,
            _,
            prob_neutral,
            prob_sad,
            prob_focused,
        ) = [float(v) for v in features]

        if is_drowsy_eye >= 0.5 or ear < 0.19 or ear_below_ratio > 0.55:
            probs = {"engaged": 0.05, "distracted": 0.10, "drowsy": 0.80, "idle": 0.05}
        elif abs_yaw > 25.0 or abs_pitch > 20.0 or gaze_dev > 0.35:
            probs = {"engaged": 0.08, "distracted": 0.77, "drowsy": 0.05, "idle": 0.10}
        elif engagement < 0.50 or (prob_neutral + prob_sad > 0.72 and prob_focused < 0.25):
            probs = {"engaged": 0.20, "distracted": 0.15, "drowsy": 0.10, "idle": 0.55}
        else:
            probs = {"engaged": 0.78, "distracted": 0.08, "drowsy": 0.04, "idle": 0.10}
        return probs

    def predict(
        self,
        pose_gaze: HeadPoseGazeResult,
        emotion: EmotionPrediction,
    ) -> AttentionPrediction:
        """Classify a single frame into engaged, distracted, drowsy, or idle."""
        features = build_feature_vector(pose_gaze, emotion)
        return self.predict_from_features(features)

    def predict_from_features(self, features: np.ndarray) -> AttentionPrediction:
        """Predict attention state directly from a 14-element feature vector."""
        vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if self._model is not None:
            raw_probs = self._model.predict_proba(vec)[0]
            probs = {
                str(cls_name): float(prob)
                for cls_name, prob in zip(self._model.classes_, raw_probs)
            }
            for state in self.config.attention_states:
                probs.setdefault(state, 0.0)
        else:
            probs = self._heuristic_predict(vec[0])

        best_state = max(self.config.attention_states, key=lambda s: probs.get(s, 0.0))
        confidence = float(probs.get(best_state, 0.0))
        return AttentionPrediction(
            state=best_state,
            confidence=confidence,
            probabilities=probs,
            features=vec[0],
        )


class TemporalWindowAggregator:
    """Aggregate frame-level attention predictions over configurable time windows."""

    def __init__(
        self,
        window_seconds: float = 5.0,
        min_samples_per_window: int = 2,
        attention_states: Tuple[str, ...] = ("engaged", "distracted", "drowsy", "idle"),
    ) -> None:
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be positive.")
        self.window_seconds = float(window_seconds)
        self.min_samples_per_window = max(1, int(min_samples_per_window))
        self.attention_states = attention_states

        self._buffers: Dict[str, List[FrameObservation]] = defaultdict(list)
        self._window_starts: Dict[str, float] = {}
        self._window_counters: Dict[str, int] = defaultdict(int)

    def reset(self) -> None:
        """Reset all per-student window buffers."""
        self._buffers.clear()
        self._window_starts.clear()
        self._window_counters.clear()

    def add_observation(self, obs: FrameObservation) -> Optional[WindowSummary]:
        """Add one frame observation; emit a WindowSummary when its window completes."""
        key = obs.student_id
        if key not in self._window_starts:
            self._window_starts[key] = obs.timestamp_sec

        window_start = self._window_starts[key]
        emitted: Optional[WindowSummary] = None

        if (obs.timestamp_sec - window_start) >= self.window_seconds and self._buffers[key]:
            emitted = self._summarize_buffer(
                key,
                window_start,
                obs.timestamp_sec,
            )
            self._buffers[key].clear()
            self._window_starts[key] = obs.timestamp_sec

        self._buffers[key].append(obs)
        return emitted

    def flush_all(self, end_timestamp_sec: Optional[float] = None) -> List[WindowSummary]:
        """Flush any partial remaining buffers into WindowSummaries at session end."""
        summaries: List[WindowSummary] = []
        for key in list(self._buffers.keys()):
            buf = self._buffers[key]
            if len(buf) < self.min_samples_per_window:
                continue
            start_sec = self._window_starts.get(key, buf[0].timestamp_sec)
            end_sec = (
                end_timestamp_sec
                if end_timestamp_sec is not None
                else max(start_sec + 0.1, buf[-1].timestamp_sec)
            )
            summary = self._summarize_buffer(key, start_sec, end_sec)
            if summary is not None:
                summaries.append(summary)
        self._buffers.clear()
        self._window_starts.clear()
        return summaries

    def _summarize_buffer(
        self,
        student_id: str,
        window_start: float,
        window_end: float,
    ) -> Optional[WindowSummary]:
        buf = self._buffers.get(student_id, [])
        if not buf:
            return None

        mean_probs: Dict[str, float] = {}
        for state in self.attention_states:
            mean_probs[state] = float(
                np.mean([obs.prediction.probabilities.get(state, 0.0) for obs in buf])
            )

        best_state = max(self.attention_states, key=lambda s: mean_probs[s])
        confidence = float(mean_probs[best_state])
        emotion_counts = Counter(obs.emotion for obs in buf)
        dominant_emotion = emotion_counts.most_common(1)[0][0]

        win_idx = self._window_counters[student_id]
        self._window_counters[student_id] += 1

        latest = buf[-1]
        return WindowSummary(
            window_index=win_idx,
            window_start_sec=float(window_start),
            window_end_sec=float(window_end),
            timestamp_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            student_id=latest.student_id,
            student_name=latest.student_name,
            track_id=latest.track_id,
            sample_count=len(buf),
            attention_state=best_state,
            attention_confidence=confidence,
            dominant_emotion=dominant_emotion,
            mean_engagement_score=float(np.mean([obs.engagement_score for obs in buf])),
            mean_ear=float(np.mean([obs.ear for obs in buf])),
            mean_abs_yaw=float(np.mean([obs.abs_yaw_deg for obs in buf])),
            mean_abs_pitch=float(np.mean([obs.abs_pitch_deg for obs in buf])),
            mean_gaze_deviation=float(np.mean([obs.gaze_deviation for obs in buf])),
            state_probabilities=mean_probs,
        )
