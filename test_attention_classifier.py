"""Unit tests for Stage 7: Random Forest AttentionClassifier & TemporalWindowAggregator."""

from __future__ import annotations

import numpy as np

from config import ClassifierConfig
from modules.attention_classifier import (
    ATTENTION_FEATURE_NAMES,
    AttentionClassifier,
    AttentionPrediction,
    FrameObservation,
    TemporalWindowAggregator,
)
from train_classifier import generate_sample_dataset


def test_train_save_and_predict_random_forest(tmp_path) -> None:
    df = generate_sample_dataset(samples_per_class=80, random_state=42)
    X = df[list(ATTENTION_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = df["attention_state"].to_numpy()

    model_path = tmp_path / "attention_rf.pkl"
    clf = AttentionClassifier(
        config=ClassifierConfig(n_estimators=40, max_depth=8, random_state=42),
        model_path=model_path,
    )
    clf.train(X, y)
    clf.save()

    reloaded = AttentionClassifier(model_path=model_path)
    assert reloaded.is_trained is True

    # Engaged feature sample
    engaged_vec = np.array(
        [4.0, 4.0, 2.0, 0.02, 0.01, 0.022, 0.29, 0.0, 0.0, 0.92, 0.20, 0.10, 0.02, 0.68],
        dtype=np.float32,
    )
    pred = reloaded.predict_from_features(engaged_vec)
    assert pred.state == "engaged"
    assert pred.confidence > 0.5

    # Drowsy feature sample
    drowsy_vec = np.array(
        [8.0, 14.0, 5.0, 0.0, 0.15, 0.15, 0.14, 0.85, 1.0, 0.45, 0.05, 0.40, 0.45, 0.10],
        dtype=np.float32,
    )
    pred_drowsy = reloaded.predict_from_features(drowsy_vec)
    assert pred_drowsy.state == "drowsy"


def test_temporal_window_aggregator_emits_and_flushes() -> None:
    agg = TemporalWindowAggregator(window_seconds=2.0, min_samples_per_window=2)

    def _obs(t: float, state: str) -> FrameObservation:
        probs = {s: 0.05 for s in ("engaged", "distracted", "drowsy", "idle")}
        probs[state] = 0.85
        return FrameObservation(
            timestamp_sec=t,
            student_id="S001",
            student_name="Alice",
            track_id=1,
            prediction=AttentionPrediction(
                state=state,
                confidence=0.85,
                probabilities=probs,
                features=np.zeros(14, dtype=np.float32),
            ),
            emotion="focused" if state == "engaged" else "neutral",
            engagement_score=0.9 if state == "engaged" else 0.4,
            ear=0.28,
            abs_yaw_deg=5.0,
            abs_pitch_deg=5.0,
            gaze_deviation=0.05,
        )

    assert agg.add_observation(_obs(0.0, "engaged")) is None
    assert agg.add_observation(_obs(1.0, "engaged")) is None
    # Crossing 2.0s triggers summary for [0.0, 2.0)
    win0 = agg.add_observation(_obs(2.1, "distracted"))
    assert win0 is not None
    assert win0.attention_state == "engaged"
    assert win0.sample_count == 2

    assert agg.add_observation(_obs(2.6, "distracted")) is None
    flushed = agg.flush_all(end_timestamp_sec=3.0)
    assert len(flushed) == 1
    assert flushed[0].attention_state == "distracted"
