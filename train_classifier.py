"""Sample data generator and Random Forest training script for attention classification."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from config import DEFAULT_CONFIG, setup_logging
from modules.attention_classifier import ATTENTION_FEATURE_NAMES, AttentionClassifier


logger = logging.getLogger("classroom_cv.train_classifier")


def generate_sample_dataset(
    samples_per_class: int = 600,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset combining pose, gaze, EAR, and emotion."""
    rng = np.random.default_rng(random_state)
    rows = []

    def _dirichlet_emotion(alpha: Tuple[float, float, float, float]) -> np.ndarray:
        return rng.dirichlet(alpha)

    engagement_weights = np.array([0.90, 0.65, 0.30, 0.95], dtype=np.float64)

    for state in ("engaged", "distracted", "drowsy", "idle"):
        for _ in range(samples_per_class):
            if state == "engaged":
                abs_yaw = float(np.clip(rng.normal(6.5, 4.5), 0.0, 22.0))
                abs_pitch = float(np.clip(rng.normal(5.5, 4.0), 0.0, 17.0))
                abs_roll = float(np.clip(rng.normal(4.0, 3.0), 0.0, 15.0))
                gaze_x = float(np.clip(rng.normal(0.0, 0.11), -0.32, 0.32))
                gaze_y = float(np.clip(rng.normal(0.0, 0.11), -0.32, 0.32))
                ear = float(np.clip(rng.normal(0.285, 0.025), 0.215, 0.38))
                ear_below_ratio = float(np.clip(rng.beta(1.2, 14.0), 0.0, 0.25))
                is_drowsy_eye = 0.0
                # Focused or happy dominant
                emo_probs = _dirichlet_emotion((3.0, 2.0, 0.6, 7.5))

            elif state == "distracted":
                # Looking sideways/down or strong gaze deviation
                if rng.random() < 0.65:
                    abs_yaw = float(np.clip(rng.normal(35.0, 8.0), 22.0, 65.0))
                    abs_pitch = float(np.clip(rng.normal(14.0, 7.0), 2.0, 40.0))
                else:
                    abs_yaw = float(np.clip(rng.normal(16.0, 7.0), 3.0, 38.0))
                    abs_pitch = float(np.clip(rng.normal(27.0, 6.0), 18.0, 48.0))
                abs_roll = float(np.clip(rng.normal(9.0, 5.0), 0.0, 28.0))
                gaze_x = float(np.clip(rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.85), -0.95, 0.95))
                gaze_y = float(np.clip(rng.normal(0.05, 0.22), -0.75, 0.75))
                ear = float(np.clip(rng.normal(0.27, 0.03), 0.20, 0.36))
                ear_below_ratio = float(np.clip(rng.beta(1.5, 10.0), 0.0, 0.30))
                is_drowsy_eye = 0.0
                emo_probs = _dirichlet_emotion((2.0, 4.5, 1.5, 1.2))

            elif state == "drowsy":
                abs_yaw = float(np.clip(rng.normal(9.0, 5.5), 0.0, 26.0))
                abs_pitch = float(np.clip(rng.normal(16.0, 6.5), 3.0, 35.0))
                abs_roll = float(np.clip(rng.normal(7.5, 4.5), 0.0, 24.0))
                gaze_x = float(np.clip(rng.normal(0.0, 0.14), -0.40, 0.40))
                gaze_y = float(np.clip(rng.normal(0.18, 0.15), -0.25, 0.60))
                ear = float(np.clip(rng.normal(0.155, 0.025), 0.08, 0.205))
                ear_below_ratio = float(np.clip(rng.beta(8.0, 2.2), 0.40, 1.0))
                is_drowsy_eye = 1.0 if (ear < 0.19 and rng.random() < 0.88) else 0.0
                emo_probs = _dirichlet_emotion((0.5, 3.5, 4.5, 0.8))

            else:  # idle
                abs_yaw = float(np.clip(rng.normal(11.0, 5.0), 0.0, 24.0))
                abs_pitch = float(np.clip(rng.normal(10.0, 4.5), 0.0, 19.0))
                abs_roll = float(np.clip(rng.normal(6.0, 4.0), 0.0, 20.0))
                gaze_x = float(np.clip(rng.normal(0.0, 0.16), -0.35, 0.35))
                gaze_y = float(np.clip(rng.normal(0.05, 0.14), -0.30, 0.35))
                ear = float(np.clip(rng.normal(0.24, 0.022), 0.195, 0.31))
                ear_below_ratio = float(np.clip(rng.beta(2.2, 8.0), 0.0, 0.42))
                is_drowsy_eye = 0.0
                # Low-energy neutral/sad dominant
                emo_probs = _dirichlet_emotion((0.6, 6.0, 4.5, 1.0))

            gaze_deviation = float(np.hypot(gaze_x, gaze_y))
            engagement_score = float(np.dot(emo_probs, engagement_weights))

            rows.append(
                {
                    "abs_yaw_deg": round(abs_yaw, 4),
                    "abs_pitch_deg": round(abs_pitch, 4),
                    "abs_roll_deg": round(abs_roll, 4),
                    "gaze_x": round(gaze_x, 4),
                    "gaze_y": round(gaze_y, 4),
                    "gaze_deviation": round(gaze_deviation, 4),
                    "ear": round(ear, 4),
                    "ear_below_threshold_ratio": round(ear_below_ratio, 4),
                    "is_drowsy_eye": is_drowsy_eye,
                    "emotion_engagement_score": round(engagement_score, 4),
                    "prob_happy": round(float(emo_probs[0]), 4),
                    "prob_neutral": round(float(emo_probs[1]), 4),
                    "prob_sad": round(float(emo_probs[2]), 4),
                    "prob_focused": round(float(emo_probs[3]), 4),
                    "attention_state": state,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df


def train_and_evaluate(
    dataset_path: Path,
    samples_per_class: int = 600,
    regenerate: bool = True,
) -> Dict[str, float]:
    """Generate/load dataset, train RandomForestClassifier, evaluate, and save model."""
    paths = DEFAULT_CONFIG.paths
    paths.ensure_directories()

    if regenerate or not dataset_path.exists():
        df = generate_sample_dataset(
            samples_per_class=samples_per_class,
            random_state=DEFAULT_CONFIG.classifier.random_state,
        )
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dataset_path, index=False, encoding="utf-8")
        logger.info("Generated sample training dataset (%d rows) -> %s", len(df), dataset_path)
    else:
        df = pd.read_csv(dataset_path)
        logger.info("Loaded training dataset (%d rows) from %s", len(df), dataset_path)

    X = df[list(ATTENTION_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = df["attention_state"].astype(str).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=DEFAULT_CONFIG.classifier.random_state,
    )

    classifier = AttentionClassifier(
        config=DEFAULT_CONFIG.classifier,
        model_path=paths.attention_rf_path,
    )
    eval_model = classifier.train(X_train, y_train)

    y_pred = eval_model.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=DEFAULT_CONFIG.classifier.random_state,
    )
    cv_scores = cross_val_score(eval_model, X, y, cv=cv, scoring="accuracy")

    logger.info("Hold-out Test Accuracy: %.4f", test_acc)
    logger.info(
        "5-Fold CV Accuracy: %.4f +/- %.4f",
        float(cv_scores.mean()),
        float(cv_scores.std()),
    )
    print("\nClassification Report (Hold-out Test Set):")
    print(classification_report(y_test, y_pred, digits=4))

    # Refit on full dataset before persisting production artifact.
    classifier.train(X, y)
    classifier.save()

    return {
        "test_accuracy": test_acc,
        "cv_mean_accuracy": float(cv_scores.mean()),
        "cv_std_accuracy": float(cv_scores.std()),
        "num_samples": float(len(df)),
    }


def main() -> int:
    """CLI entrypoint for training the Random Forest attention classifier."""
    parser = argparse.ArgumentParser(
        description="Generate sample data and train Random Forest attention classifier."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_CONFIG.paths.sample_training_data_path,
        help="Path to training CSV dataset.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=600,
        help="Synthetic samples per class when generating training data.",
    )
    parser.add_argument(
        "--use-existing",
        action="store_true",
        help="Use existing CSV at --dataset instead of regenerating sample data.",
    )
    args = parser.parse_args()

    setup_logging(DEFAULT_CONFIG.log_level, DEFAULT_CONFIG.paths.log_file_path)
    metrics = train_and_evaluate(
        dataset_path=args.dataset,
        samples_per_class=args.samples_per_class,
        regenerate=not args.use_existing,
    )
    logger.info("Training complete: %s", metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
