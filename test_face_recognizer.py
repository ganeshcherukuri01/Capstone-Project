"""Unit tests for Stage 5A: LBPH FaceRecognizer."""

from __future__ import annotations

import numpy as np

from config import RecognitionConfig
from modules.face_recognizer import FaceRecognizer, StudentIdentity


def _make_synthetic_face(seed: int, brightness_shift: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((160, 160), 120 + brightness_shift, dtype=np.uint8)
    # Draw distinct facial structure per identity
    img[40:60, 40:65] = 40
    img[40:60, 95:120] = 40
    img[70:105, 72:88] = 80
    img[118:132, 50:110] = 50
    noise = rng.integers(-6, 7, size=(160, 160), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_lbph_train_save_load_and_predict(tmp_path) -> None:
    model_path = tmp_path / "lbph.yml"
    labels_path = tmp_path / "labels.json"
    cfg = RecognitionConfig(lbph_confidence_threshold=95.0)

    recognizer = FaceRecognizer(
        config=cfg,
        model_path=model_path,
        labels_path=labels_path,
    )

    s1_imgs = [_make_synthetic_face(100 + i, brightness_shift=0) for i in range(6)]
    s2_imgs = [
        np.fliplr(np.rot90(_make_synthetic_face(200 + i, brightness_shift=20)))
        for i in range(6)
    ]

    label_map = {
        1: StudentIdentity(numeric_label=1, student_id="S001", name="Alice"),
        2: StudentIdentity(numeric_label=2, student_id="S002", name="Bob"),
    }
    recognizer.train(s1_imgs + s2_imgs, [1] * 6 + [2] * 6, label_map)
    recognizer.save()

    reloaded = FaceRecognizer(
        config=cfg,
        model_path=model_path,
        labels_path=labels_path,
    )
    assert reloaded.load() is True
    assert len(reloaded.enrolled_students) == 2

    res = reloaded.predict(_make_synthetic_face(101, brightness_shift=0))
    assert res.recognized is True
    assert res.student_id == "S001"
    assert res.name == "Alice"
