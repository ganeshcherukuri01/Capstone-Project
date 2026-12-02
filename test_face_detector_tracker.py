"""Unit tests for Stage 4: CentroidTracker and FaceDetectorTracker."""

from __future__ import annotations

import numpy as np

from config import DetectionTrackingConfig
from modules.face_detector_tracker import (
    CentroidTracker,
    FaceDetection,
    FaceDetectorTracker,
)


def test_centroid_tracker_persistent_ids_and_expiry() -> None:
    tracker = CentroidTracker(max_disappeared=2, max_distance=50.0)

    d1 = [
        FaceDetection(bbox=(100, 100, 50, 50), confidence=0.9),
        FaceDetection(bbox=(300, 100, 50, 50), confidence=0.9),
    ]
    t1 = tracker.update(d1)
    assert [t.track_id for t in t1] == [1, 2]

    # Slightly moved faces should retain same IDs
    d2 = [
        FaceDetection(bbox=(305, 108, 50, 50), confidence=0.9),
        FaceDetection(bbox=(106, 104, 50, 50), confidence=0.9),
    ]
    t2 = tracker.update(d2)
    ids_by_x = {round(t.centroid[0], -1): t.track_id for t in t2}
    assert ids_by_x[130.0] == 1
    assert ids_by_x[330.0] == 2

    # Disappear for more than max_disappeared -> deregister
    for _ in range(3):
        assert tracker.update([]) == []
    assert tracker.active_tracks == {}


def test_face_detector_falls_back_to_haar_when_yunet_missing(tmp_path) -> None:
    missing_yunet = tmp_path / "nonexistent_yunet.onnx"
    detector = FaceDetectorTracker(
        config=DetectionTrackingConfig(),
        yunet_model_path=missing_yunet,
    )
    assert detector.active_backend == "haar"
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert detector.detect_and_track(blank) == []
