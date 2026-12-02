"""Unit tests for mobile phone detection and student-to-phone association."""

from __future__ import annotations

from modules.face_detector_tracker import TrackedFace
from modules.phone_detector import PhoneDetection, associate_phones_to_faces


def test_associate_phones_to_nearest_student_below_face() -> None:
    face_left = TrackedFace(
        track_id=1,
        bbox=(80, 100, 70, 70),
        centroid=(115.0, 135.0),
        confidence=0.95,
    )
    face_right = TrackedFace(
        track_id=2,
        bbox=(380, 100, 70, 70),
        centroid=(415.0, 135.0),
        confidence=0.95,
    )
    # Phone held in front of left student
    phone_left = PhoneDetection(bbox=(95, 220, 45, 70), confidence=0.82)

    mapping = associate_phones_to_faces([phone_left], [face_left, face_right])
    assert 1 in mapping
    assert 2 not in mapping
    assert mapping[1] == phone_left


def test_associate_phones_ignores_distant_objects() -> None:
    face = TrackedFace(
        track_id=1,
        bbox=(80, 100, 70, 70),
        centroid=(115.0, 135.0),
        confidence=0.95,
    )
    far_phone = PhoneDetection(bbox=(520, 110, 40, 60), confidence=0.75)

    mapping = associate_phones_to_faces([far_phone], [face])
    assert mapping == {}
