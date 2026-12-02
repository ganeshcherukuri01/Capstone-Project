"""Unit tests for Stage 5C: EAR, solvePnP head pose, and gaze math."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from modules.head_pose_gaze import (
    MODEL_POINTS_3D,
    POSE_LANDMARK_IDS,
    compute_eye_aspect_ratio,
    estimate_gaze_from_landmarks,
    estimate_head_pose_from_landmarks,
)


def test_eye_aspect_ratio_open_vs_closed() -> None:
    open_eye = np.array(
        [
            [0.0, 10.0],
            [5.0, 4.0],
            [15.0, 4.0],
            [20.0, 10.0],
            [15.0, 16.0],
            [5.0, 16.0],
        ],
        dtype=np.float32,
    )
    closed_eye = np.array(
        [
            [0.0, 10.0],
            [5.0, 9.0],
            [15.0, 9.0],
            [20.0, 10.0],
            [15.0, 11.0],
            [5.0, 11.0],
        ],
        dtype=np.float32,
    )

    ear_open = compute_eye_aspect_ratio(open_eye)
    ear_closed = compute_eye_aspect_ratio(closed_eye)
    assert ear_open > 0.45
    assert ear_closed < 0.15


def test_head_pose_frontal_projection() -> None:
    img_w, img_h = 640, 480
    focal = float(max(img_w, img_h))
    cam_mat = np.array(
        [[focal, 0.0, img_w / 2.0], [0.0, focal, img_h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.array([[0.0], [0.0], [450.0]], dtype=np.float64)
    proj, _ = cv2.projectPoints(MODEL_POINTS_3D, rvec, tvec, cam_mat, np.zeros((4, 1)))
    proj = proj.reshape(-1, 2)

    landmarks = np.zeros((478, 3), dtype=np.float32)
    for idx, pt in zip(POSE_LANDMARK_IDS, proj):
        landmarks[idx, :2] = pt

    yaw, pitch, roll = estimate_head_pose_from_landmarks(landmarks, (img_w, img_h))
    assert abs(yaw) < 5.0
    assert abs(pitch) < 5.0
    assert abs(roll) < 5.0


def test_gaze_estimation_centered_vs_shifted() -> None:
    landmarks = np.zeros((478, 3), dtype=np.float32)
    # Left eye [33..133], [159..145], iris 468
    landmarks[33, :2] = [100.0, 100.0]
    landmarks[133, :2] = [140.0, 100.0]
    landmarks[159, :2] = [120.0, 92.0]
    landmarks[145, :2] = [120.0, 108.0]
    landmarks[468, :2] = [120.0, 100.0]

    # Right eye [362..263], [386..374], iris 473
    landmarks[362, :2] = [180.0, 100.0]
    landmarks[263, :2] = [220.0, 100.0]
    landmarks[386, :2] = [200.0, 92.0]
    landmarks[374, :2] = [200.0, 108.0]
    landmarks[473, :2] = [200.0, 100.0]

    gx, gy, dev = estimate_gaze_from_landmarks(landmarks)
    assert gx == pytest.approx(0.0, abs=1e-4)
    assert gy == pytest.approx(0.0, abs=1e-4)
    assert dev == pytest.approx(0.0, abs=1e-4)

    # Shift both irises right
    landmarks[468, 0] = 134.0
    landmarks[473, 0] = 214.0
    gx2, _, dev2 = estimate_gaze_from_landmarks(landmarks)
    assert gx2 > 0.5
    assert dev2 > 0.5
