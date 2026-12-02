"""Pipeline Stage 5C: MediaPipe Face Landmarker, solvePnP head pose, EAR, and gaze."""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import HeadPoseGazeConfig, PathConfig


logger = logging.getLogger("classroom_cv.head_pose_gaze")

# 3D canonical facial model points in millimeters (OpenCV image-aligned: +X right, +Y down, +Z backward)
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, 63.6, -12.5),       # Chin (152)
        (-43.3, -32.7, -26.0),    # Left eye outer corner (33)
        (43.3, -32.7, -26.0),     # Right eye outer corner (263)
        (-28.9, 28.9, -24.1),     # Left mouth corner (61)
        (28.9, 28.9, -24.1),      # Right mouth corner (291)
    ],
    dtype=np.float64,
)
POSE_LANDMARK_IDS = (1, 152, 33, 263, 61, 291)

LEFT_EYE_EAR_IDS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_IDS = (362, 385, 387, 263, 373, 380)

LEFT_IRIS_ID = 468
RIGHT_IRIS_ID = 473


@dataclass
class _EyeBlinkTracker:
    """Per-track temporal state for blinks and prolonged eye closure."""

    consec_closed: int = 0
    total_blinks: int = 0
    was_closed: bool = False
    ear_window: Deque[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.ear_window is None:
            self.ear_window = deque(maxlen=30)


@dataclass(frozen=True)
class HeadPoseGazeResult:
    """Extracted facial landmarks, 3D head pose, EAR, blink, and gaze metrics."""

    landmarks_px: Optional[np.ndarray]  # shape (N, 2) or (N, 3) in full-frame pixel coords
    blendshapes: Dict[str, float]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    left_ear: float
    right_ear: float
    ear: float
    gaze_x: float
    gaze_y: float
    gaze_deviation: float
    looking_away: bool
    is_blinking: bool
    is_drowsy_eye: bool
    blink_count: int
    ear_below_threshold_ratio: float
    landmarks_detected: bool


def compute_eye_aspect_ratio(eye_pts: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 `(x, y)` eye landmarks."""
    if eye_pts.shape[0] < 6:
        return 0.30
    p1, p2, p3, p4, p5, p6 = eye_pts[:6, :2]
    vertical_1 = float(np.linalg.norm(p2 - p6))
    vertical_2 = float(np.linalg.norm(p3 - p5))
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal < 1e-6:
        return 0.30
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def estimate_head_pose_from_landmarks(
    landmarks_px: np.ndarray,
    image_size: Tuple[int, int],
) -> Tuple[float, float, float]:
    """Estimate head pose `(yaw_deg, pitch_deg, roll_deg)` using cv2.solvePnP."""
    img_w, img_h = image_size
    if landmarks_px.shape[0] <= max(POSE_LANDMARK_IDS):
        return 0.0, 0.0, 0.0

    image_points = np.array(
        [landmarks_px[idx, :2] for idx in POSE_LANDMARK_IDS],
        dtype=np.float64,
    )

    focal_length = float(max(img_w, img_h))
    center = (img_w / 2.0, img_h / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    # Use RQDecomp3x3 or projection decomposition for intuitive Euler angles.
    proj_matrix = np.hstack((rmat, tvec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

    pitch = float(euler_angles[0, 0])
    yaw = float(euler_angles[1, 0])
    roll = float(euler_angles[2, 0])

    # Normalize pitch around 0 for upright frontal cameras (+/-180 wraparound handling).
    if pitch > 90.0:
        pitch = 180.0 - pitch
    elif pitch < -90.0:
        pitch = -180.0 - pitch

    return yaw, pitch, roll


def estimate_gaze_from_landmarks(landmarks_px: np.ndarray) -> Tuple[float, float, float]:
    """Estimate normalized iris gaze `(gaze_x, gaze_y, deviation)` in `[-1, 1]`."""
    if landmarks_px.shape[0] <= RIGHT_IRIS_ID:
        return 0.0, 0.0, 0.0

    def _eye_gaze(
        inner_id: int,
        outer_id: int,
        top_id: int,
        bottom_id: int,
        iris_id: int,
    ) -> Tuple[float, float]:
        p_left = landmarks_px[outer_id, :2]
        p_right = landmarks_px[inner_id, :2]
        p_top = landmarks_px[top_id, :2]
        p_bot = landmarks_px[bottom_id, :2]
        p_iris = landmarks_px[iris_id, :2]

        eye_center = 0.5 * (p_left + p_right)
        half_w = max(1.0, 0.5 * float(np.linalg.norm(p_right - p_left)))
        half_h = max(1.0, 0.5 * float(np.linalg.norm(p_bot - p_top)))

        gx = float((p_iris[0] - eye_center[0]) / half_w)
        gy = float((p_iris[1] - 0.5 * (p_top[1] + p_bot[1])) / half_h)
        return float(np.clip(gx, -1.0, 1.0)), float(np.clip(gy, -1.0, 1.0))

    lgx, lgy = _eye_gaze(133, 33, 159, 145, LEFT_IRIS_ID)
    rgx, rgy = _eye_gaze(263, 362, 386, 374, RIGHT_IRIS_ID)

    gaze_x = 0.5 * (lgx + rgx)
    gaze_y = 0.5 * (lgy + rgy)
    deviation = float(math.hypot(gaze_x, gaze_y))
    return gaze_x, gaze_y, deviation


class HeadPoseGazeAnalyzer:
    """Extract 478 facial landmarks via MediaPipe Face Landmarker (or FaceMesh fallback)."""

    def __init__(
        self,
        config: Optional[HeadPoseGazeConfig] = None,
        landmarker_model_path: Optional[Path] = None,
    ) -> None:
        self.config = config or HeadPoseGazeConfig()
        self.landmarker_model_path = (
            landmarker_model_path or PathConfig().face_landmarker_path
        )

        self._landmarker = None
        self._face_mesh = None
        self._backend: str = "uninitialized"
        self._eye_trackers: Dict[int, _EyeBlinkTracker] = defaultdict(_EyeBlinkTracker)

        self._init_mediapipe()

    @property
    def active_backend(self) -> str:
        """Return active MediaPipe backend ('face_landmarker' or 'face_mesh')."""
        return self._backend

    def _init_mediapipe(self) -> None:
        if self.landmarker_model_path.exists():
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                base_options = mp_python.BaseOptions(
                    model_asset_path=str(self.landmarker_model_path)
                )
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=float(
                        self.config.min_detection_confidence
                    ),
                    min_face_presence_confidence=float(
                        self.config.min_presence_confidence
                    ),
                    min_tracking_confidence=float(
                        self.config.min_tracking_confidence
                    ),
                    output_face_blendshapes=True,
                )
                self._landmarker = vision.FaceLandmarker.create_from_options(options)
                self._backend = "face_landmarker"
                logger.info(
                    "Initialized MediaPipe FaceLandmarker from %s",
                    self.landmarker_model_path,
                )
                return
            except Exception as exc:
                logger.warning(
                    "Failed to initialize FaceLandmarker (%s); falling back to FaceMesh.",
                    exc,
                )

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=float(self.config.min_detection_confidence),
            min_tracking_confidence=float(self.config.min_tracking_confidence),
        )
        self._backend = "face_mesh"
        logger.info(
            "Using MediaPipe FaceMesh fallback (download face_landmarker.task for Tasks API)."
        )

    def _extract_roi_landmarks(
        self,
        bgr_frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        img_h, img_w = bgr_frame.shape[:2]
        if bbox is not None:
            x, y, w, h = bbox
            pad_x = int(w * 0.25)
            pad_y = int(h * 0.25)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(img_w, x + w + pad_x)
            y2 = min(img_h, y + h + pad_y)
            roi = bgr_frame[y1:y2, x1:x2]
        else:
            x1, y1 = 0, 0
            roi = bgr_frame

        if roi.size == 0:
            return None, {}

        roi_h, roi_w = roi.shape[:2]
        rgb_roi = np.ascontiguousarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

        if self._landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_roi)
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                return None, {}
            lms = result.face_landmarks[0]
            coords = np.array(
                [
                    [x1 + lm.x * roi_w, y1 + lm.y * roi_h, lm.z * roi_w]
                    for lm in lms
                ],
                dtype=np.float32,
            )
            blendshapes: Dict[str, float] = {}
            if result.face_blendshapes:
                for bs in result.face_blendshapes[0]:
                    blendshapes[bs.category_name] = float(bs.score)
            return coords, blendshapes

        if self._face_mesh is not None:
            mesh_result = self._face_mesh.process(rgb_roi)
            if not mesh_result.multi_face_landmarks:
                return None, {}
            lms = mesh_result.multi_face_landmarks[0].landmark
            coords = np.array(
                [
                    [x1 + lm.x * roi_w, y1 + lm.y * roi_h, lm.z * roi_w]
                    for lm in lms
                ],
                dtype=np.float32,
            )
            return coords, {}

        return None, {}

    def analyze(
        self,
        bgr_frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        track_id: int = 0,
    ) -> HeadPoseGazeResult:
        """Analyze head pose, EAR, blink/drowsiness, and gaze for a tracked face."""
        img_h, img_w = bgr_frame.shape[:2]
        landmarks_px, blendshapes = self._extract_roi_landmarks(bgr_frame, bbox)

        if landmarks_px is None:
            return HeadPoseGazeResult(
                landmarks_px=None,
                blendshapes={},
                yaw_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                left_ear=0.30,
                right_ear=0.30,
                ear=0.30,
                gaze_x=0.0,
                gaze_y=0.0,
                gaze_deviation=0.0,
                looking_away=False,
                is_blinking=False,
                is_drowsy_eye=False,
                blink_count=self._eye_trackers[track_id].total_blinks,
                ear_below_threshold_ratio=0.0,
                landmarks_detected=False,
            )

        yaw, pitch, roll = estimate_head_pose_from_landmarks(
            landmarks_px, (img_w, img_h)
        )

        left_ear = compute_eye_aspect_ratio(landmarks_px[list(LEFT_EYE_EAR_IDS)])
        right_ear = compute_eye_aspect_ratio(landmarks_px[list(RIGHT_EYE_EAR_IDS)])
        ear = 0.5 * (left_ear + right_ear)

        eye_state = self._eye_trackers[track_id]
        eye_state.ear_window.append(ear)

        is_blinking = False
        if ear < self.config.ear_blink_threshold:
            eye_state.consec_closed += 1
            eye_state.was_closed = True
        else:
            if eye_state.was_closed and eye_state.consec_closed >= 1:
                eye_state.total_blinks += 1
                is_blinking = True
            eye_state.consec_closed = 0
            eye_state.was_closed = False

        is_drowsy_eye = (
            ear < self.config.ear_drowsy_threshold
            and eye_state.consec_closed >= self.config.ear_consec_frames_drowsy
        )

        below_count = sum(
            1 for v in eye_state.ear_window if v < self.config.ear_drowsy_threshold
        )
        ear_below_ratio = (
            below_count / float(len(eye_state.ear_window))
            if eye_state.ear_window
            else 0.0
        )

        gaze_x, gaze_y, gaze_deviation = estimate_gaze_from_landmarks(landmarks_px)
        looking_away = (
            abs(yaw) > self.config.yaw_distracted_deg
            or abs(pitch) > self.config.pitch_distracted_deg
            or gaze_deviation > self.config.gaze_deviation_threshold
        )

        return HeadPoseGazeResult(
            landmarks_px=landmarks_px,
            blendshapes=blendshapes,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            left_ear=left_ear,
            right_ear=right_ear,
            ear=ear,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_deviation=gaze_deviation,
            looking_away=looking_away,
            is_blinking=is_blinking,
            is_drowsy_eye=is_drowsy_eye,
            blink_count=eye_state.total_blinks,
            ear_below_threshold_ratio=ear_below_ratio,
            landmarks_detected=True,
        )

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None
