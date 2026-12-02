"""Centralized configuration for the AI Classroom Attention & Behavior Analysis System."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


BASE_DIR: Path = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths for models, datasets, outputs, and logs."""

    base_dir: Path = BASE_DIR
    models_dir: Path = BASE_DIR / "models"
    data_dir: Path = BASE_DIR / "data"
    students_dir: Path = BASE_DIR / "data" / "students"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    outputs_dir: Path = BASE_DIR / "outputs"
    reports_dir: Path = BASE_DIR / "outputs" / "reports"
    sessions_dir: Path = BASE_DIR / "outputs" / "sessions"
    logs_dir: Path = BASE_DIR / "logs"

    yunet_model_path: Path = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    face_landmarker_path: Path = BASE_DIR / "models" / "face_landmarker.task"
    lbph_model_path: Path = BASE_DIR / "models" / "lbph_face_recognizer.yml"
    student_labels_path: Path = BASE_DIR / "models" / "student_labels.json"
    attention_rf_path: Path = BASE_DIR / "models" / "attention_rf.pkl"
    emotion_model_path: Path = BASE_DIR / "models" / "emotion_classifier.pkl"
    yolox_model_path: Path = BASE_DIR / "models" / "object_detection_yolox_2022nov.onnx"
    sample_training_data_path: Path = BASE_DIR / "data" / "sample_training_data.csv"
    live_state_path: Path = BASE_DIR / "outputs" / "live_state.json"
    log_file_path: Path = BASE_DIR / "logs" / "classroom_analysis.log"

    def ensure_directories(self) -> None:
        """Create required directories if they do not already exist."""
        for directory in (
            self.models_dir,
            self.data_dir,
            self.students_dir,
            self.uploads_dir,
            self.outputs_dir,
            self.reports_dir,
            self.sessions_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class VideoConfig:
    """Video acquisition and frame sampling configuration."""

    default_source: str | int = 0
    target_fps: float = 5.0
    frame_width: int = 640
    frame_height: int = 480
    rtsp_reconnect_attempts: int = 3
    rtsp_reconnect_delay_sec: float = 2.0
    capture_timeout_sec: float = 10.0


@dataclass(frozen=True)
class PreprocessConfig:
    """Image preprocessing configuration."""

    resize_width: int = 640
    resize_height: int = 360
    gaussian_kernel_size: Tuple[int, int] = (3, 3)
    gaussian_sigma: float = 0.0
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    normalize_output: bool = False


@dataclass(frozen=True)
class DetectionTrackingConfig:
    """Face detection (YuNet / Haar) and centroid tracking thresholds."""

    yunet_score_threshold: float = 0.65
    yunet_nms_threshold: float = 0.30
    yunet_top_k: int = 500
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_size: Tuple[int, int] = (40, 40)
    min_face_size: int = 36
    tracker_max_disappeared: int = 25
    tracker_max_distance: float = 110.0


@dataclass(frozen=True)
class RecognitionConfig:
    """LBPH face recognition configuration."""

    lbph_radius: int = 1
    lbph_neighbors: int = 8
    lbph_grid_x: int = 8
    lbph_grid_y: int = 8
    lbph_confidence_threshold: float = 125.0
    face_crop_size: Tuple[int, int] = (160, 160)
    enroll_samples_count: int = 25


@dataclass(frozen=True)
class HeadPoseGazeConfig:
    """Head pose (solvePnP), EAR drowsiness, and gaze thresholds."""

    ear_blink_threshold: float = 0.21
    ear_drowsy_threshold: float = 0.19
    ear_consec_frames_drowsy: int = 6
    yaw_distracted_deg: float = 25.0
    pitch_distracted_deg: float = 20.0
    gaze_deviation_threshold: float = 0.32
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class EmotionConfig:
    """Facial landmark emotion classification configuration."""

    classes: Tuple[str, ...] = ("happy", "neutral", "sad", "focused")
    engagement_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "focused": 0.95,
            "happy": 0.90,
            "neutral": 0.65,
            "sad": 0.30,
        }
    )


@dataclass(frozen=True)
class ClassifierConfig:
    """Random Forest behavior classifier and temporal aggregation settings."""

    attention_states: Tuple[str, ...] = ("engaged", "distracted", "drowsy", "idle")
    window_seconds: float = 5.0
    min_samples_per_window: int = 2
    n_estimators: int = 150
    max_depth: int = 12
    random_state: int = 42
    attendance_min_seen_seconds: float = 2.0
    drowsy_alert_windows: int = 2
    distracted_alert_windows: int = 3


@dataclass(frozen=True)
class PhoneDetectionConfig:
    """OpenCV DNN YOLOX mobile phone detection and student association thresholds."""

    enabled: bool = True
    confidence_threshold: float = 0.40
    nms_threshold: float = 0.45
    imgsz: int = 640
    detect_every_n_frames: int = 2
    consec_frames_for_alert: int = 3
    coco_cell_phone_class_id: int = 67


@dataclass(frozen=True)
class PrivacyConfig:
    """Privacy & local data governance settings."""

    local_only_storage: bool = True
    require_consent_ack: bool = True
    blur_unrecognized_faces: bool = False
    save_raw_video: bool = False
    retention_days: int = 30


@dataclass(frozen=True)
class SystemConfig:
    """Root system configuration container."""

    paths: PathConfig = field(default_factory=PathConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detection: DetectionTrackingConfig = field(default_factory=DetectionTrackingConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    head_pose_gaze: HeadPoseGazeConfig = field(default_factory=HeadPoseGazeConfig)
    emotion: EmotionConfig = field(default_factory=EmotionConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    phone_detection: PhoneDetectionConfig = field(default_factory=PhoneDetectionConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    log_level: str = "INFO"


DEFAULT_CONFIG = SystemConfig()


def setup_logging(
    level: str = "INFO",
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure structured logging for console and optional rotating file output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("classroom_cv")
    root_logger.setLevel(numeric_level)

    if root_logger.handlers:
        return root_logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger
