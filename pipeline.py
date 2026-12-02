"""End-to-end classroom analysis pipeline orchestrating stages 3 through 7."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import DEFAULT_CONFIG, SystemConfig
from modules.attention_classifier import (
    AttentionClassifier,
    AttentionPrediction,
    FrameObservation,
    TemporalWindowAggregator,
    WindowSummary,
)
from modules.emotion_analyzer import EmotionAnalyzer, EmotionPrediction
from modules.face_detector_tracker import FaceDetectorTracker, TrackedFace
from modules.face_recognizer import FaceRecognizer, RecognitionResult, StudentIdentity
from modules.head_pose_gaze import HeadPoseGazeAnalyzer, HeadPoseGazeResult
from modules.phone_detector import PhoneDetection, PhoneDetector, associate_phones_to_faces
from modules.preprocessing import FramePreprocessor


logger = logging.getLogger("classroom_cv.pipeline")

STATE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "engaged": (60, 200, 75),      # Green
    "distracted": (0, 165, 255),   # Orange
    "drowsy": (50, 50, 235),       # Red
    "idle": (180, 140, 70),        # Steel Blue
}


@dataclass
class StudentLiveStatus:
    """Current and cumulative session state for one student."""

    student_id: str
    name: str
    track_id: int
    enrolled: bool
    attendance: str  # "present" or "absent"
    first_seen_sec: Optional[float]
    last_seen_sec: Optional[float]
    total_seen_seconds: float
    frames_seen: int
    current_emotion: str
    emotion_engagement_score: float
    current_attention_state: str
    attention_confidence: float
    ear: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    gaze_deviation: float
    blink_count: int
    using_mobile: bool = False
    mobile_frames_detected: int = 0
    consecutive_mobile_frames: int = 0
    mobile_alerted: bool = False
    consecutive_drowsy_windows: int = 0
    consecutive_distracted_windows: int = 0
    engagement_history: List[float] = field(default_factory=list)


@dataclass(frozen=True)
class AlertEvent:
    """Behavior/attention alert raised during live or recorded analysis."""

    timestamp_sec: float
    timestamp_iso: str
    student_id: str
    student_name: str
    alert_type: str  # "drowsy_alert", "distracted_alert"
    severity: str    # "high", "medium"
    message: str


@dataclass
class FrameAnalysisOutput:
    """Per-frame output returned by ClassroomAnalysisPipeline.process_frame."""

    frame_index: int
    timestamp_sec: float
    annotated_frame: np.ndarray
    tracked_count: int
    active_students: List[StudentLiveStatus]
    emitted_windows: List[WindowSummary]
    new_alerts: List[AlertEvent]


class ClassroomAnalysisPipeline:
    """Coordinated CV + ML pipeline for classroom attention and behavior analysis."""

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.config.paths.ensure_directories()

        self.preprocessor = FramePreprocessor(self.config.preprocess)
        self.detector_tracker = FaceDetectorTracker(
            config=self.config.detection,
            yunet_model_path=self.config.paths.yunet_model_path,
        )
        self.recognizer = FaceRecognizer(
            config=self.config.recognition,
            model_path=self.config.paths.lbph_model_path,
            labels_path=self.config.paths.student_labels_path,
        )
        self.recognizer.load()

        self.pose_gaze = HeadPoseGazeAnalyzer(
            config=self.config.head_pose_gaze,
            landmarker_model_path=self.config.paths.face_landmarker_path,
        )
        self.emotion_analyzer = EmotionAnalyzer(
            config=self.config.emotion,
            model_path=self.config.paths.emotion_model_path,
        )
        self.classifier = AttentionClassifier(
            config=self.config.classifier,
            model_path=self.config.paths.attention_rf_path,
        )
        self.phone_detector = PhoneDetector(
            config=self.config.phone_detection,
            model_path=self.config.paths.yolox_model_path,
        )
        self.aggregator = TemporalWindowAggregator(
            window_seconds=self.config.classifier.window_seconds,
            min_samples_per_window=self.config.classifier.min_samples_per_window,
            attention_states=self.config.classifier.attention_states,
        )

        self._student_states: Dict[str, StudentLiveStatus] = {}
        self._window_history: List[WindowSummary] = []
        self._alerts: List[AlertEvent] = []
        self._track_identity_votes: Dict[int, Counter[str]] = defaultdict(Counter)
        self._track_locked_identity: Dict[int, Tuple[str, str]] = {}
        self._last_frame_ts: Optional[float] = None
        self._session_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._seed_enrolled_roster()

    def _seed_enrolled_roster(self) -> None:
        """Initialize all enrolled students as absent until observed in stream."""
        for ident in self.recognizer.enrolled_students:
            self._student_states[ident.student_id] = StudentLiveStatus(
                student_id=ident.student_id,
                name=ident.name,
                track_id=-1,
                enrolled=True,
                attendance="absent",
                first_seen_sec=None,
                last_seen_sec=None,
                total_seen_seconds=0.0,
                frames_seen=0,
                current_emotion="neutral",
                emotion_engagement_score=0.0,
                current_attention_state="idle",
                attention_confidence=0.0,
                ear=0.0,
                yaw_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                gaze_deviation=0.0,
                blink_count=0,
            )

    def reset_session(self) -> None:
        """Reset tracking, temporal buffers, and session logs for a new run."""
        self.detector_tracker.tracker.reset()
        self.aggregator.reset()
        self._student_states.clear()
        self._window_history.clear()
        self._alerts.clear()
        self._track_identity_votes.clear()
        self._track_locked_identity.clear()
        self._last_frame_ts = None
        self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._seed_enrolled_roster()

    @property
    def session_id(self) -> str:
        """Return unique identifier for the current analysis session."""
        return self._session_id

    @property
    def student_states(self) -> Dict[str, StudentLiveStatus]:
        """Return mapping of student_id -> StudentLiveStatus."""
        return dict(self._student_states)

    @property
    def window_history(self) -> List[WindowSummary]:
        """Return all completed temporal window summaries."""
        return list(self._window_history)

    @property
    def alerts(self) -> List[AlertEvent]:
        """Return all alerts raised during the session."""
        return list(self._alerts)

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: float,
        frame_index: int = 0,
    ) -> FrameAnalysisOutput:
        """Execute stages 3-7 on a single sampled BGR frame."""
        prep = self.preprocessor.process(frame)
        annotated = prep.resized_bgr.copy()

        dt = (
            max(0.0, min(2.0, timestamp_sec - self._last_frame_ts))
            if self._last_frame_ts is not None
            else (1.0 / max(1.0, self.config.video.target_fps))
        )
        self._last_frame_ts = timestamp_sec

        tracked_faces = self.detector_tracker.detect_and_track(
            prep.enhanced_bgr,
            gray_frame=prep.gray_clahe,
        )
        phone_detections = self.phone_detector.detect(
            prep.resized_bgr,
            frame_index=frame_index,
        )
        phone_by_track = associate_phones_to_faces(phone_detections, tracked_faces)
        for phone in phone_detections:
            px, py, pw, ph = phone.bbox
            cv2.rectangle(annotated, (px, py), (px + pw, py + ph), (255, 0, 220), 2)
            cv2.putText(
                annotated,
                f"MOBILE {phone.confidence:.2f}",
                (px, max(18, py - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 220),
                2,
                cv2.LINE_AA,
            )

        active_students: List[StudentLiveStatus] = []
        emitted_windows: List[WindowSummary] = []
        new_alerts: List[AlertEvent] = []

        for face in tracked_faces:
            raw_rec = self.recognizer.predict(
                prep.gray_clahe,
                bbox=face.bbox,
                fallback_track_id=face.track_id,
            )
            rec = self._resolve_track_identity(face.track_id, raw_rec)

            if self.config.privacy.blur_unrecognized_faces and not rec.recognized:
                self._blur_face_region(annotated, face.bbox)

            pose_gaze = self.pose_gaze.analyze(
                prep.enhanced_bgr,
                bbox=face.bbox,
                track_id=face.track_id,
            )
            emotion = self.emotion_analyzer.predict(
                pose_gaze.landmarks_px,
                ear=pose_gaze.ear,
                blendshapes=pose_gaze.blendshapes,
            )
            attention = self.classifier.predict(pose_gaze, emotion)

            using_mobile = face.track_id in phone_by_track
            if using_mobile:
                attention = AttentionPrediction(
                    state="distracted",
                    confidence=max(attention.confidence, 0.90),
                    probabilities={
                        "engaged": 0.03,
                        "distracted": 0.92,
                        "drowsy": 0.02,
                        "idle": 0.03,
                    },
                    features=attention.features,
                )

            status = self._update_student_status(
                face=face,
                rec=rec,
                pose_gaze=pose_gaze,
                emotion=emotion,
                attention=attention,
                using_mobile=using_mobile,
                timestamp_sec=timestamp_sec,
                dt=dt,
            )
            active_students.append(status)

            if (
                status.consecutive_mobile_frames
                >= self.config.phone_detection.consec_frames_for_alert
                and not status.mobile_alerted
            ):
                status.mobile_alerted = True
                mobile_alert = AlertEvent(
                    timestamp_sec=timestamp_sec,
                    timestamp_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    student_id=status.student_id,
                    student_name=status.name,
                    alert_type="mobile_usage_alert",
                    severity="high",
                    message=(
                        f"{status.name} ({status.student_id}) is using a mobile phone."
                    ),
                )
                new_alerts.append(mobile_alert)
                self._alerts.append(mobile_alert)

            obs = FrameObservation(
                timestamp_sec=timestamp_sec,
                student_id=rec.student_id,
                student_name=rec.name,
                track_id=face.track_id,
                prediction=attention,
                emotion=emotion.emotion,
                engagement_score=emotion.engagement_score,
                ear=pose_gaze.ear,
                abs_yaw_deg=abs(pose_gaze.yaw_deg),
                abs_pitch_deg=abs(pose_gaze.pitch_deg),
                gaze_deviation=pose_gaze.gaze_deviation,
            )
            summary = self.aggregator.add_observation(obs)
            if summary is not None:
                emitted_windows.append(summary)
                self._window_history.append(summary)
                alert = self._evaluate_alerts(status, summary, timestamp_sec)
                if alert is not None:
                    new_alerts.append(alert)
                    self._alerts.append(alert)

            self._draw_face_overlay(
                annotated,
                face=face,
                status=status,
                pose_gaze=pose_gaze,
                emotion=emotion,
                attention=attention,
            )

        self._draw_global_hud(annotated, timestamp_sec, len(tracked_faces))

        return FrameAnalysisOutput(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            annotated_frame=annotated,
            tracked_count=len(tracked_faces),
            active_students=active_students,
            emitted_windows=emitted_windows,
            new_alerts=new_alerts,
        )

    def _resolve_track_identity(
        self,
        track_id: int,
        rec: RecognitionResult,
    ) -> RecognitionResult:
        """Smooth LBPH predictions per track_id to prevent flickering to Student #N."""
        if rec.recognized:
            votes = self._track_identity_votes[track_id]
            votes[rec.student_id] += 1
            best_id = votes.most_common(1)[0][0]
            best_name = (
                self._student_states[best_id].name
                if best_id in self._student_states
                else rec.name
            )
            self._track_locked_identity[track_id] = (best_id, best_name)
            return RecognitionResult(
                student_id=best_id,
                name=best_name,
                distance=rec.distance,
                similarity=rec.similarity,
                recognized=True,
            )

        locked = self._track_locked_identity.get(track_id)
        if locked is not None:
            locked_id, locked_name = locked
            return RecognitionResult(
                student_id=locked_id,
                name=locked_name,
                distance=rec.distance,
                similarity=rec.similarity,
                recognized=True,
            )

        return rec

    def _update_student_status(
        self,
        face: TrackedFace,
        rec: RecognitionResult,
        pose_gaze: HeadPoseGazeResult,
        emotion: EmotionPrediction,
        attention: AttentionPrediction,
        using_mobile: bool,
        timestamp_sec: float,
        dt: float,
    ) -> StudentLiveStatus:
        existing = self._student_states.get(rec.student_id)
        if existing is None:
            existing = StudentLiveStatus(
                student_id=rec.student_id,
                name=rec.name,
                track_id=face.track_id,
                enrolled=rec.recognized,
                attendance="absent",
                first_seen_sec=timestamp_sec,
                last_seen_sec=timestamp_sec,
                total_seen_seconds=0.0,
                frames_seen=0,
                current_emotion=emotion.emotion,
                emotion_engagement_score=emotion.engagement_score,
                current_attention_state=attention.state,
                attention_confidence=attention.confidence,
                ear=pose_gaze.ear,
                yaw_deg=pose_gaze.yaw_deg,
                pitch_deg=pose_gaze.pitch_deg,
                roll_deg=pose_gaze.roll_deg,
                gaze_deviation=pose_gaze.gaze_deviation,
                blink_count=pose_gaze.blink_count,
            )
            self._student_states[rec.student_id] = existing

        if existing.first_seen_sec is None:
            existing.first_seen_sec = timestamp_sec
        existing.last_seen_sec = timestamp_sec
        existing.track_id = face.track_id
        existing.frames_seen += 1
        existing.total_seen_seconds += dt
        if (
            existing.total_seen_seconds >= self.config.classifier.attendance_min_seen_seconds
            or existing.frames_seen >= 3
        ):
            existing.attendance = "present"

        existing.current_emotion = emotion.emotion
        existing.emotion_engagement_score = emotion.engagement_score
        existing.current_attention_state = attention.state
        existing.attention_confidence = attention.confidence
        existing.ear = pose_gaze.ear
        existing.yaw_deg = pose_gaze.yaw_deg
        existing.pitch_deg = pose_gaze.pitch_deg
        existing.roll_deg = pose_gaze.roll_deg
        existing.gaze_deviation = pose_gaze.gaze_deviation
        existing.blink_count = pose_gaze.blink_count
        existing.using_mobile = using_mobile
        if using_mobile:
            existing.mobile_frames_detected += 1
            existing.consecutive_mobile_frames += 1
        else:
            existing.consecutive_mobile_frames = 0
            existing.mobile_alerted = False
        existing.engagement_history.append(emotion.engagement_score)
        if len(existing.engagement_history) > 300:
            existing.engagement_history = existing.engagement_history[-300:]

        return existing

    def _evaluate_alerts(
        self,
        status: StudentLiveStatus,
        summary: WindowSummary,
        timestamp_sec: float,
    ) -> Optional[AlertEvent]:
        if summary.attention_state == "drowsy":
            status.consecutive_drowsy_windows += 1
            status.consecutive_distracted_windows = 0
            if status.consecutive_drowsy_windows >= self.config.classifier.drowsy_alert_windows:
                return AlertEvent(
                    timestamp_sec=timestamp_sec,
                    timestamp_iso=summary.timestamp_iso,
                    student_id=status.student_id,
                    student_name=status.name,
                    alert_type="drowsy_alert",
                    severity="high",
                    message=(
                        f"{status.name} ({status.student_id}) drowsy for "
                        f"{status.consecutive_drowsy_windows} consecutive window(s) "
                        f"(EAR={summary.mean_ear:.2f})."
                    ),
                )
        elif summary.attention_state == "distracted":
            status.consecutive_distracted_windows += 1
            status.consecutive_drowsy_windows = 0
            if (
                status.consecutive_distracted_windows
                >= self.config.classifier.distracted_alert_windows
            ):
                return AlertEvent(
                    timestamp_sec=timestamp_sec,
                    timestamp_iso=summary.timestamp_iso,
                    student_id=status.student_id,
                    student_name=status.name,
                    alert_type="distracted_alert",
                    severity="medium",
                    message=(
                        f"{status.name} ({status.student_id}) distracted for "
                        f"{status.consecutive_distracted_windows} consecutive window(s) "
                        f"(yaw={summary.mean_abs_yaw:.1f}deg)."
                    ),
                )
        else:
            status.consecutive_drowsy_windows = 0
            status.consecutive_distracted_windows = 0
        return None

    @staticmethod
    def _blur_face_region(
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> None:
        x, y, w, h = bbox
        img_h, img_w = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img_w, x + w), min(img_h, y + h)
        if x2 > x1 and y2 > y1:
            roi = frame[y1:y2, x1:x2]
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (35, 35), 15)

    @staticmethod
    def _draw_face_overlay(
        frame: np.ndarray,
        face: TrackedFace,
        status: StudentLiveStatus,
        pose_gaze: HeadPoseGazeResult,
        emotion: EmotionPrediction,
        attention: AttentionPrediction,
    ) -> None:
        x, y, w, h = face.bbox
        color = STATE_COLORS_BGR.get(attention.state, (200, 200, 200))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        mobile_tag = " | MOBILE" if status.using_mobile else ""
        header = f"#{face.track_id} {status.name} | {attention.state.upper()}{mobile_tag}"
        subtext = (
            f"{emotion.emotion} ({emotion.engagement_score:.2f}) | "
            f"EAR:{pose_gaze.ear:.2f} Y:{pose_gaze.yaw_deg:.0f}"
        )

        cv2.rectangle(
            frame,
            (x, max(0, y - 40)),
            (min(frame.shape[1], x + max(w, 250)), y),
            color,
            -1,
        )
        cv2.putText(
            frame,
            header,
            (x + 4, max(14, y - 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            subtext,
            (x + 4, max(28, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    def _draw_global_hud(
        self,
        frame: np.ndarray,
        timestamp_sec: float,
        tracked_count: int,
    ) -> None:
        hud_text = (
            f"Session: {self._session_id} | t={timestamp_sec:.1f}s | "
            f"Faces: {tracked_count} | Det: {self.detector_tracker.active_backend} | "
            f"LM: {self.pose_gaze.active_backend}"
        )
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (25, 25, 25), -1)
        cv2.putText(
            frame,
            hud_text,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    def finalize_session(self, end_timestamp_sec: Optional[float] = None) -> List[WindowSummary]:
        """Flush pending temporal windows and return any newly emitted summaries."""
        flushed = self.aggregator.flush_all(end_timestamp_sec=end_timestamp_sec)
        for summary in flushed:
            self._window_history.append(summary)
            status = self._student_states.get(summary.student_id)
            if status is not None:
                alert = self._evaluate_alerts(
                    status,
                    summary,
                    summary.window_end_sec,
                )
                if alert is not None:
                    self._alerts.append(alert)
        return flushed

    def export_live_state(self, output_path: Optional[Path] = None) -> Path:
        """Persist current student states, windows, and alerts to JSON for dashboard sync."""
        target = output_path or self.config.paths.live_state_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": self._session_id,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "students": [
                {
                    k: v
                    for k, v in asdict(s).items()
                    if k != "engagement_history"
                }
                for s in self._student_states.values()
            ],
            "windows": [asdict(w) for w in self._window_history],
            "alerts": [asdict(a) for a in self._alerts],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def close(self) -> None:
        """Release underlying CV/MediaPipe resources."""
        self.pose_gaze.close()
        self.phone_detector.close()
