"""Pipeline Stage 4: Face detection (YuNet with Haar fallback) and centroid tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import DetectionTrackingConfig, PathConfig


logger = logging.getLogger("classroom_cv.face_detector_tracker")


@dataclass(frozen=True)
class FaceDetection:
    """Single detected face bounding box and optional 5-point landmarks."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    landmarks_5pt: Optional[np.ndarray] = None  # shape (5, 2) if YuNet
    backend: str = "yunet"

    @property
    def centroid(self) -> Tuple[float, float]:
        """Compute center `(cx, cy)` of the bounding box."""
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


@dataclass
class TrackedFace:
    """Tracked face with persistent track ID across frames."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    confidence: float
    landmarks_5pt: Optional[np.ndarray] = None
    backend: str = "yunet"
    frames_tracked: int = 1
    disappeared_frames: int = 0


class CentroidTracker:
    """Assign and maintain persistent IDs for detected faces via centroid distance."""

    def __init__(
        self,
        max_disappeared: int = 15,
        max_distance: float = 90.0,
    ) -> None:
        if max_disappeared < 0:
            raise ValueError("max_disappeared must be >= 0")
        if max_distance <= 0.0:
            raise ValueError("max_distance must be > 0")

        self.max_disappeared = max_disappeared
        self.max_distance = float(max_distance)
        self._next_object_id: int = 1
        self._objects: Dict[int, TrackedFace] = {}

    def reset(self) -> None:
        """Clear all active tracks and reset ID counter."""
        self._next_object_id = 1
        self._objects.clear()

    @property
    def active_tracks(self) -> Dict[int, TrackedFace]:
        """Return currently registered tracks (including momentarily occluded ones)."""
        return dict(self._objects)

    def _register(self, detection: FaceDetection) -> TrackedFace:
        track_id = self._next_object_id
        self._next_object_id += 1
        tracked = TrackedFace(
            track_id=track_id,
            bbox=detection.bbox,
            centroid=detection.centroid,
            confidence=detection.confidence,
            landmarks_5pt=detection.landmarks_5pt,
            backend=detection.backend,
            frames_tracked=1,
            disappeared_frames=0,
        )
        self._objects[track_id] = tracked
        return tracked

    def _deregister(self, track_id: int) -> None:
        self._objects.pop(track_id, None)

    def update(self, detections: List[FaceDetection]) -> List[TrackedFace]:
        """Update tracker state with current frame detections and return visible tracks."""
        if not detections:
            for track_id in list(self._objects.keys()):
                self._objects[track_id].disappeared_frames += 1
                if self._objects[track_id].disappeared_frames > self.max_disappeared:
                    self._deregister(track_id)
            return []

        if not self._objects:
            return [self._register(det) for det in detections]

        object_ids = list(self._objects.keys())
        object_centroids = np.array(
            [self._objects[oid].centroid for oid in object_ids], dtype=np.float32
        )
        input_centroids = np.array(
            [det.centroid for det in detections], dtype=np.float32
        )

        # Pairwise Euclidean distance matrix (num_objects x num_detections)
        diff = object_centroids[:, np.newaxis, :] - input_centroids[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        # Greedy bipartite matching ordered by smallest distance first
        candidates: List[Tuple[float, int, int]] = []
        for row in range(dist_matrix.shape[0]):
            for col in range(dist_matrix.shape[1]):
                dist = float(dist_matrix[row, col])
                if dist <= self.max_distance:
                    candidates.append((dist, row, col))
        candidates.sort(key=lambda item: item[0])

        used_rows = set()
        used_cols = set()
        visible_tracks: List[TrackedFace] = []

        for _, row, col in candidates:
            if row in used_rows or col in used_cols:
                continue
            track_id = object_ids[row]
            det = detections[col]
            tracked = self._objects[track_id]
            tracked.bbox = det.bbox
            tracked.centroid = det.centroid
            tracked.confidence = det.confidence
            tracked.landmarks_5pt = det.landmarks_5pt
            tracked.backend = det.backend
            tracked.frames_tracked += 1
            tracked.disappeared_frames = 0
            visible_tracks.append(tracked)
            used_rows.add(row)
            used_cols.add(col)

        for row, track_id in enumerate(object_ids):
            if row not in used_rows:
                self._objects[track_id].disappeared_frames += 1
                if self._objects[track_id].disappeared_frames > self.max_disappeared:
                    self._deregister(track_id)

        for col, det in enumerate(detections):
            if col not in used_cols:
                visible_tracks.append(self._register(det))

        visible_tracks.sort(key=lambda t: t.track_id)
        return visible_tracks


class FaceDetectorTracker:
    """Face detector using OpenCV YuNet with Haar Cascade fallback + CentroidTracker."""

    def __init__(
        self,
        config: Optional[DetectionTrackingConfig] = None,
        yunet_model_path: Optional[Path] = None,
    ) -> None:
        self.config = config or DetectionTrackingConfig()
        self.yunet_model_path = yunet_model_path or PathConfig().yunet_model_path

        self._yunet: Optional[cv2.FaceDetectorYN] = None
        self._haar: Optional[cv2.CascadeClassifier] = None
        self._backend: str = "uninitialized"

        self._init_detectors()
        self.tracker = CentroidTracker(
            max_disappeared=self.config.tracker_max_disappeared,
            max_distance=self.config.tracker_max_distance,
        )

    @property
    def active_backend(self) -> str:
        """Return currently active detector backend ('yunet' or 'haar')."""
        return self._backend

    def _init_detectors(self) -> None:
        if self.yunet_model_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(self.yunet_model_path),
                    "",
                    (320, 320),
                    float(self.config.yunet_score_threshold),
                    float(self.config.yunet_nms_threshold),
                    int(self.config.yunet_top_k),
                )
                self._backend = "yunet"
                logger.info("Initialized YuNet face detector from %s", self.yunet_model_path)
            except cv2.error as exc:
                logger.warning("Failed to load YuNet (%s); falling back to Haar.", exc)
                self._yunet = None

        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if haar_path.exists():
            cascade = cv2.CascadeClassifier(str(haar_path))
            if not cascade.empty():
                self._haar = cascade

        if self._yunet is None:
            if self._haar is None:
                raise RuntimeError(
                    "Neither YuNet model nor OpenCV Haar cascade could be loaded."
                )
            self._backend = "haar"
            logger.warning(
                "YuNet model not found at %s; using Haar Cascade fallback.",
                self.yunet_model_path,
            )

    def detect(
        self,
        bgr_frame: np.ndarray,
        gray_frame: Optional[np.ndarray] = None,
    ) -> List[FaceDetection]:
        """Detect faces in a BGR frame using YuNet (or Haar fallback)."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        img_h, img_w = bgr_frame.shape[:2]

        if self._yunet is not None:
            try:
                self._yunet.setInputSize((img_w, img_h))
                _, raw_faces = self._yunet.detect(bgr_frame)
                return self._parse_yunet_faces(raw_faces, img_w, img_h)
            except cv2.error as exc:
                logger.warning("YuNet inference failed (%s); falling back to Haar.", exc)
                if self._haar is None:
                    return []

        return self._detect_haar(bgr_frame, gray_frame, img_w, img_h)

    def _parse_yunet_faces(
        self,
        raw_faces: Optional[np.ndarray],
        img_w: int,
        img_h: int,
    ) -> List[FaceDetection]:
        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections: List[FaceDetection] = []
        for row in raw_faces:
            x, y, w, h = [int(round(v)) for v in row[:4]]
            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            w = max(0, min(w, img_w - x))
            h = max(0, min(h, img_h - y))
            if w < self.config.min_face_size or h < self.config.min_face_size:
                continue
            landmarks = row[4:14].reshape(5, 2).astype(np.float32)
            score = float(row[14])
            detections.append(
                FaceDetection(
                    bbox=(x, y, w, h),
                    confidence=score,
                    landmarks_5pt=landmarks,
                    backend="yunet",
                )
            )
        return detections

    def _detect_haar(
        self,
        bgr_frame: np.ndarray,
        gray_frame: Optional[np.ndarray],
        img_w: int,
        img_h: int,
    ) -> List[FaceDetection]:
        if self._haar is None:
            return []
        gray = (
            gray_frame
            if gray_frame is not None
            else cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        )
        boxes = self._haar.detectMultiScale(
            gray,
            scaleFactor=float(self.config.haar_scale_factor),
            minNeighbors=int(self.config.haar_min_neighbors),
            minSize=self.config.haar_min_size,
        )
        detections: List[FaceDetection] = []
        for x, y, w, h in boxes:
            x_i, y_i, w_i, h_i = int(x), int(y), int(w), int(h)
            x_i = max(0, min(x_i, img_w - 1))
            y_i = max(0, min(y_i, img_h - 1))
            w_i = max(0, min(w_i, img_w - x_i))
            h_i = max(0, min(h_i, img_h - y_i))
            if w_i < self.config.min_face_size or h_i < self.config.min_face_size:
                continue
            detections.append(
                FaceDetection(
                    bbox=(x_i, y_i, w_i, h_i),
                    confidence=0.75,
                    landmarks_5pt=None,
                    backend="haar",
                )
            )
        return detections

    def detect_and_track(
        self,
        bgr_frame: np.ndarray,
        gray_frame: Optional[np.ndarray] = None,
    ) -> List[TrackedFace]:
        """Detect faces and update the centroid tracker to return persistent TrackedFaces."""
        detections = self.detect(bgr_frame, gray_frame=gray_frame)
        return self.tracker.update(detections)
