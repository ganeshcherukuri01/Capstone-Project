"""Mobile phone detection using OpenCV DNN (YOLOX ONNX) with async background inference."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import PathConfig, PhoneDetectionConfig
from modules.face_detector_tracker import TrackedFace


logger = logging.getLogger("classroom_cv.phone_detector")


@dataclass(frozen=True)
class PhoneDetection:
    """Single detected mobile phone bounding box and confidence."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float

    @property
    def centroid(self) -> Tuple[float, float]:
        """Return `(cx, cy)` center of the phone bounding box."""
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


def associate_phones_to_faces(
    phones: Sequence[PhoneDetection],
    faces: Sequence[TrackedFace],
) -> Dict[int, PhoneDetection]:
    """Match each detected phone to the most likely student face track_id.

    A held phone typically sits below the student's face (chest/desk region)
    and within ~2.2x face width horizontally.
    """
    if not phones or not faces:
        return {}

    assignments: Dict[int, PhoneDetection] = {}
    best_dist_for_track: Dict[int, float] = {}

    for phone in phones:
        px, py = phone.centroid
        best_track_id: Optional[int] = None
        best_dist = float("inf")

        for face in faces:
            fx, fy, fw, fh = face.bbox
            face_cx = fx + fw / 2.0
            max_horiz = max(fw * 2.2, 140.0)
            min_y = fy - fh * 0.25
            max_y = fy + fh * 4.5

            if abs(px - face_cx) > max_horiz:
                continue
            if not (min_y <= py <= max_y):
                continue

            anchor_y = fy + fh * 1.4
            dist = math.hypot(px - face_cx, py - anchor_y)
            if dist < best_dist:
                best_dist = dist
                best_track_id = face.track_id

        if best_track_id is not None:
            prev_dist = best_dist_for_track.get(best_track_id, float("inf"))
            if best_dist < prev_dist:
                best_dist_for_track[best_track_id] = best_dist
                assignments[best_track_id] = phone

    return assignments


def _build_yolox_grids(input_size: int = 640) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute YOLOX anchor grid offsets and strides for 640x640 inference."""
    grids: List[np.ndarray] = []
    expanded_strides: List[np.ndarray] = []
    for stride in (8, 16, 32):
        h_grid = input_size // stride
        w_grid = input_size // stride
        xv, yv = np.meshgrid(np.arange(w_grid), np.arange(h_grid))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((grid.shape[0],), stride, dtype=np.float32))
    return (
        np.concatenate(grids, axis=0).astype(np.float32),
        np.concatenate(expanded_strides, axis=0).astype(np.float32),
    )


class PhoneDetector:
    """Detect mobile phones (COCO class 67) via OpenCV DNN YOLOX ONNX.

    Runs inference on a background thread when `async_mode=True` so the live
    video loop stays at ~30 ms/frame without blocking on object detection.
    """

    def __init__(
        self,
        config: Optional[PhoneDetectionConfig] = None,
        model_path: Optional[Path] = None,
        async_mode: bool = True,
    ) -> None:
        self.config = config or PhoneDetectionConfig()
        self.model_path = model_path or PathConfig().yolox_model_path
        self.async_mode = async_mode

        self._net: Optional[cv2.dnn.Net] = None
        self._available = False
        self._last_detections: List[PhoneDetection] = []
        self._grids, self._strides = _build_yolox_grids(int(self.config.imgsz))

        # Async worker state
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        if self.config.enabled:
            self._init_model()
            if self._available and self.async_mode:
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="PhoneDetectorWorker",
                    daemon=True,
                )
                self._worker_thread.start()

    @property
    def is_available(self) -> bool:
        """Return True if YOLOX ONNX is loaded and ready for inference."""
        return self._available

    def _init_model(self) -> None:
        if not self.model_path.exists():
            logger.warning(
                "YOLOX model not found at %s; run `python download_models.py` to enable "
                "mobile phone detection.",
                self.model_path,
            )
            return

        try:
            net = cv2.dnn.readNetFromONNX(str(self.model_path))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._net = net
            self._available = True
            logger.info("Initialized OpenCV DNN YOLOX phone detector from %s.", self.model_path)
        except Exception as exc:
            logger.warning("Could not load YOLOX ONNX (%s); phone detection disabled.", exc)
            self._net = None
            self._available = False

    def _run_inference(self, bgr_frame: np.ndarray) -> List[PhoneDetection]:
        if self._net is None:
            return []

        input_size = int(self.config.imgsz)
        orig_h, orig_w = bgr_frame.shape[:2]
        scale = min(input_size / max(1, orig_h), input_size / max(1, orig_w))
        new_w = max(1, int(orig_w * scale))
        new_h = max(1, int(orig_h * scale))

        resized = cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(padded)
        self._net.setInput(blob)
        outputs = self._net.forward(self._net.getUnconnectedOutLayersNames())
        preds = outputs[0][0]  # shape (8400, 85)

        class_col = 5 + int(self.config.coco_cell_phone_class_id)
        phone_scores = preds[:, 4] * preds[:, class_col]
        mask = phone_scores >= float(self.config.confidence_threshold)

        if not np.any(mask):
            return []

        sel_preds = preds[mask]
        sel_scores = phone_scores[mask]
        sel_grids = self._grids[mask]
        sel_strides = self._strides[mask]

        cx = (sel_preds[:, 0] + sel_grids[:, 0]) * sel_strides
        cy = (sel_preds[:, 1] + sel_grids[:, 1]) * sel_strides
        bw = np.exp(sel_preds[:, 2]) * sel_strides
        bh = np.exp(sel_preds[:, 3]) * sel_strides

        boxes_xywh: List[List[int]] = []
        scores_list: List[float] = []
        for x_c, y_c, w_b, h_b, sc in zip(cx, cy, bw, bh, sel_scores):
            x1 = max(0, int(round((x_c - w_b / 2.0) / scale)))
            y1 = max(0, int(round((y_c - h_b / 2.0) / scale)))
            w_orig = max(1, min(orig_w - x1, int(round(w_b / scale))))
            h_orig = max(1, min(orig_h - y1, int(round(h_b / scale))))
            boxes_xywh.append([x1, y1, w_orig, h_orig])
            scores_list.append(float(sc))

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            scores_list,
            float(self.config.confidence_threshold),
            float(self.config.nms_threshold),
        )

        detections: List[PhoneDetection] = []
        if len(indices) > 0:
            for idx in np.asarray(indices).flatten():
                bx, by, bw_i, bh_i = boxes_xywh[int(idx)]
                detections.append(
                    PhoneDetection(
                        bbox=(bx, by, bw_i, bh_i),
                        confidence=scores_list[int(idx)],
                    )
                )
        return detections

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            triggered = self._new_frame_event.wait(timeout=0.2)
            if not triggered or self._stop_event.is_set():
                continue
            self._new_frame_event.clear()

            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                continue

            try:
                detections = self._run_inference(frame)
                with self._lock:
                    self._last_detections = detections
            except Exception as exc:
                logger.debug("Async phone inference error: %s", exc)
            # Brief yield so OpenCV CPU threads don't starve the main video loop
            time.sleep(0.05)

    def detect(
        self,
        bgr_frame: np.ndarray,
        frame_index: int = 0,
    ) -> List[PhoneDetection]:
        """Return latest phone detections without blocking the main video loop."""
        if not self.config.enabled or not self._available or self._net is None:
            return []
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        if not self.async_mode:
            stride = max(1, int(self.config.detect_every_n_frames))
            if frame_index % stride == 0:
                self._last_detections = self._run_inference(bgr_frame)
            return list(self._last_detections)

        stride = max(1, int(self.config.detect_every_n_frames))
        if frame_index % stride == 0:
            with self._lock:
                if self._pending_frame is None:
                    self._pending_frame = bgr_frame.copy()
                    self._new_frame_event.set()

        with self._lock:
            return list(self._last_detections)

    def close(self) -> None:
        """Stop the background worker thread cleanly."""
        self._stop_event.set()
        self._new_frame_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
            self._worker_thread = None
