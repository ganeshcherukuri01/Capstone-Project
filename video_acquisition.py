"""Pipeline Stage 1: Video acquisition from webcam, RTSP stream, or video file."""

from __future__ import annotations

import logging
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import cv2
import numpy as np

from config import VideoConfig


logger = logging.getLogger("classroom_cv.video_acquisition")

VideoSource = Union[int, str, Path]


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing the opened video stream or file."""

    source_repr: str
    source_type: str  # "webcam", "rtsp", or "file"
    is_live: bool
    fps: float
    width: int
    height: int
    total_frames: int


def classify_source(source: VideoSource) -> Tuple[Union[int, str], str, bool]:
    """Normalize a video source and classify it as webcam, rtsp, or file."""
    if isinstance(source, int):
        return source, "webcam", True

    source_str = str(source).strip()
    if source_str.isdigit():
        return int(source_str), "webcam", True

    lower = source_str.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return source_str, "rtsp", True

    return source_str, "file", False


class VideoAcquisition:
    """Wrapper around OpenCV VideoCapture supporting webcam, RTSP, and video files."""

    def __init__(
        self,
        source: VideoSource = 0,
        config: Optional[VideoConfig] = None,
    ) -> None:
        self.config = config or VideoConfig()
        self.raw_source = source
        self.normalized_source, self.source_type, self.is_live = classify_source(source)
        self._cap: Optional[cv2.VideoCapture] = None
        self._metadata: Optional[VideoMetadata] = None

    @property
    def is_opened(self) -> bool:
        """Return True if the underlying VideoCapture is open."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def metadata(self) -> VideoMetadata:
        """Return metadata for the active capture (opens lazily if required)."""
        if self._metadata is None:
            raise RuntimeError("Video source is not open. Call open() first.")
        return self._metadata

    def open(self) -> VideoMetadata:
        """Open the video capture device or file and collect stream metadata."""
        if self.source_type == "file":
            file_path = Path(str(self.normalized_source))
            if not file_path.exists():
                raise FileNotFoundError(f"Video file not found: {file_path}")

        cap = self._create_capture()
        if not cap.isOpened():
            raise ConnectionError(
                f"Failed to open {self.source_type} video source: {self.raw_source}"
            )

        if self.is_live:
            # Minimize capture queue depth to avoid stale-frame lag on webcams/RTSP.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.source_type == "webcam":
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.frame_width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.frame_height))

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or np.isnan(fps):
            fps = 30.0 if self.is_live else 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.config.frame_width)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.config.frame_height)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if self.is_live or total_frames < 0:
            total_frames = 0

        self._cap = cap
        self._metadata = VideoMetadata(
            source_repr=str(self.raw_source),
            source_type=self.source_type,
            is_live=self.is_live,
            fps=fps,
            width=width,
            height=height,
            total_frames=total_frames,
        )
        logger.info(
            "Opened %s source '%s' (%dx%d @ %.2f FPS, live=%s)",
            self.source_type,
            self.raw_source,
            width,
            height,
            fps,
            self.is_live,
        )
        return self._metadata

    def _create_capture(self) -> cv2.VideoCapture:
        """Instantiate cv2.VideoCapture with OS-appropriate webcam fallback."""
        if self.source_type == "webcam" and platform.system() == "Windows":
            cap = cv2.VideoCapture(self.normalized_source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(self.normalized_source)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame, attempting RTSP reconnection on transient drops."""
        if not self.is_opened or self._cap is None:
            raise RuntimeError("VideoAcquisition is not open. Call open() before read().")

        ok, frame = self._cap.read()
        if ok and frame is not None:
            return True, frame

        if self.source_type == "rtsp":
            return self._reconnect_and_read()

        return False, None

    def _reconnect_and_read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Retry opening an RTSP stream after a dropped read."""
        for attempt in range(1, self.config.rtsp_reconnect_attempts + 1):
            logger.warning(
                "RTSP read failed; reconnect attempt %d/%d",
                attempt,
                self.config.rtsp_reconnect_attempts,
            )
            self.release()
            time.sleep(self.config.rtsp_reconnect_delay_sec)
            try:
                self.open()
            except ConnectionError:
                continue
            if self._cap is not None:
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    return True, frame
        logger.error("Exhausted RTSP reconnect attempts for %s", self.raw_source)
        return False, None

    def frames(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield sequential `(frame_index, frame)` pairs until stream end."""
        if not self.is_opened:
            self.open()
        frame_idx = 0
        while True:
            ok, frame = self.read()
            if not ok or frame is None:
                break
            yield frame_idx, frame
            frame_idx += 1

    def release(self) -> None:
        """Release the VideoCapture resource safely."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.debug("Released video source '%s'", self.raw_source)

    def __enter__(self) -> "VideoAcquisition":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
