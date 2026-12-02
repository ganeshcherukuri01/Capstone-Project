"""Pipeline Stage 2: Frame extraction at a configurable target FPS."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from modules.video_acquisition import VideoAcquisition


logger = logging.getLogger("classroom_cv.frame_extractor")


@dataclass(frozen=True)
class SampledFrame:
    """Container for a sampled video frame and timing metadata."""

    source_frame_index: int
    sampled_index: int
    timestamp_sec: float
    frame: np.ndarray


class FrameExtractor:
    """Sample frames from a live or recorded video stream at a target FPS."""

    def __init__(
        self,
        target_fps: float = 5.0,
        source_fps: float = 30.0,
        is_live: bool = False,
    ) -> None:
        if target_fps <= 0.0:
            raise ValueError(f"target_fps must be positive, got {target_fps}")
        if source_fps <= 0.0:
            raise ValueError(f"source_fps must be positive, got {source_fps}")

        self.target_fps = float(target_fps)
        self.source_fps = float(source_fps)
        self.is_live = bool(is_live)
        self.min_interval_sec = 1.0 / self.target_fps
        self.frame_stride = max(1, int(round(self.source_fps / self.target_fps)))

        self._sampled_count = 0
        self._last_sample_time: Optional[float] = None
        self._start_wall_time: Optional[float] = None

    def reset(self) -> None:
        """Reset internal sampling state."""
        self._sampled_count = 0
        self._last_sample_time = None
        self._start_wall_time = None

    def should_sample(
        self,
        source_frame_index: int,
        wall_time: Optional[float] = None,
    ) -> Optional[float]:
        """Decide whether a frame should be sampled; returns timestamp_sec or None."""
        if not self.is_live:
            if source_frame_index % self.frame_stride != 0:
                return None
            return source_frame_index / self.source_fps

        now = time.monotonic() if wall_time is None else wall_time
        if self._start_wall_time is None:
            self._start_wall_time = now

        if (
            self._last_sample_time is None
            or (now - self._last_sample_time) >= self.min_interval_sec
        ):
            self._last_sample_time = now
            return now - self._start_wall_time
        return None

    def accept(
        self,
        source_frame_index: int,
        frame: np.ndarray,
        wall_time: Optional[float] = None,
    ) -> Optional[SampledFrame]:
        """Return a SampledFrame if the incoming frame meets the FPS schedule."""
        timestamp_sec = self.should_sample(source_frame_index, wall_time=wall_time)
        if timestamp_sec is None:
            return None

        sampled = SampledFrame(
            source_frame_index=source_frame_index,
            sampled_index=self._sampled_count,
            timestamp_sec=timestamp_sec,
            frame=frame,
        )
        self._sampled_count += 1
        return sampled

    def extract(
        self,
        acquisition: VideoAcquisition,
        max_frames: Optional[int] = None,
    ) -> Iterator[SampledFrame]:
        """Iterate over sampled frames from an opened or unopened VideoAcquisition."""
        if not acquisition.is_opened:
            acquisition.open()

        meta = acquisition.metadata
        self.source_fps = meta.fps
        self.is_live = meta.is_live
        self.frame_stride = max(1, int(round(self.source_fps / self.target_fps)))
        self.reset()

        logger.info(
            "Starting frame extraction (source_fps=%.2f, target_fps=%.2f, stride=%d, live=%s)",
            self.source_fps,
            self.target_fps,
            self.frame_stride,
            self.is_live,
        )

        for frame_idx, frame in acquisition.frames():
            sampled = self.accept(frame_idx, frame)
            if sampled is None:
                continue
            yield sampled
            if max_frames is not None and self._sampled_count >= max_frames:
                break
