"""Pipeline Stage 3: Frame preprocessing (resize, Gaussian blur, CLAHE, normalization)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config import PreprocessConfig


logger = logging.getLogger("classroom_cv.preprocessing")


@dataclass(frozen=True)
class PreprocessedFrame:
    """Outputs produced by frame preprocessing."""

    resized_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    gray_clahe: np.ndarray
    normalized: Optional[np.ndarray]
    scale_x: float
    scale_y: float


class FramePreprocessor:
    """Resize, denoise, apply CLAHE illumination adjustment, and normalize frames."""

    def __init__(
        self,
        config: Optional[PreprocessConfig] = None,
        keep_aspect_ratio: bool = True,
    ) -> None:
        self.config = config or PreprocessConfig()
        self.keep_aspect_ratio = keep_aspect_ratio

        kx, ky = self.config.gaussian_kernel_size
        if kx % 2 == 0 or ky % 2 == 0 or kx < 1 or ky < 1:
            raise ValueError(f"Gaussian kernel dimensions must be odd and >= 1, got {(kx, ky)}")

        self._clahe = cv2.createCLAHE(
            clipLimit=float(self.config.clahe_clip_limit),
            tileGridSize=self.config.clahe_tile_grid_size,
        )

    def _compute_target_size(self, width: int, height: int) -> Tuple[int, int]:
        """Compute output (width, height) honoring max bounds and aspect ratio."""
        target_w = self.config.resize_width
        target_h = self.config.resize_height
        if not self.keep_aspect_ratio:
            return target_w, target_h

        scale = min(target_w / max(1, width), target_h / max(1, height))
        if scale >= 1.0:
            return width, height
        return max(2, int(round(width * scale))), max(2, int(round(height * scale)))

    def process(self, frame: np.ndarray) -> PreprocessedFrame:
        """Run full preprocessing pipeline on a BGR image."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image, got shape {frame.shape}")

        orig_h, orig_w = frame.shape[:2]
        out_w, out_h = self._compute_target_size(orig_w, orig_h)
        if (out_w, out_h) != (orig_w, orig_h):
            interpolation = cv2.INTER_AREA if out_w < orig_w else cv2.INTER_LINEAR
            resized = cv2.resize(frame, (out_w, out_h), interpolation=interpolation)
        else:
            resized = frame.copy()

        # Denoise gently before local contrast enhancement to avoid amplifying noise.
        denoised = cv2.GaussianBlur(
            resized,
            self.config.gaussian_kernel_size,
            self.config.gaussian_sigma,
        )

        # Illumination normalization via CLAHE on luminance (L) channel in LAB space.
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_clahe = self._clahe.apply(l_channel)
        enhanced_lab = cv2.merge((l_clahe, a_channel, b_channel))
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        gray_clahe = self._clahe.apply(gray)

        normalized: Optional[np.ndarray] = None
        if self.config.normalize_output:
            normalized = enhanced_bgr.astype(np.float32) / 255.0

        return PreprocessedFrame(
            resized_bgr=resized,
            enhanced_bgr=enhanced_bgr,
            gray_clahe=gray_clahe,
            normalized=normalized,
            scale_x=out_w / float(orig_w),
            scale_y=out_h / float(orig_h),
        )
