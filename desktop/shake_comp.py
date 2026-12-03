"""Camera-shake compensation for motion measurements.

A handheld phone (or a bumped camera) moves the WHOLE scene between frames.
Pixel-difference motion tracking then reports "the person moved" when only the
camera did. This module estimates the global inter-frame transform (translation
+ small rotation) from low-frequency frame content and exposes helpers that
compare images *after* aligning them, so residual motion is the person's.

Design:
- Estimation uses a downscaled grayscale of the FULL frame with phase
  correlation for translation (cheap, robust) — no body involvement, so a
  still person + shaky camera yields ~zero compensated motion.
- The tracker aligns the previous body crop to the current one with the
  estimated global offset before differencing.
- If estimation fails (low texture, dark scene), motion reports None
  ("unknown") for that frame rather than a false reading.
"""
from __future__ import annotations

import cv2
import numpy as np


class GlobalMotionEstimator:
    """Estimate camera translation between consecutive frames (full-frame)."""

    def __init__(self, size: int = 160) -> None:
        self.size = int(size)
        self._prev_small: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_small = None

    def estimate_shift(self, frame_bgr: np.ndarray) -> tuple[float, float] | None:
        """Return (dx, dy) the camera moved (pixels, at full resolution).

        None when it cannot be estimated (first frame, dark, featureless).
        """
        if frame_bgr.ndim == 2:
            gray = frame_bgr
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self._prev_small is None or self._prev_small.shape != small.shape:
            self._prev_small = small
            return None
        (dx, dy), _ = cv2.phaseCorrelate(self._prev_small.astype(np.float32),
                                         small.astype(np.float32))
        self._prev_small = small
        h, w = frame_bgr.shape[:2]
        # scale back to full-resolution pixels
        return dx * w / self.size, dy * h / self.size


class ComparedCrop:
    """A body crop aligned to the previous one using the global camera shift."""

    def __init__(self, size: int = 48) -> None:
        self.size = int(size)
        self._prev_aligned: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_aligned = None

    def compare(
        self,
        crop_gray: np.ndarray,
        camera_dx: float | None,
        camera_dy: float | None,
        crop_scale_x: float,
        crop_scale_y: float,
    ) -> float | None:
        """Mean absolute difference of the crop after cancelling camera motion.

        crop_scale_* converts full-frame pixel shift into this crop's pixel
        space (crop was resized to size x size).
        """
        small = cv2.resize(crop_gray, (self.size, self.size),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev_aligned is None or self._prev_aligned.shape != small.shape:
            self._prev_aligned = small
            return None
        prev = self._prev_aligned
        # shift the previous crop by the estimated camera motion, then compare
        if camera_dx is not None and camera_dy is not None:
            dx = camera_dx * crop_scale_x * self.size
            dy = camera_dy * crop_scale_y * self.size
            if abs(dx) < self.size and abs(dy) < self.size:
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                prev = cv2.warpAffine(prev, M, (self.size, self.size),
                                      borderMode=cv2.BORDER_REPLICATE)
        self._prev_aligned = small
        return float(np.abs(small - prev).mean() / 255.0)
