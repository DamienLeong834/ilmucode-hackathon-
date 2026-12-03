"""Shared helpers for FaceSense: colours, overlay drawing, smoothing, FPS, alert."""

from __future__ import annotations

import io
import time
import wave
from collections import defaultdict, deque

import cv2
import numpy as np

# Green = neutral, red = angry, orange = pain, yellow = uncomfortable.
COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "NEUTRAL": (94, 180, 40),
    "ANGRY": (68, 68, 239),
    "PAIN": (22, 115, 249),
    "UNCOMFORTABLE": (11, 158, 234),
    "UNCERTAIN": (130, 130, 130),
}
COLORS_HEX: dict[str, str] = {
    "NEUTRAL": "#28b45e",
    "ANGRY": "#ef4444",
    "PAIN": "#f97316",
    "UNCOMFORTABLE": "#ea9e0b",
    "UNCERTAIN": "#828282",
}

# Landmarks drawn on the frame: eye corners/lids, brow centres, mouth, chin.
KEY_POINTS = (
    "right_eye_outer",
    "right_eye_inner",
    "right_eye_upper",
    "right_eye_lower",
    "left_eye_inner",
    "left_eye_outer",
    "left_eye_upper",
    "left_eye_lower",
    "right_brow_mid",
    "right_brow_inner",
    "left_brow_mid",
    "left_brow_inner",
    "mouth_left",
    "mouth_right",
    "mouth_upper",
    "mouth_lower",
    "chin",
)


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode JPEG/PNG/WebP bytes (webcam snapshot or upload) into a BGR array."""
    if not data:
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def draw_overlay(
    frame_bgr: np.ndarray,
    geom,
    label: str,
    confidence: float,
    show_points: bool = True,
) -> np.ndarray:
    """Draw the face box, a label tag and (optionally) key landmarks."""
    canvas = frame_bgr.copy()
    x, y, w, h = geom.bbox
    colour = COLORS_BGR.get(label, COLORS_BGR["UNCERTAIN"])
    scale = max(min(frame_bgr.shape[:2]) / 700.0, 0.55)

    cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, max(2, int(2 * scale)))

    if show_points:
        for name in KEY_POINTS:
            point = geom.points.get(name)
            if point is None:
                continue
            cv2.circle(canvas, (int(point[0]), int(point[1])), max(1, int(2 * scale)), colour, -1)

    text = f"{label} {confidence * 100:.0f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_scale = 0.7 * scale
    thickness = max(1, int(2 * scale))
    (tw, th), baseline = cv2.getTextSize(text, font, text_scale, thickness)
    pad = int(6 * scale)
    top = y - th - 2 * pad
    if top < 0:  # keep the tag inside the image when the face is near the top
        top = y + pad
    cv2.rectangle(canvas, (x, top), (x + tw + 2 * pad, top + th + 2 * pad), colour, -1)
    cv2.putText(
        canvas,
        text,
        (x + pad, top + th + pad - baseline // 2),
        font,
        text_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return canvas


def draw_zones(frame_bgr: np.ndarray, zones, alpha: float = 0.16) -> np.ndarray:
    """Tint and label the rest zones so the user can check the marking.

    Green = a place where being still is normal (bed, sofa). Red = a marked
    area that is *not* a rest zone. Unmarked space counts as not-a-rest-zone.
    """
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    if not zones:
        return canvas
    overlay = canvas.copy()
    for zone in zones:
        x0, y0 = int(zone.x * width), int(zone.y * height)
        x1, y1 = int((zone.x + zone.w) * width), int((zone.y + zone.h) * height)
        colour = (80, 190, 90) if zone.rest else (60, 60, 215)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), colour, -1)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    scale = max(min(height, width) / 700.0, 0.55)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for zone in zones:
        x0, y0 = int(zone.x * width), int(zone.y * height)
        x1, y1 = int((zone.x + zone.w) * width), int((zone.y + zone.h) * height)
        colour = (80, 190, 90) if zone.rest else (60, 60, 215)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, max(1, int(2 * scale)))
        text = f"{'REST' if zone.rest else 'NOT REST'}: {zone.name}"
        text_scale = 0.5 * scale
        thickness = max(1, int(1.5 * scale))
        (tw, th), baseline = cv2.getTextSize(text, font, text_scale, thickness)
        pad = int(4 * scale)
        top = max(y0 + pad, th + 2 * pad)
        cv2.rectangle(canvas, (x0, top - th - 2 * pad), (x0 + tw + 2 * pad, top), colour, -1)
        cv2.putText(
            canvas,
            text,
            (x0 + pad, top - pad - baseline // 2),
            font,
            text_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


class Smoother:
    """Temporal smoothing that works on the whole probability distribution.

    With ``probabilities`` the per-class probabilities are averaged with an
    exponential moving average (so weak intermediate frames still contribute)
    and the label only changes once the new leader is ahead by ``switch_margin``
    for ``confirm`` updates in a row. That hysteresis is what stops a one-frame
    flicker from becoming a visible label change.

    Without probabilities it falls back to a confidence-weighted majority vote
    over the last ``window`` frames.
    """

    def __init__(
        self,
        window: int = 8,
        switch_margin: float = 0.10,
        confirm: int = 2,
    ) -> None:
        self.window = max(int(window), 1)
        self.alpha = 2.0 / (self.window + 1)
        self.switch_margin = float(switch_margin)
        self.confirm = max(int(confirm), 1)
        self._frames: deque[tuple[str, float]] = deque(maxlen=self.window)
        self._probs: dict[str, float] | None = None
        self._label = "NEUTRAL"
        self._confidence = 0.0
        self._updates = 0
        self._pending = ""
        self._pending_count = 0

    def update(
        self,
        label: str,
        confidence: float,
        probabilities: dict[str, float] | None = None,
    ) -> tuple[str, float]:
        self._frames.append((label, float(confidence)))
        self._updates = min(self._updates + 1, self.window)
        if not probabilities:
            return self.current

        if self._probs is None:
            self._probs = {name: float(value) for name, value in probabilities.items()}
        else:
            keys = set(self._probs) | set(probabilities)
            self._probs = {
                key: (1.0 - self.alpha) * self._probs.get(key, 0.0)
                + self.alpha * float(probabilities.get(key, 0.0))
                for key in keys
            }
        total = sum(self._probs.values()) or 1.0
        self._probs = {key: value / total for key, value in self._probs.items()}

        leader = max(self._probs, key=self._probs.get)
        if self._updates <= self.confirm or leader == self._label:
            # Not enough history yet, or the leader is already shown.
            self._label = leader
            self._pending, self._pending_count = "", 0
        else:
            ahead = self._probs[leader] - self._probs.get(self._label, 0.0)
            if leader == self._pending and ahead >= self.switch_margin:
                self._pending_count += 1
            else:
                self._pending, self._pending_count = leader, 1
            if self._pending_count >= self.confirm and ahead >= self.switch_margin:
                self._label = leader
                self._pending, self._pending_count = "", 0

        self._confidence = float(self._probs.get(self._label, 0.0))
        if label == "UNCERTAIN" and self._confidence < 0.35:
            # Keep reporting uncertainty while the smoothed distribution is flat.
            self._label = "UNCERTAIN"
        return self.current

    @property
    def current(self) -> tuple[str, float]:
        if self._probs is not None:
            return self._label, self._confidence
        if not self._frames:
            return "NEUTRAL", 0.0
        weight: dict[str, float] = defaultdict(float)
        weighted_conf: dict[str, float] = defaultdict(float)
        for label, confidence in self._frames:
            w = max(confidence, 0.05)  # a low-confidence frame still gets a vote
            weight[label] += w
            weighted_conf[label] += w * confidence
        winner = max(weight, key=weight.get)
        return winner, weighted_conf[winner] / weight[winner]

    def reset(self) -> None:
        self._frames.clear()
        self._probs = None
        self._label = "NEUTRAL"
        self._confidence = 0.0
        self._updates = 0
        self._pending = ""
        self._pending_count = 0

    def __len__(self) -> int:
        return self._updates if self._probs is not None else len(self._frames)


class FpsMeter:
    """Estimate throughput as 1 / mean processing time over recent frames."""

    def __init__(self, window: int = 10) -> None:
        self._durations: deque[float] = deque(maxlen=window)

    def tick(self, duration_s: float) -> float:
        self._durations.append(max(duration_s, 1e-6))
        return self.fps

    @property
    def fps(self) -> float:
        if not self._durations:
            return 0.0
        return 1.0 / (sum(self._durations) / len(self._durations))


class PainAlert:
    """Fire once when PAIN stays confident for N consecutive frames."""

    def __init__(self, frames: int = 5, threshold: float = 0.7, cooldown_s: float = 3.0) -> None:
        self.frames = int(frames)
        self.threshold = float(threshold)
        self.cooldown_s = float(cooldown_s)
        self._streak = 0
        self._last_trigger = 0.0

    def update(self, label: str, confidence: float, now: float | None = None) -> bool:
        """Feed one smoothed frame; return True only on the triggering frame."""
        now = time.monotonic() if now is None else now
        if label == "PAIN" and confidence >= self.threshold:
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self.frames and now - self._last_trigger >= self.cooldown_s:
            self._last_trigger = now
            self._streak = 0  # require a fresh streak before the next beep
            return True
        return False

    @property
    def active(self) -> bool:
        """True while the sustained-pain condition is currently met."""
        return self._streak >= self.frames

    def reset(self) -> None:
        self._streak = 0
        self._last_trigger = 0.0


def beep_wav(duration_ms: int = 180, frequency: float = 880.0, rate: int = 22050) -> bytes:
    """Build a short beep as an in-memory WAV file (no external audio assets)."""
    samples = int(rate * duration_ms / 1000)
    t = np.arange(samples) / rate
    fade = max(int(rate * 0.01), 1)
    envelope = np.ones(samples)
    ramp = np.linspace(0.0, 1.0, fade)
    envelope[:fade] = ramp
    envelope[-fade:] = ramp[::-1]
    wave_data = (0.30 * np.sin(2 * np.pi * frequency * t) * envelope * 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(wave_data.tobytes())
    return buffer.getvalue()
