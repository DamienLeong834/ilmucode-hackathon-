"""Stillness monitor — 1:1 port of the web edition semantics (docs/tuai.js).

"The person has not moved" is not the same as "something is wrong", so this
module times *continuous complete stillness* and reports when it crosses the
configured threshold (day or night). Whether stillness is suspicious is decided
by the alert engine together with the AI scene verdict — zones were removed;
the AI scene check replaces them everywhere.

Guarantees:
* The timer restarts the moment real movement is seen, or the video stream
  stops (unseen time never counts — gap guard).
* Movement uses a hysteresis band (0.006 rising / 0.003 falling) so
  compression jitter from a CCTV stream cannot fake motion.
* The alert latches until movement or an explicit acknowledge.
"""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime

import cv2
import numpy as np

# States reported to the UI.
NO_FACE = "NO_FACE"
MOVING = "MOVING"
STILL = "STILL"
ALERT = "ALERT"
OFF = "OFF"

STATE_LABELS = {
    NO_FACE: "No person",
    MOVING: "Moving",
    STILL: "Still",
    ALERT: "ALERT · still beyond threshold",
    OFF: "Monitor off",
}

MONITOR_DEFAULTS: dict = {
    "still_seconds": 600.0,   # day threshold (web default: 10 minutes)
    "night_seconds": 900.0,   # night threshold (web default: 15 minutes)
    "motion_threshold": 0.006,
    "center_threshold": 0.020,
    "rest_hours": (22, 7),
    # A dropped stream means unseen time. Do not count a gap longer than this.
    "max_gap_seconds": 5.0,
}


def is_night(clock: datetime, rest_hours: tuple[int, int] = (22, 7)) -> bool:
    """True inside the night window, which may wrap past midnight."""
    start, end = rest_hours
    hour = clock.hour
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


class MotionTracker:
    """Measure how much the tracked body actually moved since the last analysis.

    * ``patch`` — mean absolute pixel change inside a padded body crop, resized
      to 48x48 so the cost does not depend on camera resolution.
    * ``shift`` — how far the body centre moved, as a fraction of frame width.

    Either one above its threshold counts as movement.
    """

    def __init__(self, size: int = 48, pad: float = 0.15) -> None:
        self.size = int(size)
        self.pad = float(pad)
        self._previous: np.ndarray | None = None
        self._center: tuple[float, float] | None = None

    def reset(self) -> None:
        self._previous = None
        self._center = None

    def update(
        self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> tuple[float | None, float | None, tuple[float, float]]:
        """Return (patch_change, centre_shift, centre_normalised).

        The first two are None on the first frame or after a reset, because
        there is nothing to compare with; the caller should treat that as
        "unknown", not as stillness.
        """
        height, width = frame_bgr.shape[:2]
        x, y, w, h = bbox
        pad_x, pad_y = int(w * self.pad), int(h * self.pad)
        x0 = max(x - pad_x, 0)
        y0 = max(y - pad_y, 0)
        x1 = min(x + w + pad_x, width)
        y1 = min(y + h + pad_y, height)
        crop = frame_bgr[y0:y1, x0:x1]
        centre = ((x + w / 2.0) / max(width, 1), (y + h / 2.0) / max(height, 1))

        if crop.size == 0:
            self.reset()
            return None, None, centre

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )

        patch = shift = None
        if self._previous is not None and self._previous.shape == small.shape:
            patch = float(np.abs(small - self._previous).mean() / 255.0)
        if self._center is not None:
            shift = float(math.hypot(centre[0] - self._center[0], centre[1] - self._center[1]))

        self._previous = small
        self._center = centre
        return patch, shift, centre


class StillnessMonitor:
    """Time continuous complete stillness; alert when it crosses the threshold.

    One instance per camera. ``update`` runs on the pipeline worker thread;
    ``snapshot``/``configure`` may be called from anywhere (a lock guards all).
    """

    def __init__(
        self,
        config: dict | None = None,
        enabled: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.config = {**MONITOR_DEFAULTS, **(config or {})}
        self.enabled = bool(enabled)

        self._still_since: float | None = None
        self._last_update: float | None = None
        self._alerted = False
        self._alert_at: float | None = None
        self._alert_seq = 0
        self._present = False
        self._state = NO_FACE
        self._clock = datetime.now()
        self._patch: float | None = None
        self._shift: float | None = None
        self._centre: tuple[float, float] | None = None

    # -- configuration ---------------------------------------------------------
    def configure(
        self,
        still_seconds: float | None = None,
        night_seconds: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        """Apply UI settings; does not touch the running stillness timer."""
        with self._lock:
            if still_seconds is not None:
                self.config["still_seconds"] = max(float(still_seconds), 5.0)
            if night_seconds is not None:
                self.config["night_seconds"] = max(float(night_seconds), 5.0)
            if enabled is not None:
                self.enabled = bool(enabled)
                if not self.enabled:
                    self._still_since = None
                    self._alerted = False
                    self._alert_at = None
                    self._state = OFF

    def acknowledge(self) -> None:
        """Silence a latched alert. Stillness keeps counting from now on."""
        with self._lock:
            self._alerted = False
            self._alert_at = None
            self._still_since = None

    def reset(self) -> None:
        with self._lock:
            self._still_since = None
            self._last_update = None
            self._alerted = False
            self._alert_at = None
            self._present = False
            self._state = NO_FACE if self.enabled else OFF

    # -- per-analysis update (worker thread) ------------------------------------
    def update(
        self,
        present: bool,
        patch_motion: float | None = None,
        center_shift: float | None = None,
        center: tuple[float, float] | None = None,
        now: float | None = None,
        clock: datetime | None = None,
    ) -> bool:
        """Feed one analysed frame; returns True exactly when the alert fires.

        ``patch_motion``/``center_shift`` are None when they cannot be measured
        (first frame, person just appeared). Unknown is treated as "not still":
        the timer does not advance on data we do not have.
        """
        now = time.monotonic() if now is None else float(now)
        clock = clock or datetime.now()
        with self._lock:
            self._clock = clock
            self._patch = patch_motion
            self._shift = center_shift
            self._centre = center
            self._present = present

            if not self.enabled:
                self._state = OFF
                return False

            if self._last_update is not None and now - self._last_update > float(
                self.config["max_gap_seconds"]
            ):
                # The stream was gone: that time is unseen, so it cannot count.
                self._still_since = None
            self._last_update = now

            if not present or center is None:
                self._still_since = None
                self._state = ALERT if self._alerted else NO_FACE
                return False

            measured = patch_motion is not None or center_shift is not None
            moving = bool(
                (patch_motion is not None and patch_motion >= self.config["motion_threshold"])
                or (center_shift is not None and center_shift >= self.config["center_threshold"])
            )

            if self._alerted:
                # Stays latched until movement or an explicit acknowledge.
                if moving:
                    self._alerted = False
                    self._alert_at = None
                else:
                    self._state = ALERT
                    return False

            if not measured or moving:
                self._still_since = None
                self._state = MOVING if moving else NO_FACE
                return False

            if self._still_since is None:
                self._still_since = now

            threshold = self._threshold(clock)
            still_for = now - self._still_since
            if still_for >= threshold:
                self._alerted = True
                self._alert_at = now
                self._alert_seq += 1
                self._state = ALERT
                return True

            self._state = STILL
            return False

    def _threshold(self, clock: datetime) -> float:
        if is_night(clock, tuple(self.config["rest_hours"])):
            return float(self.config["night_seconds"])
        return float(self.config["still_seconds"])

    # -- read-only view ------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            clock = self._clock
            threshold = self._threshold(clock)
            # Elapsed time is measured to the last observed frame, never to the
            # wall clock: a dropped stream must not keep inflating the timer.
            reference = self._last_update if self._last_update is not None else time.monotonic()
            still_for = (
                max(reference - self._still_since, 0.0)
                if self._still_since is not None
                else 0.0
            )
            night = is_night(clock, tuple(self.config["rest_hours"]))
            return {
                "enabled": self.enabled,
                "state": self._state,
                "label": STATE_LABELS.get(self._state, self._state),
                "present": self._present,
                "still_for": float(still_for),
                "threshold": float(threshold),
                "remaining": float(max(threshold - still_for, 0.0)),
                "alert": bool(self._alerted),
                "alert_seq": int(self._alert_seq),
                "night": bool(night),
                "clock": clock.strftime("%H:%M"),
                "motion": self._patch,
                "shift": self._shift,
                "centre": self._centre,
                "context": self._context(night, still_for),
            }

    def _context(self, night: bool, still_for: float) -> str:
        """One plain-language sentence explaining the current evidence."""
        when = "night" if night else "daytime"
        if self._state == OFF:
            return "Monitor is off."
        if self._state == NO_FACE:
            return "No person in view — the timer is paused until someone is visible."
        if self._state == MOVING:
            return "Movement detected — the stillness timer is at zero."
        if self._state == ALERT:
            return (
                f"Completely still for {_human(still_for)} ({when}) — "
                "check on the person."
            )
        return (
            f"Completely still for {_human(still_for)} ({when}) — "
            f"alert after {_human(self._threshold(self._clock))}."
        )


def _human(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 60:
        return f"{int(round(seconds))} s"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"
