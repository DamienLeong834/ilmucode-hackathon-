"""Context-aware stillness monitor.

The point: "the person has not moved" is not the same as "something is wrong".
A face that is completely still for half an hour is normal in a bed at 2am and
suspicious in a kitchen at 2pm. So this module never alerts on stillness alone —
it combines four pieces of context:

1. **Zones.** Rectangles the user marks on the video (bed, sofa = rest zones;
   anything else, including the floor, is not). Stillness inside a rest zone is
   expected and never alerts.
2. **Time of day.** At night an unexpected still body is more urgent, so the
   alert delay is shortened by `night_factor` (30 min -> 15 min by default).
3. **Duration.** Only a long, *continuous* stillness alerts. The timer restarts
   the moment any movement is seen, when the person moves between zones, or
   when the video stream stops (unseen time never counts).
4. **Complete stillness.** Both the pixel change inside the face patch and the
   movement of the face centre must stay quiet. "Fully still, not moving at all."

Deliberate limits, kept visible in the UI and README: this is a demo heuristic,
not a fall detector. It cannot see breathing, it needs the face in view, and it
does not replace a nurse call system.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime

import cv2
import numpy as np

# States reported to the UI.
NO_FACE = "NO_FACE"
MOVING = "MOVING"
STILL_REST = "STILL_REST"  # completely still inside a rest zone: normal
STILL_OUTSIDE = "STILL_OUTSIDE"  # completely still outside every rest zone
ALERT = "ALERT"  # still outside a rest zone for the whole threshold
OFF = "OFF"  # monitor disabled

STATE_LABELS = {
    NO_FACE: "No face",
    MOVING: "Moving",
    STILL_REST: "Still · rest zone",
    STILL_OUTSIDE: "Still · outside rest zone",
    ALERT: "ALERT · still outside rest zone",
    OFF: "Monitor off",
}

MONITOR_DEFAULTS: dict = {
    # 30 minutes of complete stillness outside a rest zone, per the brief.
    "still_seconds": 1800.0,
    "night_seconds": 900.0,  # at night half the delay: a body on the floor is urgent
    "motion_threshold": 0.006,  # mean |pixel change| / 255 inside the face patch
    "center_threshold": 0.020,  # face centre moved > 2% of frame width
    "rest_hours": (22, 7),  # [22:00, 07:00) counts as night
    # A dropped stream means unseen time. Do not count a gap longer than this.
    "max_gap_seconds": 5.0,
    # After this much continuous stillness in a rest zone we call it "resting".
    "rest_note_seconds": 600.0,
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


@dataclass(frozen=True)
class Zone:
    """A rectangle in normalised frame coordinates (0..1), optionally a rest zone."""

    name: str
    x: float
    y: float
    w: float
    h: float
    rest: bool = True

    def contains(self, cx: float, cy: float) -> bool:
        return self.x <= cx <= self.x + self.w and self.y <= cy <= self.y + self.h

    def clamped(self) -> "Zone":
        """Keep the rectangle inside the frame and give it a usable size."""
        x = float(np.clip(self.x, 0.0, 1.0))
        y = float(np.clip(self.y, 0.0, 1.0))
        w = float(np.clip(self.w, 0.05, 1.0 - x))
        h = float(np.clip(self.h, 0.05, 1.0 - y))
        name = (self.name or "Zone").strip()[:24]
        return replace(self, name=name, x=x, y=y, w=w, h=h)


DEFAULT_ZONES = (
    # A phone propped up facing a bed normally has the bed in the lower part of
    # the frame. The user adjusts this in the sidebar.
    Zone("Bed", 0.00, 0.38, 1.00, 0.62, True),
)


def zones_from_rows(rows: list[dict]) -> list[Zone]:
    """Build zones from editable table rows, dropping blanks and clamping."""
    zones: list[Zone] = []
    for row in rows:
        try:
            zone = Zone(
                str(row.get("name", "") or "").strip() or "Zone",
                float(row.get("x", 0.0)),
                float(row.get("y", 0.0)),
                float(row.get("w", 0.0)),
                float(row.get("h", 0.0)),
                bool(row.get("rest", True)),
            )
        except (TypeError, ValueError):
            continue
        if zone.w <= 0.01 or zone.h <= 0.01:
            continue
        zones.append(zone.clamped())
    return zones


def zone_rows(zones: list[Zone]) -> list[dict]:
    """The inverse of `zones_from_rows`, for the editable table."""
    return [
        {"name": z.name, "x": z.x, "y": z.y, "w": z.w, "h": z.h, "rest": z.rest}
        for z in zones
    ]


class MotionTracker:
    """Measure how much the face actually moved since the previous analysis.

    Two numbers, because they catch different failures:

    * ``patch`` — mean absolute pixel change inside a padded face crop, resized
      to 48x48 so the cost does not depend on camera resolution. Breathing,
      blinking and tiny head drift stay near 0.001-0.004; talking or shifting
      weight jumps above ~0.01.
    * ``shift`` — how far the face centre moved, as a fraction of frame width.
      This catches a slow pan that a tight crop could hide.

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
    """Turn motion + zone + clock into a status and, eventually, one alert.

    One instance is shared between the WebRTC video thread (``update``) and the
    Streamlit script thread (``snapshot``, ``configure``), so every method takes
    a lock. The alert is latched: it fires once and stays on until the person
    moves or the user acknowledges it.
    """

    def __init__(
        self,
        zones: list[Zone] | None = None,
        config: dict | None = None,
        enabled: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.zones: list[Zone] = [z.clamped() for z in (zones or DEFAULT_ZONES)]
        self.config = {**MONITOR_DEFAULTS, **(config or {})}
        self.enabled = bool(enabled)

        self._still_since: float | None = None
        self._still_in_rest: bool | None = None
        self._last_update: float | None = None
        self._alerted = False
        self._alert_at: float | None = None
        self._alert_seq = 0
        self._zone: str | None = None
        self._in_rest = False
        self._present = False
        self._state = NO_FACE
        self._clock = datetime.now()
        self._patch: float | None = None
        self._shift: float | None = None
        self._centre: tuple[float, float] | None = None

    # -- configuration ---------------------------------------------------------
    def configure(
        self,
        zones: list[Zone] | None = None,
        still_seconds: float | None = None,
        night_seconds: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        """Apply UI settings; does not touch the running stillness timer."""
        with self._lock:
            if zones is not None:
                self.zones = [z.clamped() for z in zones]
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
            # Restart on the next observed frame, not on the wall clock: the
            # video thread supplies the time every other reading uses.
            self._still_since = None

    def reset(self) -> None:
        with self._lock:
            self._still_since = None
            self._still_in_rest = None
            self._last_update = None
            self._alerted = False
            self._alert_at = None
            self._zone = None
            self._in_rest = False
            self._present = False
            self._state = NO_FACE if self.enabled else OFF

    # -- per-analysis update (video thread) ------------------------------------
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
        (first frame, face just appeared). Unknown is treated as "not still":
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
                self._still_in_rest = None
            self._last_update = now

            if not present or center is None:
                # No face: nothing to measure. Pause the timer instead of
                # guessing, but never drop a latched alert.
                self._still_since = None
                self._still_in_rest = None
                self._zone = None
                self._state = ALERT if self._alerted else NO_FACE
                return False

            zone = next((z for z in self.zones if z.contains(*center)), None)
            in_rest = bool(zone and zone.rest)
            self._zone = zone.name if zone else None
            self._in_rest = in_rest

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
                self._still_in_rest = None
                self._state = MOVING if moving else NO_FACE
                return False

            if self._still_since is None or self._still_in_rest != in_rest:
                # Start counting, and restart if the person moved between a rest
                # zone and open space: time in the bed does not count as time on
                # the floor.
                self._still_since = now
                self._still_in_rest = in_rest

            threshold = self._threshold(clock)
            still_for = now - self._still_since
            if not in_rest and still_for >= threshold:
                self._alerted = True
                self._alert_at = now
                self._alert_seq += 1
                self._state = ALERT
                return True

            self._state = STILL_REST if in_rest else STILL_OUTSIDE
            return False

    def _threshold(self, clock: datetime) -> float:
        """Night shortens the delay; rest zones never alert anyway."""
        if is_night(clock, tuple(self.config["rest_hours"])):
            return float(self.config["night_seconds"])
        return float(self.config["still_seconds"])

    # -- read-only view (script thread) ---------------------------------------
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
            state = self._state
            zone = self._zone
            return {
                "enabled": self.enabled,
                "state": state,
                "label": STATE_LABELS.get(state, state),
                "zone": zone,
                "in_rest": self._in_rest,
                "present": self._present,
                "still_for": float(still_for),
                "threshold": float(threshold),
                "remaining": float(max(threshold - still_for, 0.0)),
                "alert": bool(self._alerted),
                "alert_seq": int(self._alert_seq),
                "night": bool(night),
                "clock": clock.strftime("%H:%M"),
                "rest_hours": tuple(self.config["rest_hours"]),
                "motion": self._patch,
                "shift": self._shift,
                "centre": self._centre,
                "zones": [z.name for z in self.zones],
                "in_rest_zone": self._in_rest,
                "context": self._context(night, still_for, zone),
            }

    def _context(self, night: bool, still_for: float, zone: str | None) -> str:
        """One plain-language sentence explaining the current evidence."""
        where = zone or "outside every rest zone"
        when = "night" if night else "daytime"
        if self._state == OFF:
            return "Monitor is off."
        if self._state == NO_FACE:
            return "No face in view — the timer is paused until someone is visible."
        if self._state == MOVING:
            return "Movement detected — the stillness timer is at zero."
        if self._state == ALERT:
            return (
                f"Completely still outside a rest zone for {_human(still_for)} "
                f"({when}) — check on the person."
            )
        if self._state == STILL_REST:
            return (
                f"Completely still for {_human(still_for)} inside {where} — "
                "normal place to rest, no alert."
            )
        return (
            f"Completely still for {_human(still_for)} {where} ({when}) — "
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
