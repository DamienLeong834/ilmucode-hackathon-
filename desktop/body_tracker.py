"""Body tracker: whole-person posture and position, no face needed.

MediaPipe PoseLandmarker gives 33 body landmarks per person. From those we
derive the signals the alert engine cares about — none of them involve facial
identity or expression:

* ``present``        — a body is visible at all
* ``bbox``           — the body's bounding box (drives the motion tracker and zones)
* ``posture``        — UPRIGHT / LYING / BENT / UNCERTAIN, from shoulder-hip geometry
* ``body_angle``     — torso tilt in degrees (0 = vertical, 90 = horizontal)
* ``center``         — body centre, normalised (zone membership + centre shift)
* ``people``         — how many bodies are in frame

A tall-narrow silhouette that goes wide-fast is the classic fall signature; the
engine reads ``posture`` changes plus the motion numbers to catch it.
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field

import cv2
import numpy as np

MODEL_PATH = str(pathlib.Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task")

UPRIGHT = "UPRIGHT"
LYING = "LYING"
BENT = "BENT"
UNCERTAIN = "UNCERTAIN"

# Landmark indices (MediaPipe pose)
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24


@dataclass
class BodyReading:
    present: bool = False
    bbox: tuple[int, int, int, int] | None = None      # x, y, w, h in pixels
    posture: str = UNCERTAIN
    body_angle: float | None = None                    # degrees from vertical
    center: tuple[float, float] | None = None          # normalised (x, y)
    people: int = 0
    landmarks: list = field(default_factory=list)      # for skeleton drawing
    smoothed_lm: list = field(default_factory=list)    # [(x,y,visibility), ...]


class _SimpleLandmarks:
    """Duck-typed landmark list (x/.y/.visibility attrs) from smoothed tuples —
    lets draw_body and downstream consumers treat EMA output like MediaPipe's."""

    def __init__(self, triples):
        self._pts = [type("P", (), {"x": x, "y": y, "visibility": v})()
                     for x, y, v in triples]

    def __len__(self):
        return len(self._pts)

    def __getitem__(self, i):
        return self._pts[i]


class BodyTracker:
    """Whole-person detector + posture classifier on a background model."""

    def __init__(self) -> None:
        self._landmarker = None
        self._error = ""
        self._load()
        self._last_ts_ms = -1
        # EMA smoothing state (web parity: 0.75 prev / 0.25 new)
        self._smoothed: list | None = None

    def _load(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=4,                    # web parity: multi-person
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        except Exception as exc:
            self._error = str(exc)
            self._landmarker = None

    @property
    def available(self) -> bool:
        return self._landmarker is not None

    @property
    def error(self) -> str:
        return self._error

    # -- one frame -------------------------------------------------------------
    def update(self, frame_bgr: np.ndarray) -> BodyReading:
        reading = BodyReading()
        if self._landmarker is None:
            return reading
        h, w = frame_bgr.shape[:2]
        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # VIDEO mode needs strictly increasing timestamps (web parity:
            # temporal tracking + person persistence across frames)
            ts_ms = int(max(self._last_ts_ms + 1, cv2.getTickCount() / cv2.getTickFrequency() * 1000))
            self._last_ts_ms = ts_ms
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            self._error = str(exc)
            return reading

        poses = result.pose_landmarks or []
        reading.people = len(poses)
        if not poses:
            return reading

        # largest visible body (the person the camera is watching)
        best, best_area = None, 0.0
        for lm in poses:
            xs = [p.x * w for p in lm]
            ys = [p.y * h for p in lm]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if area > best_area:
                best, best_area = lm, area
        if best is None:
            return reading

        # hard gate: a human body shows a visible torso — shoulders AND hips
        # with usable visibility. A pillow/blanket blob fails this.
        torso_idx = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
        vis = [best[i].visibility for i in torso_idx]
        if sum(v > 0.5 for v in vis) < 3:
            return reading  # no credible torso: not a person
        # proportion gate: human torso aspect (height vs width) is > 0.9
        # upright, and even lying it's >= 0.45; blobs (pillows) are ~1:1 blobs
        try:
            sh = ((best[L_SHOULDER].x + best[R_SHOULDER].x) / 2,
                  (best[L_SHOULDER].y + best[R_SHOULDER].y) / 2)
            hp = ((best[L_HIP].x + best[R_HIP].x) / 2,
                  (best[L_HIP].y + best[R_HIP].y) / 2)
            import math as _m
            torso_len = _m.hypot(sh[0] - hp[0], sh[1] - hp[1])
            torso_w = abs(best[L_SHOULDER].x - best[R_SHOULDER].x)
            if torso_len < 0.02 or (torso_w > 0 and torso_len / max(torso_w, 1e-3) < 0.4):
                return reading  # geometry says not a body
        except (IndexError, ValueError):
            return reading

        reading.present = True
        # EMA smoothing (web parity constants): steady skeleton + jitter-free
        # motion, so compression noise from an RTSP stream can't fake movement
        sm = [(p.x, p.y, p.visibility) for p in best]
        if self._smoothed is not None and len(self._smoothed) == len(sm):
            sm = [(0.75 * ps[0] + 0.25 * p[0],
                   0.75 * ps[1] + 0.25 * p[1],
                   0.7 * p[2] + 0.3 * ps[2])
                  for p, ps in zip(sm, self._smoothed)]
            best = _SimpleLandmarks(sm)   # smoothed landmarks drive everything
        self._smoothed = sm
        reading.landmarks = best

        xs = [p.x * w for p in best]
        ys = [p.y * h for p in best]
        x0, x1 = max(min(xs), 0), min(max(xs), w)
        y0, y1 = max(min(ys), 0), min(max(ys), h)
        reading.bbox = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        reading.center = (
            ((x0 + x1) / 2.0) / max(w, 1),
            ((y0 + y1) / 2.0) / max(h, 1),
        )

        # torso angle: hip-centre -> shoulder-centre vector vs vertical
        try:
            sh = (
                (best[L_SHOULDER].x + best[R_SHOULDER].x) / 2.0 * w,
                (best[L_SHOULDER].y + best[R_SHOULDER].y) / 2.0 * h,
            )
            hp = (
                (best[L_HIP].x + best[R_HIP].x) / 2.0 * w,
                (best[L_HIP].y + best[R_HIP].y) / 2.0 * h,
            )
            dx, dy = sh[0] - hp[0], sh[1] - hp[1]
            if abs(dx) < 1e-3 and abs(dy) < 1e-3:
                reading.body_angle = None
            else:
                # angle between the torso vector and straight up (0, -1)
                angle = math.degrees(math.acos(
                    max(-1.0, min(1.0, (-dy) / math.sqrt(dx * dx + dy * dy)))))
                reading.body_angle = float(angle)
                if angle >= 60.0:
                    reading.posture = LYING
                elif angle >= 30.0:
                    reading.posture = BENT
                else:
                    reading.posture = UPRIGHT
        except (IndexError, ValueError):
            reading.posture = UNCERTAIN

        return reading

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


def draw_body(canvas: np.ndarray, reading: BodyReading) -> np.ndarray:
    """Draw the body box, torso line and posture label — no face landmarks."""
    if not reading.present or reading.bbox is None:
        return canvas
    x, y, w, h = reading.bbox
    color = {"UPRIGHT": (0, 200, 120), "LYING": (60, 60, 255),
             "BENT": (0, 170, 255), "UNCERTAIN": (170, 170, 170)}.get(
                 reading.posture, (170, 170, 170))
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
    tag = f"{reading.posture}" + (
        f" {reading.body_angle:.0f}°" if reading.body_angle is not None else "")
    cv2.rectangle(canvas, (x, max(y - 26, 0)), (x + 8 * len(tag) + 8, y), color, -1)
    cv2.putText(canvas, tag, (x + 4, max(y - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (12, 14, 20), 2)
    # torso line
    if reading.landmarks:
        h0, w0 = canvas.shape[:2]
        try:
            sh = (int((reading.landmarks[L_SHOULDER].x + reading.landmarks[R_SHOULDER].x)
                      / 2 * w0),
                  int((reading.landmarks[L_SHOULDER].y + reading.landmarks[R_SHOULDER].y)
                      / 2 * h0))
            hp = (int((reading.landmarks[L_HIP].x + reading.landmarks[R_HIP].x)
                      / 2 * w0),
                  int((reading.landmarks[L_HIP].y + reading.landmarks[R_HIP].y)
                      / 2 * h0))
            cv2.line(canvas, sh, hp, color, 3)
            cv2.circle(canvas, sh, 5, color, -1)
            cv2.circle(canvas, hp, 5, color, -1)
        except (IndexError, ValueError):
            pass
    return canvas
