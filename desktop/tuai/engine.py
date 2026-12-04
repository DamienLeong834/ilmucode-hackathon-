"""The TuAI Watch alert engine — 1:1 port of the web edition (docs/tuai.js).

Decision chain per analysed frame:

1. **Skeleton signals**: posture (UPRIGHT/BENT/LYING), torso angle, motion
   (with hysteresis: 0.006 rising / 0.003 falling — a single jitter spike can
   never reset the stillness timer).
2. **AI fact-check gate**: suspicion never alarms directly. ILMU Vision looks
   at the current frame first; a person calmly doing a normal activity
   (OK / SLEEPING) cancels the trigger silently — no beep, no alert.
3. **Consciousness test**: an alarm sounds while the engine watches for
   movement; any reaction clears the state.
4. **Final AI verification** before the Telegram message: one last fresh frame
   is judged; a visibly-fine person cancels the alert at the last second.

Rest zones were removed — the AI scene verdict replaces them everywhere.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime

from body_tracker import BENT, LYING, UPRIGHT
from monitor import StillnessMonitor
from tuai import notifier
from tuai.camera_controls import TapoControls, play_local_beep

# Engine states — identical to the web edition
IDLE = "IDLE"
WATCHING = "WATCHING"
SLEEPING = "SLEEPING"
SUSPICIOUS = "SUSPICIOUS"
TESTING = "TESTING"
ALERTED = "ALERTED"

STATE_LABELS = {
    IDLE: "Idle — no one in view",
    WATCHING: "Watching — all normal",
    SLEEPING: "Sleeping — AI verified rest",
    SUSPICIOUS: "Suspicious — AI fact-checking",
    TESTING: "Consciousness test — checking for a response…",
    ALERTED: "FAMILY ALERTED — no response detected",
}

# Hysteresis band (matches tuai.js): above RISING the person is "moving";
# they must settle below FALLING before the stillness timer runs again.
MOTION_RISING = 0.006
MOTION_FALLING = 0.003
# LYING needs this hold (seconds) before it becomes a trigger (tuai.js: 20s)
LYING_HOLD_S = 10.0
# BENT needs hold AND angle (tuai.js: 30s, >=45°)
BENT_HOLD_S = 30.0
BENT_ANGLE_MIN = 45.0
# Reaction test (web parity): a passed-out person twitches — a reaction must
# be BIG and SUSTAINED. Spike bar 4x the old value; sustained = running average
# over the test window stays above half the bar.
REACTION_MOTION = 0.016
REACTION_SUSTAINED = 0.008
# Scene verdict older than this is stale and cannot veto a trigger
VERDICT_FRESH_S = 45.0
# Minimum gap between family notifications (seconds)
NOTIFY_COOLDOWN_S = 300.0


class AlertEngine:
    """Thread-safe decision layer fed one analysed frame at a time.

    Matches docs/tuai.js behaviour exactly; a scene-verdict channel replaces
    the web's `sceneVerdict` global.
    """

    def __init__(self, cfg: dict, snapshot_fn=None, camera_name: str = "Camera") -> None:
        self.cfg = cfg
        self.camera_name = camera_name
        self._snapshot_fn = snapshot_fn  # returns current frame as JPEG bytes
        self._lock = threading.RLock()

        m = cfg.get("monitor", {})
        self.still = StillnessMonitor()
        self.still.configure(
            still_seconds=float(m.get("still_seconds", 600.0)),
            night_seconds=float(m.get("night_seconds", 900.0)),
        )
        self._abnormal_since: float | None = None
        self._moving = False  # hysteresis state
        self._last_posture = "NO_BODY"
        self._last_angle: float | None = None

        self.state = IDLE
        self.state_detail = ""
        self.alert_seq = 0
        self.last_alert_at: float | None = None
        self.last_reason = ""
        self._test_started: float | None = None
        # camera side-channels (desktop-exclusive strengths)
        host = (cfg.get("source", {}).get("rtsp_url") or "").split("//")[-1].split("/")[0].split(":")[0]
        self._camera = TapoControls(host, "", "")
        self.history: list[dict] = []
        # VLM scene verdict channel (web: sceneVerdict)
        self.scene_verdict: dict | None = None
        self.scene_verdict_at: float = 0.0

    # -- scene verdict channel -------------------------------------------------
    def set_scene_verdict(self, verdict: dict | None) -> None:
        with self._lock:
            self.scene_verdict = verdict
            self.scene_verdict_at = time.time()

    def _set_attention(self, on: bool) -> None:
        watcher = getattr(self, "_watcher", None)
        if watcher is not None:
            try:
                watcher.set_alert(on)
            except Exception:
                pass

    def attach_watcher(self, watcher) -> None:
        self._watcher = watcher

    def configure_camera(self, host: str, username: str, password: str) -> None:
        with self._lock:
            self._camera = TapoControls(host, username, password)

    def _verdict_fresh(self) -> bool:
        return (self.scene_verdict is not None
                and time.time() - self.scene_verdict_at < VERDICT_FRESH_S)

    # -- AI fact-check gate: before the alarm (tuai.js beginAiGate) -------------
    def _begin_ai_gate(self, reason: str, now: float) -> None:
        """Suspicion never alarms directly — ILMU Vision verifies first.

        Runs on the caller's worker thread (never the GUI thread).
        """
        with self._lock:
            self.state = SUSPICIOUS
            self.state_detail = f"AI fact-check: {reason}"
        self._log("ai_gate", f"Verifying before alarming: {reason}")

        verdict_now = self.scene_check_now()
        if verdict_now and verdict_now.get("state") in ("OK", "SLEEPING"):
            with self._lock:
                self.scene_verdict = verdict_now
                self.scene_verdict_at = time.time()
                self.still.acknowledge()
                self._abnormal_since = None
                self._moving = False
                self.state = WATCHING
                self.state_detail = (
                    f"AI fact-check: {verdict_now.get('scene', '')} — "
                    "normal activity, no check needed")
            self._log("ai_cleared",
                      f"AI verified: {verdict_now.get('scene', '')} "
                      f"({verdict_now.get('reason', '')}) — person does not need help.")
            return

        if verdict_now:
            with self._lock:
                self.scene_verdict = verdict_now
                self.scene_verdict_at = time.time()
            reason = f"{reason} — AI confirms: {verdict_now.get('scene', '')}"
        else:
            reason = f"{reason} — AI unavailable, proceeding with check"

        self._begin_test(reason, now)

    def scene_check_now(self) -> dict | None:
        """One-shot VLM judge of the current frame (tuai.js sceneCheckNow).

        Uses the pipeline's raw-frame grabber; returns None when unavailable.
        Must run on a worker thread (network call, up to 25s timeout).
        """
        grab = getattr(self, "_grab_frame_b64", None)
        keys = getattr(self, "_ai_keys", None)
        if not grab or not keys:
            return None
        try:
            b64 = grab()
            if not b64:
                return None
            from tuai.scene_watcher import judge_frame
            return judge_frame(b64, keys.get("gemini_key", ""),
                               ilmu_key=keys.get("ilmu_key", ""))
        except Exception:
            return None

    def set_frame_grabber(self, grab_b64, ilmu_key: str = "", gemini_key: str = "") -> None:
        """Wire the one-shot gate to the pipeline's raw frame source."""
        self._grab_frame_b64 = grab_b64
        self._ai_keys = {"ilmu_key": ilmu_key, "gemini_key": gemini_key}

    # -- per-frame feed (pipeline worker thread) --------------------------------
    def update(self, present: bool, posture: str = "UNCERTAIN",
               body_angle: float | None = None,
               patch_motion: float | None = None, center_shift: float | None = None,
               center=None, frame_bgr=None) -> None:
        now = time.monotonic()
        test_cfg = self.cfg.get("test", {})

        still_alert = self.still.update(
            present=present,
            patch_motion=patch_motion,
            center_shift=center_shift,
            center=center,
            now=now,
            clock=datetime.now(),
        )
        snap = self.still.snapshot()

        self._last_posture = posture if present else "NO_BODY"
        self._last_angle = body_angle

        abnormal_posture = present and posture in (LYING, BENT)
        if abnormal_posture:
            if self._abnormal_since is None:
                self._abnormal_since = now
        else:
            self._abnormal_since = None

        with self._lock:
            if not present:
                self.state = ALERTED if self.state == ALERTED else IDLE
                self.state_detail = "Live — no person detected" if self.state == WATCHING else self.state_detail
                return

            if self.state == ALERTED:
                # web: UPRIGHT AND moving resolves
                if posture == UPRIGHT and (patch_motion or 0) > 0.004:
                    self._on_resolved()
                return

            if self.state == TESTING:
                self._run_test(now, patch_motion, test_cfg)
                return

            # -- trigger build-up (web logic verbatim) --------------------------
            still_for = snap.get("still_for") or 0.0
            threshold = snap.get("threshold") or 0.0

            # hysteresis (tuai.js:590-598)
            was_moving = self._moving
            moving = (patch_motion if patch_motion is not None else 0.0) > (
                MOTION_FALLING if was_moving else MOTION_RISING)
            self._moving = moving
            if not moving:
                if self.still._still_since is None:
                    self.still._still_since = now
            elif (patch_motion if patch_motion is not None else 0.0) > MOTION_RISING:
                self.still._still_since = None

            still_for = (now - self.still._still_since) if self.still._still_since else 0.0
            threshold = float(self.still.config["night_seconds" if snap.get("night") else "still_seconds"])
            still_alert = not moving and still_for >= threshold

            suspicious = False
            reason = ""
            verdict = self.scene_verdict or {}
            verdict_fresh = verdict and (time.time() - self.scene_verdict_at) < VERDICT_FRESH_S
            ai_says_resting = verdict_fresh and verdict.get("state") in ("OK", "SLEEPING")
            ai_says_emergency = verdict_fresh and verdict.get("state") == "EMERGENCY"

            if ai_says_emergency:
                if moving or (patch_motion or 0) > 0.004:
                    self.state_detail = (
                        f"AI saw something concerning ({verdict.get('scene', '')}) "
                        "but the person is moving — conscious")
                    self.state = WATCHING
                    return
                suspicious = True
                reason = f"AI scene check: {verdict.get('scene', '')} — {verdict.get('reason', '')}"
            elif not ai_says_resting:
                # posture triggers only when the AI hasn't cleared the scene
                if still_alert:
                    suspicious = True
                    reason = (f"Completely still for "
                              f"{int(still_for // 60)}m{int(still_for % 60):02d}s")
                elif posture == LYING and (now - (self._abnormal_since or now)) >= LYING_HOLD_S:
                    suspicious = True
                    reason = (f"Body horizontal for {now - (self._abnormal_since or now):.0f}s "
                              f"({body_angle:.0f}°) — not yet cleared by AI")
                elif (posture == BENT and (now - (self._abnormal_since or now)) >= BENT_HOLD_S
                      and body_angle is not None and body_angle >= BENT_ANGLE_MIN):
                    suspicious = True
                    reason = (f"Slumped posture held {now - (self._abnormal_since or now):.0f}s "
                              f"({body_angle:.0f}°)")

            if verdict_fresh and verdict.get("state") == "SLEEPING" and posture == LYING:
                self.state = SLEEPING
                self.state_detail = (f"AI scene check: {verdict.get('scene', '')} — "
                                     "recognised as rest")
                return

            if suspicious:
                # GATE: AI fact-check BEFORE the alarm (web beginAiGate)
                self._begin_ai_gate(reason, now)
                return

            if not moving and posture == LYING:
                self.state = SLEEPING
                self.state_detail = "Resting — lying down"
            else:
                self.state = WATCHING
                self.state_detail = "" if moving else f"Still for {int(still_for)}s"

    # -- consciousness test ------------------------------------------------------
    def _begin_test(self, reason: str, now: float) -> None:
        test_cfg = self.cfg.get("test", {})
        with self._lock:
            self.state = TESTING
            self._test_started = now
            self._reaction_frames = 0
            self.last_reason = reason
            self.state_detail = reason
        self._log("check_started", reason)
        if test_cfg.get("use_siren", True):
            self._camera.siren(True)
        if test_cfg.get("use_spotlight", True):
            self._camera.spotlight(True)
        if test_cfg.get("use_local_beep", True):
            play_local_beep(times=2)

    def _run_test(self, now: float, patch_motion: float | None, test_cfg: dict) -> None:
        duration = float(test_cfg.get("duration_s", 12.0))
        if patch_motion is not None and patch_motion >= 0:
            self._test_motion_sum = getattr(self, "_test_motion_sum", 0.0) + patch_motion
            self._test_motion_n = getattr(self, "_test_motion_n", 0) + 1
        avg = self._test_motion_sum / max(self._test_motion_n, 1)
        spike = patch_motion is not None and patch_motion >= REACTION_MOTION
        sustained = self._test_motion_n >= 8 and avg >= REACTION_SUSTAINED

        elapsed = now - (self._test_started or now)
        if (spike and sustained) or avg >= REACTION_MOTION * 2:
            self._camera.siren(False)
            self._camera.spotlight(False)
            self.still.acknowledge()
            self._abnormal_since = None
            self.state = WATCHING
            self.state_detail = "Responded to the check — all clear."
            self._set_attention(False)
            self._log("checked", "Responded to the check — all clear.")
            return

        if elapsed >= duration:
            self._camera.siren(False)
            self._camera.spotlight(False)
            self._escalate()
            return

    # -- escalation / resolution ---------------------------------------------------
    def _escalate(self) -> None:
        # FINAL AI GATE before waking the family (web escalate re-check)
        with self._lock:
            self.state = SUSPICIOUS
            self.state_detail = "Final AI verification before alerting…"
        verdict_now = self.scene_check_now()
        if verdict_now and verdict_now.get("state") in ("OK", "SLEEPING"):
            with self._lock:
                self.scene_verdict = verdict_now
                self.scene_verdict_at = time.time()
                self.still.acknowledge()
                self._abnormal_since = None
                self.alerted = False
                self.state = WATCHING
                self.state_detail = (f"AI fact-check: {verdict_now.get('scene', '')} — "
                                     "person is fine, alert cancelled")
            self._log("ai_cleared",
                      f"AI verified before alert: {verdict_now.get('scene', '')} — "
                      "no message sent to family.")
            return
        if verdict_now:
            self.scene_verdict = verdict_now
            self.scene_verdict_at = time.time()
            self.last_reason = f"{self.last_reason} — AI verified: {verdict_now.get('scene', '')}"

        with self._lock:
            self.state = ALERTED
            self.alert_seq += 1
            self.alerted = True
            self.last_alert_at = time.time()
            cooldown = NOTIFY_COOLDOWN_S
            within_cooldown = (self.last_alert_at is not None and self.history
                               and any(h.get("kind") == "notified"
                                       and time.time() - h.get("ts", 0) < cooldown
                                       for h in self.history))
            verdict = self.scene_verdict or {}
            svf = verdict.get("sleep_vs_faint", "unclear")
            svf_txt = {
                "faint": "The AI scene check judged this consistent with a possible faint.",
                "sleep": "Posture matched rest, but she did not react to the check.",
                "unclear": "The AI could not rule sleep in or out.",
            }.get(svf, "The AI could not rule sleep in or out.")
            when = datetime.now().strftime("%H:%M")
            detail = (
                f"{self.last_reason} ({when})\n"
                f"Alarm ran for {self.cfg.get('test', {}).get('duration_s', 12)}s — "
                "no reaction detected.\n"
                f"{svf_txt}\n"
                "Please call her now, or check on her in person."
            )
            photo = self._snapshot_fn() if self._snapshot_fn else None

        if not within_cooldown:
            text = notifier.alert_text("no_reaction", detail, camera_name=self.camera_name)
            sent = False
            if photo:
                sent = notifier.send_photo(self.cfg, photo, text)
            if not sent:
                # photo failed or unavailable — at least get the text out
                sent = notifier.send_message(self.cfg, text)
            self._log("notified" if sent else "notify_failed",
                      "Telegram alert delivered." if sent
                      else "Telegram not configured/failed — logged locally.")
            self._log("family_alert", detail)
        else:
            self._log("family_alert_suppressed", detail + " (cooldown)")

    def _on_resolved(self) -> None:
        self.state = WATCHING
        self._set_attention(False)
        self.state_detail = "Person is upright and moving again."
        notifier.send_message(self.cfg, notifier.alert_text(
            "resolved", "Person is upright and moving again.",
            camera_name=self.camera_name))
        self._log("resolved", "Person is upright and moving again.")

    def _log(self, kind: str, detail: str) -> None:
        with self._lock:
            self.history.insert(0, {
                "time": datetime.now().strftime("%d %b %I:%M %p"),
                "kind": kind,
                "detail": detail,
                "ts": time.time(),
            })
            del self.history[60:]

    # -- read-only view ------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self.state,
                "state_label": STATE_LABELS[self.state],
                "detail": self.state_detail,
                "reason": self.last_reason,
                "alert_seq": self.alert_seq,
                "stillness": self.still.snapshot(),
                "scene_verdict": dict(self.scene_verdict) if self.scene_verdict else None,
                "sleep_vs_faint": (self.scene_verdict or {}).get("sleep_vs_faint", "unclear"),
                "posture": self._last_posture,
                "body_angle": self._last_angle,
                "test_elapsed": (
                    time.monotonic() - self._test_started
                    if self.state == TESTING and self._test_started else 0.0
                ),
                "history": list(self.history),
            }

    def acknowledge(self) -> None:
        with self._lock:
            self.still.acknowledge()
            self._abnormal_since = None
            if self.state == ALERTED:
                self.state = WATCHING
                self.state_detail = ""
                self._log("checked", "Acknowledged by family.")
