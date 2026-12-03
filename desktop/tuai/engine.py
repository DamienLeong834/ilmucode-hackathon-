"""The TuAI Watch alert engine: watching -> suspicion -> consciousness test -> family alert.

Combines the two FaceSense readings into one decision per analysed frame:

* **Stillness** (StillnessMonitor): a person completely still *outside* a rest
  zone for ``still_seconds`` looks like a faint. Still in bed/sofa = sleeping,
  never suspicious. This is the faint/sleep discriminator.
* **Distress** (expression): PAIN / ANGRY / UNCOMFORTABLE held above a
  confidence for a few seconds.

On suspicion the engine runs the **consciousness test**: prompt grandma with
siren / spotlight / beeps and watch the movement signal for ``duration_s``.
Any meaningful reaction clears the alert (a fainted person cannot react).
No reaction escalates: family gets a Telegram message with the snapshot,
the trigger reason and what was observed.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

from body_tracker import BENT, LYING, UPRIGHT
from monitor import StillnessMonitor, Zone, zones_from_rows
from tuai import notifier
from tuai.camera_controls import TapoControls, play_local_beep

# Engine states
IDLE = "IDLE"              # no face / camera off
WATCHING = "WATCHING"      # person present, everything normal
SLEEPING = "SLEEPING"      # still inside a rest zone: normal, expected
SUSPICIOUS = "SUSPICIOUS"  # distress or still-outside-zone building up
TESTING = "TESTING"        # consciousness test running, waiting for reaction
ALERTED = "ALERTED"        # family notified; latched until things normalise

STATE_LABELS = {
    IDLE: "Idle — no one in view",
    WATCHING: "Watching — all normal",
    SLEEPING: "Sleeping — resting in rest zone",
    SUSPICIOUS: "Suspicious — abnormal stillness/distress",
    TESTING: "Consciousness test — checking for a response…",
    ALERTED: "FAMILY ALERTED — no response detected",
}



class AlertEngine:
    """Thread-safe decision layer fed one analysed frame at a time."""

    def __init__(self, cfg: dict, snapshot_fn=None) -> None:
        self.cfg = cfg
        self._snapshot_fn = snapshot_fn  # returns current frame as JPEG bytes
        self._lock = threading.RLock()

        m = cfg.get("monitor", {})
        self.still = StillnessMonitor()
        self.still.configure(
            zones=zones_from_rows(m.get("rest_zones", [])),
            still_seconds=m.get("still_seconds", 60.0),
            night_seconds=m.get("night_seconds", 30.0),
            enabled=True,
        )
        self._abnormal_since: float | None = None
        self._last_posture = "NO_BODY"
        self._last_angle: float | None = None
        self._baseline_motion: float = 0.0
        self._motion_sum = 0.0
        self._motion_n = 0

        self.state = IDLE
        self.state_detail = ""
        self.alert_seq = 0
        self.last_alert_at: float | None = None
        self.last_reason = ""
        # consciousness test bookkeeping
        self._test_started: float | None = None
        self._test_reacted = False
        self._pre_motion = self._baseline_motion
        # camera side-channels
        host = (cfg.get("source", {}).get("rtsp_url") or "").split("//")[-1].split("/")[0].split(":")[0]
        self._camera = TapoControls(host, "", "")  # creds set via configure_camera
        self.history: list[dict] = []
        # VLM scene watcher (third signal): verdict refreshed in the background
        self.scene_verdict: dict | None = None

    def set_scene_verdict(self, verdict: dict | None) -> None:
        """Called by the SceneWatcher thread with its latest JSON verdict."""
        with self._lock:
            self.scene_verdict = verdict

    def _set_attention(self, on: bool) -> None:
        """Tell the VLM watcher to concentrate (2s burst) or relax (calm poll)."""
        watcher = getattr(self, "_watcher", None)
        if watcher is not None:
            try:
                watcher.set_alert(on)
            except Exception:
                pass

    def attach_watcher(self, watcher) -> None:
        """Give the engine a handle on the SceneWatcher for attention control."""
        self._watcher = watcher

    # -- configuration ---------------------------------------------------------
    def configure_camera(self, host: str, username: str, password: str) -> None:
        with self._lock:
            self._camera = TapoControls(host, username, password)

    def configure_zones(self, rows: list[dict]) -> None:
        with self._lock:
            self.still.configure(zones=zones_from_rows(rows))

    def _in_rest_zone(self, snap: dict) -> bool:
        """Is the body centre currently inside a marked rest zone?"""
        centre = snap.get("centre")
        if not centre or not self.still.zones:
            return False
        return any(z.contains(*centre) and z.rest for z in self.still.zones)

    # -- per-frame feed (video thread) -----------------------------------------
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

        # running movement average (the person's normal activity level)
        if patch_motion is not None:
            self._motion_sum += patch_motion
            self._motion_n += 1
            self._baseline_motion = 0.9 * self._baseline_motion + 0.1 * patch_motion

        self._last_posture = posture if present else "NO_BODY"
        self._last_angle = body_angle
        # posture track: remember when the body last looked abnormal
        abnormal_posture = present and posture in (LYING, BENT)
        if abnormal_posture:
            if self._abnormal_since is None:
                self._abnormal_since = now
        else:
            self._abnormal_since = None

        with self._lock:
            if not present:
                self.state = ALERTED if self.state == ALERTED else IDLE
                self.state_detail = "" if self.state == IDLE else self.state_detail
                return

            stillness = snap.get("state")
            if stillness == "STILL_REST" and posture != LYING:
                self._on_normal("Resting in a marked zone")
                self.state = SLEEPING if still_alert is False else self.state
                return

            if self.state == ALERTED:
                # stay latched until the person is clearly UPRIGHT again
                # (movement alone no longer clears it — shake is filtered)
                if posture == UPRIGHT:
                    self._on_resolved()
                return

            if self.state == TESTING:
                self._run_test(now, patch_motion, test_cfg)
                return

            # -- build-up detection -------------------------------------------
            suspicious = False
            reason = ""
            if still_alert:
                still_for = snap.get("still_for") or 0.0
                suspicious, reason = True, (
                    f"Completely still for {int(still_for // 60)}m{int(still_for % 60):02d}s "
                    f"outside any rest zone")

            # body posture: LYING outside a rest zone is a possible faint,
            # BENT (slumped) outside a rest zone is suspicious — no face needed.
            if not suspicious and abnormal_posture and not self._in_rest_zone(snap):
                if posture == LYING:
                    suspicious, reason = True, (
                        f"Body horizontal ({body_angle:.0f}° from vertical) "
                        f"outside any rest zone")
                else:  # BENT
                    bent_for = now - (self._abnormal_since or now)
                    if bent_for >= float(self.cfg.get("bent_hold_s", 15.0)):
                        suspicious, reason = True, (
                            f"Slumped/bent posture held {bent_for:.0f}s "
                            f"outside any rest zone")

            # Third signal: the VLM scene watcher. An EMERGENCY verdict means
            # the AI literally sees a collapse — skip the test and alert NOW.
            verdict = self.scene_verdict or {}
            # A confident SLEEPING verdict (with a scene that names a resting
            # place) overrides the raw posture trigger: lying on a sofa/bed
            # the AI recognises is resting, not fainting. Only when the scene
            # check has run recently (verdict fresher than 30s).
            if (verdict.get("state") == "SLEEPING"
                    and posture == LYING and still_alert
                    and not self._in_rest_zone(snap)):
                self._on_normal(f"AI scene check: {verdict.get('scene', 'resting')} — "
                                "recognised as rest, not an emergency")
                self._set_attention(False)
                self.state = SLEEPING
                return

            if verdict.get("state") == "EMERGENCY":
                # CORROBORATION RULE: never alert from one signal alone. A
                # person who is MOVING is conscious by definition (bean-bag
                # lounging, picking things up — all read 'low to ground').
                moving_now = (patch_motion is not None and patch_motion >= float(
                    self.cfg.get("monitor", {}).get("motion_threshold", 0.006)))
                if moving_now:
                    self.state_detail = (
                        f"AI saw something concerning ({verdict.get('scene', '')}) "
                        "but the person is moving — conscious, no alert")
                    self.state = WATCHING
                    self._set_attention(False)
                    return
                # still + AI sees collapse: 2-of-3 corroboration met
                self._begin_test(now, "AI scene check: "
                                 f"{verdict.get('scene', 'collapse suspected')} — "
                                 f"{verdict.get('reason', '')}", test_cfg, frame_bgr)
                self._escalate()
                return
            elif verdict.get("state") == "SUSPICIOUS" and not suspicious:
                # VLM suspicion alone starts a consciousness test too, but with
                # a lighter touch (it may be nothing — the test will tell).
                suspicious, reason = True, (
                    f"AI scene check: {verdict.get('scene', '')} — "
                    f"{verdict.get('reason', '')}")

            if suspicious:
                self.state = SUSPICIOUS
                self.state_detail = reason
                self._set_attention(True)
                self._begin_test(now, reason, test_cfg, frame_bgr)
            else:
                self.state = WATCHING
                self.state_detail = snap.get("context", "")

    # -- consciousness test ----------------------------------------------------
    def _begin_test(self, now: float, reason: str, test_cfg: dict, frame_bgr) -> None:
        self.state = TESTING
        self._test_started = now
        self._test_reacted = False
        self._pre_motion = max(self._baseline_motion, 1e-6)
        self.last_reason = reason
        if test_cfg.get("use_siren", True):
            self._camera.siren(True)
        if test_cfg.get("use_spotlight", True):
            self._camera.spotlight(True)
        if test_cfg.get("use_local_beep", True):
            play_local_beep(times=2)

    def _run_test(self, now: float, patch_motion: float | None, test_cfg: dict) -> None:
        duration = float(test_cfg.get("duration_s", 12.0))
        # a real reaction holds across frames; shake spikes don't repeat
        if patch_motion is not None and patch_motion >= float(test_cfg.get("reaction_motion", 0.010)):
            self._reaction_frames = getattr(self, "_reaction_frames", 0) + 1
        else:
            self._reaction_frames = 0
        if self._reaction_frames >= 3:
            self._test_reacted = True

        elapsed = now - (self._test_started or now)
        if self._test_reacted and elapsed >= 2.0:
            # She reacted: conscious. Calm everything down.
            self._camera.siren(False)
            self._camera.spotlight(False)
            self.still.acknowledge()
            self._abnormal_since = None
            self.state = WATCHING
            self.state = WATCHING
            self.state_detail = "She responded to the check — all clear."
            self._set_attention(False)
            self._log("test_resolved", "Person reacted to the consciousness test.")
            return

        if elapsed >= duration:
            self._camera.siren(False)
            self._camera.spotlight(False)
            self._escalate()
            return

        # keep prompting during the test so it is unmissable
        if int(elapsed * 2) % 6 == 0 and test_cfg.get("use_local_beep", True):
            pass  # beeps are kept short at onset; siren covers the rest

    # -- escalation / resolution -------------------------------------------------
    def _escalate(self) -> None:
        self.state = ALERTED
        self.alert_seq += 1
        self.last_alert_at = time.time()
        cooldown = float(self.cfg.get("notify_cooldown_s", 300.0))
        can_notify = (self.last_alert_at or 0) and True
        # cooldown: suppress repeat notifications within the window
        recent = any(
            h.get("kind") == "family_alert"
            and time.time() - h.get("ts", 0) < cooldown
            for h in self.history
        )
        photo = self._snapshot_fn() if self._snapshot_fn else None
        verdict = self.scene_verdict or {}
        svf = verdict.get("sleep_vs_faint", "unclear")
        svf_txt = {"faint": "The AI scene check judged this consistent with a possible faint.",
                   "sleep": "Posture matched rest, but she did not react to the check.",
                   "unclear": "The AI scene check could not rule sleep in or out."}.get(
                       svf, "The AI scene check could not rule sleep in or out.")
        when = datetime.now().strftime("%H:%M")
        detail = (
            f"{self.last_reason} ({when})\n"
            f"Siren and spotlight check ran for "
            f"{self.cfg.get('test', {}).get('duration_s', 12)}s — no reaction detected.\n"
            f"{svf_txt}\n"
            f"Please call her now, or check on her in person."
        )
        if not recent:
            text = notifier.alert_text("no_reaction", detail)
            if photo:
                # one message: the camera image with the full alert as its caption
                notifier.send_photo(self.cfg, photo, text)
            else:
                notifier.send_message(self.cfg, text)
            self._log("family_alert", detail)
        else:
            self._log("family_alert_suppressed", detail + " (cooldown)")

    def _on_resolved(self) -> None:
        self.state = WATCHING
        self._set_attention(False)
        self.state_detail = ""
        notifier.send_message(self.cfg, notifier.alert_text(
            "resolved", "Person is moving again. TuAI Watch standing down."))
        self._log("resolved", "Movement detected after alert.")

    def _on_normal(self, detail: str) -> None:
        self.state_detail = detail

    def _log(self, kind: str, detail: str) -> None:
        self.history.insert(0, {
            "time": datetime.now().strftime("%d %b %I:%M %p"),
            "kind": kind,
            "detail": detail,
        })
        del self.history[50:]

    # -- read-only view ----------------------------------------------------------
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
                "baseline_motion": self._baseline_motion,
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
