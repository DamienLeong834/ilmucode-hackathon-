"""Simulate a faint and check the stillness monitor — no camera needed.

Two modes:

    python facesense/faint_sim.py
        Drives StillnessMonitor with virtual time. A 45-minute faint takes
        milliseconds here, and every rule in the brief gets its own check.

    python facesense/faint_sim.py --image path/to/portrait.jpg
        Replays a real photo through the actual MediaPipe detector and
        MotionTracker — the same path the WebRTC video thread uses — with a
        3-second alert delay so the end-to-end wake-up is quick.

Exit code is 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from monitor import (  # noqa: E402
    ALERT,
    MOVING,
    NO_FACE,
    OFF,
    STILL_OUTSIDE,
    STILL_REST,
    MotionTracker,
    StillnessMonitor,
    Zone,
)

DAY = datetime(2026, 11, 30, 14, 0, 0)
NIGHT = datetime(2026, 11, 30, 2, 0, 0)
BED = Zone("Bed", 0.0, 0.0, 1.0, 0.5, True)
FLOOR = (0.5, 0.85)
ON_BED = (0.5, 0.25)

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


class Sim:
    """A monitor plus a virtual clock, fed like the video thread feeds it."""

    def __init__(self, zones, still: float = 1800.0, night: float = 900.0) -> None:
        self.monitor = StillnessMonitor(
            zones=zones, config={"still_seconds": still, "night_seconds": night}
        )

    def feed(
        self,
        start: float,
        end: float,
        step: float = 5.0,
        patch: float = 0.001,
        shift: float = 0.002,
        centre: tuple[float, float] = FLOOR,
        clock: datetime = DAY,
        present: bool = True,
    ) -> list[float]:
        fired: list[float] = []
        moment = start
        while moment <= end + 1e-9:
            if self.monitor.update(
                present=present,
                patch_motion=patch,
                center_shift=shift,
                center=centre,
                now=moment,
                clock=clock,
            ):
                fired.append(moment)
            moment += step
        return fired


def virtual_time_checks() -> None:
    print("\n== Virtual time: the four context rules ==")

    # 1. Bed is a rest zone: 45 completely still minutes must never alert.
    sim = Sim([BED])
    fired = sim.feed(0, 2700, centre=ON_BED)
    snap = sim.monitor.snapshot()
    check("bed, 45 min still -> no alert", not fired and not snap["alert"], snap["label"])
    check("bed, 45 min still -> STILL_REST", snap["state"] == STILL_REST, snap["state"])
    check("bed -> 45 min counted, threshold not reached", snap["still_for"] == 2700, f"{snap['still_for']:.0f}s")

    # 2. Floor, daytime: alert only after the full 30 minutes.
    sim = Sim([BED])
    early = sim.feed(0, 1795)
    snap = sim.monitor.snapshot()
    check("floor, 29:55 day -> no alert", not early and not snap["alert"], snap["label"])
    check("floor, 29:55 day -> STILL_OUTSIDE", snap["state"] == STILL_OUTSIDE, snap["state"])
    late = sim.feed(1800, 1800)
    check("floor, 30:00 day -> alert fires once", late == [1800.0], f"fired at {late}")
    snap = sim.monitor.snapshot()
    check("alert is latched", snap["alert"] and snap["state"] == ALERT, snap["label"])
    check("alert sequence incremented", snap["alert_seq"] == 1, str(snap["alert_seq"]))
    repeat = sim.feed(1805, 1860)
    check("staying still does not re-fire", not repeat, f"{len(repeat)} extra fires")

    # 3. Night halves the delay: 15 minutes.
    sim = Sim([BED])
    early = sim.feed(0, 895, clock=NIGHT)
    check("floor, 14:55 night -> no alert", not early, f"{len(early)} fires")
    late = sim.feed(900, 900, clock=NIGHT)
    check("floor, 15:00 night -> alert", late == [900.0], f"fired at {late}")

    # 4. Any movement restarts the timer.
    sim = Sim([BED])
    sim.feed(0, 1200)
    moving = sim.feed(1205, 1205, patch=0.05, shift=0.10)
    snap = sim.monitor.snapshot()
    check("movement at 20 min clears the timer", not moving and snap["still_for"] == 0.0, snap["label"])
    late = sim.feed(1210, 3005)
    check("timer restarts after movement", not late, f"fired at {late}")
    late = sim.feed(3010, 3010)
    check("alert 30 min after last movement", late == [3010.0], f"fired at {late}")

    # 5. A dropped stream means unseen time, so a gap pushes the alert back.
    sim = Sim([BED])
    sim.feed(0, 600)
    late = sim.feed(606, 2401)
    check("6 s stream gap restarts the timer", not late, f"fired at {late}")
    late = sim.feed(2406, 2406)
    check("alert 30 min after the gap", late == [2406.0], f"fired at {late}")

    # 6. Bed time does not count as floor time.
    sim = Sim([BED])
    sim.feed(0, 1200, centre=ON_BED)
    late = sim.feed(1205, 3000, centre=FLOOR)
    check("20 min in bed does not shorten the floor timer", not late, f"fired at {late}")
    late = sim.feed(3005, 3005, centre=FLOOR)
    check("alert 30 min after leaving the bed", late == [3005.0], f"fired at {late}")

    # 7. No face means no evidence: the timer must stay at zero.
    sim = Sim([BED])
    fired = sim.feed(0, 3600, present=False)
    snap = sim.monitor.snapshot()
    check("no face for 60 min -> no alert", not fired and not snap["alert"], snap["label"])
    check("no face -> NO_FACE, timer 0", snap["state"] == NO_FACE and snap["still_for"] == 0.0, snap["state"])

    # 8. Acknowledge silences an active alert, and the timer restarts.
    sim = Sim([BED])
    sim.feed(0, 1800)
    sim.monitor.acknowledge()
    snap = sim.monitor.snapshot()
    check("acknowledge clears the alert", not snap["alert"], snap["label"])
    early = sim.feed(1810, 3605)
    check("acknowledged timer restarts", not early, f"fired at {early}")
    late = sim.feed(3610, 3610)
    check("alert 30 min after acknowledge", late == [3610.0], f"fired at {late}")

    # 9. Breathing-level noise must not stop the timer.
    sim = Sim([BED])
    fired = sim.feed(0, 1800, patch=0.004, shift=0.005)
    check("breathing micro-motion still alerts at 30 min", fired == [1800.0], f"fired at {fired}")

    # 10. Visible movement at any frame resets, so no alert ever accumulates.
    sim = Sim([BED])
    fired = sim.feed(0, 3600, patch=0.02, shift=0.01)
    snap = sim.monitor.snapshot()
    check("visible motion never alerts", not fired and snap["state"] == MOVING, snap["label"])

    # 11. Turning the monitor off reports OFF and never alerts.
    sim = Sim([BED], still=5.0)
    sim.monitor.configure(enabled=False)
    fired = sim.feed(0, 600)
    snap = sim.monitor.snapshot()
    check("monitor off -> OFF, no alert", not fired and snap["state"] == OFF, snap["label"])


def real_frame_checks(image_path: Path) -> None:
    """Replay one static photo exactly the way LiveProcessor._analyse does."""
    import cv2

    from detector import FaceDetector

    frame = cv2.imread(str(image_path))
    if frame is None:
        check("portrait loads", False, f"could not read {image_path}")
        return
    frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
    detector = FaceDetector()
    check("real detector backend", detector.backend == "mediapipe", detector.backend)
    geom = detector.detect(frame)
    if geom is None:
        check("portrait has a detectable face", False, "MediaPipe found no face")
        return
    check("portrait has a detectable face", True, f"bbox={geom.bbox}")

    def replay(monitor: StillnessMonitor, seconds: float, jitter: bool = False) -> tuple[int, str]:
        tracker = MotionTracker()
        fired = 0
        state = NO_FACE
        started = time.monotonic()
        index = 0
        while time.monotonic() - started < seconds:
            index += 1
            pic = frame
            if jitter:
                pic = np.roll(frame, 30 if index % 2 else -30, axis=1)
            face = detector.detect(pic)
            if face is None:
                monitor.update(present=False, now=time.monotonic(), clock=DAY)
                tracker.reset()
                state = monitor.snapshot()["state"]
                time.sleep(1 / 15)
                continue
            patch, shift, centre = tracker.update(pic, face.bbox)
            if monitor.update(
                present=True,
                patch_motion=patch,
                center_shift=shift,
                center=centre,
                now=time.monotonic(),
                clock=DAY,
            ):
                fired += 1
            state = monitor.snapshot()["state"]
            time.sleep(1 / 15)
        return fired, state

    print("\n== Real frames: detector + motion + monitor (3 s delay) ==")
    # A rest zone that does not contain the face: the video thread sees the
    # person outside every rest zone, which is the faint case.
    away = Zone("Bed", 0.0, 0.0, 0.2, 0.2, True)
    faint = StillnessMonitor(zones=[away], config={"still_seconds": 3.0, "night_seconds": 3.0})
    fired, state = replay(faint, 4.5)
    snap = faint.snapshot()
    check("static face outside rest zones -> alert", fired == 1 and snap["alert"], f"fired={fired} state={state}")
    check("alert carries the context sentence", "outside a rest zone" in snap["context"], snap["context"])
    extra, _ = replay(faint, 2.0)
    check("latched alert does not re-fire", extra == 0, f"{extra} extra fires")

    rest = StillnessMonitor(
        zones=[Zone("Bed", 0.0, 0.0, 1.0, 1.0, True)],
        config={"still_seconds": 3.0, "night_seconds": 3.0},
    )
    fired, state = replay(rest, 4.5)
    check("same stillness inside a rest zone -> no alert", fired == 0 and state == STILL_REST, state)

    noisy = StillnessMonitor(
        zones=[away], config={"still_seconds": 2.0, "night_seconds": 2.0}
    )
    fired, state = replay(noisy, 4.0, jitter=True)
    check("moving face -> no alert", fired == 0 and state == MOVING, f"fired={fired} state={state}")

    detector.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="optional portrait for the real-frame part")
    args = parser.parse_args()

    virtual_time_checks()
    if args.image:
        real_frame_checks(args.image)
    else:
        print("\n(skipping real-frame part — pass --image to include it)")

    print(f"\n{len(failures)} failure(s)")
    for name in failures:
        print(f"  - {name}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
