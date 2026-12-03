"""Tapo C530WS siren/spotlight control via pytapo's local API.

Confirmed against the camera (fw 1.4.1):
- siren:  startManualAlarm() / stopManualAlarm()
- spotlight: manualFloodlightOp(True/False)  (C530WS has a real floodlight)

The Tapo instance is shared and lazily connected; failures degrade gracefully
so the consciousness test still runs (local beep) when the camera is
unreachable. All calls are serialized — the camera rejects concurrent sessions.
"""
from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)


class TapoControls:
    """Siren + spotlight control for a Tapo camera via pytapo."""

    def __init__(self, host: str = "", username: str = "", password: str = "") -> None:
        self.host, self.username, self.password = host, username, password
        self._tapo = None
        self._lock = threading.Lock()
        self._failed = False
        if host and username and password:
            self._connect()

    def _connect(self) -> None:
        try:
            from pytapo import Tapo

            with self._lock:
                self._tapo = Tapo(self.host, self.username, self.password)
            self._failed = False
            log.info("Tapo control connected to %s", self.host)
        except Exception as exc:
            self._tapo = None
            self._failed = True
            log.warning("Tapo control connect failed: %s", exc)

    def _retry_once(self, fn) -> bool:
        """Run fn; on failure reconnect once and retry (suspensions heal)."""
        if not self._tapo and not self._failed:
            self._connect()
        for attempt in (1, 2):
            try:
                with self._lock:
                    fn(self._tapo)
                return True
            except Exception as exc:
                log.warning("tapo call attempt %d failed: %s", attempt, exc)
                self._tapo = None
                if attempt == 1 and not self._failed:
                    self._connect()
        return False

    @property
    def enabled(self) -> bool:
        return bool(self.host and self.username and self.password)

    def siren(self, on: bool) -> bool:
        """Toggle the camera's alarm siren."""
        if not self.enabled:
            return False
        fn = (lambda t: t.startManualAlarm()) if on else (lambda t: t.stopManualAlarm())
        return self._retry_once(fn)

    def spotlight(self, on: bool) -> bool:
        """Toggle the camera's floodlight."""
        if not self.enabled:
            return False
        return self._retry_once(lambda t: t.manualFloodlightOp(bool(on)))

    def status(self) -> str:
        if not self.enabled:
            return "not configured"
        ok = self._retry_once(lambda t: t.getBasicInfo())
        return "connected" if ok else "unreachable"


def play_local_beep(times: int = 4, frequency: float = 880.0) -> None:
    """Fallback prompt: loud beeps from the machine running TuAI Watch."""
    try:
        import numpy as np
        import simpleaudio  # optional dependency

        rate = 22050
        for _ in range(times):
            tone = (np.sin(2 * np.pi * frequency
                           * np.linspace(0, 0.45, int(rate * 0.45)))
                    * 32767).astype(np.int16)
            pause = np.zeros(int(rate * 0.25), dtype=np.int16)
            simpleaudio.play_buffer(np.concatenate([tone, pause]).tobytes(),
                                    1, 2, rate).wait_done()
        return
    except Exception:
        pass
    try:
        import winsound

        for _ in range(times):
            winsound.Beep(int(frequency), 450)
    except Exception as exc:
        log.warning("No audio fallback available: %s", exc)
