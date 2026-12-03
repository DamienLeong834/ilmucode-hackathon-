"""Video sources for TuAI Watch: RTSP (Tapo/network) or a local webcam.

The reader runs on its own thread and always hands out the freshest frame, so
slow model inference never builds a laggy backlog — exactly what you want when
the point is to react to what is happening *now*.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class VideoSource:
    """Background frame grabber with auto-reconnect."""

    def __init__(self, cfg: dict) -> None:
        src = cfg.get("source", {})
        self.kind = src.get("kind", "webcam")
        self.rtsp_url = src.get("rtsp_url", "")
        self.webcam_index = int(src.get("webcam_index", 0))
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._last_grab = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open(self) -> cv2.VideoCapture | None:
        if self.kind == "rtsp" and self.rtsp_url:
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap if cap.isOpened() else None
        # DSHOW for webcams: enumerates virtual cams (GlideX/phone) reliably
        cap = cv2.VideoCapture(self.webcam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            return None
        # virtual cameras deliver black frames for the first seconds; prime
        # the pump so the app never shows a black feed at start
        for _ in range(12):
            ok, frame = cap.read()
            if ok and frame is not None and frame.mean() > 5:
                self._last_grab = time.monotonic()
                self._grab_seq = getattr(self, "_grab_seq", 0) + 1
                with self._lock:
                    self._frame = frame
                break
            time.sleep(0.3)
        return cap

    def _loop(self) -> None:
        while not self._stop.is_set():
            cap = self._cap
            if cap is None:
                self._cap = self._open()
                if self._cap is None:
                    time.sleep(2.0)
                    continue
            ok, frame = self._cap.read()
            if not ok or frame is None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
                time.sleep(1.0)
                continue
            with self._lock:
                self._frame = frame
            self._last_grab = time.monotonic()
            self._grab_seq = getattr(self, "_grab_seq", 0) + 1

    def read(self) -> np.ndarray | None:
        """Latest frame, or None when the source is down."""
        with self._lock:
            frame = self._frame
        stale = time.monotonic() - self._last_grab > 5.0
        return None if stale else frame

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
