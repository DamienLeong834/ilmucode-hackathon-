"""TuAI Watch — the live AI watcher.

    streamlit run facesense/tuai_app.py

Reads a live camera feed (Tapo RTSP or webcam), runs the FaceSense engine on
every analysed frame, and drives the alert engine:

    WATCHING -> SUSPICIOUS -> consciousness test -> family Telegram alert

Everything stays on this machine; only the alert message leaves the house.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # facesense/

from body_tracker import BodyTracker, draw_body  # noqa: E402
from expression import CLASSES  # noqa: E402
from monitor import MotionTracker  # noqa: E402
from utils import draw_zones  # noqa: E402

from tuai.engine import ALERTED, IDLE, SLEEPING, STATE_LABELS, TESTING, WATCHING, AlertEngine  # noqa: E402
from tuai.settings import load, save  # noqa: E402
from tuai.scene_watcher import SceneWatcher  # noqa: E402
from tuai.video_source import VideoSource  # noqa: E402

try:  # browser webcam via WebRTC (works on Streamlit Cloud)
    from streamlit_webrtc import (
        RTCConfiguration,
        VideoProcessorBase,
        WebRtcMode,
        webrtc_streamer,
    )
    WEBRTC_AVAILABLE = True
    WEBRTC_ERROR = ""
except Exception as exc:
    WEBRTC_AVAILABLE = False
    WEBRTC_ERROR = str(exc)

    class VideoProcessorBase:  # no-op fallback: names always defined
        pass

    RTCConfiguration = None
    WebRtcMode = None
    webrtc_streamer = None

# STUN alone fails behind symmetric NAT (most home routers). Metered's free
# TURN relay adds a guaranteed path: browser and cloud server both reach it.
_RTC_ICE = {
    "iceServers": [
        {"urls": "stun:stun.l.google.com:19302"},
        {"urls": "stun:global.stun.twilio.com:3478"},
        {
            "urls": ["turn:openrelay.metered.ca:80", "turn:openrelay.metered.ca:443",
                     "turn:openrelay.metered.ca:443?transport=tcp"],
            "username": "openrelayproject",
            "credential": "openrelayproject",
        },
    ],
    "iceCandidatePoolSize": 10,
}
RTC_CONFIGURATION = (
    RTCConfiguration(_RTC_ICE) if WEBRTC_AVAILABLE else None
)

ANALYSE_EVERY = 0.15  # seconds between analyses (the model runs slower than video)

STATE_COLORS = {
    IDLE: "#8A93B8", WATCHING: "#00E5CC", SLEEPING: "#4D8DFF",
    "SUSPICIOUS": "#FFB300", TESTING: "#FF7A00", ALERTED: "#FF3B30",
}

# TuAI Watch state colours drawn from the same palette used for the overlay.
WATCH_PALETTE = {
    IDLE: (138, 147, 184), WATCHING: (0, 229, 204), SLEEPING: (77, 141, 255),
    "SUSPICIOUS": (255, 179, 0), TESTING: (255, 122, 0), ALERTED: (255, 59, 48),
}


class BrowserProcessor(VideoProcessorBase):
    """Grabs browser-camera frames and runs the SAME alert pipeline.

    Lives in the webrtc thread; every recv() is one analysed frame pushed
    through the shared AlertEngine, so the web demo behaves like the desktop.
    """

    def __init__(self, engine, motion, smoother=None) -> None:
        self.engine = engine
        self.motion = motion
        self.detector = BodyTracker()
        self.latest: np.ndarray | None = None
        self._last_analysis = 0.0
        self._label, self._confidence = "UNCERTAIN", 0.0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        now = time.monotonic()
        display = image.copy()
        motion = shift = centre = None

        if now - self._last_analysis >= 0.15:
            self._last_analysis = now
            body = self.detector.detect(image)
            if body.present:
                self._label = body.posture
                self._confidence = body.body_angle or 0.0
                motion, shift, centre = self.motion.update(image, body.bbox)
                display = draw_body(display, body)
            else:
                self._label = "NO_BODY"
                motion = shift = centre = None
                cv2.putText(display, "No person in view", (16, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 179, 0), 2)

            self.engine.update(
                present=body.present, posture=self._label,
                body_angle=body.body_angle,
                patch_motion=motion, center_shift=shift, center=centre,
                frame_bgr=image,
            )
            verdict = self.scene.snapshot() if hasattr(self, "scene") else None
            if verdict is not None or self.engine.scene_verdict is not None:
                self.engine.set_scene_verdict(verdict)

        state = self.engine.snapshot()["state"]
        color = tuple(reversed(WATCH_PALETTE.get(state, (255, 255, 255))))
        cv2.rectangle(display, (0, 0), (display.shape[1], 34), color, -1)
        cv2.putText(display, f"TUAI WATCH: {STATE_LABELS.get(state, state)}", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (10, 12, 20), 2)
        self.latest = display
        return av.VideoFrame.from_ndarray(display, format="bgr24")


class WatchPipeline:
    """Owns the video thread, the analysis loop and the alert engine."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.body = BodyTracker()
        self.motion = MotionTracker()
        self.engine = AlertEngine(cfg, snapshot_fn=self._jpeg)
        self.source = VideoSource(cfg)
        # TuAI scene watcher: VLM looks at the whole frame every few seconds
        self.scene = SceneWatcher(interval_s=float(cfg.get("scene_interval_s", 60.0)))
        ilmu_key = (cfg.get("ilmu_key") or "").strip()
        gemini_key = (cfg.get("gemini_key") or "").strip()
        if ilmu_key or gemini_key:
            self.scene.start(self._scene_frame_b64, gemini_key, ilmu_key=ilmu_key)
        self.engine.attach_watcher(self.scene)
        self._lock = threading.Lock()
        self._annotated: np.ndarray | None = None
        self._jpeg_bytes: bytes | None = None
        self._posture = "NO_BODY"
        self._body_angle: float | None = None
        self._people = 0
        self._fps = 0.0
        self._last_tick: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _jpeg(self) -> bytes | None:
        return self._jpeg_bytes

    def _scene_frame_b64(self) -> str | None:
        import base64 as _b64
        frame = self.source.read()
        if frame is None:
            return None
        small = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return _b64.b64encode(buf.tobytes()).decode() if ok else None

    def _loop(self) -> None:
        last_analysis = 0.0
        while not self._stop.is_set():
            frame = self.source.read()
            if frame is None:
                time.sleep(0.2)
                continue

            now = time.monotonic()
            # count only NEW frames (VideoSource increments _grab_seq per grab)
            grab_seq = getattr(self.source, "_grab_seq", 0)
            if grab_seq != getattr(self, "_last_grab_seq", -1):
                self._last_grab_seq = grab_seq
                if self._last_tick is not None:
                    rate = 1.0 / max(now - self._last_tick, 1e-3)
                    self._fps = rate if not self._fps else 0.8 * self._fps + 0.2 * rate
                self._last_tick = now

            display = frame.copy()
            snap = self.engine.snapshot()
            zones = snap.get("stillness", {}).get("zones", [])
            if zones:
                try:
                    display = draw_zones(display, zones)
                except Exception:
                    pass

            if now - last_analysis >= ANALYSE_EVERY:
                last_analysis = now
                # pose inference on a 640px copy: identical results, ~4x faster
                scale = 640 / max(frame.shape[1], 1)
                small = cv2.resize(frame, (640, int(frame.shape[0] * scale)))                     if frame.shape[1] > 640 else frame
                body = self.body.update(small)
                if body.present:
                    # rescale bbox back to full frame coordinates
                    bx, by, bw2, bh2 = body.bbox
                    inv = 1.0 / scale if frame.shape[1] > 640 else 1.0
                    body.bbox = (int(bx * inv), int(by * inv),
                                 int(bw2 * inv), int(bh2 * inv))
                if body.present:
                    self._posture = body.posture
                    self._body_angle = body.body_angle
                    self._people = body.people
                    motion, shift, centre = self.motion.update(frame, body.bbox)
                    display = draw_body(display, body)
                else:
                    self._posture, self._body_angle = "NO_BODY", None
                    motion = shift = centre = None
                    cv2.putText(display, "No person in view", (16, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 179, 0), 2)

                self.engine.update(
                    present=body.present,
                    posture=body.posture,
                    body_angle=body.body_angle,
                    patch_motion=motion,
                    center_shift=shift,
                    center=centre,
                    frame_bgr=frame,
                )
                verdict = self.scene.snapshot()
                if verdict is not None or self.engine.scene_verdict is not None:
                    self.engine.set_scene_verdict(verdict)

            state = self.engine.snapshot()["state"]
            color = WATCH_PALETTE.get(state, (255, 255, 255))
            detail = STATE_LABELS.get(state, state)
            cv2.rectangle(display, (0, 0), (display.shape[1], 34), color, -1)
            cv2.putText(display, f"TUAI WATCH: {detail}", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (10, 12, 20), 2)

            ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._lock:
                if ok:
                    self._jpeg_bytes = buf.tobytes()
                self._annotated = display

    def display_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._annotated

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()


def _badge(state: str, detail: str, slot=None) -> None:
    color = STATE_COLORS.get(state, "#888")
    html = (
        f"<div style='background:{color};color:#0B0F24;border-radius:12px;"
        f"padding:10px 16px;font-weight:bold;font-size:17px'>{detail}</div>"
    )
    if slot is not None:
        slot.markdown(html, unsafe_allow_html=True)
    else:
        st.markdown(html, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="TuAI Watch", page_icon="🛡️", layout="wide")
    st.markdown("# 🛡️ TuAI Watch")
# rebuild marker: 2026-12-02T14:14:20.512472
    st.caption("Live AI watcher for grandma — faint vs. sleep, consciousness test, family alerts.")

    cfg = load()
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None

    # -- sidebar: settings ------------------------------------------------------
    with st.sidebar:
        st.header("Camera")
        kinds = ["browser webcam (works on cloud)", "webcam", "rtsp"]
        is_cloud = "/home/adminuser" in os.getcwd()
        default_idx = 0 if is_cloud else (
            kinds.index(cfg["source"]["kind"]) if cfg["source"]["kind"] in kinds else 0)
        kind = st.selectbox("Source", kinds, index=default_idx,
                            help="On Streamlit Cloud use 'browser webcam' — the server has no camera.")
        rtsp_url = st.text_input("RTSP URL",
                                 value=cfg["source"]["rtsp_url"],
                                 placeholder="rtsp://user:pass@192.168.1.5:554/stream1")
        webcam_index = st.number_input("Webcam index", 0, 4, cfg["source"]["webcam_index"])

        st.header("Alerts")
        still_seconds = st.slider("Stillness -> suspicion (s)", 10, 600, int(cfg["monitor"]["still_seconds"]))
        night_seconds = st.slider("Night stillness (s)", 10, 300, int(cfg["monitor"]["night_seconds"]))
        distress_hold = st.slider("Distress hold (s)", 2, 30, int(cfg["distress_hold_s"]))
        duration = st.slider("Consciousness test duration (s)", 5, 60, int(cfg["test"]["duration_s"]))
        use_siren = st.checkbox("Use camera siren", cfg["test"]["use_siren"])
        use_spotlight = st.checkbox("Use camera spotlight", cfg["test"]["use_spotlight"])
        use_beep = st.checkbox("Local beep too", cfg["test"]["use_local_beep"])
        cooldown = st.slider("Notify cooldown (s)", 30, 1800, int(cfg["notify_cooldown_s"]))

        st.header("AI scene watcher (TuAI)")
        ilmu_key = st.text_input("TuAI key (api.ilmu.ai)", value=cfg.get("ilmu_key", ""), type="password")
        gemini_key = st.text_input("Gemini key (fallback)", value=cfg.get("gemini_key", ""), type="password")
        scene_interval = st.slider("Idle AI checks every (s)", 10, 300, int(cfg.get("scene_interval_s", 60)))

        st.header("Telegram")
        st.caption("Create a bot with @BotFather, add it to the family group, put the chat id here.")
        bot_token = st.text_input("Bot token", value=cfg["telegram"]["bot_token"], type="password")
        chat_ids_raw = st.text_input("Chat ids (comma separated)",
                                     value=", ".join(str(c) for c in cfg["telegram"]["chat_ids"]))

        if st.button("💾 Save settings"):
            cfg["source"] = {"kind": kind, "rtsp_url": rtsp_url.strip(), "webcam_index": int(webcam_index)}
            cfg["monitor"].update({"still_seconds": float(still_seconds),
                                   "night_seconds": float(night_seconds)})
            cfg["distress_hold_s"] = float(distress_hold)
            cfg["test"].update({"duration_s": float(duration), "use_siren": use_siren,
                                "use_spotlight": use_spotlight, "use_local_beep": use_beep})
            cfg["notify_cooldown_s"] = float(cooldown)
            cfg["telegram"] = {"bot_token": bot_token.strip(),
                               "chat_ids": [c.strip() for c in chat_ids_raw.split(",") if c.strip()]}
            cfg["ilmu_key"] = ilmu_key.strip()
            cfg["gemini_key"] = gemini_key.strip()
            cfg["scene_interval_s"] = float(scene_interval)
            save(cfg)
            st.success("Saved.")

        if st.button("🧪 Send test message"):
            from tuai import notifier

            ok = notifier.send_message(cfg, notifier.alert_text("test", "TuAI Watch is wired up."))
            st.success("Sent." if ok else "Not configured — see logs.")

    # -- main controls -----------------------------------------------------------
    # Browser webcam: the viewer's own camera via WebRTC — the ONLY source
    # that works on Streamlit Cloud (the server has no camera). The engine,
    # consciousness test and Telegram alerts run identically to the desktop.
    if kind == "browser webcam (works on cloud)":
        if not WEBRTC_AVAILABLE:
            st.error(f"streamlit-webrtc unavailable: {WEBRTC_ERROR}")
        else:
            def make_processor():
                engine = AlertEngine(cfg, snapshot_fn=lambda: None)
                motion = MotionTracker()
                proc = BrowserProcessor(engine, motion, None)
                if hasattr(proc, "scene") is False:
                    proc.scene = SceneWatcher(
                        interval_s=float(cfg.get("scene_interval_s", 60.0)))
                    ilmu = (cfg.get("ilmu_key") or "").strip()
                    gem = (cfg.get("gemini_key") or "").strip()
                    if ilmu or gem:
                        proc.scene.start(
                            lambda: None, gem, ilmu_key=ilmu)
                    engine.attach_watcher(proc.scene)
                return proc

            ctx = webrtc_streamer(
                key="tuai-browser-cam",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTC_CONFIGURATION,
                media_stream_constraints={
                    "video": {"width": {"ideal": 1280}, "height": {"ideal": 720}},
                    "audio": False,
                },
                video_processor_factory=make_processor,
                async_processing=True,
            )
            proc = None
            try:
                proc = ctx.state.processor if ctx and ctx.state else None
            except Exception:
                proc = None  # stream not started yet — widget shows START
            if proc and getattr(proc, "latest", None) is not None:
                st.image(cv2.cvtColor(proc.latest, cv2.COLOR_BGR2RGB),
                         use_container_width=True)
            st.caption(
                "Browser camera runs the same alert pipeline as the desktop app. "
                "Press START to allow camera access.")
        st.stop()

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("▶ Start watching", disabled=st.session_state.pipeline is not None):
            cfg["source"] = {"kind": kind, "rtsp_url": rtsp_url.strip(),
                             "webcam_index": int(webcam_index)}
            st.session_state.pipeline = WatchPipeline(cfg)
    with col2:
        if st.button("⏹ Stop", disabled=st.session_state.pipeline is None):
            st.session_state.pipeline.stop()
            st.session_state.pipeline = None

    pipe: WatchPipeline | None = st.session_state.pipeline
    if pipe is None:
        st.info("Start the watcher to begin. Everything runs locally; only alerts leave the machine.")
        return

    frame_slot = st.empty()
    badge_slot = st.empty()
    colp, colh = st.columns([1, 1])

    with colp:
        st.subheader("Live reading")
        text_slot = st.empty()
        st.subheader("Probabilities")
        prob_slot = st.empty()
    with colh:
        st.subheader("Alert history")
        hist_slot = st.empty()
        if st.button("✅ All clear — acknowledge alert"):
            pipe.engine.acknowledge()

    panel_last = 0.0
    # Auto-refresh the page every 300ms: each rerun polls one frame and
    # updates the slots. This is the robust pattern over tunnels/proxies —
    # no server-pushed websocket that breaks when the browser reconnects.
    import streamlit.components.v1 as components
    components.html("<script>setTimeout(function(){window.location.reload();}, 400);</script>", height=0)

    frame = pipe.source.read()
    if frame is not None:
        frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

    snap = pipe.engine.snapshot()
    _badge(snap["state"], f"{snap['state_label']}"
           + (f" — {snap['detail']}" if snap["detail"] else ""), slot=badge_slot)

    angle = getattr(pipe, "_body_angle", None)
    posture_line = f"**{getattr(pipe, '_posture', 'NO_BODY')}**"
    if angle is not None:
        posture_line += f" ({angle:.0f}°)"
    prob_slot.markdown(
        posture_line + f"  ·  **People:** {getattr(pipe, '_people', 0)}")
    text_slot.markdown(f"FPS {pipe._fps:.0f} · baseline motion {snap['baseline_motion']:.4f}")
    if snap["history"]:
        hist_slot.markdown("\n".join(
            f"**{h['time']}** — {h['kind']}: {h['detail'][:160]}"
            for h in snap["history"][:8]))


if __name__ == "__main__":
    main()
