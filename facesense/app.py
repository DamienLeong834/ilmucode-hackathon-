"""FaceSense — a local facial-expression demo built with Streamlit.

Run it with:  streamlit run facesense/app.py

Live mode streams the camera of the device showing the page (phone or laptop)
through WebRTC, so a phone uses its own camera. Snapshot and upload modes accept
browser input. Every frame is analysed on this machine and nothing is written to
disk or sent anywhere.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

# Keep the flat imports below working no matter where Streamlit is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_model import ExpressionAI
from detector import FaceDetector, assess_quality
from expression import (
    CLASSES,
    CONFIG,
    blend_tier_b,
    calibration_stats,
    classify,
    fuse_ai,
    tier_b_probabilities,
)
from monitor import (
    ALERT,
    MOVING,
    NO_FACE,
    OFF,
    STILL_OUTSIDE,
    STILL_REST,
    MotionTracker,
    StillnessMonitor,
    Zone,
    zone_rows,
    zones_from_rows,
)
from utils import (
    COLORS_HEX,
    FpsMeter,
    PainAlert,
    Smoother,
    beep_wav,
    decode_image,
    draw_overlay,
    draw_zones,
)

try:  # the live camera is optional at runtime, required in practice
    import av
    from streamlit_webrtc import (
        RTCConfiguration,
        VideoProcessorBase,
        WebRtcMode,
        webrtc_streamer,
    )

    WEBRTC_AVAILABLE = True
    WEBRTC_ERROR = ""
except Exception as exc:  # missing package or broken native wheel
    WEBRTC_AVAILABLE = False
    WEBRTC_ERROR = str(exc)

TIER_B_ENABLED = os.getenv("FACESENSE_TIER_B", "0") == "1"
AI_ENABLED = os.getenv("FACESENSE_AI", "1") != "0"
PANEL_INTERVAL_S = 0.4  # how often the text panel refreshes (tiny updates)
ANALYSE_EVERY_N_FRAMES = 2  # video keeps full frame rate, the model runs at half
CALIBRATION_FRAMES = 20  # ~2 s of analysed frames for the neutral baseline

# MediaPipe is fast but not documented as thread-safe; the video thread and the
# script thread never run the model at the same time.
DETECT_LOCK = threading.Lock()

# A single STUN server lets ICE work across networks; on the same Wi-Fi the
# direct host candidates are enough even without internet.
RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


st.set_page_config(page_title="FaceSense", page_icon="🙂", layout="wide")

st.markdown(
    """
    <style>
    .fs-badge { padding: 20px 22px; border-radius: 16px; color: #fff; text-align: center;
                box-shadow: 0 6px 20px rgba(0,0,0,.18); margin-bottom: 12px; }
    .fs-badge .label { font-size: .78rem; letter-spacing: .16em; opacity: .9; }
    .fs-badge .name { font-size: 2.4rem; font-weight: 800; line-height: 1.15; }
    .fs-badge .conf { font-size: 1.25rem; font-weight: 600; opacity: .95; }
    .fs-alert { animation: fs-flash .7s linear infinite; background: #7f1d1d; color: #fff;
                padding: 12px 16px; border-radius: 10px; font-weight: 700;
                text-align: center; margin: 8px 0; }
    @keyframes fs-flash { 0%, 100% { opacity: 1; } 50% { opacity: .35; } }
    /* The rerun spinner blinks on every live refresh; hide it so the page is still. */
    [data-testid="stStatusWidget"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading face landmark model…")
def load_detector() -> FaceDetector:
    """One detector per server process; model start-up is the slow part."""
    return FaceDetector()


@st.cache_resource(show_spinner="Loading expression model…")
def load_ai() -> ExpressionAI:
    """The bundled FER+ CNN, loaded once per server process."""
    return ExpressionAI()


def _session(key: str, factory):
    if key not in st.session_state:
        st.session_state[key] = factory()
    return st.session_state[key]


def badge_html(label: str, confidence: float) -> str:
    """Colour-coded result badge."""
    colour = COLORS_HEX.get(label, COLORS_HEX["UNCERTAIN"])
    return (
        f'<div class="fs-badge" style="background:{colour}">'
        '<div class="label">DOMINANT EXPRESSION</div>'
        f'<div class="name">{label}</div>'
        f'<div class="conf">{confidence * 100:.0f}% confidence</div>'
        "</div>"
    )


def formatted_probabilities(probabilities: dict[str, float]) -> str:
    """One line per class with a colour dot, percentage and bar."""
    rows = []
    for name in CLASSES:
        value = probabilities.get(name, 0.0)
        rows.append(
            f'<div style="display:flex;justify-content:space-between;font-size:.85rem">'
            f'<span><span style="color:{COLORS_HEX[name]}">●</span> {name}</span>'
            f"<span>{value * 100:.0f}%</span></div>"
        )
        rows.append(
            '<div style="height:7px;border-radius:4px;background:#e5e7eb;margin:2px 0 10px">'
            f'<div style="height:7px;width:{max(value, 0) * 100:.1f}%;border-radius:4px;'
            f'background:{COLORS_HEX[name]}"></div></div>'
        )
    return "".join(rows)


def score_face(frame, geom, baseline=None, spread=None):
    """Classify one face, then fuse the learned FER+ model's opinion.

    Falls back to the blendshape score when the model is disabled or missing,
    so the app keeps working without onnxruntime.
    """
    result = classify(geom, baseline, spread)
    if not AI_ENABLED:
        return result
    ai = load_ai()
    if not ai.available:
        return result
    raw = ai.predict_frame(frame, geom)
    return fuse_ai(result, raw) if raw else result


def analyse_frame(frame) -> tuple:
    """Stage 1 + stage 2 (+ learned model, + optional Tier B) for one BGR frame.

    Returns (geometry or None, result or None, processing seconds).
    """
    detector = load_detector()
    baseline = st.session_state.get("neutral_baseline")
    spread = st.session_state.get("neutral_spread")
    started = time.perf_counter()
    with DETECT_LOCK:
        geom = detector.detect(frame)
    result = None
    if geom is not None:
        result = score_face(frame, geom, baseline, spread)
        if TIER_B_ENABLED:
            model_probs = tier_b_probabilities(frame, geom.bbox)
            if model_probs:
                result = blend_tier_b(result, model_probs)
    return geom, result, time.perf_counter() - started


# ------------------------------------------------------------ live camera core
class LiveConfig:
    """Settings shared between one script run and the WebRTC video thread.

    The video processor runs on its own thread and cannot read ``st.session_state``,
    so this small object carries the controls in and the calibration status out.
    """

    def __init__(self) -> None:
        self.alert_mode = False
        self.show_points = True
        self.calibrating = False
        self.reset_calibration = False
        self.baseline: dict[str, float] | None = None
        self.baseline_spread: dict[str, float] | None = None
        self.calibration_progress = 0
        # Set by the video-processor factory when the browser starts streaming, so
        # the timer-driven panel can find it without waiting for a full rerun.
        self.processor = None
        # Safety monitor wiring, refreshed each script run from the sidebar.
        self.ai: ExpressionAI | None = None
        self.monitor: StillnessMonitor | None = None
        self.zones: list[Zone] = []
        self.show_zones = True


class LiveProcessor(VideoProcessorBase):
    """Annotate browser-camera frames and publish the latest reading."""

    def __init__(self, config: LiveConfig, detector: FaceDetector) -> None:
        self._config = config
        self._detector = detector
        self._lock = threading.Lock()
        self._smoother = Smoother(CONFIG["smoothing_frames"])
        self._alert = PainAlert()
        self._frames = 0
        self._calibration_samples: list[dict[str, float]] = []
        self._last_tick: float | None = None
        self._geom = None
        self._motion = MotionTracker()
        # Analysis stride adapts to the device: a slow phone analyses fewer frames.
        self._stride = ANALYSE_EVERY_N_FRAMES

        self.label = "UNCERTAIN"
        self.confidence = 0.0
        self.probabilities: dict[str, float] = {}
        self.has_face = False
        self.n_faces = 0
        self.warnings: list[str] = []
        self.elapsed = 0.0
        self.fps = 0.0
        self.alert_seq = 0
        self.last_frame_at = 0.0

    # -- video thread ----------------------------------------------------------
    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        config = self._config
        self._frames += 1
        self.last_frame_at = time.monotonic()

        if config.reset_calibration:
            config.reset_calibration = False
            config.baseline = None
            config.baseline_spread = None
            config.calibration_progress = 0
            self._calibration_samples = []

        if self._frames % self._stride == 1:
            self._analyse(image)

        geom = self._geom
        canvas = image
        if config.show_zones and config.zones:
            canvas = draw_zones(canvas, config.zones)
        if geom is not None:
            canvas = draw_overlay(canvas, geom, self.label, self.confidence, config.show_points)
        output = av.VideoFrame.from_ndarray(canvas, format="bgr24")
        # Keep the stream's clock when there is one; some sources deliver frames
        # without a time base, and assigning None raises.
        if frame.time_base is not None:
            output.time_base = frame.time_base
            output.pts = frame.pts
        return output

    def _analyse(self, image) -> None:
        config = self._config
        started = time.perf_counter()
        with DETECT_LOCK:
            geom = self._detector.detect(image)
        elapsed = time.perf_counter() - started
        # Keep the stream smooth on slow devices: fewer analyses, same video rate.
        self._stride = 2 if elapsed <= 0.030 else 3 if elapsed <= 0.060 else 4

        now = time.monotonic()
        if self._last_tick is not None:
            rate = 1.0 / max(now - self._last_tick, 1e-6)
            self.fps = rate if not self.fps else 0.8 * self.fps + 0.2 * rate
        self._last_tick = now

        # Movement is measured on the same analysed frames as the expression, so
        # the stillness timer only advances while the face is actually visible.
        motion = motion_shift = None
        centre = None
        if geom is not None:
            motion, motion_shift, centre = self._motion.update(image, geom.bbox)
        else:
            self._motion.reset()

        if config.monitor is not None:
            config.monitor.update(
                present=geom is not None,
                patch_motion=motion,
                center_shift=motion_shift,
                center=centre,
                now=now,
                clock=datetime.now(),
            )

        triggered = False
        if geom is None:
            self._smoother.reset()
            self._alert.reset()
            label, confidence, result = "UNCERTAIN", 0.0, None
        else:
            result = score_face(image, geom, config.baseline, config.baseline_spread)
            label, confidence = self._smoother.update(
                result.label, result.confidence, result.probabilities
            )
            if config.alert_mode and self._alert.update(label, confidence):
                triggered = True

        if config.calibrating:
            if geom is not None and geom.blendshapes:
                self._calibration_samples.append(geom.blendshapes)
                config.calibration_progress = len(self._calibration_samples)
                if len(self._calibration_samples) >= CALIBRATION_FRAMES:
                    config.baseline, config.baseline_spread = calibration_stats(
                        self._calibration_samples
                    )
                    config.calibrating = False
                    config.calibration_progress = 0
                    self._calibration_samples = []
                else:
                    config.baseline = None  # classify against the default while sampling
                    config.baseline_spread = None
            else:
                config.calibrating = False
                config.calibration_progress = 0
                self._calibration_samples = []

        with self._lock:
            self._geom = geom
            self.label = label
            self.confidence = confidence
            self.has_face = geom is not None
            self.n_faces = geom.n_faces if geom is not None else 0
            self.elapsed = elapsed
            self.probabilities = dict(result.probabilities) if result else {}
            self.warnings = assess_quality(image, geom.bbox)["warnings"] if geom is not None else []
            if triggered:
                self.alert_seq += 1

    # -- script thread ---------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "label": self.label,
                "confidence": self.confidence,
                "probabilities": dict(self.probabilities),
                "has_face": self.has_face,
                "n_faces": self.n_faces,
                "warnings": list(self.warnings),
                "elapsed": self.elapsed,
                "fps": self.fps,
                "alert_seq": self.alert_seq,
                "alert_active": self._alert.active,
                "active": (time.monotonic() - self.last_frame_at) < 1.5,
            }


def render_result_panel(
    geom,
    result,
    frame,
    label: str,
    confidence: float,
    fps: float,
    elapsed: float,
    mode: str,
    show_debug: bool = True,
    smoothing_count: int | None = None,
    alert_state: tuple[bool, bool, bool] = (False, False, False),
) -> None:
    """Badge, confidence, metrics, warnings, probabilities and optional debug.

    ``alert_state`` is (enabled, currently_sustained, triggered_this_frame).
    """
    alert_enabled, alert_active, alert_triggered = alert_state
    st.subheader("Result")
    if geom is None:
        st.warning(
            "No face detected. Move closer, face the camera and add light — "
            "or check that the photo contains a visible face."
        )
        return

    st.markdown(badge_html(label, confidence), unsafe_allow_html=True)
    st.progress(min(max(confidence, 0.0), 1.0), text=f"Confidence {confidence * 100:.0f}%")
    if confidence < CONFIG["uncertain_below"]:
        st.caption("Below 35% confidence — the label is reported as UNCERTAIN rather than guessed.")

    metric_fps, metric_faces, metric_latency = st.columns(3)
    metric_fps.metric("FPS", f"{fps:.0f}")
    metric_faces.metric("Faces", geom.n_faces)
    metric_latency.metric("Latency", f"{elapsed * 1000:.0f} ms")

    for message in assess_quality(frame, geom.bbox)["warnings"]:
        st.warning(message)
    if load_detector().backend != "mediapipe":
        st.error(
            "MediaPipe is not available, so expressions cannot be read. "
            "Only the face box is shown."
        )

    if alert_enabled and (alert_triggered or alert_active):
        st.markdown(
            '<div class="fs-alert">⚠️ Sustained PAIN detected — alert mode</div>',
            unsafe_allow_html=True,
        )
    if alert_triggered:
        st.audio(beep_wav(), format="audio/wav", autoplay=True)

    st.markdown("##### Class probabilities")
    st.markdown(formatted_probabilities(result.probabilities), unsafe_allow_html=True)
    if mode == "Upload image":
        st.caption("Single image — no temporal smoothing applied.")
    elif smoothing_count is not None:
        st.caption(
            f"Smoothed over {smoothing_count}/{CONFIG['smoothing_frames']} frames; bars show the "
            "latest frame. FPS is the live capture rate."
        )

    st.caption(
        "The stillness safety monitor needs live video — a single image has no movement "
        "history."
    )

    if show_debug:
        with st.expander("Debug: landmark features", expanded=False):
            quality = assess_quality(frame, geom.bbox)
            st.json(
                {
                    "backend": load_detector().backend,
                    "landmark_model": load_detector().landmark_model,
                    "expression_model": load_ai().describe(),
                    "neutral_baseline": (
                        "calibrated" if st.session_state.get("neutral_baseline") else "default"
                    ),
                    "faces_found": geom.n_faces,
                    "bbox_xywh": geom.bbox,
                    "sharpness": round(quality["sharpness"], 1),
                    "brightness": round(quality["brightness"], 1),
                }
            )
            st.json({key: round(value, 4) for key, value in result.features.items()})
            if result.ai:
                st.caption("Learned model (FER+), eight classes:")
                st.json({name: round(value, 3) for name, value in result.ai.items()})
            st.caption(
                "Features are in inter-ocular units. Ramps and weights for these raw "
                "values live in the CONFIG block of facesense/expression.py."
            )


MONITOR_COLORS = {
    MOVING: "#2563eb",
    STILL_REST: "#28b45e",
    STILL_OUTSIDE: "#ea9e0b",
    ALERT: "#ef4444",
    NO_FACE: "#828282",
    OFF: "#828282",
}


def _mmss(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    return f"{seconds // 60}:{seconds % 60:02d}"


def render_monitor_panel(reading: dict) -> None:
    """Status, context sentence and alert for the stillness monitor."""
    st.markdown("##### Safety monitor · stillness")
    colour = MONITOR_COLORS.get(reading["state"], "#828282")
    zone = reading["zone"] or "no rest zone"
    phase = "night" if reading["night"] else "day"
    st.markdown(
        f'<div style="border-left:6px solid {colour};padding:8px 12px;'
        f'background:rgba(127,127,127,.10);border-radius:8px">'
        f'<div style="font-weight:700;color:{colour}">{reading["label"]}</div>'
        f'<div style="font-size:.85rem">zone: {zone} · {reading["clock"]} ({phase})</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(reading["context"])

    if reading["alert"]:
        st.markdown(
            '<div class="fs-alert">🚨 Fully still outside a rest zone — check on the person</div>',
            unsafe_allow_html=True,
        )
        if reading["alert_seq"] != st.session_state.get("played_monitor_seq"):
            st.session_state["played_monitor_seq"] = reading["alert_seq"]
            st.audio(beep_wav(duration_ms=400, frequency=520.0), format="audio/wav", autoplay=True)
    if reading["state"] in (STILL_OUTSIDE, ALERT):
        ratio = min(reading["still_for"] / max(reading["threshold"], 1.0), 1.0)
        st.progress(
            ratio,
            text=f"{_mmss(reading['still_for'])} still · alert at {_mmss(reading['threshold'])}",
        )
    elif reading["state"] == STILL_REST:
        st.caption(f"Still for {_mmss(reading['still_for'])} — rest zone, so this is normal.")


@st.fragment(run_every=PANEL_INTERVAL_S)
def live_result_panel() -> None:
    """Refresh only the text panel. The video itself is streamed by WebRTC, so
    nothing is re-sent through Streamlit on every frame."""
    config = st.session_state.get("live_config")
    processor = getattr(config, "processor", None)
    st.subheader("Result")
    if processor is None:
        st.info("Press **START** in the video box above to allow camera access.")
        return

    reading = processor.snapshot()
    if not reading["active"]:
        st.info(
            "No video arriving — press **START** in the video box above and allow "
            "camera access when the browser asks."
        )
        return
    monitor = st.session_state.get("monitor")
    if monitor is not None:
        render_monitor_panel(monitor.snapshot())

    if not reading["has_face"]:
        st.markdown(badge_html("UNCERTAIN", 0.0), unsafe_allow_html=True)
        st.caption(
            "No face in view — centre your face in the picture, face the light and "
            "hold the phone steady."
        )
        return

    st.markdown(badge_html(reading["label"], reading["confidence"]), unsafe_allow_html=True)
    st.progress(
        min(max(reading["confidence"], 0.0), 1.0),
        text=f"Confidence {reading['confidence'] * 100:.0f}%",
    )

    metric_rate, metric_faces, metric_latency = st.columns(3)
    metric_rate.metric("Readings/s", f"{reading['fps']:.0f}")
    metric_faces.metric("Faces", reading["n_faces"])
    metric_latency.metric("Latency", f"{reading['elapsed'] * 1000:.0f} ms")

    for message in reading["warnings"]:
        st.caption(f"⚠️ {message}")

    if reading["alert_seq"] and reading["alert_seq"] != st.session_state.get("played_alert_seq"):
        st.session_state["played_alert_seq"] = reading["alert_seq"]
        st.audio(beep_wav(), format="audio/wav", autoplay=True)
    if reading["alert_active"]:
        st.markdown(
            '<div class="fs-alert">⚠️ Sustained PAIN detected — alert mode</div>',
            unsafe_allow_html=True,
        )

    st.markdown("##### Class probabilities")
    st.markdown(formatted_probabilities(reading["probabilities"]), unsafe_allow_html=True)
    st.caption("Smoothed over the last 8 readings. Bars show the latest reading.")


detector = load_detector()
if detector.backend == "unavailable":
    st.error(f"Face detection could not start. {detector.init_error}")
    st.stop()

live_config = _session("live_config", LiveConfig)
monitor = _session("monitor", StillnessMonitor)
if "zones" not in st.session_state:
    st.session_state["zones"] = [Zone("Bed", 0.0, 0.38, 1.0, 0.62, True)]
zones: list[Zone] = st.session_state["zones"]


def start_live_processor() -> LiveProcessor:
    """Factory the WebRTC session calls when the browser starts the camera."""
    processor = LiveProcessor(live_config, detector)
    live_config.processor = processor
    return processor


smoother = _session("smoother", lambda: Smoother(CONFIG["smoothing_frames"]))
pain_alert = _session("pain_alert", PainAlert)

# ---------------------------------------------------------------- page header
st.title("FaceSense")
st.caption(
    "Facial-expression demo · NEUTRAL / ANGRY / PAIN / UNCOMFORTABLE · "
    "learned FER+ model + blendshapes · stillness safety monitor · runs fully offline"
)
st.markdown(
    "> ⚠️ **Not a medical device.** Pain and discomfort are heuristic estimates from face "
    "landmarks, not clinical measurements. Frames are processed in memory, never saved "
    "or uploaded. For demo purposes only."
)

with st.expander("How it works", expanded=False):
    st.markdown(
        """
**Stage 1 — face detection + landmarks.** MediaPipe FaceMesh finds the largest face and
returns 468 landmarks; OpenCV's Haar cascade is the fallback (box only).

**Stage 2 — classification.** MediaPipe's FaceLandmarker also returns 52 blendshape
scores (browDown, eyeSquint, eyeBlink, jawOpen, noseSneer, mouthFrown, mouthPress,
mouthStretch, ...) from a neural model trained on tens of thousands of faces.
FaceSense reads the expression-relevant ones, subtracts a neutral baseline and
applies transparent weights into NEUTRAL / ANGRY / PAIN / UNCOMFORTABLE plus a
confidence. If only FaceMesh landmarks are available, the same idea runs on geometric
ratios instead. Every threshold is in one `CONFIG` block in `expression.py`.

**Calibrate once for your face.** Neutral faces differ a lot between people, so the
baseline can be learned in about two seconds: **Calibrate neutral (2s)** in live mode,
or **Set neutral from this frame** on a photo. Every score is then measured relative to
*your* relaxed face. Nothing is trained on a dataset, uploaded or stored.

**Noise handling.** Calibration also measures how much each blendshape jitters on your
face, and every threshold is raised above that noise, so a shaky phone camera cannot
trigger a label on its own. A class must also be backed by more than one strong cue,
and a clear smile or a talking jaw is never reported as pain or anger.

**Learned expression model (on by default).** `models/emotion-ferplus-8.onnx` is the
FER+ CNN from the ONNX Model Zoo, trained on crowd-labelled faces. It runs locally
through onnxruntime on an eye-aligned 64×64 crop and contributes a second, learned
opinion (45% when it is decisive) that is fused with the blendshape score. It has no
pain class, so its pain vote is capped — PAIN still needs grimace evidence. Disable it
with `FACESENSE_AI=0`.

**Safety monitor (live mode).** "Not moving" is not "in trouble", so the monitor uses
context instead of a bare motion threshold: mark the **rest zones** (bed, sofa) on the
video and stillness there never alerts. Outside every rest zone, a completely still face
— both pixel change in the face patch and face-centre drift below threshold — alerts
after 30 minutes by default (15 at night, 22:00–07:00). Movement, a zone change, a lost
face or a dropped video stream reset or pause the timer, so unseen time never counts.

Plain-language rules:
- **ANGRY** — brows pulled down and together (inner brow tucked toward the eye),
  narrowed eyes, pressed lips.
- **PAIN** — eyes squeezed shut, nose wrinkled (shorter + wider), mouth open in a
  grimace.
- **UNCOMFORTABLE** — inner brows raised, mouth corners pulled down, tight lips.
- **NEUTRAL** — none of those signals are strong. Under 35% confidence the UI says
  **UNCERTAIN** instead of guessing.

**Tier B (optional).** With `FACESENSE_TIER_B=1` and `deepface` installed, a pretrained
7-class emotion model is blended in at 30% weight: angry → ANGRY, and fear/sad/disgust
are re-mapped as weak proxies for PAIN/UNCOMFORTABLE. That is a proxy, not pain
detection, so it stays off by default.

**Live camera mode.** The camera of the device showing the page — the phone's own
camera, or this laptop's — is streamed to the server with WebRTC and drawn back
annotated. That means a phone works without OpenCV seeing a camera on this machine.
The model runs on every second frame; the video itself keeps full frame rate.

**Known limitations.** Frontal, well-lit faces only; glasses, hands, masks, strong head
angle and heavy shadows degrade accuracy. Absolute thresholds cannot fit every face
shape perfectly. The Haar fallback cannot read expressions at all and reports
UNCERTAIN.
"""
    )
    if TIER_B_ENABLED:
        st.warning("Tier B model blend is enabled (FACESENSE_TIER_B=1).")
    else:
        st.caption("Tier B model blend is disabled — Tier A heuristics only.")

# ------------------------------------------------------------------- controls
with st.sidebar:
    st.header("Controls")
    mode = st.radio("Frame source", ("Live camera", "Camera snapshot", "Upload image"))
    alert_mode = st.checkbox(
        "Alert mode",
        help="Beep and show a flashing banner when PAIN holds above 70% for 5 readings "
        "(live camera only).",
        disabled=mode != "Live camera",
    )
    show_points = st.checkbox("Draw key landmarks", value=True)
    if mode == "Live camera":
        live_config.alert_mode = alert_mode
        live_config.show_points = show_points
    if st.button("Reset smoothing"):
        smoother.reset()
        pain_alert.reset()
        live_config.reset_calibration = True
    st.divider()
    st.subheader("Calibration")
    calibrated = bool(live_config.baseline or st.session_state.get("neutral_baseline"))
    st.caption("Neutral baseline: " + ("calibrated" if calibrated else "default"))
    if mode == "Live camera":
        if st.button(
            "Calibrate neutral (2s)",
            help="Hold a relaxed, neutral face for about two seconds.",
        ):
            live_config.calibrating = True
            live_config.calibration_progress = 0
        if live_config.calibrating:
            st.caption(
                f"Calibrating: {live_config.calibration_progress}/{CALIBRATION_FRAMES} readings — "
                "hold a relaxed face."
            )
    if st.button("Reset calibration"):
        live_config.reset_calibration = True
        live_config.baseline = None
        live_config.baseline_spread = None
        st.session_state.pop("neutral_baseline", None)
        st.session_state.pop("neutral_spread", None)

    st.divider()
    st.subheader("Safety monitor")
    monitor_enabled = st.toggle(
        "Detect dangerous stillness",
        value=True,
        help="Alerts only when someone stays completely still outside a marked rest "
        "zone for a long time. Stillness in bed or on the sofa is normal.",
    )
    alert_minutes = st.number_input(
        "Alert after (min, fully still outside rest zones)",
        min_value=1,
        max_value=240,
        value=30,
        step=1,
    )
    night_minutes = st.number_input(
        "…at night (min)",
        min_value=1,
        max_value=240,
        value=15,
        step=1,
        help="A still body on the floor at night is more urgent, so the night delay is "
        "shorter. Night is 22:00–07:00.",
    )
    show_zones = st.checkbox("Show rest zones on the video", value=True)
    with st.expander("Rest zones (bed / sofa)", expanded=False):
        st.caption(
            "Rectangles in fractions of the frame: x, y = top-left corner, w, h = size. "
            "Green zones are normal places to rest. Everything else — floor, chair, "
            "hallway — is not a rest zone, so long stillness there can alert."
        )
        # Imported here on purpose: on Windows, importing pandas *before*
        # MediaPipe makes MediaPipe's native DLL fail to initialise, which would
        # silently downgrade the whole app to the Haar fallback. By this point
        # the detector exists, and the order is then safe.
        import pandas as pd

        edited = st.data_editor(
            pd.DataFrame(zone_rows(zones)),
            key="zone_editor",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Name", width="small"),
                "x": st.column_config.NumberColumn(
                    "x", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"
                ),
                "y": st.column_config.NumberColumn(
                    "y", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"
                ),
                "w": st.column_config.NumberColumn(
                    "w", min_value=0.02, max_value=1.0, step=0.01, format="%.2f"
                ),
                "h": st.column_config.NumberColumn(
                    "h", min_value=0.02, max_value=1.0, step=0.01, format="%.2f"
                ),
                "rest": st.column_config.CheckboxColumn("Rest zone"),
            },
        )
        edited_zones = zones_from_rows(edited.to_dict("records"))
        if edited_zones and edited_zones != zones:
            zones = edited_zones
            st.session_state["zones"] = zones
        centre = monitor.snapshot()["centre"]
        if st.button("Add a rest zone where the face is now", disabled=centre is None):
            cx, cy = centre
            zones = zones + [
                Zone(f"Zone {len(zones) + 1}", cx - 0.25, cy - 0.20, 0.50, 0.40, True)
            ]
            st.session_state["zones"] = zones
            st.rerun()
    action_reset, action_ack = st.columns(2)
    if action_reset.button("Reset timer", use_container_width=True, key="monitor_reset"):
        monitor.reset()
        st.session_state.pop("played_monitor_seq", None)
    if action_ack.button("Acknowledge", use_container_width=True, key="monitor_ack"):
        monitor.acknowledge()
    st.divider()
    if mode == "Live camera":
        st.caption(
            "The camera belongs to the device showing this page. Use the **STOP** "
            "button under the video to switch it off."
        )
    if detector.backend == "mediapipe":
        st.success(f"Landmarks: MediaPipe ({detector.landmark_model})")
    else:
        st.warning("Landmarks: OpenCV fallback (expressions unavailable)")
    expression_model = load_ai()
    if not AI_ENABLED:
        st.caption("Expression model disabled (FACESENSE_AI=0) — blendshapes only.")
    elif expression_model.available:
        st.success(f"Expression model: {expression_model.describe()}")
    else:
        st.warning(f"Expression model off — {expression_model.error}")
    st.caption(f"Smoothing window: {CONFIG['smoothing_frames']} frames")

    ca_file = Path(__file__).resolve().parent / "certs" / "facesense-ca.crt"
    if ca_file.exists():
        with st.expander("Phone camera over HTTPS"):
            st.caption(
                "Browsers only allow camera access on HTTPS. Install this certificate on "
                "the phone, then open https://192.168.1.246:8501 and allow the camera."
            )
            st.download_button(
                "Download certificate",
                ca_file.read_bytes(),
                file_name="facesense-ca.crt",
                mime="application/x-x509-ca-cert",
            )

# Apply the sidebar settings to the shared monitor, then hand it to the video thread.
zones = st.session_state.get("zones", zones)
monitor.configure(
    zones=zones,
    still_seconds=float(alert_minutes) * 60.0,
    night_seconds=float(night_minutes) * 60.0,
    enabled=monitor_enabled,
)
live_config.zones = zones
live_config.monitor = monitor
live_config.show_zones = show_zones
live_config.ai = load_ai()

# ------------------------------------------------------------------ live mode
if mode == "Live camera":
    left, right = st.columns([1.35, 1.0], gap="large")
    with left:
        st.subheader("Frame")
        if not WEBRTC_AVAILABLE:
            st.error(
                "The browser camera needs the `streamlit-webrtc` package, which failed to "
                f"load: {WEBRTC_ERROR}. Install it with "
                "`pip install streamlit-webrtc` and restart the app."
            )
        else:
            webrtc_streamer(
                key="facesense-camera",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTC_CONFIGURATION,
                media_stream_constraints={
                    "video": {"facingMode": "user", "width": 640, "height": 480},
                    "audio": False,
                },
                video_processor_factory=start_live_processor,
                async_processing=True,
            )
            st.caption(
                "Live camera · press START above to allow access, STOP to switch it off · "
                "frames are analysed on this machine and never saved."
            )
            if live_config.baseline:
                st.session_state["neutral_baseline"] = live_config.baseline
                st.session_state["neutral_spread"] = live_config.baseline_spread
    with right:
        live_result_panel()
    st.stop()

# A camera should not stay busy once another source is selected.
st.session_state.pop("played_alert_seq", None)

left, right = st.columns([1.35, 1.0], gap="large")

# --------------------------------------------------------------------- input
with left:
    st.subheader("Frame")
    frame = None
    if mode == "Camera snapshot":
        shot = st.camera_input(
            "Camera snapshot",
            help="Take one photo per reading. Take several to fill the smoothing window.",
        )
        if shot is not None:
            frame = decode_image(shot.getvalue())
    else:
        upload = st.file_uploader("Face image", type=["jpg", "jpeg", "png", "webp", "bmp"])
        if upload is not None:
            frame = decode_image(upload.getvalue())
            if frame is None:
                st.error("That file could not be decoded as an image.")
                st.stop()

    if frame is None:
        st.info(
            "No frame yet. Take a snapshot or upload a face photo — "
            "one face, roughly frontal, filling a good part of the frame."
        )
        st.stop()

# ------------------------------------------------------------------ pipeline
try:
    geom, result, elapsed = analyse_frame(frame)
    fps = _session("still_fps", FpsMeter).tick(elapsed)
except Exception as exc:  # a bad frame should never take the app down
    st.error(f"Could not process that frame: {exc}")
    st.stop()

frame_id = hashlib.sha1(frame.tobytes()).hexdigest()
is_new_frame = frame_id != st.session_state.get("frame_id")
st.session_state["frame_id"] = frame_id

# ------------------------------------------------- smoothing + alert state
if geom is None:
    smoother.reset()
    pain_alert.reset()
    display_label, display_confidence = "UNCERTAIN", 0.0
else:
    if mode == "Camera snapshot":
        if is_new_frame:
            smoother.update(result.label, result.confidence, result.probabilities)
        if len(smoother):
            display_label, display_confidence = smoother.current
        else:
            display_label, display_confidence = result.label, result.confidence
    else:
        # A single image has no temporal history, so smoothing does not apply.
        display_label, display_confidence = result.label, result.confidence

annotated = (
    draw_overlay(frame, geom, display_label, display_confidence, show_points=show_points)
    if geom is not None
    else frame
)

with left:
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    st.caption(
        "Box and landmarks are drawn for the largest face only. "
        "Nothing in this frame leaves your machine."
    )

with right:
    render_result_panel(
        geom,
        result,
        frame,
        display_label,
        display_confidence,
        fps,
        elapsed,
        mode,
        show_debug=True,
        smoothing_count=len(smoother) if mode == "Camera snapshot" else None,
    )

if geom is not None and geom.blendshapes:
    with st.sidebar:
        if st.button("Set neutral from this frame"):
            st.session_state["neutral_baseline"] = dict(geom.blendshapes)
            # One frame cannot measure jitter, so keep any previous spread.
            st.rerun()

st.divider()
st.caption(
    "FaceSense · heuristic expression estimates for a hackathon demo · "
    "not a medical device · no face data is stored or transmitted."
)
