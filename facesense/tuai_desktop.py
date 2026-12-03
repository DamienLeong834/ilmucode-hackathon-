"""TuAI Watch — native desktop app.

    python tuai_desktop.py

A single window: live camera feed with the AI state banner, controls, alert
history and settings. Same engine as the Streamlit version, no browser needed.
"""
from __future__ import annotations

import base64
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # facesense/

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QAction, QFont, QIcon, QImage, QPixmap, QColor, QPalette
from PySide6.QtWidgets import (
    QScrollArea, QStatusBar, QListWidgetItem, 
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QComboBox, QCheckBox, QSlider, QSpinBox,
    QDoubleSpinBox, QFrame, QGroupBox, QListWidget, QMessageBox, QFileDialog,
)

from body_tracker import BodyTracker, draw_body
from shake_comp import GlobalMotionEstimator, ComparedCrop
from monitor import MotionTracker, Zone, zones_from_rows
from utils import draw_zones

from tuai import notifier
from tuai.engine import (
    ALERTED, IDLE, SLEEPING, STATE_LABELS, SUSPICIOUS, TESTING, WATCHING,
    AlertEngine,
)
from tuai.settings import DEFAULTS, SETTINGS_PATH, load, save
from tuai.scene_watcher import SceneWatcher
from tuai.video_source import VideoSource
from ui_anim import PulseDot
from hud_overlay import HudOverlay

ANALYSE_EVERY = 0.15  # seconds between model runs; video renders at full rate


# ── TuAI Watch modern dark theme ────────────────────────────────────────────
# Neutral black console palette (user's shade: #171717)
BG = "#0E0E0E"; PANEL = "#171717"; CARD = "#171717"; CARD2 = "#1F1F1F"
CARD3 = "#262626"; LINE = "#2A2A2A"; ACCENT = "#58A6FF"; ACCENT2 = "#2F81F7"
TEAL = "#3FB950"; TXT = "#EDEDED"; DIM = "#8A8A8A"; GOOD = "#3FB950"
WARN = "#F0883E"; BAD = "#F85149"

STATE_QCOLOR = {
    IDLE: DIM, WATCHING: TEAL, SLEEPING: ACCENT,
    SUSPICIOUS: "#D29922", TESTING: "#F0883E", ALERTED: BAD,
}

SENTINEL_PALETTE = None  # legacy name kept for imports

STYLE = f"""
* {{ font-family: 'Segoe UI Variable Text', 'Segoe UI', Inter, sans-serif;
    font-size: 13px; color: {TXT}; }}
QMainWindow, QWidget#Root {{ background: {BG}; }}
QLabel {{ color: {TXT}; background: transparent; }}

QLabel.over {{ color: {DIM}; font-size: 10px; font-weight: 600;
               letter-spacing: 1.2px; }}
QLabel.h1 {{ font-size: 18px; font-weight: 600; }}
QLabel.dim {{ color: {DIM}; font-size: 12px; }}
QLabel.metric {{ font-size: 24px; font-weight: 600; }}

QFrame.card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; }}
QFrame#Rail {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
QFrame#Topbar {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
QFrame#Side {{ background: {PANEL}; border-left: 1px solid {LINE}; }}
QFrame#Hero {{ background: #000000; border: 1px solid {LINE}; border-radius: 12px; }}
QFrame#StatTile {{
  background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
              stop:0 #1C1C20, stop:1 #171717);
  border: 1px solid {LINE}; border-top: 2px solid {ACCENT2};
  border-radius: 12px;
}}
QFrame#StatTile QLabel {{ background: transparent; border: none; }}

QPushButton {{
  background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
              stop:0 #3B82F6, stop:1 {ACCENT2});
  color: white; border: 1px solid #2563EB; border-radius: 10px;
  padding: 14px 32px; font-weight: 700; font-size: 14px; letter-spacing: 0.3px;
}}
QPushButton:hover {{ background: {ACCENT}; border-color: #60A5FA;
                     padding: 15px 34px; }}
QPushButton:pressed {{ background: #1D4ED8; padding: 13px 30px; }}
QPushButton:disabled {{ background: {CARD2}; color: {DIM}; border: 1px solid {LINE}; }}
QPushButton#Ghost {{
  background: {CARD2}; color: {TXT}; border: 1px solid {LINE};
  padding: 14px 26px; font-weight: 600; font-size: 14px;
}}
QPushButton#Ghost:hover {{ background: {CARD3}; border-color: #4B5563;
                           color: white; padding: 15px 30px; }}
QPushButton#Ghost:pressed {{ background: #101012; padding: 13px 26px; }}
QPushButton#Danger {{
  background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
              stop:0 #EF4444, stop:1 #DC2626);
  color: white; border: 1px solid #B91C1C; padding: 14px 26px; font-weight: 700;
}}
QPushButton#Danger:hover {{ background: {BAD}; padding: 15px 30px; }}
QPushButton#Teal {{
  background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
              stop:0 #22C55E, stop:1 #16A34A);
  color: white; border: 1px solid #15803D;
  padding: 14px 34px; font-weight: 700; font-size: 14px; letter-spacing: 0.3px;
}}
QPushButton#Teal:hover {{ background: {GOOD}; border-color: {GOOD};
                          padding: 15px 38px; }}
QPushButton#Teal:pressed {{ background: #15803D; padding: 13px 32px; }}
QPushButton#RailBtn {{
  background: transparent; border: none; border-radius: 10px;
  font-size: 18px; padding: 12px 0;
}}
QPushButton#RailBtn:hover {{ background: {CARD2}; }}
QPushButton#RailBtn:checked {{ background: {CARD2}; border-left: 3px solid {ACCENT}; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
  background: {CARD2}; color: {TXT}; border: 1px solid {LINE};
  border-radius: 9px; padding: 9px 12px; selection-background-color: {ACCENT2};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
  border-color: #4B5563; background: {CARD3};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
  border: 1px solid {ACCENT}; background: #1A1A1C;
}}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
  background: {CARD2}; color: {TXT}; border: 1px solid {LINE};
  selection-background-color: {ACCENT2}; outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
  background: transparent; border: none; width: 14px;
}}
QCheckBox {{ color: {TXT}; spacing: 8px; }}
QCheckBox::indicator {{
  width: 18px; height: 18px; border-radius: 5px;
  border: 1px solid {LINE}; background: {CARD2};
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT2}; border-color: {ACCENT2}; }}

QGroupBox {{
  background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px;
  margin-top: 16px; padding: 16px 12px 10px 12px; font-weight: 600;
}}
QGroupBox::title {{
  subcontrol-origin: margin; left: 14px; top: 4px;
  color: {DIM}; font-size: 10px; letter-spacing: 1.2px;
}}

QListWidget {{
  background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;
  padding: 4px; color: {TXT}; outline: none;
}}
QListWidget::item {{ padding: 10px; border-radius: 8px; margin: 3px;
                     border-left: 3px solid transparent; }}
QListWidget::item:hover {{ background: {CARD3}; }}
QListWidget::item:selected {{ background: {CARD2}; border-left: 3px solid {ACCENT}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #52525B; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: {CARD2}; color: {TXT}; border: 1px solid {LINE}; padding: 7px; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {LINE}; }}
QScrollArea {{ background: transparent; }}
"""

STATE_COLORS = STATE_QCOLOR  # alias


class EngineBridge(QObject):
    """Marshals engine events from the video thread onto the GUI thread."""

    alert_fired = Signal(int)      # alert_seq
    state_changed = Signal(str)    # new state


class WatchPipeline:
    """Video thread + analysis + alert engine, same as the Streamlit version."""

    def __init__(self, cfg: dict, bridge: EngineBridge) -> None:
        self.cfg = cfg
        self.bridge = bridge
        self.body = BodyTracker()
        self.motion = MotionTracker()
        # camera-shake compensation: a shaky phone must not read as person motion
        self._shake = GlobalMotionEstimator()
        self._crop_cmp = ComparedCrop()
        self.engine = AlertEngine(cfg, snapshot_fn=self._jpeg)
        self.source = VideoSource(cfg)
        # AI scene watcher: a VLM looks at the whole frame every few seconds
        self.scene = SceneWatcher(interval_s=float(cfg.get("scene_interval_s", 60.0)))
        ilmu_key = (cfg.get("ilmu_key") or "").strip()
        gemini_key = (cfg.get("gemini_key") or "").strip()
        if ilmu_key or gemini_key:
            self.scene.start(self._scene_frame_b64, gemini_key, ilmu_key=ilmu_key)
        self.engine.attach_watcher(self.scene)
        self._annotated: np.ndarray | None = None
        self._jpeg_bytes: bytes | None = None
        self._posture = "NO_BODY"
        self._body_angle: float | None = None
        self._people = 0
        self._fps = 0.0
        self._last_tick: float | None = None
        self._last_state = IDLE
        self._stop_flag = False

    def _jpeg(self) -> bytes | None:
        return self._jpeg_bytes

    def _scene_frame_b64(self) -> str | None:
        """Fresh raw frame (not annotated) as base64 JPEG for the VLM."""
        frame = self.source.read()
        if frame is None:
            return None
        small = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buf.tobytes()).decode() if ok else None

    def poll(self) -> None:
        """One analysis pass; called from a GUI timer, kept fast."""
        frame = self.source.read()
        now = time.monotonic()
        if frame is None:
            return
        # FPS = genuinely new frames per second, via the source's grab counter
        grab_seq = getattr(self.source, "_grab_seq", 0)
        if grab_seq != getattr(self, "_last_grab_seq", -1):
            self._frame_count = getattr(self, "_frame_count", 0) + 1
            self._last_grab_seq = grab_seq
        if not hasattr(self, "_fps_window_start"):
            self._fps_window_start = now
            self._frame_count = 0
        elif now - self._fps_window_start >= 1.0:
            elapsed = now - self._fps_window_start
            self._fps = self._frame_count / max(elapsed, 1e-3)
            self._frame_count = 0
            self._fps_window_start = now
        self._last_tick = now
        if now - getattr(self, "_last_analysis", 0.0) < ANALYSE_EVERY:
            # throttle only the model run; the video keeps rendering every tick
            return
        self._last_analysis = now

        body = self.body.update(frame)
        display = frame.copy()
        zones = self.engine.snapshot()["stillness"].get("zones", [])
        if zones:
            try:
                display = draw_zones(display, zones)
            except Exception:
                pass

        # estimate the camera's own shake from the full frame (person-independent)
        cam_dx = cam_dy = None
        try:
            est = self._shake.estimate_shift(frame)
            if est is not None:
                cam_dx, cam_dy = est
        except Exception:
            pass

        # temporal debounce: bodies flicker (pillows, blankets, chair backs);
        # require 4 consecutive detections to become present, 8 to disappear
        if body.present:
            self._present_run = getattr(self, "_present_run", 0) + 1
            self._absent_run = 0
        else:
            self._absent_run = getattr(self, "_absent_run", 0) + 1
            self._present_run = 0
        if not getattr(self, "_person_stable", False):
            if self._present_run < 4:
                body.present = False
            if self._present_run >= 4:
                self._person_stable = True
        else:
            if self._absent_run >= 8:
                self._person_stable = False

        if body.present:
            self._posture, self._body_angle, self._people = body.posture, body.body_angle, body.people
            # compensated patch motion: align the body crop by the camera shake
            x, y, w, h = body.bbox
            pad_x, pad_y = int(w * 0.15), int(h * 0.15)
            x0, y0 = max(x - pad_x, 0), max(y - pad_y, 0)
            x1 = min(x + w + pad_x, frame.shape[1])
            y1 = min(y + h + pad_y, frame.shape[0])
            crop = frame[y0:y1, x0:x1]
            if crop.size:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                crop_w = max(x1 - x0, 1)
                crop_h = max(y1 - y0, 1)
                motion = self._crop_cmp.compare(gray, cam_dx, cam_dy,
                                                crop_w / max(frame.shape[1], 1),
                                                crop_h / max(frame.shape[0], 1))
            else:
                motion = None
            # centre shift: the pose tracker locks onto the body, so the
            # body centre moving IS the person moving — keep it, but scale
            # threshold handles handheld jitter naturally
            bw = frame.shape[1]
            bh = frame.shape[0]
            centre = body.center
            shift = None
            if getattr(self, "_prev_body_centre", None) is not None:
                shift = ((centre[0] - self._prev_body_centre[0]) ** 2
                         + (centre[1] - self._prev_body_centre[1]) ** 2) ** 0.5
            self._prev_body_centre = centre
            display = draw_body(display, body)
        else:
            self._posture, self._body_angle, self._people = "NO_BODY", None, body.people
            motion = shift = centre = None
            self._prev_body_centre = None
            cv2.putText(display, "No person in view", (16, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 179, 255), 2)

        self.engine.update(
            present=body.present, posture=self._posture, body_angle=self._body_angle,
            patch_motion=motion, center_shift=shift, center=centre, frame_bgr=frame,
        )
        # hand the latest VLM verdict to the engine
        verdict = self.scene.snapshot()
        if verdict is not None or self.engine.scene_verdict is not None:
            self.engine.set_scene_verdict(verdict)
        state = self.engine.snapshot()["state"]
        if state != self._last_state:
            self._last_state = state
            self.bridge.state_changed.emit(state)
            if state == ALERTED:
                self.bridge.alert_fired.emit(self.engine.alert_seq)

        color_hex = STATE_QCOLOR.get(state, "#FFFFFF").lstrip("#")
        color = (int(color_hex[0:2], 16), int(color_hex[2:4], 16), int(color_hex[4:6], 16))
        ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            self._jpeg_bytes = buf.tobytes()
        self._annotated = display

    def display_frame(self) -> np.ndarray | None:
        return self._annotated

    def snapshot(self) -> dict:
        snap = self.engine.snapshot()
        snap.update({
            "posture": self._posture,
            "body_angle": self._body_angle,
            "people": self._people,
            "fps": self._fps,
            "scene": self.scene.snapshot(),
            "active": self.source.read() is not None,
        })
        return snap

    def stop(self) -> None:
        self._stop_flag = True
        try:
            self.scene.stop()
        except Exception:
            pass
        try:
            self.source.stop()
        except Exception:
            pass


def to_qimage(frame_bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)


class SettingsPanel(QWidget):
    """Sidebar with camera, alert and Telegram settings (mirrors settings.py)."""

    def __init__(self, cfg: dict, on_save, on_test_msg, on_mark_zone=None, on_control=None, parent=None) -> None:
        super().__init__(parent)
        self._on_save, self._on_test = on_save, on_test_msg
        self._on_mark_zone = on_mark_zone
        self._on_control = on_control
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        cam = QGroupBox("Camera")
        cl = QVBoxLayout(cam)
        self.kind = QComboBox()
        self.kind.addItems(["webcam", "rtsp"])
        self.kind.setCurrentText(cfg["source"]["kind"])
        self.rtsp = QLineEdit(cfg["source"]["rtsp_url"])
        self.rtsp.setPlaceholderText("rtsp://user:pass@192.168.1.5:554/stream1")
        self.cam_index = QSpinBox()
        self.cam_index.setRange(0, 5)
        self.cam_index.setValue(int(cfg["source"]["webcam_index"]))
        self.cam_index.setToolTip(
            "0 = built-in webcam, 1 = phone camera via GlideX. "
            "Start GlideX Webcam on the phone first.")
        cl.addWidget(QLabel("Source type"))
        cl.addWidget(self.kind)
        tapo_cap = QLabel("RTSP URL (Tapo camera)")
        tapo_cap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        cl.addWidget(tapo_cap)
        cl.addWidget(self.rtsp)
        h = QHBoxLayout()
        h.addWidget(QLabel("Webcam index"))
        h.addWidget(self.cam_index)
        cl.addLayout(h)
        lay.addWidget(cam)

        alerts = QGroupBox("Alerts")
        al = QVBoxLayout(alerts)
        def field(label, widget):
            box = QVBoxLayout()
            box.setSpacing(2)
            cap = QLabel(label)
            cap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
            box.addWidget(cap)
            box.addWidget(widget)
            al.addLayout(box)

        self.still_seconds = QSpinBox()
        self.still_seconds.setRange(10, 3600)
        self.still_seconds.setValue(int(cfg["monitor"]["still_seconds"]))
        self.still_seconds.setSuffix(" s")
        field("Stillness until suspicion", self.still_seconds)
        self.night_seconds = QSpinBox()
        self.night_seconds.setRange(10, 1800)
        self.night_seconds.setValue(int(cfg["monitor"]["night_seconds"]))
        self.night_seconds.setSuffix(" s")
        field("Night stillness", self.night_seconds)
        self.distress_hold = QDoubleSpinBox()
        self.distress_hold.setRange(2.0, 60.0)
        self.distress_hold.setValue(float(cfg["distress_hold_s"]))
        self.distress_hold.setSuffix(" s")
        field("Abnormal posture hold", self.distress_hold)
        self.test_duration = QSpinBox()
        self.test_duration.setRange(5, 120)
        self.test_duration.setValue(int(cfg["test"]["duration_s"]))
        self.test_duration.setSuffix(" s")
        field("Consciousness test duration", self.test_duration)
        self.use_siren = QCheckBox("Camera siren")
        self.use_siren.setChecked(cfg["test"]["use_siren"])
        self.use_spotlight = QCheckBox("Camera spotlight")
        self.use_spotlight.setChecked(cfg["test"]["use_spotlight"])
        self.use_beep = QCheckBox("Local beep")
        self.use_beep.setChecked(cfg["test"]["use_local_beep"])
        for w in (self.use_siren, self.use_spotlight, self.use_beep):
            al.addWidget(w)
        lay.addWidget(alerts)

        tg = QGroupBox("AI SCENE WATCHER")
        vl = QVBoxLayout(tg)
        vl.setSpacing(6)
        tcap = QLabel("TuAI key (api.ilmu.ai) — the AI that watches the scene")
        tcap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(tcap)
        # competition build: key pre-provisioned; judges/users just press Start.
        # Change COMPETITION_KEY env to override, or clear the field to disable.
        default_key = os.environ.get("TUAI_ILMU_KEY", "")
        stored = cfg.get("ilmu_key", "") or default_key
        self.ilmu_key = QLineEdit(stored)
        self.ilmu_key.setEchoMode(QLineEdit.Password)
        self.ilmu_key.setPlaceholderText("ILMU API key (auto-provisioned for the competition build)")
        vl.addWidget(self.ilmu_key)
        link = QLabel('<a href="https://console.ilmu.ai" style="color:#58A6FF;">Get your own key at console.ilmu.ai</a>')
        link.setOpenExternalLinks(True)
        vl.addWidget(link)
        gcap = QLabel("Gemini key (optional fallback)")
        gcap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(gcap)
        self.gemini_key = QLineEdit(cfg.get("gemini_key", ""))
        self.gemini_key.setEchoMode(QLineEdit.Password)
        self.gemini_key.setPlaceholderText("Google AI Studio key (optional)")
        vl.addWidget(self.gemini_key)
        vcap = QLabel("Idle check interval — auto-tightens to 2s on suspicion")
        vcap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(vcap)
        self.scene_interval = QSpinBox()
        self.scene_interval.setRange(10, 300)
        self.scene_interval.setValue(int(cfg.get("scene_interval_s", 60)))
        self.scene_interval.setSuffix(" s")
        vcap = QLabel("Idle check interval (auto-tightens to 2s on suspicion)")
        vcap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(vcap)
        vl.addWidget(self.scene_interval)
        lay.addWidget(tg)

        tg = QGroupBox("Telegram (family alerts)")
        tl = QVBoxLayout(tg)
        self.bot_token = QLineEdit(cfg["telegram"]["bot_token"])
        self.bot_token.setEchoMode(QLineEdit.Password)
        self.bot_token.setPlaceholderText("token from @BotFather")
        self.chat_ids = QLineEdit(", ".join(str(c) for c in cfg["telegram"]["chat_ids"]))
        self.chat_ids.setPlaceholderText("family chat ids, comma separated")
        tl.addWidget(QLabel("Bot token"))
        tl.addWidget(self.bot_token)
        tl.addWidget(QLabel("Chat ids"))
        tl.addWidget(self.chat_ids)
        b_test = QPushButton("🧪 Send test message")
        b_test.clicked.connect(self._test)
        tl.addWidget(b_test)
        lay.addWidget(tg)

        zone_btn = QPushButton("⛳ Mark current spot as rest zone")
        zone_btn.setObjectName("Ghost")
        zone_btn.setToolTip(
            "Sit/lie where grandma normally rests, then click this: the area "
            "around her becomes a rest zone (stillness there = sleeping).")
        zone_btn.clicked.connect(self._mark_zone)
        lay.addWidget(zone_btn)
        tc = QGroupBox("CAMERA CONTROLS (siren / spotlight / PTZ)")
        tv = QVBoxLayout(tc)
        tv.setSpacing(6)
        ucap = QLabel("Camera Account username")
        ucap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        tv.addWidget(ucap)
        self.tapo_user = QLineEdit(cfg.get("tapo_control", {}).get("username", ""))
        self.tapo_user.setPlaceholderText("e.g. damien")
        tv.addWidget(self.tapo_user)
        pcap = QLabel("Camera Account password")
        pcap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        tv.addWidget(pcap)
        self.tapo_pass = QLineEdit(cfg.get("tapo_control", {}).get("password", ""))
        self.tapo_pass.setEchoMode(QLineEdit.Password)
        tv.addWidget(self.tapo_pass)
        grid = QGridLayout()
        grid.setSpacing(6)
        specs = [
            ("🚨 Siren ON", "siren_on"), ("🔇 Siren OFF", "siren_off"),
            ("💡 Spotlight ON", "light_on"), ("🌓 Spotlight OFF", "light_off"),
            ("← Pan left", "left"), ("→ Pan right", "right"),
            ("↑ Tilt up", "up"), ("↓ Tilt down", "down"),
        ]
        self._control_buttons = {}
        for i, (label, action) in enumerate(specs):
            b = QPushButton(label)
            b.setStyleSheet(
                f"background: {CARD2}; color: {TXT}; border: 1px solid {LINE}; "
                "border-radius: 8px; padding: 9px 10px; font-weight: 600; font-size: 12px;")
            b.clicked.connect(lambda _=False, a=action: self._control(a))
            grid.addWidget(b, i // 2, i % 2)
            self._control_buttons[action] = b
        tv.addLayout(grid)
        self.control_status = QLabel("")
        self.control_status.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        tv.addWidget(self.control_status)
        lay.addWidget(tc)

        b_save = QPushButton("💾 Save settings")
        b_save.clicked.connect(self._save)
        lay.addWidget(b_save)
        lay.addStretch(1)

    def collect(self, cfg: dict) -> dict:
        cfg["source"] = {"kind": self.kind.currentText(),
                         "rtsp_url": self.rtsp.text().strip(),
                         "webcam_index": self.cam_index.value()}
        cfg["monitor"]["still_seconds"] = float(self.still_seconds.value())
        cfg["monitor"]["night_seconds"] = float(self.night_seconds.value())
        cfg["distress_hold_s"] = float(self.distress_hold.value())
        cfg["test"]["duration_s"] = float(self.test_duration.value())
        cfg["test"]["use_siren"] = self.use_siren.isChecked()
        cfg["test"]["use_spotlight"] = self.use_spotlight.isChecked()
        cfg["test"]["use_local_beep"] = self.use_beep.isChecked()
        cfg["telegram"] = {
            "bot_token": self.bot_token.text().strip(),
            "chat_ids": [c.strip() for c in self.chat_ids.text().split(",") if c.strip()],
        }
        cfg["ilmu_key"] = self.ilmu_key.text().strip()
        cfg["gemini_key"] = self.gemini_key.text().strip()
        cfg["scene_interval_s"] = float(self.scene_interval.value())
        cfg["tapo_control"] = {"username": getattr(self, "tapo_user", "").text().strip(),
                               "password": getattr(self, "tapo_pass", "").text().strip()}
        return cfg

    def _save(self) -> None:
        self._on_save(self.collect(load()))
        QMessageBox.information(self, "TuAI Watch", "Settings saved.")

    def _test(self) -> None:
        self._on_test(self.collect(load()))

    def _mark_zone(self) -> None:
        if self._on_mark_zone:
            self._on_mark_zone(self.collect(load()))

    def _control(self, action: str) -> None:
        cfg = self.collect(load())
        if self._on_control:
            self._on_control(action, cfg)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TuAI Watch — grandma guardian")
        self.resize(1280, 800)
        self.cfg = load()
        self.pipe: WatchPipeline | None = None
        self.bridge = EngineBridge()
        self.bridge.alert_fired.connect(self._on_alert)
        self.bridge.state_changed.connect(lambda _s: None)

        central = QWidget()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # ── left icon rail ─────────────────────────────────────────────────
        rail = QFrame()
        rail.setObjectName("Rail")
        rail.setFixedWidth(58)
        rl = QVBoxLayout(rail)
        rl.setContentsMargins(8, 10, 8, 10)
        rl.setSpacing(6)
        logo = QLabel("\U0001F6E1")
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet("font-size: 20px; padding: 4px 0 10px 0;")
        rl.addWidget(logo)
        self._nav = {}
        for key, icon in (("live", "\u25C9"), ("events", "\u26A0"), ("config", "\u2699")):
            b = QPushButton(icon)
            b.setObjectName("RailBtn")
            b.setCheckable(True)
            b.setFixedSize(42, 42)
            b.clicked.connect(lambda _=False, k=key: self._nav_to(k))
            rl.addWidget(b)
            self._nav[key] = b
        self._nav["live"].setChecked(True)
        rl.addStretch(1)
        shell.addWidget(rail)

        # ── main column: topbar + hero + metrics ──────────────────────────
        main = QWidget()
        main.setStyleSheet("background: #0D1117;")
        mv = QVBoxLayout(main)
        mv.setContentsMargins(18, 12, 18, 14)
        mv.setSpacing(12)

        # top bar: title left, live pill + clock right
        topbar = QFrame()
        topbar.setObjectName("Topbar")
        topbar.setStyleSheet(
            f"background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;")
        tl = QHBoxLayout(topbar)
        tl.setContentsMargins(16, 10, 16, 10)
        tcol = QVBoxLayout()
        tcol.setSpacing(0)
        t1 = QLabel("TuAI Watch")
        t1.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {TXT};")
        t2 = QLabel("GRANDMOTHER CAM \u00B7 LIVING ROOM")
        t2.setStyleSheet(f"color: {DIM}; font-size: 10px; letter-spacing: 1.2px; font-weight: 600;")
        tcol.addWidget(t1)
        tcol.addWidget(t2)
        tl.addLayout(tcol)
        tl.addStretch(1)
        self.header_pill = QLabel("\u25CF OFFLINE")
        self.header_pill.setStyleSheet(
            f"background: {CARD2}; color: {DIM}; border-radius: 11px; "
            "padding: 5px 14px; font-weight: 600; font-size: 11px;")
        tl.addWidget(self.header_pill)
        self._pill_pulse = PulseDot(self.header_pill, low=0.55, period_ms=1600)
        mv.addWidget(topbar)

        # hero video with overlay chrome (scrimmed camera name, LIVE, clock)
        hero = QFrame()
        hero.setObjectName("Hero")
        hero.setStyleSheet(f"background: #000; border: 1px solid {LINE}; border-radius: 10px;")
        hero_l = QVBoxLayout(hero)
        hero_l.setContentsMargins(1, 1, 1, 1)
        hero_l.setSpacing(0)

        # top scrim inside the video: camera name + LIVE badge
        top_scrim = QFrame()
        top_scrim.setStyleSheet("background: rgba(0,0,0,0.45); border: none;")
        ts = QHBoxLayout(top_scrim)
        ts.setContentsMargins(12, 6, 12, 6)
        self.cam_label = QLabel("LIVING ROOM CAM")
        self.cam_label.setStyleSheet(
            "color: rgba(255,255,255,0.85); font-size: 10px; "
            "letter-spacing: 1.2px; font-weight: 600; background: transparent;")
        ts.addWidget(self.cam_label)
        ts.addStretch(1)
        self.live_badge = QLabel("\u25CF OFFLINE")
        self.live_badge.setStyleSheet(
            f"background: {CARD2}; color: {DIM}; border-radius: 9px; "
            "padding: 2px 10px; font-weight: 700; font-size: 10px; letter-spacing: 1px;")
        ts.addWidget(self.live_badge)
        hero_l.addWidget(top_scrim)

        self.video = QLabel("Camera feed appears here\n\nPress ▶ Start watching")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(640, 400)
        self.video.setStyleSheet(
            f"background: #000; color: {DIM}; font-size: 14px; border: none;")
        hero_l.addWidget(self.video, 1)
        # CCTV HUD: corner brackets, scan lines, live glow (paints above video)
        self.hud = HudOverlay(self.video)
        self.hud.setGeometry(0, 0, 640, 400)
        self.hud.show()

        # bottom scrim: session clock + privacy note
        bot_scrim = QFrame()
        bot_scrim.setStyleSheet("background: rgba(0,0,0,0.45); border: none;")
        bs = QHBoxLayout(bot_scrim)
        bs.setContentsMargins(12, 5, 12, 5)
        self.session_label = QLabel("MONITORING IDLE")
        self.session_label.setStyleSheet(
            "color: rgba(255,255,255,0.6); font-size: 10px; "
            "letter-spacing: 1px; font-weight: 600; background: transparent;")
        bs.addWidget(self.session_label)
        bs.addStretch(1)
        privacy = QLabel("ON-DEVICE \u00B7 NOTHING UPLOADED")
        privacy.setStyleSheet(
            "color: rgba(255,255,255,0.45); font-size: 10px; "
            "letter-spacing: 1px; font-weight: 600; background: transparent;")
        bs.addWidget(privacy)
        hero_l.addWidget(bot_scrim)
        mv.addWidget(hero, 1)

        # metric tiles row
        mrow = QHBoxLayout()
        mrow.setSpacing(12)

        def tile(title):
            c = QFrame()
            c.setStyleSheet(
                f"background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;")
            cl = QVBoxLayout(c)
            cl.setContentsMargins(14, 10, 14, 10)
            cl.setSpacing(1)
            cap = QLabel(title)
            cap.setStyleSheet(
                f"color: {DIM}; font-size: 10px; letter-spacing: 1.2px; font-weight: 600;")
            val = QLabel("\u2014")
            val.setStyleSheet(f"color: {TXT}; font-size: 22px; font-weight: 600;")
            cl.addWidget(cap)
            cl.addWidget(val)
            return c, val

        c1, self.sig_body = tile("BODY POSTURE")
        c2, self.sig_still = tile("STILLNESS")
        c3, self.sig_ai = tile("TUAI SCENE CHECK")
        c4, self.sig_fps = tile("FPS")
        for c in (c1, c2, c3, c4):
            mrow.addWidget(c, 1)
        mv.addLayout(mrow)

        # state banner + controls row
        brow = QHBoxLayout()
        brow.setSpacing(12)
        banner_card = QFrame()
        banner_card.setStyleSheet(
            f"background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;")
        bl = QHBoxLayout(banner_card)
        bl.setContentsMargins(16, 10, 16, 10)
        self.state_dot = QLabel("\u25CF")
        self.state_dot.setStyleSheet(f"color: {DIM}; font-size: 14px; background: transparent;")
        self.state_banner = QLabel("Idle — press Start watching")
        self.state_banner.setStyleSheet(
            f"font-size: 14px; font-weight: 600; color: {DIM}; background: transparent;")
        bl.addWidget(self.state_dot)
        bl.addWidget(self.state_banner, 1)
        brow.addWidget(banner_card, 1)

        self.b_start = QPushButton("\u25B6  Start")
        self.b_start.setStyleSheet(
            f"background: #238636; color: white; border: none; border-radius: 8px; "
            "padding: 10px 22px; font-weight: 600;")
        self.b_start.clicked.connect(self.start)
        self.b_stop = QPushButton("\u25A0  Stop")
        self.b_stop.setStyleSheet(
            f"background: transparent; color: {TXT}; border: 1px solid {LINE}; "
            "border-radius: 8px; padding: 10px 18px; font-weight: 600;")
        self.b_stop.clicked.connect(self.stop)
        self.b_stop.setEnabled(False)
        self.b_ack = QPushButton("\u2713  All clear")
        self.b_ack.setStyleSheet(
            f"background: transparent; color: {TXT}; border: 1px solid {LINE}; "
            "border-radius: 8px; padding: 10px 18px; font-weight: 600;")
        self.b_ack.clicked.connect(self.acknowledge)
        brow.addWidget(self.b_start)
        brow.addWidget(self.b_stop)
        brow.addWidget(self.b_ack)
        mv.addLayout(brow)

        self.status_line = QLabel("")
        self.status_line.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        mv.addWidget(self.status_line)

        shell.addWidget(main, 1)

        # ── right side: events / configuration ─────────────────────────────
        side = QFrame()
        side.setObjectName("Side")
        side.setFixedWidth(360)
        right = QVBoxLayout(side)
        right.setContentsMargins(12, 14, 12, 12)
        right.setSpacing(8)

        # segmented control: Events | Configuration
        seg_holder = QFrame()
        seg_holder.setStyleSheet(
            f"background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px;")
        seg = QHBoxLayout(seg_holder)
        seg.setContentsMargins(2, 2, 2, 2)
        seg.setSpacing(2)
        self.seg_events = QPushButton("EVENTS")
        self.seg_config = QPushButton("CONFIGURATION")
        for i, b in enumerate((self.seg_events, self.seg_config)):
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(
                f"background: transparent; color: {DIM}; border: none; border-radius: 6px; "
                "padding: 7px 4px; font-weight: 600; font-size: 11px; letter-spacing: 1px;")
            seg.addWidget(b, 1)
        self.seg_events.setChecked(True)
        self.seg_events.setStyleSheet(
            f"background: {CARD2}; color: {TXT}; border: none; border-radius: 6px; "
            "padding: 7px 4px; font-weight: 600; font-size: 11px; letter-spacing: 1px;")
        self.seg_events.clicked.connect(lambda: self._seg(0))
        self.seg_config.clicked.connect(lambda: self._seg(1))
        right.addWidget(seg_holder)

        # events page
        self.events_page = QWidget()
        ep = QVBoxLayout(self.events_page)
        ep.setContentsMargins(0, 0, 0, 0)
        ep.setSpacing(8)
        self.history = QListWidget()
        ep.addWidget(self.history, 1)
        self.b_ack2 = QPushButton("\u2713  Acknowledge all clear")
        self.b_ack2.setObjectName("Ghost")
        self.b_ack2.clicked.connect(self.acknowledge)
        ep.addWidget(self.b_ack2)
        right.addWidget(self.events_page, 1)

        # config page (scrollable settings)
        self.config_page = QWidget()
        cp = QVBoxLayout(self.config_page)
        cp.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent; border: none;")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(0, 0, 0, 0)
        self.settings = SettingsPanel(self.cfg, self._save_cfg, self._test_message,
                              on_mark_zone=self._mark_zone, on_control=self._control_action)
        iv.addWidget(self.settings)
        iv.addStretch(1)
        scroll.setWidget(inner)
        cp.addWidget(scroll)
        self.config_page.setVisible(False)
        right.addWidget(self.config_page, 1)

        shell.addWidget(side)

        # -- status bar -----------------------------------------------------------
        sb = QStatusBar()
        sb.setStyleSheet(
            f"background: {PANEL}; color: {DIM}; border-top: 1px solid {LINE}; "
            "font-size: 11px;")
        sb.setSizeGripEnabled(False)
        self.statusbar_model = QLabel("AI: loading…")
        self.statusbar_model.setStyleSheet("color: #8A8A8A; padding-right: 16px;")
        self.statusbar_priv = QLabel("🔒 On-device processing · only alert snapshots leave")
        self.statusbar_priv.setStyleSheet("color: #8A8A8A;")
        sb.addPermanentWidget(self.statusbar_priv)
        sb.addPermanentWidget(self.statusbar_model)
        self.setStatusBar(sb)

        # About action (reachable via F1)
        about = QAction("About", self)
        about.setShortcut("F1")
        about.triggered.connect(self._show_about)
        self.addAction(about)

        # -- timers ----------------------------------------------------------------
        self._render = QTimer(self)
        self._render.timeout.connect(self._tick)
        self._render.start(80)
        self._render_counter = 0

    # -- about -----------------------------------------------------------------
    def _show_about(self) -> None:
        QMessageBox.about(
            self, "About TuAI Watch",
            "<b>TuAI Watch</b> — v1.0<br><br>"
            "An AI guardian for elderly loved ones: faint-vs-sleep detection, "
            "consciousness checks, instant family alerts.<br><br>"
            "Three AIs, one decision: on-device body tracking, context-aware "
            "stillness, and TuAI vision (ilmu-vision via api.ilmu.ai).<br><br>"
            "🔒 Frames never leave this machine. Only one alert snapshot does.<br><br>"
            "Built with Malaysia’s own AI · ILMUcode Jom Bina hackathon")

    # -- navigation ----------------------------------------------------------------
    def _nav_to(self, key: str) -> None:
        """Rail navigation: live view vs events vs configuration."""
        for k, b in self._nav.items():
            b.setChecked(k == key)
        if key == "config":
            self._seg(1)
        elif key == "events":
            self._seg(0)
        # "live" keeps whichever side panel was last shown; main view is always live

    def _seg(self, idx: int) -> None:
        """Side-panel segmented control: 0 = events, 1 = configuration."""
        self.events_page.setVisible(idx == 0)
        self.config_page.setVisible(idx == 1)
        active = (self.seg_events if idx == 0 else self.seg_config)
        inactive = (self.seg_config if idx == 0 else self.seg_events)
        active.setChecked(True)
        active.setStyleSheet(
            f"background: {CARD2}; color: {TXT}; border: none; border-radius: 6px; "
            "padding: 7px 4px; font-weight: 600; font-size: 11px; letter-spacing: 1px;")
        inactive.setChecked(False)
        inactive.setStyleSheet(
            f"background: transparent; color: {DIM}; border: none; border-radius: 6px; "
            "padding: 7px 4px; font-weight: 600; font-size: 11px; letter-spacing: 1px;")
        self._nav["events"].setChecked(idx == 0)
        self._nav["config"].setChecked(idx == 1)

    # -- controls -----------------------------------------------------------------
    def start(self) -> None:
        cfg = self.settings.collect(load())
        save(cfg)
        self.pipe = WatchPipeline(cfg, self.bridge)
        self._session_started = time.time()
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.state_banner.setText("Connecting to the camera…")

    def stop(self) -> None:
        if self.pipe:
            self.pipe.stop()
        self.pipe = None
        self.b_start.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.state_banner.setText("Idle — press Start watching")

    def acknowledge(self) -> None:
        if self.pipe:
            self.pipe.engine.acknowledge()

    def _save_cfg(self, cfg: dict) -> None:
        self.cfg = cfg
        save(cfg)

    def _control_action(self, action: str, cfg: dict) -> None:
        """Dispatch a camera control test (siren/spotlight/PTZ)."""
        import re as _re
        from tuai.camera_controls import TapoControls
        url = cfg["source"].get("rtsp_url", "")
        m = _re.match(r"rtsps?://([^:]+):([^@]+)@([^/:]+)", url)
        host = m.group(3) if m else ""
        user = cfg.get("tapo_control", {}).get("username") or (m.group(1) if m else "")
        pw = cfg.get("tapo_control", {}).get("password") or (m.group(2) if m else "")
        tc = TapoControls(host, user, pw)
        if not tc.enabled:
            self.settings.control_status.setText("No Tapo RTSP URL / credentials set.")
            return
        fn = {
            "siren_on": lambda: tc.siren(True),
            "siren_off": lambda: tc.siren(False),
            "light_on": lambda: tc.spotlight(True),
            "light_off": lambda: tc.spotlight(False),
        }
        ptz = {"left": (-0.5, 0), "right": (0.5, 0), "up": (0, 0.5), "down": (0, -0.5)}
        if action in fn:
            ok = fn[action]()
            self.settings.control_status.setText(
                f"{action}: {'OK' if ok else 'failed (suspension or unsupported)'}")
        elif action in ptz:
            angles = {"left": 350, "right": 10, "up": 80, "down": 100}
            try:
                with tc._lock:
                    tc._tapo.moveMotorStep(angles[action])
                self.settings.control_status.setText(f"PTZ {action}: OK")
            except Exception as e:
                self.settings.control_status.setText(f"PTZ {action}: {str(e)[:80]}")

    def _mark_zone(self, cfg: dict) -> None:
        """Mark a rest zone around the body's current position (or frame centre)."""
        snap = self.pipe.snapshot() if self.pipe else None
        centre = (snap or {}).get("stillness", {}).get("centre")
        if centre:
            cx, cy = centre
        else:
            cx, cy = 0.5, 0.5
        zone = {"name": f"rest {len(cfg['monitor']['rest_zones']) + 1}",
                "x": max(cx - 0.15, 0.0), "y": max(cy - 0.2, 0.0),
                "w": 0.3, "h": 0.4}
        cfg["monitor"]["rest_zones"].append(zone)
        self._save_cfg(cfg)
        if self.pipe:
            self.pipe.engine.configure_zones(cfg["monitor"]["rest_zones"])
        QMessageBox.information(
            self, "TuAI Watch",
            "Rest zone marked around the current position. Stillness here "
            "now reads as sleeping, not an emergency.")

    def _test_message(self, cfg: dict) -> None:
        ok = notifier.send_message(cfg, notifier.alert_text("test", "TuAI Watch is wired up."))
        QMessageBox.information(
            self, "TuAI Watch", "Sent to Telegram." if ok else "Telegram not configured — check the sidebar.")

    def _on_alert(self, seq: int) -> None:
        QApplication.beep()
        QMessageBox.warning(
            self, "TuAI Watch", "ALERT: no response to the consciousness check.\n"
            "Family has been notified over Telegram.")

    # -- render loop -----------------------------------------------------------------
    def _tick(self) -> None:
        if self.pipe:
            self.pipe.poll()
        frame = self.pipe.display_frame() if self.pipe else None
        if frame is not None:
            self.video.setPixmap(QPixmap.fromImage(to_qimage(frame).scaled(
                self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))
        if self.pipe:
            self.hud.setGeometry(self.video.geometry())

        self._render_counter += 1
        if self._render_counter % 5:
            return

        if not self.pipe:
            self.header_pill.setText("\u25CF OFFLINE")
            self.header_pill.setStyleSheet(
                f"background: {CARD2}; color: {DIM}; border-radius: 11px; "
                "padding: 5px 14px; font-weight: 600; font-size: 11px;")
            self.live_badge.setText("● OFFLINE")
            self.live_badge.setStyleSheet(
                f"background: {CARD2}; color: {DIM}; border-radius: 9px; "
                "padding: 2px 10px; font-weight: 700; font-size: 10px; letter-spacing: 1px;")
            self.session_label.setText("MONITORING IDLE")
            self.video.setStyleSheet(
                f"background: #000; color: {DIM}; font-size: 14px; border: none;")
            self._pill_pulse.stop()
            return

        snap = self.pipe.snapshot()
        state = snap["state"]
        color = STATE_QCOLOR.get(state, DIM)
        live = state != IDLE

        # LIVE pill in the top bar; the dot pulses while live
        self.header_pill.setText("\u25CF LIVE" if live else "\u25CF IDLE")
        pill = BAD if live else DIM
        self.header_pill.setStyleSheet(
            f"background: {CARD2}; color: {pill}; border-radius: 11px; "
            "padding: 5px 14px; font-weight: 700; font-size: 11px; letter-spacing: 1px;")
        from PySide6.QtCore import QAbstractAnimation as _QAA
        if live and self._pill_pulse._anim.state() != _QAA.Running:
            self._pill_pulse.start()
        elif not live:
            self._pill_pulse.stop()
        self.hud.set_state(QColor(color), live)
        self.live_badge.setText("● LIVE" if live else "● IDLE")
        badge_color = BAD if live else DIM
        self.live_badge.setStyleSheet(
            f"background: {CARD2}; color: {badge_color}; border-radius: 9px; "
            "padding: 2px 10px; font-weight: 700; font-size: 10px; letter-spacing: 1px;")
        elapsed = int(time.time() - getattr(self, "_session_started", time.time()))
        self.session_label.setText(
            f"MONITORING · {elapsed // 3600}:{(elapsed % 3600) // 60:02d}:{elapsed % 60:02d}")
        if snap["posture"] == "NO_BODY":
            self.session_label.setText("SEARCHING FOR A PERSON…")

        # state banner; breathes during urgency states
        self.state_dot.setStyleSheet(f"color: {color}; font-size: 14px; background: transparent;")
        if state in (TESTING, ALERTED):
            self.state_dot.setStyleSheet(
                f"color: {color}; font-size: 15px; background: transparent;"
                if int(time.time() * 2) % 2 else
                f"color: {TXT}; font-size: 14px; background: transparent;")
        self.state_banner.setText(
            snap["state_label"] + (f" — {snap['detail']}" if snap["detail"] else ""))
        self.state_banner.setStyleSheet(
            f"font-size: 14px; font-weight: 600; color: {color}; background: transparent;")

        # metric tiles
        angle = snap.get("body_angle")
        posture_txt = snap["posture"] + (f"  {angle:.0f}\u00B0" if angle is not None else "")
        pcolor = {"UPRIGHT": GOOD, "BENT": WARN, "LYING": BAD}.get(snap["posture"], TXT)
        self.sig_body.setText(posture_txt)
        self.sig_body.setStyleSheet(f"color: {pcolor}; font-size: 20px; font-weight: 600;")
        self.sig_still.setText(snap["stillness"].get("label", "\u2014").replace(" · ", "\n"))
        self.sig_still.setStyleSheet(f"color: {TXT}; font-size: 15px; font-weight: 600;")
        scene = snap.get("scene") or {}
        if scene:
            scolor = GOOD if scene.get("state") == "OK" else (
                BAD if scene.get("state") == "EMERGENCY" else WARN)
            self.sig_ai.setText(scene.get("state", "\u2014"))
            self.sig_ai.setStyleSheet(f"color: {scolor}; font-size: 20px; font-weight: 600;")
            self.status_line.setText(f"TuAI sees: {scene.get('scene', '')}")
        else:
            self.sig_ai.setText("off")
            self.sig_ai.setStyleSheet(
                f"color: {DIM}; font-size: 22px; font-weight: 700; "
                "border: none; background: transparent; font-family: 'Consolas', monospace;")
            self.status_line.setText("Add a TuAI or Gemini key (Configuration) to enable the scene checker.")
        self.sig_fps.setText(f"{snap['fps']:.0f}")
        self.sig_fps.setStyleSheet(f"color: {TXT}; font-size: 20px; font-weight: 600;")
        ai_ok = self.pipe.body.available
        self.statusbar_model.setText(
            f"body {'✓' if ai_ok else '✗'}  stillness {'✓' if snap['fps'] > 0 else '✗'}"
            f"  TuAI {'✓' if scene else '✗'}  ·  people: {snap.get('people', 0)}")

        # event feed rows with severity markers
        hist = snap.get("history", [])
        if not hist and self.history.count() == 0:
            self.history.clear()
            it = QListWidgetItem(
                "  No events yet.  When something abnormal happens,  it shows up here.")
            it.setForeground(QColor("#8A8A8A"))
            self.history.insertItem(0, it)
        elif hist and self.history.count() != len(hist):
            self.history.clear()
            style = {
                "family_alert": (BAD, "\u26A0 FAINT CHECK FAILED"),
                "family_alert_suppressed": (WARN, "\u2026 alert suppressed"),
                "resolved": (GOOD, "\u2713 resolved"),
                "test_resolved": (GOOD, "\u2713 responded to check"),
            }
            for h in hist:
                color_hex, label = style.get(h["kind"], (DIM, h["kind"]))
                it = QListWidgetItem(f"  {h['time']}   {label}\n  {h['detail'][:90]}")
                it.setForeground(QColor(color_hex))
                self.history.insertItem(0, it)

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("TuAI Watch")
    app.setStyleSheet(STYLE)
    # Windows taskbar: give the process its own AppUserModelID so the button
    # uses OUR icon, not pythonw.exe's.
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TuAI.Watch.1.0")
    except Exception:
        pass
    icon_path = Path(__file__).resolve().parent / "assets" / "tuai.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win = MainWindow()
    win.resize(1440, 860)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
