"""TuAI Watch — native desktop app (1:1 with the web edition).

    python tuai_desktop.py

Multi-camera grid, per-camera AI pipeline on worker threads, AI fact-check
gates, consciousness test, Telegram alerts — the web dashboard, native.
"""
from __future__ import annotations

import base64
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # desktop/

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QObject, QThread
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap, QColor
from PySide6.QtWidgets import (
    QScrollArea, QStatusBar, QListWidgetItem,
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QComboBox, QCheckBox, QSpinBox,
    QFrame, QGroupBox, QListWidget, QMessageBox,
)

from body_tracker import BodyTracker, draw_body
from shake_comp import GlobalMotionEstimator, ComparedCrop

from tuai import notifier
from tuai.engine import (
    ALERTED, IDLE, SLEEPING, STATE_LABELS, SUSPICIOUS, TESTING, WATCHING,
    AlertEngine,
)
from tuai.settings import SETTINGS_PATH, load, save
from tuai.scene_watcher import SceneWatcher
from tuai.video_source import VideoSource
from ui_anim import PulseDot
from hud_overlay import HudOverlay

ANALYSE_EVERY = 0.15  # seconds between model runs per camera (web: 66ms web-side)

# ── TuAI Watch theme — exact web palette (docs/index.html :root) ───────────
BG = "#0C0C0E"; PANEL = "#141416"; CARD2 = "#18181B"
CARD3 = "#232326"; LINE = "#232327"; ACCENT = "#ECECEC"; ACCENT2 = "#26619C"
TEAL = "#34D399"; TXT = "#ECECEC"; DIM = "#9CA3AF"; GOOD = "#34D399"
WARN = "#FBBF24"; BAD = "#F87171"

STATE_QCOLOR = {   # exact web STATE_COLORS (tuai.js)
    IDLE: "#8a8a8a", WATCHING: "#34d399", SLEEPING: "#58a6ff",
    SUSPICIOUS: "#d29922", TESTING: "#f0883e", ALERTED: "#f87171",
}
EVENT_COLORS = {
    "family_alert": (BAD, "\u26A0 FAMILY ALERTED"),
    "family_alert_suppressed": (WARN, "\u2026 alert suppressed (cooldown)"),
    "ai_gate": (ACCENT, "\U0001F916 AI fact-check"),
    "ai_cleared": (GOOD, "\u2713 AI cleared — no help needed"),
    "notified": (WARN, "\U0001F4F2 Telegram delivered"),
    "notify_failed": (WARN, "\u2709 Telegram failed"),
    "resolved": (GOOD, "\u2713 resolved"),
    "checked": (GOOD, "\u2713 responded to check"),
    "check_started": (WARN, "\u23F0 consciousness check"),
}

STYLE = f"""
* {{ font-family: 'Inter', 'Segoe UI Variable Text', 'Segoe UI', sans-serif;
    font-size: 13px; color: {TXT}; }}
QMainWindow, QWidget#Root {{ background: {BG}; }}
QLabel {{ color: {TXT}; background: transparent; }}

QLabel.over {{ color: {DIM}; font-size: 10px; font-weight: 600;
               letter-spacing: 1.2px; }}
QLabel.h1 {{ font-size: 18px; font-weight: 600; }}
QLabel.dim {{ color: {DIM}; font-size: 12px; }}
QLabel.metric {{ font-size: 24px; font-weight: 600; }}

QFrame.card {{ background: {PANEL}; border: 1px solid rgba(255,255,255,0.08);
               border-radius: 14px; }}
QFrame#Rail {{ background: rgba(20,20,22,0.5); border-right: 1px solid rgba(255,255,255,0.08); }}
QFrame#Topbar {{ background: rgba(20,20,22,0.6);
                 border-bottom: 1px solid rgba(255,255,255,0.08); border-radius: 0; }}
QFrame#Side {{ background: rgba(20,20,22,0.5); border-left: 1px solid rgba(255,255,255,0.08); }}
QFrame#CamTile {{ background: #000000; border: 1px solid rgba(255,255,255,0.08);
                  border-radius: 14px; }}
QFrame#StatTile {{
  background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
              stop:0 #1e1e22, stop:1 #17171a);
  border: 1px solid rgba(255,255,255,0.14); border-radius: 14px;
}}
QFrame#StatTile QLabel {{ background: transparent; border: none; }}

/* web .btn: white primary; #Ghost: dark secondary; no size shift on hover */
QPushButton {{
  background: #FFFFFF; color: #0C0C0E; border: 1px solid #FFFFFF; border-radius: 10px;
  padding: 11px 24px; font-weight: 700; font-size: 13px;
}}
QPushButton:hover {{ background: #E5E5E5; border-color: #E5E5E5; }}
QPushButton:disabled {{ background: {CARD2}; color: {DIM}; border: 1px solid rgba(255,255,255,0.08); }}
QPushButton#Ghost {{
  background: {PANEL}; color: {TXT}; border: 1px solid rgba(255,255,255,0.16);
  padding: 11px 20px; font-weight: 700; font-size: 13px;
}}
QPushButton#Ghost:hover {{ background: #232326; border-color: rgba(255,255,255,0.16); color: white; }}
QPushButton#Teal {{
  background: {PANEL}; color: {TXT}; border: 1px solid rgba(255,255,255,0.16);
  border-radius: 10px; padding: 11px 24px; font-weight: 700; font-size: 13px;
}}
QPushButton#Teal:hover {{ background: #232326; }}

QPushButton#RailBtn {{
  background: transparent; border: none; border-radius: 10px;
  font-size: 18px; padding: 12px 0;
}}
QPushButton#RailBtn:hover {{ background: rgba(255,255,255,0.1); }}
QPushButton#RailBtn:checked {{ background: rgba(255,255,255,0.1);
  border-left: 3px solid #E5E5E5; }}

QLineEdit, QComboBox, QSpinBox {{
  background: {PANEL}; color: {TXT}; border: 1px solid rgba(255,255,255,0.08);
  border-radius: 9px; padding: 8px 12px; selection-background-color: #2F81F7;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
  border: 1px solid rgba(255,255,255,0.4); background: #1A1A1C; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
  background: {PANEL}; color: {TXT}; border: 1px solid rgba(255,255,255,0.08);
  selection-background-color: #2F81F7; outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button {{
  background: transparent; border: none; width: 14px;
}}
QCheckBox {{ color: {TXT}; spacing: 8px; }}
QCheckBox::indicator {{
  width: 18px; height: 18px; border-radius: 5px;
  border: 1px solid rgba(255,255,255,0.16); background: {PANEL};
}}
QCheckBox::indicator:checked {{ background: #FFFFFF; border-color: #FFFFFF; }}

QGroupBox {{
  background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.14);
  border-radius: 12px;
  margin-top: 16px; padding: 16px 12px 10px 12px; font-weight: 600;
}}
QGroupBox::title {{
  subcontrol-origin: margin; left: 14px; top: 4px;
  color: {DIM}; font-size: 10px; letter-spacing: 1.4px;
}}

QListWidget {{
  background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
  border-radius: 10px; padding: 4px; color: {TXT}; outline: none;
}}
QListWidget::item {{ padding: 10px 12px; border-radius: 10px; margin: 3px;
                     border-left: 3px solid transparent; }}
QListWidget::item:selected {{ background: {PANEL}; border-left: 3px solid #E5E5E5; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: rgba(255,255,255,0.14); border-radius: 8px;
                               min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: {PANEL}; color: {TXT}; border: 1px solid rgba(255,255,255,0.16);
            padding: 7px; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid rgba(255,255,255,0.08); }}
QScrollArea {{ background: transparent; }}
"""


class EngineBridge(QObject):
    """Marshals per-camera engine events from worker threads to the GUI."""

    frame_ready = Signal(int, object)          # cam_idx, np.ndarray (annotated BGR)
    state_changed = Signal(int, str, str)      # cam_idx, state, detail
    history_changed = Signal(int, list)        # cam_idx, history list
    alert_fired = Signal(int, int)             # cam_idx, alert_seq


class CameraPipeline(QObject):
    """Everything one camera needs, running on its own worker thread:
    VideoSource → BodyTracker → shake-comp motion → AlertEngine → annotated
    frame. The GUI thread only renders what this emits."""

    def __init__(self, idx: int, cam_cfg: dict, global_cfg: dict, bridge: EngineBridge) -> None:
        super().__init__()
        self.idx = idx
        self.name = cam_cfg.get("name", f"Camera {idx + 1}")
        self.bridge = bridge
        self.body = BodyTracker()
        self._shake = GlobalMotionEstimator()
        self._crop_cmp = ComparedCrop()
        # per-camera engine cfg: same thresholds + this camera's source
        cfg = dict(global_cfg)
        cfg["source"] = {
            "kind": cam_cfg.get("kind", "webcam"),
            "rtsp_url": cam_cfg.get("rtsp_url", ""),
            "webcam_index": int(cam_cfg.get("webcam_index", 0)),
        }
        self.cfg = cfg
        self.engine = AlertEngine(cfg, snapshot_fn=self._jpeg, camera_name=self.name)
        self.source = VideoSource(cfg)
        self.scene = SceneWatcher(interval_s=float(global_cfg.get("scene_interval_s", 60.0)))
        ilmu_key = (global_cfg.get("ilmu_key") or "").strip()
        gemini_key = (global_cfg.get("gemini_key") or "").strip()
        self._ilmu_key, self._gemini_key = ilmu_key, gemini_key
        if ilmu_key or gemini_key:
            self.scene.start(self._scene_frame_b64, gemini_key, ilmu_key=ilmu_key)
        self.engine.attach_watcher(self.scene)
        # one-shot AI gate wiring (web: sceneCheckNow)
        self.engine.set_frame_grabber(self._scene_frame_b64, ilmu_key=ilmu_key,
                                      gemini_key=gemini_key)
        # wire camera controls to the first RTSP camera's host
        if cam_cfg.get("kind") == "rtsp":
            host = (cam_cfg.get("rtsp_url") or "").split("//")[-1].split("/")[0].split(":")[0]
            tc = global_cfg.get("tapo_control", {})
            self.engine.configure_camera(host, tc.get("username", ""), tc.get("password", ""))

        self._annotated: np.ndarray | None = None
        self._jpeg_bytes: bytes | None = None
        self._posture = "NO_BODY"
        self._body_angle: float | None = None
        self._people = 0
        self._fps = 0.0
        self._last_state = IDLE
        self._stop_flag = False

    # -- frame providers ---------------------------------------------------------
    def _jpeg(self) -> bytes | None:
        return self._jpeg_bytes

    def _scene_frame_b64(self) -> str | None:
        frame = self.source.read()
        if frame is None:
            return None
        small = cv2.resize(frame, (640, int(frame.shape[0] * 640 / max(frame.shape[1], 1))))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buf.tobytes()).decode() if ok else None

    # -- worker thread -------------------------------------------------------------
    def start(self) -> None:
        t = QThread(self)
        t.started.connect(self._work)
        self._thread = t
        t.start()

    def _work(self) -> None:
        last_analysis = 0.0
        frame_count = 0
        fps_window = time.monotonic()
        last_grab_seq = -1
        prev_centre = None
        present_run = absent_run = 0
        person_stable = False
        while not self._stop_flag:
            frame = self.source.read()
            now = time.monotonic()
            if frame is None:
                self._stop_flag.wait(0.08)
                continue
            grab_seq = getattr(self.source, "_grab_seq", 0)
            if grab_seq != last_grab_seq:
                frame_count += 1
                last_grab_seq = grab_seq
            if now - fps_window >= 1.0:
                self._fps = frame_count / max(now - fps_window, 1e-3)
                frame_count = 0
                fps_window = now

            if now - last_analysis < ANALYSE_EVERY:
                self._stop_flag.wait(0.02)
                continue
            last_analysis = now

            body = self.body.update(frame)
            display = frame.copy()

            cam_dx = cam_dy = None
            try:
                est = self._shake.estimate_shift(frame)
                if est is not None:
                    cam_dx, cam_dy = est
            except Exception:
                pass

            # presence debounce (desktop strength): 4-in / 8-out
            if body.present:
                present_run += 1
                absent_run = 0
            else:
                absent_run += 1
                present_run = 0
            if not person_stable:
                if present_run >= 4:
                    person_stable = True
                else:
                    body.present = False
            elif absent_run >= 8:
                person_stable = False

            if body.present:
                self._posture, self._body_angle, self._people = (
                    body.posture, body.body_angle, body.people)
                x, y, w, h = body.bbox
                pad_x, pad_y = int(w * 0.15), int(h * 0.15)
                x0, y0 = max(x - pad_x, 0), max(y - pad_y, 0)
                x1 = min(x + w + pad_x, frame.shape[1])
                y1 = min(y + h + pad_y, frame.shape[0])
                crop = frame[y0:y1, x0:x1]
                motion = None
                if crop.size:
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    motion = self._crop_cmp.compare(
                        gray, cam_dx, cam_dy,
                        max(x1 - x0, 1) / max(frame.shape[1], 1),
                        max(y1 - y0, 1) / max(frame.shape[0], 1))
                shift = None
                if prev_centre is not None:
                    shift = ((body.center[0] - prev_centre[0]) ** 2
                             + (body.center[1] - prev_centre[1]) ** 2) ** 0.5
                prev_centre = body.center
                display = draw_body(display, body)
            else:
                self._posture, self._body_angle, self._people = "NO_BODY", None, body.people
                motion = shift = None
                prev_centre = None
                cv2.putText(display, "No person in view", (16, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 179, 255), 2)

            self.engine.update(
                present=body.present, posture=self._posture, body_angle=self._body_angle,
                patch_motion=motion, center_shift=shift, center=body.center,
                frame_bgr=frame,
            )
            verdict = self.scene.snapshot()
            if verdict is not None or self.engine.scene_verdict is not None:
                self.engine.set_scene_verdict(verdict)

            state = self.engine.snapshot()["state"]
            if state != self._last_state:
                self._last_state = state
                self.bridge.state_changed.emit(
                    self.idx, state, self.engine.state_detail)
                if state == ALERTED:
                    self.bridge.alert_fired.emit(self.idx, self.engine.alert_seq)

            ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                self._jpeg_bytes = buf.tobytes()
            self._annotated = display
            self.bridge.frame_ready.emit(self.idx, display)

            hist = self.engine.history
            if hist and getattr(self, "_hist_len", 0) != len(hist):
                self._hist_len = len(hist)
                self.bridge.history_changed.emit(self.idx, list(hist))

    def snapshot(self) -> dict:
        snap = self.engine.snapshot()
        snap.update({
            "posture": self._posture,
            "body_angle": self._body_angle,
            "people": self._people,
            "fps": self._fps,
            "scene": self.scene.snapshot(),
            "name": self.name,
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
        t = getattr(self, "_thread", None)
        if t is not None:
            t.wait(2000)


def to_qimage(frame_bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)


class CamTile(QFrame):
    """One camera tile: header (name+badge), video+HUD, footer (state/fps)."""

    def __init__(self, idx: int, name: str, parent=None) -> None:
        super().__init__(parent)
        self.idx = idx
        self.setObjectName("CamTile")
        self.setMinimumSize(420, 320)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)

        head = QFrame()
        head.setStyleSheet(
            f"background: {PANEL}; border-bottom: 1px solid {LINE}; border: none;")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(10, 6, 10, 6)
        self.name_lbl = QLabel(name.upper())
        self.name_lbl.setStyleSheet(
            "color: rgba(255,255,255,0.85); font-size: 10px; letter-spacing: 1px; "
            "font-weight: 600; background: transparent;")
        hl.addWidget(self.name_lbl)
        hl.addStretch(1)
        self.badge = QLabel("\u25CF OFFLINE")
        self.badge.setStyleSheet(
            f"background: {CARD2}; color: {DIM}; border-radius: 9px; "
            "padding: 2px 10px; font-weight: 700; font-size: 10px;")
        hl.addWidget(self.badge)
        lay.addWidget(head)

        self.video = QLabel("Connecting…")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(400, 260)
        self.video.setStyleSheet("background: #000; color: #8A8A8A; font-size: 13px; border: none;")
        lay.addWidget(self.video, 1)
        self.hud = HudOverlay(self.video)
        self.hud.setGeometry(0, 0, 400, 260)
        self.hud.show()

        foot = QFrame()
        foot.setStyleSheet(
            f"background: {PANEL}; border-top: 1px solid {LINE}; border: none;")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(10, 5, 10, 5)
        self.state_lbl = QLabel("IDLE")
        self.state_lbl.setStyleSheet(f"color: {DIM}; font-weight: 700; font-size: 11px; background: transparent;")
        fl.addWidget(self.state_lbl)
        self.info_lbl = QLabel("—")
        self.info_lbl.setStyleSheet(f"color: {DIM}; font-size: 11px; background: transparent;")
        fl.addWidget(self.info_lbl, 1)
        self.fps_lbl = QLabel("")
        self.fps_lbl.setStyleSheet("color: #EDEDED; font-weight: 700; font-size: 11px; background: transparent;")
        fl.addWidget(self.fps_lbl)
        lay.addWidget(foot)

    def set_frame(self, frame_bgr) -> None:
        self.video.setPixmap(QPixmap.fromImage(to_qimage(frame_bgr).scaled(
            self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))
        self.hud.setGeometry(0, 0, self.video.width(), self.video.height())


class SettingsPanel(QWidget):
    """Sidebar: cameras editor, thresholds, AI keys, Telegram, Tapo controls."""

    def __init__(self, cfg: dict, on_save, on_test_msg, on_control, on_autodetect, parent=None) -> None:
        super().__init__(parent)
        self._on_save, self._on_test = on_save, on_test_msg
        self._on_control = on_control
        self._on_autodetect = on_autodetect
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        def field(grid, label, widget, row):
            cap = QLabel(label)
            cap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
            grid.addWidget(cap, row, 0)
            grid.addWidget(widget, row, 1)

        # ── cameras ──
        cams = QGroupBox("CAMERA SOURCES")
        cv_ = QVBoxLayout(cams)
        cv_.setSpacing(6)
        self._cam_rows = []
        for i, cam in enumerate(cfg.get("cameras", [])):
            cv_.addWidget(self._cam_row(cam, i))
        add_btn = QPushButton("＋ Add camera")
        add_btn.setObjectName("Ghost")
        add_btn.clicked.connect(self._add_cam)
        cv_.addWidget(add_btn)
        note = QLabel("Each camera gets its own tile, skeleton AI and alerts in the grid.")
        note.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        note.setWordWrap(True)
        cv_.addWidget(note)
        lay.addWidget(cams)

        # ── thresholds ──
        al = QGroupBox("ALERT THRESHOLDS")
        av = QVBoxLayout(al)
        av.setSpacing(6)
        self.still_seconds = QSpinBox()
        self.still_seconds.setRange(30, 1800)
        self.still_seconds.setSingleStep(30)
        self.still_seconds.setValue(int(cfg["monitor"]["still_seconds"]))
        self.still_seconds.setSuffix(" s")
        self.night_seconds = QSpinBox()
        self.night_seconds.setRange(30, 1800)
        self.night_seconds.setSingleStep(30)
        self.night_seconds.setValue(int(cfg["monitor"]["night_seconds"]))
        self.night_seconds.setSuffix(" s")
        self.test_duration = QSpinBox()
        self.test_duration.setRange(5, 60)
        self.test_duration.setValue(int(cfg["test"]["duration_s"]))
        self.test_duration.setSuffix(" s")
        for label, w in (("Stillness until suspicion", self.still_seconds),
                         ("Night stillness (22:00–07:00)", self.night_seconds),
                         ("Consciousness test duration", self.test_duration)):
            cap = QLabel(label)
            cap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
            av.addWidget(cap)
            av.addWidget(w)
        self.use_siren = QCheckBox("Camera siren (Tapo)")
        self.use_siren.setChecked(cfg["test"]["use_siren"])
        self.use_spotlight = QCheckBox("Camera spotlight (Tapo)")
        self.use_spotlight.setChecked(cfg["test"]["use_spotlight"])
        self.use_beep = QCheckBox("Local beep")
        self.use_beep.setChecked(cfg["test"]["use_local_beep"])
        for w in (self.use_siren, self.use_spotlight, self.use_beep):
            av.addWidget(w)
        lay.addWidget(al)

        # ── AI scene watcher ──
        tg = QGroupBox("AI SCENE CHECKER (TUAI VISION)")
        vl = QVBoxLayout(tg)
        vl.setSpacing(6)
        cap = QLabel("ILMU key (api.ilmu.ai) — the AI that fact-checks before every alarm")
        cap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(cap)
        default_key = os.environ.get("TUAI_ILMU_KEY", "")
        self.ilmu_key = QLineEdit((cfg.get("ilmu_key", "") or default_key))
        self.ilmu_key.setEchoMode(QLineEdit.Password)
        self.ilmu_key.setPlaceholderText("ILMU API key")
        vl.addWidget(self.ilmu_key)
        link = QLabel('<a href="https://console.ilmu.ai" style="color:#58A6FF;">Get a key at console.ilmu.ai</a>')
        link.setOpenExternalLinks(True)
        vl.addWidget(link)
        gcap = QLabel("Gemini key (optional fallback)")
        gcap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(gcap)
        self.gemini_key = QLineEdit(cfg.get("gemini_key", ""))
        self.gemini_key.setEchoMode(QLineEdit.Password)
        self.gemini_key.setPlaceholderText("Google AI Studio key (optional)")
        vl.addWidget(self.gemini_key)
        icap = QLabel("Idle check interval — auto-tightens to 8s on suspicion")
        icap.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        vl.addWidget(icap)
        self.scene_interval = QSpinBox()
        self.scene_interval.setRange(10, 300)
        self.scene_interval.setValue(int(cfg.get("scene_interval_s", 60)))
        self.scene_interval.setSuffix(" s")
        vl.addWidget(self.scene_interval)
        lay.addWidget(tg)

        # ── Telegram ──
        tg2 = QGroupBox("TELEGRAM FAMILY ALERTS")
        tl = QVBoxLayout(tg2)
        tl.setSpacing(6)
        self.bot_token = QLineEdit(cfg["telegram"]["bot_token"])
        self.bot_token.setEchoMode(QLineEdit.Password)
        self.bot_token.setPlaceholderText("token from @BotFather")
        self.chat_ids = QLineEdit(", ".join(str(c) for c in cfg["telegram"]["chat_ids"]))
        self.chat_ids.setPlaceholderText("auto-detected below")
        tl.addWidget(QLabel("Bot token"))
        tl.addWidget(self.bot_token)
        tl.addWidget(QLabel("Chat ids (comma separated)"))
        tl.addWidget(self.chat_ids)
        hrow = QHBoxLayout()
        b_auto = QPushButton("📥 Auto-detect chat ids")
        b_auto.setObjectName("Ghost")
        b_auto.clicked.connect(self._autodetect)
        b_test = QPushButton("🧪 Send test")
        b_test.setObjectName("Ghost")
        b_test.clicked.connect(self._test)
        hrow.addWidget(b_auto)
        hrow.addWidget(b_test)
        tl.addLayout(hrow)
        lay.addWidget(tg2)

        # ── camera controls (desktop-exclusive) ──
        tc = QGroupBox("CAMERA CONTROLS (siren / spotlight / PTZ)")
        tv = QVBoxLayout(tc)
        tv.setSpacing(6)
        self.tapo_user = QLineEdit(cfg.get("tapo_control", {}).get("username", ""))
        self.tapo_user.setPlaceholderText("Camera Account username")
        self.tapo_pass = QLineEdit(cfg.get("tapo_control", {}).get("password", ""))
        self.tapo_pass.setEchoMode(QLineEdit.Password)
        self.tapo_pass.setPlaceholderText("Camera Account password")
        tv.addWidget(self.tapo_user)
        tv.addWidget(self.tapo_pass)
        grid = QGridLayout()
        grid.setSpacing(6)
        specs = [
            ("🚨 Siren ON", "siren_on"), ("🔇 Siren OFF", "siren_off"),
            ("💡 Spotlight ON", "light_on"), ("🌓 Spotlight OFF", "light_off"),
            ("← Pan left", "left"), ("→ Pan right", "right"),
            ("↑ Tilt up", "up"), ("↓ Tilt down", "down"),
        ]
        for i, (label, action) in enumerate(specs):
            b = QPushButton(label)
            b.setStyleSheet(
                f"background: {CARD2}; color: {TXT}; border: 1px solid {LINE}; "
                "border-radius: 8px; padding: 8px 10px; font-weight: 600; font-size: 12px;")
            b.clicked.connect(lambda _=False, a=action: self._control(a))
            grid.addWidget(b, i // 2, i % 2)
        tv.addLayout(grid)
        self.control_status = QLabel("")
        self.control_status.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        tv.addWidget(self.control_status)
        lay.addWidget(tc)

        b_save = QPushButton("💾 Save settings")
        b_save.setObjectName("Ghost")
        b_save.clicked.connect(self._save)
        lay.addWidget(b_save)
        lay.addStretch(1)

    # -- camera rows editor ------------------------------------------------------
    def _cam_row(self, cam: dict, i: int) -> QFrame:
        frame = QFrame()
        frame.setStyleSheet(
            f"background: {CARD2}; border: 1px solid {LINE}; border-radius: 9px;")
        g = QGridLayout(frame)
        g.setContentsMargins(8, 8, 8, 8)
        g.setSpacing(4)
        name = QLineEdit(cam.get("name", f"Camera {i + 1}"))
        name.setPlaceholderText("Camera name")
        kind = QComboBox()
        kind.addItems(["webcam", "rtsp"])
        kind.setCurrentText(cam.get("kind", "webcam"))
        url = QLineEdit(cam.get("rtsp_url", ""))
        url.setPlaceholderText("rtsp://user:pass@ip:554/stream1")
        index = QSpinBox()
        index.setRange(0, 5)
        index.setValue(int(cam.get("webcam_index", 0)))
        remove = QPushButton("🗑")
        remove.setFixedWidth(36)
        remove.clicked.connect(lambda: self._remove_cam(frame))
        g.addWidget(name, 0, 0, 1, 2)
        g.addWidget(kind, 1, 0)
        g.addWidget(index, 1, 1)
        g.addWidget(url, 2, 0, 1, 2)
        g.addWidget(remove, 0, 2)
        frame._widgets = {"name": name, "kind": kind, "url": url, "index": index}
        self._cam_rows.append(frame)
        return frame

    def _add_cam(self) -> None:
        n = len(self._cam_rows) + 1
        self._cam_row({"name": f"Camera {n}", "kind": "webcam",
                       "rtsp_url": "", "webcam_index": 0}, n - 1)
        self.layout().itemAt(0).widget().layout().itemAt(len(self._cam_rows) - 1).widget() \
            if False else None
        # re-insert before the Add button: find the cams group box
        cams_box = self._cam_rows[0].parentWidget()
        cams_box.layout().insertWidget(len(self._cam_rows) - 1, self._cam_rows[-1])

    def _remove_cam(self, frame: QFrame) -> None:
        if len(self._cam_rows) <= 1:
            return
        self._cam_rows.remove(frame)
        frame.setParent(None)
        frame.deleteLater()

    # -- actions -------------------------------------------------------------------
    def collect(self, cfg: dict) -> dict:
        cams = []
        for row in self._cam_rows:
            w = row._widgets
            cams.append({
                "name": w["name"].text().strip() or "Camera",
                "kind": w["kind"].currentText(),
                "rtsp_url": w["url"].text().strip(),
                "webcam_index": w["index"].value(),
            })
        cfg["cameras"] = cams
        cfg["monitor"]["still_seconds"] = float(self.still_seconds.value())
        cfg["monitor"]["night_seconds"] = float(self.night_seconds.value())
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
        cfg["tapo_control"] = {"username": self.tapo_user.text().strip(),
                               "password": self.tapo_pass.text().strip()}
        return cfg

    def _save(self) -> None:
        self._on_save(self.collect(load()))
        QMessageBox.information(self, "TuAI Watch", "Settings saved.")

    def _test(self) -> None:
        self._on_test(self.collect(load()))

    def _autodetect(self) -> None:
        self._on_autodetect(self.collect(load()))

    def _control(self, action: str) -> None:
        self._on_control(action, self.collect(load()))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TuAI Watch — grandma guardian")
        self.resize(1380, 860)
        self.cfg = load()
        self.pipes: list[CameraPipeline] = []
        self.tiles: list[CamTile] = []
        self.bridge = EngineBridge()
        self.bridge.frame_ready.connect(self._on_frame)
        self.bridge.state_changed.connect(self._on_state)
        self.bridge.history_changed.connect(self._on_history)
        self.bridge.alert_fired.connect(self._on_alert)
        self._session_started = None
        self._running = False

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

        # ── main column ─────────────────────────────────────────────────────
        main = QWidget()
        main.setStyleSheet("background: #0D1117;")
        mv = QVBoxLayout(main)
        mv.setContentsMargins(16, 10, 16, 12)
        mv.setSpacing(10)

        # top bar — web parity: full-width header strip, clock + status pill
        topbar = QFrame()
        topbar.setObjectName("Topbar")
        tl = QHBoxLayout(topbar)
        tl.setContentsMargins(22, 12, 22, 12)
        t1 = QLabel("TUAI WATCH")
        t1.setStyleSheet(
            f"font-size: 15px; font-weight: 700; color: {TXT}; letter-spacing: 1.2px;")
        t2 = QLabel("/ Elder Monitoring")
        t2.setStyleSheet(f"color: {DIM}; font-size: 13px;")
        tl.addWidget(t1)
        tl.addWidget(t2)
        tl.addStretch(1)
        self.clock_lbl = QLabel("--:--:--")
        self.clock_lbl.setStyleSheet(
            f"color: {DIM}; font-size: 13px; font-family: 'Consolas', monospace;")
        tl.addWidget(self.clock_lbl)
        self.header_pill = QLabel("\u25CF OFFLINE")
        self.header_pill.setStyleSheet(
            f"background: {CARD2}; color: {DIM}; border-radius: 11px; "
            "padding: 5px 14px; font-weight: 700; font-size: 11px;")
        tl.addWidget(self.header_pill)
        self._pill_pulse = PulseDot(self.header_pill, low=0.55, period_ms=1600)
        mv.addWidget(topbar)

        # stat cards (web parity)
        srow = QHBoxLayout()
        srow.setSpacing(14)

        def stat_card(title):
            c = QFrame()
            c.setObjectName("StatTile")
            cl = QVBoxLayout(c)
            cl.setContentsMargins(16, 12, 16, 12)
            cl.setSpacing(3)
            cap = QLabel(title)
            cap.setStyleSheet(
                f"color: #9CA3AF; font-size: 12px; font-weight: 500; background: transparent;")
            val = QLabel("0")
            val.setStyleSheet(
                f"color: {TXT}; font-size: 26px; font-weight: 700; "
                "font-family: 'Consolas', monospace; background: transparent;")
            cl.addWidget(cap)
            cl.addWidget(val)
            return c, val

        s1, self.stat_cams = stat_card("ACTIVE CAMERAS")
        s2, self.stat_people = stat_card("PEOPLE DETECTED")
        s3, self.stat_alerts = stat_card("ACTIVE ALERTS")
        s4, self.stat_time = stat_card("ACTIVE FOR")
        for c in (s1, s2, s3, s4):
            srow.addWidget(c, 1)
        mv.addLayout(srow)

        # controls row (web parity: above the grid, always visible)
        crow = QHBoxLayout()
        crow.setSpacing(10)
        self.b_start = QPushButton("Start watching  ▶")
        self.b_start.setStyleSheet(
            "background: #FFFFFF; color: #0C0C0E; border: 1px solid #FFFFFF; "
            "border-radius: 10px; padding: 11px 24px; font-weight: 700; font-size: 13px;")
        self.b_start.clicked.connect(self.start)
        self.b_stop = QPushButton("\u25A0 Stop")
        self.b_stop.setObjectName("Ghost")
        self.b_stop.clicked.connect(self.stop)
        self.b_stop.setEnabled(False)
        self.b_ack = QPushButton("\u2713 All clear")
        self.b_ack.setObjectName("Ghost")
        self.b_ack.clicked.connect(self.acknowledge)
        self.b_ack.setEnabled(False)
        crow.addWidget(self.b_start)
        crow.addWidget(self.b_stop)
        crow.addWidget(self.b_ack)
        crow.addStretch(1)
        mv.addLayout(crow)

        # camera grid (scrollable)
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setFrameShape(QFrame.NoFrame)
        self.grid_scroll.setStyleSheet("background: transparent; border: none;")
        grid_holder = QWidget()
        grid_holder.setStyleSheet("background: transparent;")
        self.grid = QGridLayout(grid_holder)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        self._grid_empty = QLabel("No cameras configured — add one in Configuration.")
        self._grid_empty.setAlignment(Qt.AlignCenter)
        self._grid_empty.setStyleSheet(f"color: {DIM}; font-size: 14px; padding: 60px;")
        self.grid.addWidget(self._grid_empty, 0, 0)
        self.grid_scroll.setWidget(grid_holder)
        mv.addWidget(self.grid_scroll, 1)

        shell.addWidget(main, 1)

        # ── right side: events / configuration ─────────────────────────────
        side = QFrame()
        side.setObjectName("Side")
        side.setFixedWidth(350)
        right = QVBoxLayout(side)
        right.setContentsMargins(12, 12, 12, 12)
        right.setSpacing(8)

        seg_holder = QFrame()
        seg_holder.setStyleSheet(
            f"background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px;")
        seg = QHBoxLayout(seg_holder)
        seg.setContentsMargins(2, 2, 2, 2)
        seg.setSpacing(2)
        self.seg_events = QPushButton("LIVE ALERTS")
        self.seg_config = QPushButton("CONFIGURATION")
        for b in (self.seg_events, self.seg_config):
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(
                f"background: transparent; color: {DIM}; border: none; border-radius: 6px; "
                "padding: 7px 4px; font-weight: 600; font-size: 11px; letter-spacing: 1px;")
            seg.addWidget(b, 1)
        self.seg_events.setChecked(True)
        self.seg_events.clicked.connect(lambda: self._seg(0))
        self.seg_config.clicked.connect(lambda: self._seg(1))
        right.addWidget(seg_holder)

        self.events_page = QWidget()
        ep = QVBoxLayout(self.events_page)
        ep.setContentsMargins(0, 0, 0, 0)
        ep.setSpacing(8)
        self.history = QListWidget()
        self._hist_placeholder()
        ep.addWidget(self.history, 1)
        self.b_ack2 = QPushButton("\u2713 Acknowledge all clear")
        self.b_ack2.setObjectName("Ghost")
        self.b_ack2.clicked.connect(self.acknowledge)
        ep.addWidget(self.b_ack2)
        right.addWidget(self.events_page, 1)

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
                                      self._control_action, self._autodetect)
        iv.addWidget(self.settings)
        iv.addStretch(1)
        scroll.setWidget(inner)
        cp.addWidget(scroll)
        self.config_page.setVisible(False)
        right.addWidget(self.config_page, 1)

        shell.addWidget(side)

        # status bar
        sb = QStatusBar()
        sb.setStyleSheet(
            f"background: {PANEL}; color: {DIM}; border-top: 1px solid {LINE}; font-size: 11px;")
        sb.setSizeGripEnabled(False)
        self.statusbar_model = QLabel("AI: loading…")
        self.statusbar_priv = QLabel("🔒 On-device processing · only alert snapshots leave")
        sb.addPermanentWidget(self.statusbar_priv)
        sb.addPermanentWidget(self.statusbar_model)
        self.setStatusBar(sb)

        about = QAction("About", self)
        about.setShortcut("F1")
        about.triggered.connect(self._show_about)
        self.addAction(about)

        # render timer (GUI thread only renders; worker threads analyse)
        self._render = QTimer(self)
        self._render.timeout.connect(self._tick)
        self._render.start(80)
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._clock_tick)
        self._clock.start(1000)

    # -- grid management ------------------------------------------------------
    def _build_grid(self) -> None:
        for t in self.tiles:
            t.setParent(None)
            t.deleteLater()
        self.tiles = []
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        cams = self.cfg.get("cameras", [])
        if not cams:
            self.grid.addWidget(self._grid_empty, 0, 0)
            return
        cols = 1 if len(cams) == 1 else 2
        for i, cam in enumerate(cams):
            tile = CamTile(i, cam.get("name", f"Camera {i + 1}"))
            self.tiles.append(tile)
            self.grid.addWidget(tile, i // cols, i % cols)

    # -- pipeline lifecycle ------------------------------------------------------
    def start(self) -> None:
        cfg = self.settings.collect(load())
        save(cfg)
        self.cfg = cfg
        if not cfg.get("cameras"):
            QMessageBox.information(self, "TuAI Watch",
                                    "No cameras configured — add one first.")
            return
        self._build_grid()
        self.pipes = []
        for i, cam in enumerate(cfg["cameras"]):
            pipe = CameraPipeline(i, cam, cfg, self.bridge)
            self.pipes.append(pipe)
            pipe.start()
        self._session_started = time.time()
        self._running = True
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.b_ack.setEnabled(True)

    def stop(self) -> None:
        for p in self.pipes:
            p.stop()
        self.pipes = []
        self._running = False
        self.b_start.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.b_ack.setEnabled(False)
        for t in self.tiles:
            t.badge.setText("\u25CF OFFLINE")
            t.badge.setStyleSheet(
                f"background: {CARD2}; color: {DIM}; border-radius: 9px; "
                "padding: 2px 10px; font-weight: 700; font-size: 10px;")
            t.state_lbl.setText("IDLE")
            t.info_lbl.setText("—")
        self.header_pill.setText("\u25CF OFFLINE")
        self._pill_pulse.stop()
        self.stat_cams.setText("0")

    def acknowledge(self) -> None:
        for p in self.pipes:
            p.engine.acknowledge()

    def _save_cfg(self, cfg: dict) -> None:
        self.cfg = cfg
        save(cfg)

    def _control_action(self, action: str, cfg: dict) -> None:
        from tuai.camera_controls import TapoControls
        url = next((c.get("rtsp_url", "") for c in cfg.get("cameras", [])
                    if c.get("kind") == "rtsp"), "")
        m = re.match(r"rtsps?://([^:]+):([^@]+)@([^/:]+)", url)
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
        if action in fn:
            ok = fn[action]()
            self.settings.control_status.setText(
                f"{action}: {'OK' if ok else 'failed (suspension or unsupported)'}")
        elif action in ("left", "right", "up", "down"):
            angles = {"left": 350, "right": 10, "up": 80, "down": 100}
            try:
                with tc._lock:
                    tc._tapo.moveMotorStep(angles[action])
                self.settings.control_status.setText(f"PTZ {action}: OK")
            except Exception as e:
                self.settings.control_status.setText(f"PTZ {action}: {str(e)[:80]}")

    def _autodetect(self, cfg: dict) -> None:
        """Web parity: pull chat ids from getUpdates."""
        import requests
        token = (cfg.get("telegram", {}).get("bot_token") or "").strip()
        if not token:
            QMessageBox.information(self, "TuAI Watch", "Enter the bot token first.")
            return
        try:
            r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10)
            data = r.json()
            ids = []
            for u in data.get("result", []):
                m = u.get("message") or u.get("channel_post") or {}
                if m.get("chat", {}).get("id"):
                    ids.append(str(m["chat"]["id"]))
            if not ids:
                QMessageBox.information(
                    self, "TuAI Watch", "No chats found. Message the bot first, then retry.")
                return
            self.settings.chat_ids.setText(", ".join(sorted(set(ids))))
            QMessageBox.information(self, "TuAI Watch",
                                    f"Detected chat ids: {', '.join(sorted(set(ids)))}")
        except Exception as e:
            QMessageBox.warning(self, "TuAI Watch", f"Failed: {e}")

    def _test_message(self, cfg: dict) -> None:
        ok = notifier.send_message(
            cfg, notifier.alert_text("test", "TuAI Watch is wired up.", camera_name=""))
        QMessageBox.information(
            self, "TuAI Watch", "Sent to Telegram." if ok else "Telegram not configured.")

    def _on_alert(self, idx: int, seq: int) -> None:
        QApplication.beep()

    # -- signal slots ---------------------------------------------------------
    def _on_frame(self, idx: int, frame) -> None:
        if idx < len(self.tiles):
            self.tiles[idx].set_frame(frame)

    def _on_state(self, idx: int, state: str, detail: str) -> None:
        if idx >= len(self.tiles):
            return
        t = self.tiles[idx]
        color = STATE_QCOLOR.get(state, DIM)
        t.badge.setText(f"\u25CF {state}")
        t.badge.setStyleSheet(
            f"background: {CARD2}; color: {color}; border-radius: 9px; "
            "padding: 2px 10px; font-weight: 700; font-size: 10px;")
        t.state_lbl.setText(state)
        t.state_lbl.setStyleSheet(f"color: {color}; font-weight: 700; font-size: 11px;")
        t.info_lbl.setText(detail or "—")
        t.hud.set_state(QColor(color), state != IDLE)

    def _on_history(self, idx: int, hist: list) -> None:
        self.history.clear()
        if not hist:
            self._hist_placeholder()
            return
        name = self.tiles[idx].name_lbl.text() if idx < len(self.tiles) else f"Camera {idx + 1}"
        for h in hist:
            color_hex, label = EVENT_COLORS.get(h["kind"], (DIM, h["kind"]))
            it = QListWidgetItem(
                f"  [{name}] {h['time']} — {label}\n  {h['detail'][:100]}")
            it.setForeground(QColor(color_hex))
            self.history.insertItem(0, it)

    def _hist_placeholder(self) -> None:
        it = QListWidgetItem(
            "  No events yet. When something abnormal happens, it shows up here.")
        it.setForeground(QColor("#8A8A8A"))
        self.history.insertItem(0, it)

    # -- navigation ------------------------------------------------------------
    def _nav_to(self, key: str) -> None:
        for k, b in self._nav.items():
            b.setChecked(k == key)
        if key == "config":
            self._seg(1)
        elif key == "events":
            self._seg(0)

    def _seg(self, idx: int) -> None:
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

    def _show_about(self) -> None:
        QMessageBox.about(
            self, "About TuAI Watch",
            "<b>TuAI Watch</b> — desktop edition, 1:1 with the web app<br><br>"
            "An AI guardian for elderly loved ones: skeleton AI, AI fact-checks "
            "before every alarm, consciousness test, Telegram family alerts.<br><br>"
            "🔒 Frames never leave this machine. Only one alert snapshot does.<br><br>"
            "Built with Malaysia's own AI · ILMUcode Jom Bina hackathon")

    # -- render loop (GUI thread: render only) -----------------------------------
    def _tick(self) -> None:
        if not self.pipes:
            self.header_pill.setText("\u25CF OFFLINE")
            return
        active = sum(1 for p in self.pipes if p.source.read() is not None)
        people = sum(p._people for p in self.pipes)
        alerts = sum(1 for p in self.pipes if p.engine.state == ALERTED)
        self.stat_cams.setText(str(active))
        self.stat_people.setText(str(people))
        self.stat_alerts.setText(str(alerts))
        total_fps = sum(p._fps for p in self.pipes)
        self.statusbar_model.setText(
            f"body {'✓' if all(p.body.available for p in self.pipes) else '✗'}"
            f"  ·  total fps: {total_fps:.0f}  ·  cameras: {len(self.pipes)}")
        live = any(p.engine.state != IDLE for p in self.pipes)
        self.header_pill.setText("\u25CF LIVE" if live else "\u25CF IDLE")
        pill = BAD if live else DIM
        self.header_pill.setStyleSheet(
            f"background: {CARD2}; color: {pill}; border-radius: 11px; "
            "padding: 5px 14px; font-weight: 700; font-size: 11px;")
        from PySide6.QtCore import QAbstractAnimation as _QAA
        if live and self._pill_pulse._anim.state() != _QAA.Running:
            self._pill_pulse.start()
        elif not live:
            self._pill_pulse.stop()

    def _clock_tick(self) -> None:
        now = datetime.now().strftime("%H:%M:%S")
        self.clock_lbl.setText(now)
        if self._running and self._session_started:
            s = int(time.time() - self._session_started)
            self.stat_time.setText(f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
                                   if s >= 3600 else f"{s // 60}:{s % 60:02d}")

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("TuAI Watch")
    app.setStyleSheet(STYLE)
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TuAI.Watch.Desktop")
    except Exception:
        pass
    icon_path = Path(__file__).resolve().parent / "assets" / "tuai.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
