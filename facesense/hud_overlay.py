"""CCTV HUD overlay widget: corner brackets, scan lines, live glow.

The signature elements that instantly read as professional surveillance
software, painted over the video feed with QPainter (QSS can't do these):

- Four white L-shaped viewfinder corner brackets (2px, inset from corners)
- Horizontal scan lines at low alpha (2px every 3px, 6% black)
- The brackets + a subtle edge glow tint to the state color while LIVE
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter, QColor, QPen, QLinearGradient
from PySide6.QtWidgets import QWidget


class HudOverlay(QWidget):
    """Transparent overlay painted above the video label inside the hero frame."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.state_color = QColor("#8A8A8A")
        self.live = False
        self.scanlines = True
        self.brackets = True

    def set_state(self, color: QColor, live: bool) -> None:
        if color != self.state_color or live != self.live:
            self.state_color = QColor(color)
            self.live = live
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if w < 40 or h < 40:
            return

        accent = QColor(self.state_color)

        # ── scan lines (subtle CRT texture) ──
        if self.scanlines:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 14))
            y = 0
            while y < h:
                painter.drawRect(0, y, w, 1)
                y += 3

        # ── corner brackets: viewfinder L-marks in the state color ──
        if self.brackets:
            inset = 10
            leg = 22
            pen = QPen(accent, 2)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            # top-left
            painter.drawLine(inset, inset, inset + leg, inset)
            painter.drawLine(inset, inset, inset, inset + leg)
            # top-right
            painter.drawLine(w - inset - leg, inset, w - inset, inset)
            painter.drawLine(w - inset, inset, w - inset, inset + leg)
            # bottom-left
            painter.drawLine(inset, h - inset - leg, inset, h - inset)
            painter.drawLine(inset, h - inset, inset + leg, h - inset)
            # bottom-right
            painter.drawLine(w - inset - leg, h - inset, w - inset, h - inset)
            painter.drawLine(w - inset, h - inset - leg, w - inset, h - inset)

        # ── live edge glow: gradient border tint in the state color ──
        if self.live:
            glow = QColor(accent)
            glow.setAlpha(38)
            pen = QPen(glow, 3)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(QRectF(1.5, 1.5, w - 3, h - 3), 10, 10)

        # ── vignette: darken corners slightly for depth ──
        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(0, 0, 0, 60))
        grad.setColorAt(0.15, QColor(0, 0, 0, 0))
        grad.setColorAt(0.85, QColor(0, 0, 0, 0))
        grad.setColorAt(1.0, QColor(0, 0, 0, 60))
        painter.setPen(Qt.NoPen)
        painter.setBrush(grad)
        painter.drawRect(0, 0, w, h)
        painter.end()
