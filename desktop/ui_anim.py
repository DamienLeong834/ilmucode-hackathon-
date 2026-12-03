"""Animations for TuAI Watch: pulse, breathe, fade — Qt property animations."""
from __future__ import annotations

from PySide6.QtCore import (QPropertyAnimation, QEasingCurve, QTimer, Qt, Signal,
                            QObject)
from PySide6.QtGui import QColor


class PulseDot(QObject):
    """Opacity pulse for a QLabel 'dot' — the LIVE indicator heartbeat.

    1.4s sine cycle, 0.35..1.0 opacity. Feels alive without being noisy.
    """

    def __init__(self, label, high=1.0, low=0.35, period_ms=1400, parent=None) -> None:
        super().__init__(parent)
        self._label = label
        self._anim = QPropertyAnimation(label, b"windowOpacity")
        self._anim.setDuration(period_ms)
        self._anim.setStartValue(high)
        self._anim.setKeyValueAt(0.5, low)
        self._anim.setEndValue(high)
        self._anim.setLoopCount(-1)
        self._anim.setEasingCurve(QEasingCurve.InOutSine)

    def start(self) -> None:
        self._label.show()
        self._anim.start()

    def stop(self) -> None:
        self._anim.stop()
        self._label.setWindowOpacity(1.0)


class Breather(QObject):
    """Color breathing for a QLabel: fade a text/foreground color between two shades.

    Used on the state banner during TESTING/ALERTED so urgency reads as motion.
    Emits nothing; drives the label's styleSheet directly on a timer.
    """

    def __init__(self, label, base_color: str, alert_color: str, period_ms=1000,
                 parent=None) -> None:
        super().__init__(parent)
        self._label = label
        self._base = QColor(base_color)
        self._alert = QColor(alert_color)
        self._t = 0.0
        self._dir = 1
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._step)
        self._active = False

    def start(self) -> None:
        self._active = True
        self._timer.start()

    def stop(self) -> None:
        self._active = False
        self._timer.stop()
        self._label.setWindowOpacity(1.0)

    def _step(self) -> None:
        if not self._active:
            return
        self._t += 0.04 * self._dir
        if self._t >= 1.0:
            self._t, self._dir = 1.0, -1
        elif self._t <= 0.0:
            self._t, self._dir = 0.0, 1
        r = int(self._base.red() + (self._alert.red() - self._base.red()) * self._t)
        g = int(self._base.green() + (self._alert.green() - self._base.green()) * self._t)
        b = int(self._base.blue() + (self._alert.blue() - self._base.blue()) * self._t)
        self._label.setWindowOpacity(0.75 + 0.25 * (1 - abs(self._t - 0.5) * 2))
