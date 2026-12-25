"""Splash screen with original owl artwork and real bootstrap progress (FR-001)."""

from __future__ import annotations

import os
import time

# Minimum time the splash stays on screen before the main window takes over.
# Override with PECHA_SPLASH_MS=<milliseconds> (0 disables the wait) or the
# --splash-ms=<milliseconds> command-line option.
DEFAULT_MIN_DURATION_MS = 3000

from pecha import APP_NAME_BANGLA
from pecha.presentation.qt import (
    QApplication,
    QColor,
    QEasingCurve,
    QFont,
    QFontDatabase,
    QLabel,
    QPainter,
    QPen,
    QPointF,
    QPolygonF,
    QProgressBar,
    QRadialGradient,
    QRectF,
    Qt,
    QVariantAnimation,
    QWidget,
)


def splash_ms_from_env() -> int:
    raw = os.environ.get("PECHA_SPLASH_MS", "").strip()
    if not raw:
        return DEFAULT_MIN_DURATION_MS
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_MIN_DURATION_MS


class SplashScreen(QWidget):
    def __init__(
        self,
        reduced_motion: bool = False,
        min_duration_ms: int | None = None,
    ) -> None:
        super().__init__(None)
        self.min_duration_ms = (
            splash_ms_from_env() if min_duration_ms is None else max(0, int(min_duration_ms))
        )
        self._shown_at: float | None = None
        self._dismissed = False
        self._finishing = False
        self.setWindowFlags(
            Qt.WindowType.SplashScreen
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setFixedSize(680, 420)
        self.reduced_motion = reduced_motion or os.environ.get("PECHA_REDUCED_MOTION") == "1"
        self._glow = 1.0 if self.reduced_motion else 0.35
        self._stage = "Starting"
        self._progress = 0.0
        self._animation = None
        self._finished = False

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setGeometry(110, 360, 460, 8)
        self.progress_bar.setStyleSheet(
            "QProgressBar { background: #1c0508; border: none; border-radius: 4px; }"
            "QProgressBar::chunk { background: #dc2626; border-radius: 4px; }"
        )
        self.stage_label = QLabel("Starting…", self)
        self.stage_label.setStyleSheet("color: #b08a8a; font-size: 11px;")
        self.stage_label.setGeometry(110, 372, 460, 20)
        self.stage_label.setAlignment(Qt.AlignmentFlag.AlignLeft)

        if not self.reduced_motion:
            self._animation = QVariantAnimation(self)
            self._animation.setStartValue(0.35)
            self._animation.setEndValue(1.0)
            self._animation.setDuration(1400)
            self._animation.setLoopCount(-1)
            self._animation.setEasingCurve(QEasingCurve.Type.InOutSine)
            self._animation.valueChanged.connect(self._on_glow)
            self._animation.start()

    # ------------------------------------------------------------------ public
    def advance(self, stage: str, fraction: float) -> None:
        self._stage = stage
        self._progress = max(0.0, min(1.0, fraction))
        self.stage_label.setText(stage + "…")
        self.progress_bar.setValue(int(self._progress * 1000))
        QApplication.processEvents()

    def finish(self, min_duration_ms: int | None = None) -> None:
        """Close the splash, honouring the minimum display duration.

        Waits (pumping events so the glow animation keeps running) until the
        splash has been visible for at least the minimum duration, unless the
        user dismisses it early by clicking or pressing a key.
        """
        if self._finished:
            return
        self._finished = True
        wait_ms = self.min_duration_ms if min_duration_ms is None else max(0, int(min_duration_ms))
        if wait_ms > 0 and self._shown_at is not None and not self._dismissed:
            deadline = self._shown_at + wait_ms / 1000.0
            self._finishing = True
            try:
                while not self._dismissed and time.monotonic() < deadline:
                    QApplication.processEvents()
                    if self._dismissed or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
            finally:
                self._finishing = False
        if self._animation is not None:
            self._animation.stop()
        self._progress = 1.0
        self.progress_bar.setValue(1000)
        QApplication.processEvents()
        self.close()

    # ------------------------------------------------------------------ events
    def showEvent(self, event: object) -> None:  # noqa: N802
        if self._shown_at is None:
            self._shown_at = time.monotonic()
        super().showEvent(event)  # type: ignore[arg-type]

    def _on_glow(self, value: object) -> None:
        self._glow = float(value)  # type: ignore[arg-type]
        self.update()

    def mousePressEvent(self, event: object) -> None:  # noqa: N802
        self._dismissed = True
        if not self._finishing:
            self.finish(min_duration_ms=0)

    def keyPressEvent(self, event: object) -> None:  # noqa: N802
        self._dismissed = True
        if not self._finishing:
            self.finish(min_duration_ms=0)

    def paintEvent(self, event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        # Pitch black, with the faintest blood-dark falloff behind the eyes.
        gradient = QRadialGradient(340, 165, 420)
        gradient.setColorAt(0.0, QColor("#120304"))
        gradient.setColorAt(0.6, QColor("#050101"))
        gradient.setColorAt(1.0, QColor("#000000"))
        painter.fillRect(rect, gradient)

        self._draw_owl(painter)

        font = QFont()
        families = QFontDatabase.families()
        preferred = [
            name
            for name in ("Noto Sans Bengali", "Noto Serif Bengali", "Mukti", "Lohit Bengali")
            if name in families
        ]
        font.setFamilies(preferred + ["Noto Sans", "DejaVu Sans"])
        font.setPointSize(30)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor("#f8e8e8"))
        painter.drawText(QRectF(0, 272, 680, 52), Qt.AlignmentFlag.AlignCenter, APP_NAME_BANGLA)
        tagline = QFont("Noto Sans", 10)
        painter.setFont(tagline)
        painter.setPen(QColor("#9a6b6b"))
        painter.drawText(
            QRectF(0, 318, 680, 24),
            Qt.AlignmentFlag.AlignCenter,
            "non-destructive · numerically faithful · image inspection",
        )
        painter.end()

    def _draw_owl(self, painter: QPainter) -> None:
        """Scary hunter owl: outline-only face and two glowing red eyes.

        No body, no branch — in pitch black the outline and eyes are all
        that exists, staring straight at the viewer. The eye glow pulses
        via the existing _glow animation (static when reduced motion).
        """
        cx, cy = 340, 168
        glow = self._glow

        # Faint blood-red aura behind the whole head.
        aura = QRadialGradient(cx, cy - 6, 215)
        aura.setColorAt(0.0, QColor(220, 38, 38, int(64 * glow)))
        aura.setColorAt(1.0, QColor(220, 38, 38, 0))
        painter.setBrush(aura)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(cx - 215, cy - 190, 430, 380))

        # Angular face outline: sharp ear tufts, flat brow ridge, pointed chin.
        outline = QPolygonF(
            [
                QPointF(cx - 158, cy - 118),
                QPointF(cx - 172, cy - 6),
                QPointF(cx - 124, cy + 94),
                QPointF(cx - 58, cy + 146),
                QPointF(cx, cy + 164),
                QPointF(cx + 58, cy + 146),
                QPointF(cx + 124, cy + 94),
                QPointF(cx + 172, cy - 6),
                QPointF(cx + 158, cy - 118),
                QPointF(cx + 78, cy - 92),
                QPointF(cx, cy - 104),
                QPointF(cx - 78, cy - 92),
            ]
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(QColor("#b91c1c"), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.drawPolygon(outline)

        # Heavy hunter brow: thick lines from the outline sloping down-in.
        painter.setPen(
            QPen(QColor("#991b1b"), 15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.drawLine(cx - 156, cy - 68, cx - 28, cy - 30)
        painter.drawLine(cx + 156, cy - 68, cx + 28, cy - 30)

        # Glowing red eyes, pupils locked forward.
        for offset in (-72, 72):
            ex, ey = cx + offset, cy - 14
            # Outer glow breathing with the animation.
            eye_glow = QRadialGradient(ex, ey, 72)
            eye_glow.setColorAt(0.0, QColor(255, 60, 48, int(150 * glow)))
            eye_glow.setColorAt(0.55, QColor(220, 38, 38, int(80 * glow)))
            eye_glow.setColorAt(1.0, QColor(220, 38, 38, 0))
            painter.setBrush(eye_glow)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QRectF(ex - 72, ey - 72, 144, 144))
            # Iris
            iris = QRadialGradient(ex, ey - 6, 40)
            iris.setColorAt(0.0, QColor("#ff6b5e"))
            iris.setColorAt(0.55, QColor("#dc2626"))
            iris.setColorAt(1.0, QColor("#450a0a"))
            painter.setBrush(iris)
            painter.setPen(QPen(QColor("#fca5a5"), 2))
            painter.drawEllipse(QRectF(ex - 37, ey - 37, 74, 74))
            # Pupil staring straight ahead.
            painter.setBrush(QColor("#000000"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QRectF(ex - 12, ey - 12, 24, 24))
            # Cold glint.
            painter.setBrush(QColor(255, 255, 255, 170))
            painter.drawEllipse(QRectF(ex - 5, ey - 6, 7, 7))

        # Hollow beak outline.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                QColor("#b91c1c"),
                4,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(cx - 15, cy + 44),
                    QPointF(cx + 15, cy + 44),
                    QPointF(cx, cy + 68),
                ]
            )
        )
