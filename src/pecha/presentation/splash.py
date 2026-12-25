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
    QLinearGradient,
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
            "QProgressBar { background: #2a3038; border: none; border-radius: 4px; }"
            "QProgressBar::chunk { background: #e0a94a; border-radius: 4px; }"
        )
        self.stage_label = QLabel("Starting…", self)
        self.stage_label.setStyleSheet("color: #c8c2b4; font-size: 11px;")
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
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, QColor("#0d1015"))
        gradient.setColorAt(0.55, QColor("#161b22"))
        gradient.setColorAt(1.0, QColor("#202730"))
        painter.fillRect(rect, gradient)

        # Subtle light behind the owl.
        halo = QRadialGradient(340, 170, 190)
        halo.setColorAt(0.0, QColor(224, 169, 74, 44))
        halo.setColorAt(1.0, QColor(224, 169, 74, 0))
        painter.setBrush(halo)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(150, -20, 380, 380))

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
        painter.setPen(QColor("#f5e9d2"))
        painter.drawText(QRectF(0, 272, 680, 52), Qt.AlignmentFlag.AlignCenter, APP_NAME_BANGLA)
        tagline = QFont("Noto Sans", 10)
        painter.setFont(tagline)
        painter.setPen(QColor("#8e969f"))
        painter.drawText(
            QRectF(0, 318, 680, 24),
            Qt.AlignmentFlag.AlignCenter,
            "non-destructive · numerically faithful · image inspection",
        )
        painter.end()

    def _draw_owl(self, painter: QPainter) -> None:
        cx, cy = 340, 168
        # Branch
        painter.setPen(QPen(QColor("#3a2c20"), 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(220, 268, 470, 268)
        # Body
        body = QRadialGradient(cx, cy + 16, 105)
        body.setColorAt(0.0, QColor("#5c4630"))
        body.setColorAt(1.0, QColor("#2b2119"))
        painter.setBrush(body)
        painter.setPen(QPen(QColor("#201913"), 2))
        painter.drawEllipse(QRectF(cx - 78, cy - 52, 156, 170))
        # Ear tufts
        painter.setBrush(QColor("#3a2c20"))
        painter.setPen(Qt.PenStyle.NoPen)
        left_tuft = QPolygonF(
            [QPointF(cx - 72, cy - 34), QPointF(cx - 92, cy - 80), QPointF(cx - 36, cy - 58)]
        )
        right_tuft = QPolygonF(
            [QPointF(cx + 72, cy - 34), QPointF(cx + 92, cy - 80), QPointF(cx + 36, cy - 58)]
        )
        painter.drawPolygon(left_tuft)
        painter.drawPolygon(right_tuft)
        # Wings
        painter.setBrush(QColor("#33261c"))
        painter.drawEllipse(QRectF(cx - 92, cy - 6, 38, 104))
        painter.drawEllipse(QRectF(cx + 54, cy - 6, 38, 104))
        # Eye discs
        glow = self._glow
        for offset in (-39, 39):
            disc = QRadialGradient(cx + offset, cy - 8, 38)
            disc.setColorAt(0.0, QColor(255, 224, 138, int(255 * glow)))
            disc.setColorAt(0.55, QColor(232, 174, 64, int(230 * glow)))
            disc.setColorAt(1.0, QColor(150, 96, 24, int(150 * glow)))
            painter.setBrush(disc)
            painter.setPen(QPen(QColor("#1c1510"), 2))
            painter.drawEllipse(QRectF(cx + offset - 36, cy - 44, 72, 72))
            # Pupil
            painter.setBrush(QColor("#11100e"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QRectF(cx + offset - 13, cy - 21, 26, 26))
            painter.setBrush(QColor(255, 255, 255, 200))
            painter.drawEllipse(QRectF(cx + offset - 5, cy - 16, 7, 7))
        # Beak
        painter.setBrush(QColor("#c58a34"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(cx - 9, cy + 20),
                    QPointF(cx + 9, cy + 20),
                    QPointF(cx, cy + 38),
                ]
            )
        )
        # Chest speckles
        painter.setBrush(QColor("#6b5238"))
        for row in range(3):
            for column in range(3):
                painter.drawEllipse(
                    QRectF(cx - 30 + column * 22, cy + 66 + row * 18, 7, 7)
                )
