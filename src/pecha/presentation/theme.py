"""Design tokens, palettes and stylesheet (FR-015-04)."""

from __future__ import annotations

from dataclasses import dataclass

from pecha.presentation.qt import (
    QApplication,
    QColor,
    QFont,
    QPalette,
    Qt,
)


@dataclass(frozen=True)
class Tokens:
    background: str
    surface: str
    surface_alt: str
    text: str
    muted: str
    accent: str
    accent_soft: str
    border: str
    danger: str
    warning: str
    success: str
    shadow: str


LIGHT = Tokens(
    background="#f4f1ea",
    surface="#ffffff",
    surface_alt="#ebe6dc",
    text="#1f2328",
    muted="#626a73",
    accent="#b7791f",
    accent_soft="#f4e3c4",
    border="#d7d0c3",
    danger="#b42318",
    warning="#b45309",
    success="#157f3d",
    shadow="#00000022",
)

DARK = Tokens(
    background="#15181d",
    surface="#1d2128",
    surface_alt="#262c35",
    text="#e8e6e0",
    muted="#9aa3ad",
    accent="#e0a94a",
    accent_soft="#3a2f1b",
    border="#333b46",
    danger="#ff6b5e",
    warning="#f2b45c",
    success="#58c98a",
    shadow="#00000066",
)


class ThemeManager:
    def __init__(self, app: QApplication) -> None:
        self.app = app
        self.mode = "system"
        self.tokens = DARK

    def resolve(self, mode: str) -> str:
        if mode in {"light", "dark"}:
            return mode
        try:
            scheme = self.app.styleHints().colorScheme()
            return "dark" if scheme == Qt.ColorScheme.Dark else "light"
        except Exception:
            palette = self.app.palette()
            return "dark" if palette.color(QPalette.ColorRole.Window).lightness() < 128 else "light"

    def apply(self, mode: str) -> None:
        self.mode = mode
        resolved = self.resolve(mode)
        self.tokens = DARK if resolved == "dark" else LIGHT
        palette = QPalette()
        tokens = self.tokens
        palette.setColor(QPalette.ColorRole.Window, QColor(tokens.background))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(tokens.text))
        palette.setColor(QPalette.ColorRole.Base, QColor(tokens.surface))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(tokens.surface_alt))
        palette.setColor(QPalette.ColorRole.Text, QColor(tokens.text))
        palette.setColor(QPalette.ColorRole.Button, QColor(tokens.surface))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(tokens.text))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(tokens.accent))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#1a1a1a"))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(tokens.surface))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor(tokens.text))
        palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(tokens.muted))
        self.app.setPalette(palette)
        font = QFont("Noto Sans", 10)
        self.app.setFont(font)
        self.app.setStyleSheet(self.stylesheet(tokens))

    def stylesheet(self, t: Tokens) -> str:
        return f"""
        QMainWindow, QDialog {{ background: {t.background}; color: {t.text}; }}
        QWidget {{ color: {t.text}; }}
        QToolBar {{ background: {t.surface}; border-bottom: 1px solid {t.border}; spacing: 4px; padding: 3px; }}
        QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 4px; }}
        QToolButton:hover {{ background: {t.surface_alt}; border-color: {t.border}; }}
        QToolButton:checked {{ background: {t.accent_soft}; border-color: {t.accent}; }}
        QDockWidget {{ titlebar-close-icon: none; titlebar-normal-icon: none; }}
        QDockWidget::title {{ background: {t.surface_alt}; padding: 5px 8px; border-bottom: 1px solid {t.border}; }}
        QMenuBar {{ background: {t.surface}; }}
        QMenuBar::item:selected, QMenu::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
        QMenu {{ background: {t.surface}; border: 1px solid {t.border}; }}
        QStatusBar {{ background: {t.surface}; border-top: 1px solid {t.border}; }}
        QTabWidget::pane {{ border: 1px solid {t.border}; background: {t.surface}; }}
        QTabBar::tab {{ background: {t.surface_alt}; padding: 5px 6px; border: 1px solid {t.border}; border-bottom: none; }}
        QTabBar::tab:selected {{ background: {t.surface}; color: {t.accent}; }}
        QHeaderView::section {{ background: {t.surface_alt}; border: none; border-bottom: 1px solid {t.border}; padding: 5px; }}
        QTableView, QListView, QTreeWidget, QTableWidget {{ background: {t.surface}; alternate-background-color: {t.surface_alt}; border: 1px solid {t.border}; selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 4px; padding: 4px 6px; }}
        QPushButton {{ background: {t.surface_alt}; border: 1px solid {t.border}; border-radius: 5px; padding: 6px 12px; }}
        QPushButton:hover {{ border-color: {t.accent}; }}
        QPushButton:default {{ background: {t.accent}; color: #161616; border-color: {t.accent}; }}
        QProgressBar {{ background: {t.surface_alt}; border: 1px solid {t.border}; border-radius: 4px; text-align: center; }}
        QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
        QGroupBox {{ border: 1px solid {t.border}; border-radius: 6px; margin-top: 10px; padding-top: 8px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {t.muted}; }}
        QSlider::groove:horizontal {{ background: {t.border}; height: 4px; border-radius: 2px; }}
        QSlider::handle:horizontal {{ background: {t.accent}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
        QSlider::sub-page:horizontal {{ background: {t.accent}; height: 4px; border-radius: 2px; }}
        QScrollBar:vertical {{ background: {t.surface}; width: 12px; }}
        QScrollBar:horizontal {{ background: {t.surface}; height: 12px; }}
        QScrollBar::handle:horizontal {{ background: {t.border}; border-radius: 6px; min-width: 24px; }}
        QScrollBar::handle:vertical {{ background: {t.border}; border-radius: 6px; min-height: 24px; }}
        QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border}; padding: 4px; }}
        QSplitter::handle {{ background: {t.border}; }}
        """
