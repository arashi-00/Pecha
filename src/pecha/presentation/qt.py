"""Full Qt shim used only by the presentation layer (ADR-001R).

Prefers PySide6 (LGPL) and falls back to PyQt6. Application code imports
:mod:`pecha.qtcore` instead so it never pulls in widgets.
"""

from __future__ import annotations

import importlib

from pecha.qtcore import (
    PYQT,
    QT_API,
    QT_BINDING,
    Property,
    QAbstractListModel,
    QAbstractTableModel,
    QEvent,
    QMimeData,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QRunnable,
    QSettings,
    QSize,
    QSortFilterProxyModel,
    QStandardPaths,
    QThread,
    QThreadPool,
    QTimer,
    QUrl,
    Qt,
    QtCore,
    Signal,
    Slot,
)

QtGui = importlib.import_module(f"{QT_API}.QtGui")
QtWidgets = importlib.import_module(f"{QT_API}.QtWidgets")
try:
    QtSvg = importlib.import_module(f"{QT_API}.QtSvg")
except Exception:  # pragma: no cover - optional module
    QtSvg = None

QVariantAnimation = QtCore.QVariantAnimation
QEasingCurve = QtCore.QEasingCurve
QAction = QtGui.QAction
QApplication = QtWidgets.QApplication
QMainWindow = QtWidgets.QMainWindow
QWidget = QtWidgets.QWidget
QDialog = QtWidgets.QDialog
QDockWidget = QtWidgets.QDockWidget
QLabel = QtWidgets.QLabel
QPushButton = QtWidgets.QPushButton
QToolBar = QtWidgets.QToolBar
QStatusBar = QtWidgets.QStatusBar
QMenu = QtWidgets.QMenu
QMessageBox = QtWidgets.QMessageBox
QFileDialog = QtWidgets.QFileDialog
QListView = QtWidgets.QListView
QTableView = QtWidgets.QTableView
QTreeWidget = QtWidgets.QTreeWidget
QTreeWidgetItem = QtWidgets.QTreeWidgetItem
QTabWidget = QtWidgets.QTabWidget
QSplitter = QtWidgets.QSplitter
QScrollArea = QtWidgets.QScrollArea
QLineEdit = QtWidgets.QLineEdit
QComboBox = QtWidgets.QComboBox
QCheckBox = QtWidgets.QCheckBox
QSpinBox = QtWidgets.QSpinBox
QDoubleSpinBox = QtWidgets.QDoubleSpinBox
QSlider = QtWidgets.QSlider
QProgressBar = QtWidgets.QProgressBar
QGroupBox = QtWidgets.QGroupBox
QFormLayout = QtWidgets.QFormLayout
QVBoxLayout = QtWidgets.QVBoxLayout
QHBoxLayout = QtWidgets.QHBoxLayout
QGridLayout = QtWidgets.QGridLayout
QSizePolicy = QtWidgets.QSizePolicy
QFrame = QtWidgets.QFrame
QToolButton = QtWidgets.QToolButton
QStyle = QtWidgets.QStyle
QListWidget = QtWidgets.QListWidget
QListWidgetItem = QtWidgets.QListWidgetItem
QTableWidget = QtWidgets.QTableWidget
QTableWidgetItem = QtWidgets.QTableWidgetItem
QHeaderView = QtWidgets.QHeaderView
QGraphicsView = QtWidgets.QGraphicsView
QGraphicsScene = QtWidgets.QGraphicsScene
QGraphicsPixmapItem = QtWidgets.QGraphicsPixmapItem
QGraphicsEllipseItem = QtWidgets.QGraphicsEllipseItem
QGraphicsLineItem = QtWidgets.QGraphicsLineItem
QGraphicsSimpleTextItem = QtWidgets.QGraphicsSimpleTextItem
QGraphicsRectItem = QtWidgets.QGraphicsRectItem
QGraphicsItem = QtWidgets.QGraphicsItem
QDialogButtonBox = QtWidgets.QDialogButtonBox
QSpacerItem = QtWidgets.QSpacerItem
QStackedWidget = QtWidgets.QStackedWidget
QButtonGroup = QtWidgets.QButtonGroup
QRadioButton = QtWidgets.QRadioButton
QPlainTextEdit = QtWidgets.QPlainTextEdit
QTextEdit = QtWidgets.QTextEdit
QAbstractItemView = QtWidgets.QAbstractItemView
QMenuBar = QtWidgets.QMenuBar
QStatusBar = QtWidgets.QStatusBar
QApplication = QtWidgets.QApplication
QFileDialog = QtWidgets.QFileDialog
QMessageBox = QtWidgets.QMessageBox
QInputDialog = QtWidgets.QInputDialog
QColorDialog = QtWidgets.QColorDialog
QStyleOptionViewItem = QtWidgets.QStyleOptionViewItem
QStyledItemDelegate = QtWidgets.QStyledItemDelegate
QApplication = QtWidgets.QApplication
QStyleFactory = QtWidgets.QStyleFactory
QUndoStack = QtGui.QUndoStack
QUndoCommand = QtGui.QUndoCommand
QShortcut = QtGui.QShortcut
QKeySequence = QtGui.QKeySequence
QFont = QtGui.QFont
QFontDatabase = QtGui.QFontDatabase
QFontMetrics = QtGui.QFontMetrics
QColor = QtGui.QColor
QPalette = QtGui.QPalette
QPainter = QtGui.QPainter
QPen = QtGui.QPen
QBrush = QtGui.QBrush
QPixmap = QtGui.QPixmap
QImage = QtGui.QImage
QIcon = QtGui.QIcon
QPolygonF = QtGui.QPolygonF
QTransform = QtGui.QTransform
QCursor = QtGui.QCursor
QCloseEvent = QtGui.QCloseEvent
QKeyEvent = QtGui.QKeyEvent
QMouseEvent = QtGui.QMouseEvent
QWheelEvent = QtGui.QWheelEvent
QPainterPath = QtGui.QPainterPath
QLinearGradient = QtGui.QLinearGradient
QRadialGradient = QtGui.QRadialGradient
QFontMetricsF = QtGui.QFontMetricsF
QValidator = QtGui.QValidator
QIntValidator = QtGui.QIntValidator
QDesktopServices = QtGui.QDesktopServices
QActionGroup = QtGui.QActionGroup

__all__ = [name for name in globals() if not name.startswith("_")]
