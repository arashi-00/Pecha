"""QtCore-only compatibility shim (ADR-001R).

The application layer may depend on QtCore (signals, timers, thread pool) but
never on QtWidgets/QtGui. Presentation code imports the full shim from
:mod:`pecha.presentation.qt`.
"""

from __future__ import annotations

import importlib
import importlib.util
import os


def _available(api: str) -> bool:
    """True when a binding exposes the three modules Pecha needs.

    ``find_spec`` only locates modules; it does not import the widgets. This
    keeps a partial/ broken PySide6 installation from being selected just
    because ``PySide6.QtCore`` happens to import.
    """
    try:
        return all(
            importlib.util.find_spec(f"{api}.{part}") is not None
            for part in ("QtCore", "QtGui", "QtWidgets")
        )
    except Exception:
        return False


def _select_api() -> tuple[str, object]:
    requested = os.environ.get("PECHA_QT_API", "").strip()
    order = [requested] if requested in {"PySide6", "PyQt6"} else []
    for candidate in ("PySide6", "PyQt6"):
        if candidate not in order:
            order.append(candidate)
    for api in order:
        if not _available(api):
            continue
        try:
            return api, importlib.import_module(f"{api}.QtCore")
        except Exception:
            continue
    raise ImportError(
        "Pecha requires PySide6 or PyQt6 with QtCore, QtGui and QtWidgets. "
        "Install PySide6 (preferred) or PyQt6."
    )


_QT_API, QtCore = _select_api()
if _QT_API == "PySide6":
    Signal = QtCore.Signal
    Slot = QtCore.Slot
    Property = QtCore.Property
else:
    Signal = QtCore.pyqtSignal
    Slot = QtCore.pyqtSlot
    Property = QtCore.pyqtProperty

QT_API = _QT_API
QObject = QtCore.QObject
QTimer = QtCore.QTimer
QThreadPool = QtCore.QThreadPool
QRunnable = QtCore.QRunnable
QThread = QtCore.QThread
QEvent = QtCore.QEvent
QSize = QtCore.QSize
QPoint = QtCore.QPoint
QRect = QtCore.QRect
QPointF = QtCore.QPointF
QRectF = QtCore.QRectF
QUrl = QtCore.QUrl
QMimeData = QtCore.QMimeData
QModelIndex = QtCore.QModelIndex
QAbstractListModel = QtCore.QAbstractListModel
QAbstractTableModel = QtCore.QAbstractTableModel
QSortFilterProxyModel = QtCore.QSortFilterProxyModel
QSettings = QtCore.QSettings
QStandardPaths = QtCore.QStandardPaths
Qt = QtCore.Qt
PYQT = _QT_API == "PyQt6"
QT_BINDING = _QT_API

__all__ = [
    "PYQT",
    "QT_API",
    "QT_BINDING",
    "Property",
    "QAbstractListModel",
    "QAbstractTableModel",
    "QEvent",
    "QMimeData",
    "QModelIndex",
    "QObject",
    "QPoint",
    "QPointF",
    "QRect",
    "QRectF",
    "QRunnable",
    "QSettings",
    "QSize",
    "QSortFilterProxyModel",
    "QStandardPaths",
    "QThread",
    "QThreadPool",
    "QTimer",
    "QUrl",
    "Qt",
    "QtCore",
    "Signal",
    "Slot",
]
