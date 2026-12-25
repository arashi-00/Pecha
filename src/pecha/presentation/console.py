"""Activity console and task panel (FR-010, FR-011)."""

from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from pecha.application.logging_service import LoggingService
from pecha.application.task_coordinator import (
    STATE_CANCELLED,
    STATE_CANCELLING,
    STATE_FAILED,
    STATE_QUEUED,
    STATE_RUNNING,
    STATE_SUCCEEDED,
    TaskCoordinator,
)
from pecha.presentation.qt import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColor,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTimer,
    Qt,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger("pecha.presentation.console")

LEVEL_COLORS = {
    "DEBUG": "#7d8792",
    "INFO": "#9aa3ad",
    "WARNING": "#e0a94a",
    "ERROR": "#ff6b5e",
    "CRITICAL": "#ff3b30",
}
LEVEL_ORDER = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
MAX_VISIBLE = 5000


class ConsolePanel(QWidget):
    def __init__(self, logging_service: LoggingService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.logging_service = logging_service
        self._records: list[dict[str, Any]] = []
        self._paused = False
        self._pending: list[dict[str, Any]] = []
        self._minimum = 20

        self.level_combo = QComboBox()
        for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            self.level_combo.addItem(level, level)
        self.level_combo.setCurrentText("INFO")
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("Source filter…")
        self.source_edit.setMaximumWidth(180)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search messages…")
        self.search_edit.setClearButtonEnabled(True)
        self.pause_check = QCheckBox("Pause auto-scroll")
        self.pause_button = QPushButton("Copy")
        self.pause_button.setToolTip("Copy visible log text to the clipboard (selection, or all if none)")
        self.export_button = QPushButton("Export…")
        self.export_button.setToolTip("Export filtered log records to a JSONL/text file")
        self.clear_button = QPushButton("Clear visible")
        self.clear_button.setToolTip("Clear the visible records buffered in the console")
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(MAX_VISIBLE + 100)
        self.view.setMinimumHeight(40)
        self.view.setStyleSheet(
            "QPlainTextEdit { background: #14181e; color: #c9d1d9; "
            "font-family: 'DejaVu Sans Mono', monospace; font-size: 11px; border: none; }"
        )
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Time", "Level", "Source", "Message"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        _th = self.table.horizontalHeader()
        _th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        _th.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        _th.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        _th.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip("Log records as a table (filter with level/source/search above)")
        self.tabs = QTabWidget()
        self.tabs.setToolTip("Log view: Table or scrolling Text")
        self.tabs.addTab(self.table, "Table")
        self.tabs.addTab(self.view, "Text")
        self.status = QLabel("0 records")
        self.status.setStyleSheet("color: #8a939d; padding: 2px 6px;")

        controls = QHBoxLayout()
        controls.setContentsMargins(6, 6, 6, 2)
        _lvl = QLabel("Min level")
        _lvl.setFixedWidth(66)
        _lvl.setToolTip("Minimum log level shown")
        controls.addWidget(_lvl)
        controls.addWidget(self.level_combo)
        controls.addWidget(self.source_edit)
        controls.addWidget(self.search_edit, 1)
        controls.addWidget(self.pause_check)
        actions = QHBoxLayout()
        actions.setContentsMargins(6, 0, 6, 4)
        actions.addWidget(self.status, 1)
        for button in (self.pause_button, self.export_button, self.clear_button):
            actions.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(controls)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(actions)

        self.level_combo.currentIndexChanged.connect(self._rebuild)
        self.source_edit.textChanged.connect(self._rebuild)
        self.search_edit.textChanged.connect(self._rebuild)
        self.pause_check.toggled.connect(self._on_pause)
        self.pause_button.clicked.connect(self._copy)
        self.export_button.clicked.connect(self._export)
        self.clear_button.clicked.connect(self._clear)
        logging_service.records_ready.connect(self._on_records)
        for record in logging_service.snapshot():
            self._records.append(record)
        self._rebuild()

    # ------------------------------------------------------------------ events
    @staticmethod
    def _time_text(record: dict[str, Any]) -> str:
        timestamp = str(record.get("ts_utc", ""))
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone()
            return parsed.strftime("%H:%M:%S.%f")[:-3]
        except ValueError:
            return timestamp

    def _fill_table(self, records: list[dict[str, Any]]) -> None:
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            level = str(record.get("level", "INFO")).upper()
            values = (self._time_text(record), level, str(record.get("logger", "")), str(record.get("message", "")))
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col == 1 and level in LEVEL_COLORS:
                    item.setForeground(QColor(LEVEL_COLORS[level]))
                self.table.setItem(row, col, item)

    def _append_table_records(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        start_row = self.table.rowCount()
        self.table.setRowCount(start_row + len(records))
        for offset, record in enumerate(records):
            row = start_row + offset
            level = str(record.get("level", "INFO")).upper()
            values = (self._time_text(record), level, str(record.get("logger", "")), str(record.get("message", "")))
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col == 1 and level in LEVEL_COLORS:
                    item.setForeground(QColor(LEVEL_COLORS[level]))
                self.table.setItem(row, col, item)

    def _on_records(self, batch: list[dict[str, Any]]) -> None:
        self._records.extend(batch)
        if len(self._records) > 60_000:
            self._records = self._records[-50_000:]
        if self._paused:
            self._pending.extend(batch)
            self.status.setText(
                f"Paused · {len(self._pending)} new record(s) buffered"
            )
            return
        matched = [record for record in batch if self._matches(record)]
        if matched:
            # One appendHtml per batch instead of one per record (each call
            # re-lays-out the whole document).
            self.view.appendHtml("<br/>".join(self._format(record) for record in matched))
            self._append_table_records(matched)
        self._trim_view()
        self._update_status()
        self.view.verticalScrollBar().setValue(
            self.view.verticalScrollBar().maximum()
        )

    def _on_pause(self, paused: bool) -> None:
        self._paused = paused
        if not paused:
            buffered = self._pending
            self._pending = []
            matched = [record for record in buffered if self._matches(record)]
            if matched:
                self.view.appendHtml("<br/>".join(self._format(record) for record in matched))
                self._append_table_records(matched)
            self._trim_view()
        self._update_status()

    # ------------------------------------------------------------------ filter
    def _matches(self, record: dict[str, Any]) -> bool:
        level = str(record.get("level", "INFO")).upper()
        if LEVEL_ORDER.get(level, 20) < self._minimum:
            return False
        source = self.source_edit.text().strip().casefold()
        if source and source not in str(record.get("logger", "")).casefold():
            return False
        text = self.search_edit.text().strip().casefold()
        if text:
            haystack = (
                str(record.get("message", "")) + " " + str(record.get("logger", ""))
            ).casefold()
            if text not in haystack:
                return False
        return True

    def _format(self, record: dict[str, Any]) -> str:
        level = str(record.get("level", "INFO")).upper()
        color = LEVEL_COLORS.get(level, "#9aa3ad")
        timestamp = str(record.get("ts_utc", ""))
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone()
            stamp = parsed.strftime("%H:%M:%S.%f")[:-3]
        except ValueError:
            stamp = timestamp
        message = html.escape(str(record.get("message", "")))
        logger = html.escape(str(record.get("logger", "")))
        context = record.get("context") or {}
        context_text = " ".join(
            f"{html.escape(str(key))}={html.escape(str(value))}"
            for key, value in context.items()
        )
        suffix = f" <span style='color:#6f7a85'>[{context_text}]</span>" if context_text else ""
        padded_level = html.escape(f"{level:<8}")
        return (
            f"<span style='color:#6f7a85'>{stamp}</span> "
            f"<span style='color:{color};font-weight:600'>{padded_level}</span> "
            f"<span style='color:#8a939d'>{logger}</span> "
            f"<span style='color:#c9d1d9'>{message}</span>{suffix}"
        )

    def _append(self, record: dict[str, Any]) -> None:
        self.view.appendHtml(self._format(record))

    def _trim_view(self) -> None:
        document = self.view.document()
        if document.blockCount() > MAX_VISIBLE:
            cursor = self.view.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(
                cursor.MoveOperation.Down,
                cursor.MoveMode.KeepAnchor,
                document.blockCount() - MAX_VISIBLE,
            )
            cursor.removeSelectedText()
        if self.table.rowCount() > MAX_VISIBLE:
            self._fill_table([r for r in self._records[-MAX_VISIBLE:] if self._matches(r)])

    def _rebuild(self, *_: Any) -> None:
        self._minimum = LEVEL_ORDER.get(self.level_combo.currentData() or "INFO", 20)
        shown_records = [r for r in self._records[-MAX_VISIBLE:] if self._matches(r)]
        # Single appendHtml instead of per-record calls (filter changes on a
        # long session log used to stall the GUI for seconds).
        self.view.clear()
        if shown_records:
            self.view.appendHtml("<br/>".join(self._format(record) for record in shown_records))
        self._fill_table(shown_records)
        self._update_status()
        self.view.verticalScrollBar().setValue(
            self.view.verticalScrollBar().maximum()
        )

    def _update_status(self) -> None:
        if self._paused:
            self.status.setText(
                f"Paused · {len(self._pending)} new record(s) buffered"
            )
        else:
            self.status.setText(f"{len(self._records):,} record(s) in memory")

    # ----------------------------------------------------------------- actions
    def _copy(self) -> None:
        # Table tab with selected rows -> copy TSV; otherwise copy the log
        # text (selection, or all visible text when nothing is selected).
        if self.tabs.currentWidget() is self.table:
            rows = sorted({index.row() for index in self.table.selectedIndexes()})
            if rows:
                lines = []
                for row in rows:
                    lines.append("\t".join(
                        self.table.item(row, col).text() if self.table.item(row, col) else ""
                        for col in range(self.table.columnCount())
                    ))
                QApplication.clipboard().setText("\n".join(lines))
                return
        if self.view.textCursor().hasSelection():
            self.view.copy()
        else:
            QApplication.clipboard().setText(self.view.toPlainText())

    def _clear(self) -> None:
        self._records.clear()
        self.view.clear()
        self.table.setRowCount(0)
        self.logging_service.clear_visible()
        self._update_status()

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export activity log", "pecha-activity.jsonl", "JSON Lines (*.jsonl);;Text (*.txt)"
        )
        if not path:
            return
        try:
            if path.lower().endswith(".txt"):
                lines = []
                for record in self._records:
                    if self._matches(record):
                        lines.append(
                            f"{record.get('ts_utc')} {record.get('level')} "
                            f"{record.get('logger')} {record.get('message')}"
                        )
                Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                with Path(path).open("w", encoding="utf-8") as handle:
                    for record in self._records:
                        if self._matches(record):
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.info("Activity log exported to %s", path)
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))


TASK_STATES = {
    STATE_QUEUED: "Queued",
    STATE_RUNNING: "Running",
    STATE_CANCELLING: "Cancelling",
    STATE_SUCCEEDED: "Succeeded",
    STATE_FAILED: "Failed",
    STATE_CANCELLED: "Cancelled",
}


class TaskPanel(QWidget):
    def __init__(self, coordinator: TaskCoordinator, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.coordinator = coordinator
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Task", "State", "Progress", "Message", ""])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(40)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.cancel_button = QPushButton("Cancel task")
        self.cancel_button.setToolTip("Cancel the selected task(s)")
        self.clear_button = QPushButton("Clear finished")
        self.clear_button.setToolTip("Remove finished tasks from the list")
        self.cancel_button.clicked.connect(self._cancel_selected)
        self.clear_button.clicked.connect(coordinator.clear_finished)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(6, 6, 6, 6)
        buttons.setSpacing(6)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.clear_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)
        # Refresh is coalesced (120 ms) and incremental: progress ticks used
        # to rebuild the whole table (new progress bars/buttons per row),
        # which stalled the GUI thread for hundreds of ms during bursts.
        self._rows: dict[str, int] = {}
        self._bars: dict[str, Any] = {}
        self._states: dict[str, Any] = {}
        self._messages: dict[str, Any] = {}
        self._buttons: dict[str, Any] = {}
        self._signature: tuple[str, ...] = ()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(120)
        self._refresh_timer.timeout.connect(self.refresh)
        coordinator.tasks_changed.connect(lambda *_: self._schedule())
        coordinator.task_progress.connect(lambda *_: self._schedule())
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.refresh()

    def _schedule(self) -> None:
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def refresh(self, *_args: Any) -> None:
        tasks = sorted(self.coordinator.tasks(), key=lambda task: task.created_at, reverse=True)
        signature = tuple(task.task_id for task in tasks)
        if signature != self._signature:
            self._rebuild(tasks, signature)
        else:
            self._update_rows(tasks)

    def _rebuild(self, tasks: list[Any], signature: tuple[str, ...]) -> None:
        self._signature = signature
        self._rows = {}
        self._bars = {}
        self._states = {}
        self._messages = {}
        self._buttons = {}
        self.table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            kind = QTableWidgetItem(task.kind)
            kind.setData(Qt.ItemDataRole.UserRole, task.task_id)
            self.table.setItem(row, 0, kind)
            state = QTableWidgetItem()
            self.table.setItem(row, 1, state)
            self._states[task.task_id] = state
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(True)
            bar.setMaximumHeight(20)
            self.table.setCellWidget(row, 2, bar)
            self._bars[task.task_id] = bar
            message = QTableWidgetItem()
            self.table.setItem(row, 3, message)
            self._messages[task.task_id] = message
            button = QPushButton("Cancel")
            button.setToolTip("Cancel this task")
            button.clicked.connect(lambda _=False, task_id=task.task_id: self.coordinator.cancel(task_id))
            self.table.setCellWidget(row, 4, button)
            self._buttons[task.task_id] = button
            self._rows[task.task_id] = row
        self._update_rows(tasks)

    def _update_rows(self, tasks: list[Any]) -> None:
        colors = {
            STATE_FAILED: "#ff6b5e",
            STATE_SUCCEEDED: "#3fb950",
            STATE_RUNNING: "#4c9aff",
            STATE_CANCELLED: "#8a939d",
        }
        for task in tasks:
            state = self._states.get(task.task_id)
            if state is not None:
                text = TASK_STATES.get(task.state, task.state)
                if state.text() != text:
                    state.setText(text)
                    color = colors.get(task.state)
                    if color:
                        state.setForeground(QColor(color))
            bar = self._bars.get(task.task_id)
            if bar is not None:
                bar.setValue(int(task.progress * 1000))
                bar.setFormat(f"{task.progress * 100:.0f}%")
            message = self._messages.get(task.task_id)
            if message is not None and message.text() != (task.message or ""):
                message.setText(task.message or "")
            button = self._buttons.get(task.task_id)
            if button is not None:
                button.setEnabled(task.is_active)

    def _cancel_selected(self) -> None:
        rows = {index.row() for index in self.table.selectedIndexes()}
        for row in rows:
            item = self.table.item(row, 0)
            if item is not None:
                self.coordinator.cancel(str(item.data(Qt.ItemDataRole.UserRole)))
