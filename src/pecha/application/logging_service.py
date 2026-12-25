"""Logging service bridging Python logging to the GUI (§6.10)."""

from __future__ import annotations

import logging
import queue
from typing import Any

from pecha.infrastructure.logging.handlers import (
    JsonlRotatingHandler,
    QueueLogHandler,
    RingBufferHandler,
)
from pecha.qtcore import QObject, QTimer, Signal

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


class LoggingService(QObject):
    """Owns handlers and drains the queue on the GUI thread at 10 Hz."""

    records_ready = Signal(list)
    level_changed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=100_000)
        self.ring = RingBufferHandler()
        self.file_handler = JsonlRotatingHandler()
        self.queue_handler = QueueLogHandler(self.queue)
        self._logger = logging.getLogger("pecha")
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._drain)
        self._configured = False

    def setup(self, level: str = "INFO") -> None:
        if self._configured:
            return
        self._logger.setLevel(logging.DEBUG)
        self._logger.propagate = False
        for handler in (self.ring, self.file_handler, self.queue_handler):
            handler.setLevel(getattr(logging, level.upper(), logging.INFO))
            handler.setFormatter(logging.Formatter(LOG_FORMAT))
            self._logger.addHandler(handler)
        self._timer.start()
        self._configured = True

    def _drain(self) -> None:
        batch: list[dict[str, Any]] = []
        while len(batch) < 5000:
            try:
                batch.append(self.queue.get_nowait())
            except queue.Empty:
                break
        if batch:
            self.records_ready.emit(batch)

    def snapshot(self) -> list[dict[str, Any]]:
        return self.ring.snapshot()

    def clear_visible(self) -> None:
        self.ring.clear()

    def set_level(self, level: str) -> None:
        value = getattr(logging, level.upper(), logging.INFO)
        for handler in (self.ring, self.file_handler, self.queue_handler):
            handler.setLevel(value)
        self.level_changed.emit(level.upper())

    def log_file_path(self) -> str:
        return str(self.file_handler.path)

    def shutdown(self) -> None:
        self._timer.stop()
        self._drain()
        for handler in (self.ring, self.file_handler, self.queue_handler):
            self._logger.removeHandler(handler)
            handler.close()
        self._configured = False
