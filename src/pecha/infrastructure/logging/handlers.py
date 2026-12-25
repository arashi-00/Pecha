"""Logging handlers: JSON Lines rotation, in-memory ring buffer, queue bridge."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pecha.infrastructure.paths import log_file

_CONTROL = {code: f"\\x{code:02x}" for code in range(32) if code not in (9, 10)}


def _escape(text: str) -> str:
    return text.translate(_CONTROL)


def _redact(text: str, home: str | None = None) -> str:
    home = home or os.path.expanduser("~")
    if home and home != "/":
        text = text.replace(home, "~")
    return text


_CONTEXT_FIELDS = ("task_id", "project_id", "asset_id")


def record_to_dict(record: logging.LogRecord) -> dict[str, Any]:
    # exc_text is only populated by Formatter.format(); emit-style handlers
    # never call it, so compute the traceback explicitly or it is lost.
    if record.exc_info and record.exc_info[0] is not None and not record.exc_text:
        try:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        except Exception:
            record.exc_text = ""
    message = record.getMessage()
    context = {
        field: getattr(record, field, None)
        for field in _CONTEXT_FIELDS
        if getattr(record, field, None)
    }
    return {
        "ts_utc": datetime.fromtimestamp(record.created, timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "level": record.levelname,
        "logger": record.name,
        "message": _escape(_redact(message)),
        "context": context,
        "exception": _escape(record.exc_text) if record.exc_text else "",
    }


class RingBufferHandler(logging.Handler):
    """A bounded in-memory history backing the Activity Console."""

    def __init__(self, capacity: int = 50_000) -> None:
        super().__init__()
        self._records: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload = record_to_dict(record)
        except Exception:
            self.handleError(record)
            return
        with self._lock:
            self._records.append(payload)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


class QueueLogHandler(logging.Handler):
    def __init__(self, sink: "queue.Queue[dict[str, Any]]") -> None:
        super().__init__()
        self.sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.sink.put_nowait(record_to_dict(record))
        except Exception:
            self.handleError(record)


class JsonlRotatingHandler(logging.Handler):
    """Append-only JSON Lines log with bounded rotation (5 MB x 5)."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        max_bytes: int = 5 * 1024 * 1024,
        backups: int = 5,
    ) -> None:
        super().__init__()
        self.path = path or log_file()
        self.max_bytes = max_bytes
        self.backups = backups
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _rotate(self) -> None:
        try:
            if not self.path.exists() or self.path.stat().st_size < self.max_bytes:
                return
        except OSError:
            return
        for index in range(self.backups - 1, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index}")
            target = self.path.with_name(f"{self.path.name}.{index + 1}")
            if source.exists():
                try:
                    os.replace(source, target)
                except OSError:
                    pass
        try:
            os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
        except OSError:
            pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = json.dumps(record_to_dict(record), ensure_ascii=False) + "\n"
        except Exception:
            self.handleError(record)
            return
        with self._lock:
            self._rotate()
            try:
                # O_NOFOLLOW: refuse to append through a planted symlink.
                fd = os.open(
                    self.path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                with os.fdopen(fd, "a", encoding="utf-8") as handle:
                    handle.write(line)
            except OSError:
                self.handleError(record)
