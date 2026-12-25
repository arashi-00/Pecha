"""Task Coordinator: bounded, prioritised, cancellable background work (§6.4)."""

from __future__ import annotations

import heapq
import itertools
import os
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from pecha.domain.errors import PechaError, TaskCancelled
from pecha.qtcore import QObject, QRunnable, QThreadPool, QTimer, Signal

INTERACTIVE = 0
NORMAL = 1
BACKGROUND = 2

STATE_QUEUED = "queued"
STATE_RUNNING = "running"
STATE_CANCELLING = "cancelling"
STATE_SUCCEEDED = "succeeded"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"


def available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError):
        return 2 * 1024**3


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TaskCancelled("task cancelled")


def _now() -> str:
    from pecha.domain.entities import utc_now_iso

    return utc_now_iso()


@dataclass
class TaskInfo:
    task_id: str
    kind: str
    priority: int
    state: str = STATE_QUEUED
    progress: float = 0.0
    message: str = ""
    error: str = ""
    created_at: str = field(default_factory=_now)
    started_at: str = ""
    finished_at: str = ""
    estimate_bytes: int = 0
    cancel_token: CancelToken = field(default_factory=CancelToken)

    @property
    def is_active(self) -> bool:
        return self.state in (STATE_QUEUED, STATE_RUNNING, STATE_CANCELLING)


class _WorkerSignals(QObject):
    progress = Signal(str, float, str)
    finished = Signal(str, object)
    failed = Signal(str, str)
    cancelled = Signal(str)


class _Worker(QRunnable):
    def __init__(
        self,
        task_id: str,
        function: Callable[..., Any],
        token: CancelToken,
        kwargs: dict[str, Any],
    ) -> None:
        super().__init__()
        self.task_id = task_id
        self.function = function
        self.token = token
        self.kwargs = kwargs
        self.signals = _WorkerSignals()
        self.setAutoDelete(True)

    def _progress(self, fraction: float, message: str = "") -> None:
        self.signals.progress.emit(self.task_id, float(fraction), str(message))

    def run(self) -> None:  # noqa: D401 - QRunnable API
        try:
            result = self.function(self.token, self._progress, **self.kwargs)
        except TaskCancelled:
            self.signals.cancelled.emit(self.task_id)
        except PechaError as exc:
            # Expected, user-facing failures (bad input, limits, ...): report
            # the message only — a full traceback at ERROR level reads like a
            # crash and buries real defects in the log.
            self.signals.failed.emit(self.task_id, str(exc))
        except BaseException as exc:  # workers must never take down the app
            detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.signals.failed.emit(self.task_id, detail)
        else:
            self.signals.finished.emit(self.task_id, result)


class TaskCoordinator(QObject):
    """Single QThreadPool with priority dispatch and memory admission control."""

    task_queued = Signal(str)
    task_started = Signal(str)
    task_progress = Signal(str, float, str)
    task_finished = Signal(str, object)
    task_failed = Signal(str, str)
    task_cancelled = Signal(str)
    tasks_changed = Signal()
    task_log = Signal(str, str)  # level, message
    stall_detected = Signal(int)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        max_workers: int | None = None,
        memory_budget: int | None = None,
    ) -> None:
        super().__init__(parent)
        workers = max_workers or max(1, min(4, (os.cpu_count() or 2) - 1))
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max(1, workers))
        self.memory_budget = memory_budget or min(8 * 1024**3, int(available_memory_bytes() * 0.5))
        self._pending: list[tuple[int, int, TaskInfo, Callable[..., Any], dict[str, Any]]] = []
        self._sequence = itertools.count()
        self._tasks: dict[str, TaskInfo] = {}
        self._running: dict[str, TaskInfo] = {}
        self._workers: dict[str, _Worker] = {}
        self._memory_used = 0
        self._watchdog = QTimer(self)
        self._watchdog.setInterval(100)
        self._watchdog.timeout.connect(self._check_stall)
        self._last_heartbeat = time.perf_counter()
        self._watchdog.start()
        self._shutting_down = False

    # --------------------------------------------------------------- submission
    def submit(
        self,
        kind: str,
        function: Callable[..., Any],
        *,
        priority: int = NORMAL,
        estimate_bytes: int = 16 * 1024 * 1024,
        **kwargs: Any,
    ) -> str:
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        info = TaskInfo(task_id, kind, priority, estimate_bytes=int(estimate_bytes))
        self._tasks[task_id] = info
        heapq.heappush(
            self._pending,
            (priority, next(self._sequence), info, function, kwargs),
        )
        self.task_queued.emit(task_id)
        self.tasks_changed.emit()
        self._dispatch()
        return task_id

    def cancel(self, task_id: str) -> None:
        info = self._tasks.get(task_id)
        if info is None:
            return
        if info.state == STATE_QUEUED:
            info.state = STATE_CANCELLED
            info.finished_at = _now()
            info.cancel_token.cancel()
            self.task_cancelled.emit(task_id)
            self.tasks_changed.emit()
            # A cancelled queued head may have been blocking dispatch (memory
            # admission); give waiting tasks a chance to start now.
            self._dispatch()
        elif info.state == STATE_RUNNING:
            info.state = STATE_CANCELLING
            info.cancel_token.cancel()
            self.tasks_changed.emit()

    def cancel_all(self) -> None:
        for task_id in list(self._tasks):
            self.cancel(task_id)

    def is_cancelled(self, task_id: str) -> bool:
        info = self._tasks.get(task_id)
        return info is not None and info.cancel_token.is_cancelled()

    def task(self, task_id: str) -> TaskInfo | None:
        return self._tasks.get(task_id)

    def tasks(self) -> list[TaskInfo]:
        return list(self._tasks.values())

    def active_tasks(self) -> list[TaskInfo]:
        return [task for task in self._tasks.values() if task.is_active]

    def clear_finished(self) -> None:
        self._tasks = {k: v for k, v in self._tasks.items() if v.is_active}
        self.tasks_changed.emit()

    # ----------------------------------------------------------------- dispatch
    def _dispatch(self) -> None:
        if self._shutting_down:
            return
        while len(self._running) < self.pool.maxThreadCount() and self._pending:
            priority, sequence, info, function, kwargs = self._pending[0]
            if info.state == STATE_CANCELLED:
                heapq.heappop(self._pending)
                continue
            estimate = info.estimate_bytes
            if self._running and self._memory_used + estimate > self.memory_budget:
                break
            heapq.heappop(self._pending)
            self._start(info, function, kwargs)

    def _start(
        self,
        info: TaskInfo,
        function: Callable[..., Any],
        kwargs: dict[str, Any],
    ) -> None:
        if info.state == STATE_CANCELLED:
            return
        info.state = STATE_RUNNING
        info.started_at = _now()
        self._running[info.task_id] = info
        self._memory_used += info.estimate_bytes
        worker = _Worker(info.task_id, function, info.cancel_token, kwargs)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        worker.signals.cancelled.connect(self._on_cancelled)
        self._workers[info.task_id] = worker
        self.task_started.emit(info.task_id)
        self.tasks_changed.emit()
        self.pool.start(worker)

    # ------------------------------------------------------------------ slots
    def _on_progress(self, task_id: str, fraction: float, message: str) -> None:
        info = self._tasks.get(task_id)
        if info is None:
            return
        info.progress = max(0.0, min(1.0, fraction))
        info.message = message
        self.task_progress.emit(task_id, info.progress, message)

    def _on_finished(self, task_id: str, result: Any) -> None:
        self._complete(task_id, STATE_SUCCEEDED)
        self.task_finished.emit(task_id, result)

    def _on_failed(self, task_id: str, detail: str) -> None:
        info = self._tasks.get(task_id)
        if info is not None:
            info.error = detail
        self._complete(task_id, STATE_FAILED)
        self.task_failed.emit(task_id, detail)

    def _on_cancelled(self, task_id: str) -> None:
        self._complete(task_id, STATE_CANCELLED)
        self.task_cancelled.emit(task_id)

    def _complete(self, task_id: str, state: str) -> None:
        info = self._tasks.get(task_id)
        if info is not None:
            info.state = state
            info.finished_at = _now()
            if state == STATE_SUCCEEDED:
                info.progress = 1.0
        if task_id in self._running:
            self._memory_used = max(0, self._memory_used - self._running[task_id].estimate_bytes)
            del self._running[task_id]
        self._workers.pop(task_id, None)
        self.tasks_changed.emit()
        self._dispatch()

    # -------------------------------------------------------------- watchdog
    def _check_stall(self) -> None:
        now = time.perf_counter()
        gap_ms = int((now - self._last_heartbeat) * 1000)
        self._last_heartbeat = now
        if gap_ms > 250:
            self.stall_detected.emit(gap_ms)
            self.task_log.emit("WARNING", f"GUI event loop stalled for {gap_ms} ms")

    # ---------------------------------------------------------------- shutdown
    def shutdown(self, timeout_ms: int = 5000) -> bool:
        self._shutting_down = True
        self.cancel_all()
        done = self.pool.waitForDone(timeout_ms)
        self._pending.clear()
        self._watchdog.stop()
        return bool(done)
