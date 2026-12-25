"""Optional ONNX Runtime wrapper (ADR-032).

ONNX Runtime is imported lazily and only when an admitted ONNX model actually
runs. Nothing in this module imports pickle or a framework checkpoint format.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pecha.domain.errors import UserInputError


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def runtime_version() -> str:
    if not onnxruntime_available():
        return "not installed"
    import onnxruntime

    return str(getattr(onnxruntime, "__version__", "unknown"))


@dataclass(slots=True)
class SessionResult:
    outputs: dict[str, np.ndarray]
    providers: tuple[str, ...]
    duration_ms: float


class OnnxRuntime:
    """A thin, typed session cache; no graph surgery or arbitrary execution."""

    MAX_SESSIONS = 2  # bounded like the spec's session cache (ADR-032)

    def __init__(self, *, threads: int = 1) -> None:
        self.threads = max(1, int(threads))
        self._sessions: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._session_locks: dict[str, threading.Lock] = {}

    def _cache_session(self, key: str, session: Any) -> None:
        """Insert a session, evicting least-recently-used beyond the cap."""
        with self._lock:
            self._sessions[key] = session
            self._sessions.move_to_end(key)
            while len(self._sessions) > self.MAX_SESSIONS:
                self._sessions.popitem(last=False)

    def warm(self, path: Path) -> bool:
        """Pre-create the session in the background so first Run is fast."""
        if not self.available:
            return False
        try:
            self._session(path)
            return True
        except Exception:
            return False

    @property
    def available(self) -> bool:
        return onnxruntime_available()

    def _session(self, path: Path) -> Any:
        key = str(path)
        with self._lock:
            cached = self._sessions.get(key)
            if cached is not None:
                self._sessions.move_to_end(key)
                return cached
            # Per-path creation lock: concurrent warm()+run() for the same
            # model must not each build (and leak) a session.
            key_lock = self._session_locks.setdefault(key, threading.Lock())
        with key_lock:
            with self._lock:
                cached = self._sessions.get(key)
                if cached is not None:
                    self._sessions.move_to_end(key)
                    return cached
            if not onnxruntime_available():
                raise UserInputError(
                    "ONNX Runtime is not installed; install the 'ml' extra to run learned models"
                )
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._cache_session(key, session)
            return session

    def input_names(self, path: Path) -> list[str]:
        return [item.name for item in self._session(path).get_inputs()]

    def input_shape(self, path: Path) -> list[Any] | None:
        """Static/dynamic shape of the first input, e.g. [1, 3, 480, 640].

        Returns None when ONNX Runtime is unavailable or probing fails —
        callers then fall back to the model card / image size.
        """
        if not self.available:
            return None
        try:
            inputs = self._session(path).get_inputs()
            if not inputs:
                return None
            return list(inputs[0].shape)
        except Exception:
            return None

    def output_names(self, path: Path) -> list[str]:
        return [item.name for item in self._session(path).get_outputs()]

    def run(
        self, path: Path, feeds: dict[str, np.ndarray], *, cancel: Any = None
    ) -> SessionResult:
        import time

        if cancel is not None and cancel():
            from pecha.domain.errors import TaskCancelled

            raise TaskCancelled("inference cancelled")
        session = self._session(path)
        started = time.perf_counter()
        try:
            raw = session.run(None, feeds)
        except Exception as exc:
            raise UserInputError(f"ONNX inference failed: {exc}") from exc
        names = [item.name for item in session.get_outputs()]
        outputs = {name: np.asarray(value) for name, value in zip(names, raw, strict=False)}
        return SessionResult(
            outputs=outputs,
            providers=tuple(session.get_providers()),
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )


def make_input_tensor(
    array: np.ndarray,
    *,
    width: int,
    height: int,
    channels: int = 3,
    mean: tuple[float, ...] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    colour_order: str = "RGB",
) -> np.ndarray:
    """Convert a stored image into a normalised NCHW float32 tensor.

    Uses nearest/bilinear sampling implemented with NumPy so this works without
    OpenCV; the exact interpolation is recorded in the inference run.
    """
    data = np.asarray(array)
    if data.ndim not in (2, 3):
        raise UserInputError(f"expected a 2-D or 3-D image array, got shape {data.shape}")
    if len(mean) not in (0, channels):
        raise UserInputError(f"mean must have {channels} entries (or none), got {len(mean)}")
    if data.ndim == 2:
        data = np.stack([data, data, data], axis=-1)
    if data.dtype.kind in "iu":
        data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    else:
        data = data.astype(np.float32)
    if data.shape[2] > channels:
        data = data[..., :channels]
    elif data.shape[2] < channels:
        data = np.repeat(data[..., :1], channels, axis=2)
    height_in, width_in = data.shape[:2]
    if (height_in, width_in) != (height, width):
        ys = np.clip((np.arange(height) + 0.5) * height_in / height, 0, height_in - 1)
        xs = np.clip((np.arange(width) + 0.5) * width_in / width, 0, width_in - 1)
        data = data[ys.astype(int)[:, None], xs.astype(int)[None, :]]
    mean_array = (
        np.asarray(mean[:channels], dtype=np.float32)
        if mean
        else np.zeros(channels, dtype=np.float32)
    )
    data = (data - mean_array) * float(scale)
    if colour_order == "BGR":
        data = data[..., ::-1]
    return np.ascontiguousarray(np.transpose(data, (2, 0, 1))[None, ...], dtype=np.float32)
