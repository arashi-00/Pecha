"""Backend capability matrix and selection (ADR-030, FR-036)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pecha.application.image_tools.backends import BackendInfo, OperationBackend
from pecha.domain.errors import UserInputError
from pecha.domain.operations import OperationSpec, OperationRegistry
from pecha.infrastructure.image_processing.numpy_backend import NumpyBackend
from pecha.infrastructure.image_processing.opencv_backend import (
    OpenCVBackend,
    opencv_available,
)

BACKEND_NUMPY = "numpy"
BACKEND_OPENCV = "opencv"


@dataclass(frozen=True, slots=True)
class BackendCapability:
    backend_id: str
    version: str
    available: bool
    accelerated: bool
    operations: frozenset[str] = field(default_factory=frozenset)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "version": self.version,
            "available": self.available,
            "accelerated": self.accelerated,
            "operations": sorted(self.operations),
        }


class BackendResolver:
    """Resolves an operation to a concrete backend.

    ``prefer="auto"`` chooses OpenCV only for operations it genuinely
    accelerates. Any explicit request for an unavailable or unsupported backend
    raises a user-facing error rather than silently changing the numerics.
    """

    def __init__(self, *, prefer: str = "auto", enable_opencv: bool = True) -> None:
        self.prefer = prefer
        self.enable_opencv = enable_opencv
        self._numpy = NumpyBackend()
        self._opencv: OpenCVBackend | None = OpenCVBackend() if enable_opencv and opencv_available() else None

    # ------------------------------------------------------------- capability
    def capabilities(self, registry: OperationRegistry | None = None) -> list[BackendCapability]:
        numpy_ops = self._numpy.info.operations
        items = [
            BackendCapability(
                self._numpy.backend_id,
                self._numpy.version,
                available=True,
                accelerated=False,
                operations=numpy_ops,
            )
        ]
        opencv_ops = self._opencv.info.operations if self._opencv is not None else frozenset()
        items.append(
            BackendCapability(
                BACKEND_OPENCV,
                OpenCVBackend.version,
                available=self._opencv is not None,
                accelerated=True,
                operations=opencv_ops,
            )
        )
        return items

    def information(self) -> list[BackendInfo]:
        infos = [self._numpy.info]
        if self._opencv is not None:
            infos.append(self._opencv.info)
        return infos

    @property
    def opencv_enabled(self) -> bool:
        return self._opencv is not None

    # --------------------------------------------------------------- selection
    def resolve(self, spec: OperationSpec, *, backend_id: str | None = None) -> OperationBackend:
        requested = backend_id or self.prefer
        if requested == BACKEND_NUMPY:
            return self._numpy
        if requested == BACKEND_OPENCV:
            if self._opencv is None:
                raise UserInputError(
                    "OpenCV is not installed; install the 'opencv' extra or use the NumPy backend"
                )
            if not self._opencv.supports(spec):
                raise UserInputError(
                    f"{spec.operation_id} is not accelerated by OpenCV; use the NumPy backend"
                )
            return self._opencv
        if requested == "auto":
            if self._opencv is not None and self._opencv.supports(spec):
                return self._opencv
            return self._numpy
        raise UserInputError(f"Unknown backend {requested!r}")

    def backend_for(self, backend_id: str) -> OperationBackend:
        if backend_id == BACKEND_NUMPY:
            return self._numpy
        if backend_id == BACKEND_OPENCV and self._opencv is not None:
            return self._opencv
        raise UserInputError(f"Backend {backend_id!r} is not available")
