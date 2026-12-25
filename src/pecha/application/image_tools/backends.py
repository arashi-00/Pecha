"""Backend-neutral processing contracts (ADR-026, ADR-035)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from pecha.domain.artifacts import CoordinateTransform
from pecha.domain.operations import OperationSpec


@dataclass(slots=True)
class OperationInput:
    array: np.ndarray | None = None
    payload: dict[str, Any] | None = None
    artifact_type: str = "image"

    @property
    def info(self):  # type: ignore[no-untyped-def]
        from pecha.domain.artifacts import ArtifactInfo, ArtifactType

        if self.array is None:
            return ArtifactInfo(artifact_type=ArtifactType(self.artifact_type))
        return ArtifactInfo.from_array(self.array, ArtifactType(self.artifact_type))


@dataclass(slots=True)
class OperationOutput:
    artifact_type: str
    array: np.ndarray | None = None
    table: list[dict[str, Any]] | None = None
    geometry: dict[str, Any] | None = None
    transform: CoordinateTransform = field(default_factory=CoordinateTransform.identity)
    dtype: str = ""
    saturated_pixels: int = 0
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def primary(self) -> np.ndarray | dict[str, Any] | list[dict[str, Any]]:
        if self.array is not None:
            return self.array
        if self.geometry is not None:
            return self.geometry
        return self.table or []


@runtime_checkable
class OperationBackend(Protocol):
    backend_id: str
    version: str

    def supports(self, spec: OperationSpec) -> bool: ...

    def execute(
        self,
        spec: OperationSpec,
        source: OperationInput,
        params: dict[str, Any],
        *,
        cancel: Any = None,
        progress: Any = None,
    ) -> OperationOutput: ...


@dataclass(frozen=True, slots=True)
class BackendInfo:
    backend_id: str
    version: str
    operations: frozenset[str]
    dtype_support: str = "all"
    accelerated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "version": self.version,
            "operations": sorted(self.operations),
            "dtype_support": self.dtype_support,
            "accelerated": self.accelerated,
        }
