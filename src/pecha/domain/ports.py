"""Ports: capabilities defined by inner layers and implemented outside."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pecha.domain.value_objects import (
    ImageData,
    ImageMetadata,
    ImageProbe,
    Rect,
)


@runtime_checkable
class CancelToken(Protocol):
    """A token polled by long-running work at safe boundaries."""

    def is_cancelled(self) -> bool: ...


@runtime_checkable
class ImageReader(Protocol):
    """One decoding backend (ADR-006R)."""

    name: str

    def probe(self, path: Path) -> ImageProbe: ...

    def read(
        self,
        path: Path,
        *,
        region: Rect | None = None,
        frame: int = 0,
        cancel: CancelToken | None = None,
    ) -> ImageData: ...

    def read_metadata(self, path: Path) -> ImageMetadata: ...


@runtime_checkable
class ProjectRepository(Protocol):
    """Persistence boundary for projects."""

    def create(self, parent: Path, name: str) -> Path: ...

    def load(self, path: Path) -> tuple[Any, dict[str, Any]]: ...

    def save(self, project: Any, *, make_backup: bool = True) -> None: ...

    def write_journal(self, project: Any) -> Path: ...

    def latest_journal(self) -> Path | None: ...

    def delete_journals(self) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class SettingsPort(Protocol):
    def get(self, key: str, default: Any = None) -> Any: ...

    def set(self, key: str, value: Any) -> None: ...

    def sync(self) -> None: ...


@runtime_checkable
class ThumbnailPort(Protocol):
    def generate(self, asset_id: str, source: Path, checksum: str, size: int) -> Path: ...


@runtime_checkable
class ExporterPort(Protocol):
    def write_csv(self, path: Path, records: list[dict[str, Any]]) -> None: ...
