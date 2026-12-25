"""Autosave recovery journal (ADR-020, §7.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pecha.domain.errors import DataIntegrityError
from pecha.infrastructure.persistence.atomic_io import atomic_write_json, fsync_directory
from pecha.infrastructure.persistence.manifest_codec import MAX_MANIFEST_BYTES, validate_manifest

MAX_JOURNALS = 3


class JournalManager:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.directory = root / ".pecha" / "journal"

    @staticmethod
    def _sequence(path: Path) -> int | None:
        try:
            return int(path.stem.rsplit("-", 1)[-1])
        except (ValueError, IndexError):
            return None

    def _entries(self) -> list[Path]:
        if self.directory.is_symlink() or not self.directory.exists():
            return []
        numeric = [
            entry
            for entry in self.directory.glob("journal-*.json")
            if self._sequence(entry) is not None
        ]
        return sorted(numeric, key=lambda e: self._sequence(e) or 0)

    def _guard_symlink(self) -> None:
        if self.directory.is_symlink() or self.directory.parent.is_symlink():
            raise DataIntegrityError("Refusing to use symlinked journal directory")

    def write(self, snapshot: dict[str, Any]) -> Path:
        validate_manifest(snapshot)
        self._guard_symlink()
        self.directory.mkdir(parents=True, exist_ok=True)
        sequences = [self._sequence(e) or 0 for e in self._entries()]
        next_sequence = (max(sequences) + 1) if sequences else 1
        path = self.directory / f"journal-{next_sequence:06d}.json"
        atomic_write_json(path, snapshot)
        self._prune()
        return path

    def _prune(self) -> None:
        entries = self._entries()
        for old in entries[:-MAX_JOURNALS]:
            old.unlink(missing_ok=True)

    def latest(self) -> Path | None:
        entries = self._entries()
        return entries[-1] if entries else None

    def latest_newer_than(self, manifest: Path) -> Path | None:
        latest = self.latest()
        if latest is None:
            return None
        try:
            if not manifest.exists() or latest.stat().st_mtime_ns > manifest.stat().st_mtime_ns:
                return latest
        except OSError:
            return latest
        return None

    def load(self, path: Path) -> dict[str, Any]:
        try:
            resolved = path.resolve()
            resolved.relative_to(self.directory.resolve())
        except (OSError, ValueError) as exc:
            raise DataIntegrityError("Journal path escapes the journal directory") from exc
        try:
            if path.stat().st_size > MAX_MANIFEST_BYTES:
                raise DataIntegrityError("Recovery journal exceeds the size limit")
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataIntegrityError(f"Cannot read recovery journal: {exc}") from exc
        validate_manifest(data)
        return data

    def clear(self) -> None:
        self._guard_symlink()
        for entry in self._entries():
            entry.unlink(missing_ok=True)
        if self.directory.exists():
            fsync_directory(self.directory)
