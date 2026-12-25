"""QSettings-backed settings adapter (ADR-011)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pecha.infrastructure.paths import settings_file
from pecha.qtcore import QSettings


class QSettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._settings = QSettings(str(self.path), QSettings.Format.IniFormat)

    def get(self, key: str, default: Any = None) -> Any:
        value = self._settings.value(key, default)
        return value

    def set(self, key: str, value: Any) -> None:
        self._settings.setValue(key, value)

    def sync(self) -> None:
        self._settings.sync()

    def contains(self, key: str) -> bool:
        return self._settings.contains(key)

    def remove(self, key: str) -> None:
        self._settings.remove(key)

    def all_keys(self) -> list[str]:
        return list(self._settings.allKeys())
