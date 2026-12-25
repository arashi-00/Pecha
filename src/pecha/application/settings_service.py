"""Typed, validated settings service (FR-012, §6.11)."""

from __future__ import annotations

import json
import logging
from typing import Any

from pecha.domain.ports import SettingsPort

log = logging.getLogger("pecha.application.settings")

DEFAULTS: dict[str, Any] = {
    "app/settings_version": 1,
    "ui/theme": "system",
    "ui/reduced_motion": False,
    "ui/thumbnail_size": 128,
    "ui/autosave_interval": 120,
    "ui/default_zoom": "fit",
    "ui/console_min_level": "INFO",
    "ui/layout_version": 2,
    "ui/layout_preset": "",
    "ui/workspace_page": "viewer",
    "ui/inspector_tab": 0,
    "ui/info_tab": 0,
    "ui/library_tab": 0,
    "ui/tools_splitter": "",
    "ui/results_splitter": "",
    "ui/window_geometry": "",
    "ui/window_state": "",
    "ui/last_directory": "",
    "project/default_storage_mode": "copy",
    "import/recursive": False,
    "recent/projects": [],
    # Web search is opt-in (it uses the network); off by default.
    "websearch/enabled": False,
    "websearch/binary_path": "",
    "websearch/port": 0,
}


class SettingsService:
    def __init__(self, port: SettingsPort) -> None:
        self.port = port

    # ------------------------------------------------------------------ basics
    def get(self, key: str) -> Any:
        default = DEFAULTS.get(key)
        try:
            value = self.port.get(key, default)
        except Exception as exc:
            log.warning("Settings read failed for %s: %s", key, exc)
            return default
        if value is None:
            return default
        return value

    def set(self, key: str, value: Any, *, sync: bool = True) -> None:
        self.port.set(key, value)
        if sync:
            self.port.sync()

    def sync(self) -> None:
        self.port.sync()

    # ------------------------------------------------------------------ typed
    def bool_value(self, key: str) -> bool:
        value = self.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def int_value(self, key: str, minimum: int, maximum: int) -> int:
        try:
            value = int(self.get(key))
        except (TypeError, ValueError):
            value = int(DEFAULTS[key])
        if not minimum <= value <= maximum:
            log.warning("Setting %s out of range (%s); clamped", key, value)
            value = max(minimum, min(maximum, value))
        return value

    def theme(self) -> str:
        value = str(self.get("ui/theme") or "system").lower()
        return value if value in {"light", "dark", "system"} else "system"

    def set_theme(self, theme: str) -> None:
        self.set("ui/theme", theme if theme in {"light", "dark", "system"} else "system")

    def reduced_motion(self) -> bool:
        return self.bool_value("ui/reduced_motion")

    def thumbnail_size(self) -> int:
        return self.int_value("ui/thumbnail_size", 64, 256)

    def autosave_interval(self) -> int:
        return self.int_value("ui/autosave_interval", 30, 600)

    def default_storage_mode(self) -> str:
        value = str(self.get("project/default_storage_mode") or "copy")
        return value if value in {"copy", "link"} else "copy"

    def console_min_level(self) -> str:
        value = str(self.get("ui/console_min_level") or "INFO").upper()
        return value if value in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"} else "INFO"

    def recursive_import(self) -> bool:
        return self.bool_value("import/recursive")

    # ---------------------------------------------------------------- websearch
    def websearch_enabled(self) -> bool:
        return self.bool_value("websearch/enabled")

    def websearch_binary_path(self) -> str:
        return str(self.get("websearch/binary_path") or "")

    def websearch_port(self) -> int:
        """0 = pick a free loopback port at startup."""
        return self.int_value("websearch/port", 0, 65535)

    # ------------------------------------------------------------------ recent
    def recent_projects(self) -> list[str]:
        raw = self.get("recent/projects")
        if isinstance(raw, list):
            values = raw
        elif isinstance(raw, str):
            try:
                values = json.loads(raw)
            except ValueError:
                log.warning("Corrupt recent-projects setting; resetting")
                values = []
        else:
            values = []
        result: list[str] = []
        for item in values:
            if isinstance(item, str) and item not in result:
                result.append(item)
        return result[:30]

    def set_recent_projects(self, paths: list[str]) -> None:
        unique: list[str] = []
        for path in paths:
            if path and path not in unique:
                unique.append(path)
        self.set("recent/projects", json.dumps(unique[:30]))

    def add_recent_project(self, path: str) -> None:
        recent = [path] + [item for item in self.recent_projects() if item != path]
        self.set_recent_projects(recent[:10])

    def clear_recent_projects(self) -> None:
        self.set_recent_projects([])

    # ----------------------------------------------------------------- misc
    def last_directory(self) -> str:
        return str(self.get("ui/last_directory") or "")

    def set_last_directory(self, value: str) -> None:
        self.set("ui/last_directory", value)
