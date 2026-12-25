"""XDG base-directory paths (PCH-SRS-001 §7.10)."""

from __future__ import annotations

import os
from pathlib import Path


def _xdg(env: str, fallback: str) -> Path:
    value = os.environ.get(env)
    if value:
        candidate = Path(value).expanduser()
        # XDG spec: relative base-directory values must be ignored, otherwise
        # settings/logs silently anchor under the current working directory.
        if candidate.is_absolute():
            return candidate
    return Path(fallback).expanduser()


def config_home() -> Path:
    return _xdg("XDG_CONFIG_HOME", "~/.config")


def state_home() -> Path:
    return _xdg("XDG_STATE_HOME", "~/.local/state")


def data_home() -> Path:
    return _xdg("XDG_DATA_HOME", "~/.local/share")


def cache_home() -> Path:
    return _xdg("XDG_CACHE_HOME", "~/.cache")


def settings_file() -> Path:
    return config_home() / "OSINET" / "Pecha.conf"


def log_dir() -> Path:
    return state_home() / "pecha" / "logs"


def crash_dir() -> Path:
    return state_home() / "pecha" / "crash"


def log_file() -> Path:
    return log_dir() / "pecha.jsonl"


def ensure_dirs() -> None:
    for directory in (settings_file().parent, log_dir(), crash_dir()):
        directory.mkdir(parents=True, exist_ok=True)
