"""Crash-safe atomic file operations (PCH-SRS-001 §7.5)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any


def _is_cancelled(cancel: Any) -> bool:
    if cancel is None:
        return False
    is_cancelled = getattr(cancel, "is_cancelled", None)
    if callable(is_cancelled):
        return bool(is_cancelled())
    return bool(cancel()) if callable(cancel) else False


def fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _temp_path(destination: Path) -> Path:
    token = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
    return destination.with_name(f".{destination.name}.tmp-{token}")


def atomic_write_bytes(destination: Path, payload: bytes, *, mode: int = 0o600) -> None:
    """Write ``payload`` then atomically replace ``destination``.

    The temporary file lives in the destination directory so ``os.replace``
    is atomic; the file and the directory entry are both fsynced.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temp_path(destination)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        fsync_directory(destination.parent)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        finally:
            raise


def atomic_write_text(destination: Path, text: str, *, encoding: str = "utf-8") -> None:
    atomic_write_bytes(destination, text.encode(encoding))


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def atomic_write_json(destination: Path, payload: Any) -> None:
    atomic_write_text(destination, canonical_json(payload))


def copy_file_atomic(source: Path, destination: Path, *, cancel: Any = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temp_path(destination)
    try:
        _fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with source.open("rb") as reader, os.fdopen(_fd, "wb") as writer:
            while True:
                if _is_cancelled(cancel):
                    from pecha.domain.errors import TaskCancelled

                    raise TaskCancelled("copy cancelled")
                chunk = reader.read(1024 * 1024)
                if not chunk:
                    break
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)
        fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def sha256_file(path: Path, *, cancel: Any = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if _is_cancelled(cancel):
                from pecha.domain.errors import TaskCancelled

                raise TaskCancelled("checksum cancelled")
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def make_temp_file(directory: Path, suffix: str = ".tmp") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pecha-", suffix=suffix, dir=directory)
    os.close(fd)
    return Path(name)
