"""Advisory project lock using ``flock`` (PCH-SRS-001 §7.6)."""

from __future__ import annotations

import fcntl
import json
import os
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pecha import __version__
from pecha.domain.errors import DataIntegrityError, ProjectLockedError


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class LockInfo:
    pid: int
    hostname: str
    started_at: str
    version: str


class ProjectLock:
    """An exclusive, process-lifetime lock on ``<project>/.pecha/lock.json``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / ".pecha" / "lock.json"
        self._fd: int | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(
                self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600
            )
        except OSError as exc:
            raise DataIntegrityError(
                f"Refusing to follow symlinked lock file {self.path}: {exc}"
            ) from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            holder = self.read_info()
            detail = f" (held by pid {holder.pid} on {holder.hostname})" if holder else ""
            raise ProjectLockedError(f"Project is already open{detail}") from exc
        self._fd = fd
        info = LockInfo(os.getpid(), socket.gethostname(), _now(), __version__)
        payload = json.dumps(info.__dict__, indent=2).encode("utf-8")
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        os.fsync(fd)

    def read_info(self) -> LockInfo | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return LockInfo(
                int(data.get("pid", 0)),
                str(data.get("hostname", "?")),
                str(data.get("started_at", "")),
                str(data.get("version", "")),
            )
        except (OSError, ValueError, TypeError):
            return None

    def release(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                # Unlink only if the path still names our inode, and do it
                # while still holding the flock: otherwise a second holder
                # that flocked the same inode can lose its lock file, and a
                # third process then locks a fresh inode concurrently.
                try:
                    ours = os.fstat(fd)
                    current = os.stat(self.path)
                    if (ours.st_dev, ours.st_ino) == (current.st_dev, current.st_ino):
                        self.path.unlink(missing_ok=True)
                except OSError:
                    pass
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @property
    def held(self) -> bool:
        return self._fd is not None


def stale_lock_info(root: Path) -> LockInfo | None:
    """Return lock metadata when a lock file exists but no process holds the flock."""
    path = root / ".pecha" / "lock.json"
    if not path.exists():
        return None
    try:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise DataIntegrityError(f"Cannot inspect project lock: {exc}") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return None
        fcntl.flock(fd, fcntl.LOCK_UN)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return LockInfo(
                int(data.get("pid", 0)),
                str(data.get("hostname", "?")),
                str(data.get("started_at", "")),
                str(data.get("version", "")),
            )
        except (OSError, ValueError, TypeError):
            return LockInfo(0, "?", "", "")
    finally:
        os.close(fd)
