"""Path containment and filename safety (PCH-SRS-001 §7.9)."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path, PurePosixPath

from pecha.domain.errors import DataIntegrityError, UserInputError

_FORBIDDEN = {"\x00", "\\"}
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def validate_project_name(name: str) -> str:
    name = nfc(name.strip())
    if not name:
        raise UserInputError("Project name must not be empty")
    if len(name) > 128:
        raise UserInputError("Project name must be 128 characters or fewer")
    if name in {".", ".."}:
        raise UserInputError("Project name is reserved")
    if any(character in name for character in _FORBIDDEN) or "/" in name:
        raise UserInputError("Project name must not contain path separators or NUL")
    if name.split(".")[0].upper() in _RESERVED_NAMES:
        raise UserInputError("Project name is reserved by the operating system")
    return name


def safe_filename(filename: str) -> str:
    """Return a single safe path component, preserving the human-readable stem."""
    candidate = nfc(Path(filename).name.replace("\\", "_").replace("\x00", "_"))
    candidate = candidate.strip().strip(".")
    if not candidate:
        candidate = "image"
    if len(candidate) > 200:
        stem, dot, suffix = candidate.rpartition(".")
        candidate = (stem[: 200 - len(suffix) - 1] + dot + suffix) if dot else candidate[:200]
    if candidate.split(".")[0].upper() in _RESERVED_NAMES:
        candidate = "_" + candidate
    return candidate


def resolve_in_project(root: Path, relative: str) -> Path:
    """Resolve a stored project-relative POSIX path, rejecting escapes."""
    if not relative:
        raise DataIntegrityError("Empty project path")
    if "\x00" in relative or "\\" in relative:
        raise DataIntegrityError(f"Illegal project path: {relative!r}")
    pure = PurePosixPath(relative)
    if not pure.parts:
        raise DataIntegrityError(f"Project path does not name a file: {relative!r}")
    if pure.is_absolute() or (pure.parts and pure.parts[0] == ".."):
        raise DataIntegrityError(f"Project path escapes the project: {relative!r}")
    if any(part in ("", ".", "..") for part in pure.parts):
        raise DataIntegrityError(f"Project path contains dot segments: {relative!r}")
    root_real = root.resolve()
    candidate = (root_real / Path(*pure.parts)).resolve(strict=False)
    try:
        candidate.relative_to(root_real)
    except ValueError as exc:
        raise DataIntegrityError(f"Project path escapes the project: {relative!r}") from exc
    return candidate


def native_path(relative: str) -> Path:
    return Path(*PurePosixPath(relative).parts)


def to_posix(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def open_readonly(path: Path) -> int:
    """Open a file read-only, refusing a final symlink."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if nofollow:
        return os.open(path, flags | nofollow)  # ELOOP on a symlink: propagate
    # No O_NOFOLLOW support: refuse symlinks and verify the fd is the same file.
    if path.is_symlink():
        raise DataIntegrityError(f"Refusing to follow symlink: {path}")
    before = path.lstat()
    fd = os.open(path, flags)
    after = os.fstat(fd)
    if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
        os.close(fd)
        raise DataIntegrityError(f"Path changed while opening: {path}")
    return fd
