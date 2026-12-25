"""Error taxonomy (PCH-SRS-001 §6.12)."""

from __future__ import annotations


class PechaError(Exception):
    """Base class for every application error."""


class UserInputError(PechaError):
    """Invalid user input; presented inline, logged at INFO."""


class DataIntegrityError(PechaError):
    """Manifest, checksum, missing asset or other persisted-data problem."""


class ImageDecodeError(PechaError):
    """A decoder failed or returned data at the wrong precision."""


class UnsupportedFormatError(ImageDecodeError):
    """The file is not a supported image format."""


class ResourceLimitError(PechaError):
    """A configured size, memory or disk limit was exceeded."""


class TaskCancelled(PechaError):
    """A background task was cancelled by the user; not an error."""


class InternalError(PechaError):
    """A programming defect; presented with diagnostics."""


class ProjectLockedError(DataIntegrityError):
    """Another process holds the project lock."""


class ProjectNotFoundError(DataIntegrityError):
    """The project directory or manifest does not exist."""
