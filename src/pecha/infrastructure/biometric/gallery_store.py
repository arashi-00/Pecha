"""Encrypted on-disk gallery: ``<project>/biometric/gallery.enc.json``.

Only template *vectors* live here, encrypted with the user's passphrase.
Template/person metadata lives in the manifest; reconciliation on unlock
drops vectors whose metadata no longer exists (the deletion cascade), so
deleting a person while the gallery is locked still purges their vectors at
the next unlock.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.infrastructure.biometric import crypto
from pecha.infrastructure.persistence.atomic_io import atomic_write_json


class GalleryStore:
    """Loads/saves the encrypted vector map for one project root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "biometric" / "gallery.enc.json"

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def load(self, passphrase: str) -> dict[str, list[float]]:
        if not self.path.is_file():
            return {}
        try:
            envelope = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataIntegrityError(f"Cannot read encrypted gallery: {exc}") from exc
        if not isinstance(envelope, dict):
            raise DataIntegrityError("Encrypted gallery is malformed")
        return crypto.loads_vectors(crypto.decrypt_gallery(envelope, passphrase))

    def save(self, passphrase: str, vectors: dict[str, list[float]]) -> None:
        if not passphrase:
            raise UserInputError("A gallery passphrase is required to save templates")
        salt: bytes | None = None
        iterations = crypto.DEFAULT_ITERATIONS
        if self.path.is_file():
            # Keep the existing salt (and iteration count) across saves.
            try:
                existing: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
                import base64

                salt = base64.b64decode(str(existing["kdf"]["salt"]))
                iterations = int(existing["kdf"]["iterations"])
            except Exception:  # noqa: BLE001 - malformed old file: fresh salt is safe
                salt = None
        envelope = crypto.encrypt_gallery(
            crypto.dumps_vectors(vectors), passphrase, salt=salt, iterations=iterations
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.path, envelope)

    def delete(self) -> bool:
        if self.path.is_file():
            self.path.unlink()
            return True
        return False
