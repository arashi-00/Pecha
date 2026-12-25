"""Passphrase encryption for the biometric gallery (AES-256-GCM).

The gallery file is a small JSON envelope::

    {"format": "pecha.biometric.gallery/1", "kdf": {...}, "nonce": b64,
     "ciphertext": b64}

The plaintext is the JSON encoding of ``{template_id: [embedding floats]}``.
The key is derived from the user passphrase with PBKDF2-HMAC-SHA256
(600_000 iterations by default; the count is stored in the envelope so it can
be raised later). A wrong passphrase or any tampering fails GCM tag
verification and is reported as :class:`UserInputError` — never as a partial
decrypt. The passphrase itself is never written to disk.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from pecha.domain.errors import UserInputError

GALLERY_FORMAT = "pecha.biometric.gallery/1"
DEFAULT_ITERATIONS = 600_000
_KEY_BYTES = 32
_SALT_BYTES = 16
_NONCE_BYTES = 12


def _derive_key(passphrase: str, salt: bytes, iterations: int) -> bytes:
    if not passphrase:
        raise UserInputError("A gallery passphrase is required")
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    from cryptography.hazmat.primitives import hashes

    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=_KEY_BYTES, salt=salt, iterations=iterations)
    return kdf.derive(passphrase.encode("utf-8"))


def encrypt_gallery(
    plaintext: bytes,
    passphrase: str,
    *,
    salt: bytes | None = None,
    iterations: int = DEFAULT_ITERATIONS,
) -> dict[str, Any]:
    """Encrypt gallery plaintext bytes into a JSON-serialisable envelope."""
    if not passphrase:
        raise UserInputError("A gallery passphrase is required")
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    salt = salt or os.urandom(_SALT_BYTES)
    nonce = os.urandom(_NONCE_BYTES)
    key = _derive_key(passphrase, salt, iterations)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, GALLERY_FORMAT.encode("ascii"))
    return {
        "format": GALLERY_FORMAT,
        "kdf": {
            "algorithm": "PBKDF2-HMAC-SHA256",
            "iterations": int(iterations),
            "salt": base64.b64encode(salt).decode("ascii"),
        },
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }


def decrypt_gallery(envelope: dict[str, Any], passphrase: str) -> bytes:
    """Decrypt an envelope; wrong passphrase / tampering raises UserInputError."""
    if not passphrase:
        raise UserInputError("A gallery passphrase is required")
    if envelope.get("format") != GALLERY_FORMAT:
        raise UserInputError("Not a Pecha encrypted biometric gallery")
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        kdf_info = envelope["kdf"]
        salt = base64.b64decode(str(kdf_info["salt"]))
        iterations = int(kdf_info["iterations"])
        nonce = base64.b64decode(str(envelope["nonce"]))
        ciphertext = base64.b64decode(str(envelope["ciphertext"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise UserInputError(f"Encrypted gallery is malformed: {exc}") from exc
    key = _derive_key(passphrase, salt, iterations)
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, GALLERY_FORMAT.encode("ascii"))
    except InvalidTag as exc:
        raise UserInputError(
            "Wrong gallery passphrase, or the gallery file was modified/tampered with"
        ) from exc


def dumps_vectors(vectors: dict[str, list[float]]) -> bytes:
    payload = {"templates": {tid: [float(v) for v in vec] for tid, vec in vectors.items()}}
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def loads_vectors(plaintext: bytes) -> dict[str, list[float]]:
    try:
        payload = json.loads(plaintext.decode("utf-8"))
        templates = payload["templates"]
        return {
            str(tid): [float(v) for v in vec] for tid, vec in dict(templates).items()
        }
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        raise UserInputError(f"Decrypted gallery payload is invalid: {exc}") from exc
