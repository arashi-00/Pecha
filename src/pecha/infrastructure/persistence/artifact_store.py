"""Content-addressed artifact storage (ADR-027, §5.13.3).

Bulk data lives outside the manifest. Images and fields are lossless TIFF;
masks are compressed NPZ; geometry, tables and typed model outputs are JSON.
There is no pickle path anywhere in the store.
"""

from __future__ import annotations

import io
import json
import re
import os
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from pecha.domain.artifacts import (
    Artifact,
    ArtifactType,
    artifact_id_for,
    hash_array,
    hash_json,
)
from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.infrastructure.persistence.atomic_io import (
    atomic_write_bytes,
    fsync_directory,
    sha256_file,
)
from pecha.infrastructure.persistence.path_guard import resolve_in_project, safe_filename

_ARTIFACT_ID_RE = re.compile(r"^art_[A-Za-z0-9_-]+$")

_PAYLOAD_NAMES = {
    ArtifactType.IMAGE: "payload.tif",
    ArtifactType.FIELD: "payload.tif",
    ArtifactType.MASK: "payload.npz",
    ArtifactType.GEOMETRY: "payload.json",
    ArtifactType.TABLE: "payload.json",
    ArtifactType.MODEL_OUTPUT: "payload.json",
}


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.base = root / "artifacts"

    @property
    def available(self) -> bool:
        return self.root.is_dir()

    def _directory(self, artifact_id: str) -> Path:
        if (
            not artifact_id.startswith("art_")
            or not _ARTIFACT_ID_RE.match(artifact_id)
            or len(artifact_id) > 100
        ):
            raise UserInputError(f"invalid artifact id {artifact_id!r}")
        directory = self.base / safe_filename(artifact_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def path_for(self, artifact: Artifact) -> Path:
        return resolve_in_project(self.root, artifact.relative_path)

    # ------------------------------------------------------------------ write
    def write(
        self,
        artifact: Artifact,
        *,
        array: np.ndarray | None = None,
        table: list[dict[str, Any]] | None = None,
        geometry: dict[str, Any] | None = None,
        payload: Any = None,
    ) -> Artifact:
        kind = ArtifactType(artifact.artifact_type)
        if kind in {ArtifactType.IMAGE, ArtifactType.FIELD, ArtifactType.MASK}:
            if array is None:
                raise UserInputError(f"{kind.value} artifacts need an array")
            array = np.ascontiguousarray(array)
            content_hash = hash_array(array)
        elif kind is ArtifactType.GEOMETRY:
            if geometry is None:
                raise UserInputError("geometry artifacts need a geometry payload")
            content_hash = hash_json(geometry)
        elif kind is ArtifactType.TABLE:
            if table is None:
                raise UserInputError("table artifacts need rows")
            content_hash = hash_json(table)
        elif kind is ArtifactType.MODEL_OUTPUT:
            if payload is None:
                raise UserInputError("model outputs need a typed payload")
            content_hash = hash_json(payload)
        else:  # pragma: no cover - enum is exhaustive
            raise UserInputError(f"unsupported artifact type {kind}")

        artifact.content_hash = content_hash
        artifact.artifact_id = artifact.artifact_id or artifact_id_for(content_hash)
        filename = _PAYLOAD_NAMES[kind]
        directory = self._directory(artifact.artifact_id)
        payload_path = directory / filename
        artifact.relative_path = artifact.relative_path or payload_path.relative_to(
            self.root
        ).as_posix()

        if payload_path.exists():
            existing = self._hash_payload(payload_path, kind)
            if existing != content_hash:
                raise DataIntegrityError(
                    f"Artifact {artifact.artifact_id} already exists with different content"
                )
        else:
            if kind in {ArtifactType.IMAGE, ArtifactType.FIELD}:
                self._write_tiff(payload_path, array, kind)  # type: ignore[arg-type]
            elif kind is ArtifactType.MASK:
                self._write_npz(payload_path, array)  # type: ignore[arg-type]
            elif kind is ArtifactType.GEOMETRY:
                self._write_json(payload_path, geometry)
            elif kind is ArtifactType.TABLE:
                self._write_json(payload_path, table)
            else:
                self._write_json(payload_path, payload)

        artifact.dtype = str(array.dtype) if array is not None else artifact.dtype
        if array is not None:
            artifact.shape = tuple(int(v) for v in array.shape)
            if kind is ArtifactType.FIELD and artifact.effective_range is None:
                finite = array[np.isfinite(array)]
                artifact.effective_range = (
                    (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
                )
        artifact.status = "committed"
        self._write_metadata(directory / "artifact.json", artifact)
        return artifact

    def _write_tiff(self, path: Path, array: np.ndarray, kind: ArtifactType) -> None:
        buffer = io.BytesIO()
        photometric = "minisblack"
        if array.ndim == 3 and array.shape[2] in (3, 4):
            photometric = "rgb"
        tifffile.imwrite(
            buffer,
            array,
            photometric=photometric,
            compression="deflate",
            metadata={"pecha_artifact": kind.value},
        )
        atomic_write_bytes(path, buffer.getvalue())
        fsync_directory(path.parent)

    def _write_npz(self, path: Path, array: np.ndarray) -> None:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, mask=array)
        atomic_write_bytes(path, buffer.getvalue())
        fsync_directory(path.parent)

    def _write_json(self, path: Path, payload: Any) -> None:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        atomic_write_bytes(path, text.encode("utf-8"))
        fsync_directory(path.parent)

    def _write_metadata(self, path: Path, artifact: Artifact) -> None:
        # Always rewrite: the previous early-return left stale metadata when a
        # payload was re-committed with updated fields.
        if path.is_symlink():
            raise DataIntegrityError("Refusing to write metadata through symlink")
        self._write_json(path, artifact.to_dict())

    # ------------------------------------------------------------------- read
    def read(self, artifact: Artifact) -> Any:
        kind = ArtifactType(artifact.artifact_type)
        path = self.path_for(artifact)
        if not path.is_file():
            raise DataIntegrityError(f"Artifact payload is missing: {artifact.relative_path}")
        if kind in {ArtifactType.IMAGE, ArtifactType.FIELD}:
            return self.read_tiff(path)
        if kind is ArtifactType.MASK:
            with np.load(path, allow_pickle=False) as archive:
                if "mask" not in archive:
                    raise DataIntegrityError("mask artifact has no 'mask' array")
                return np.array(archive["mask"], copy=True)
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def read_tiff(path: Path) -> np.ndarray:
        try:
            array = tifffile.imread(path)
        except (OSError, ValueError) as exc:
            raise DataIntegrityError(f"Cannot decode artifact TIFF: {exc}") from exc
        return np.ascontiguousarray(array)

    def read_metadata(self, artifact: Artifact) -> dict[str, Any]:
        directory = resolve_in_project(self.root, f"artifacts/{artifact.artifact_id}")
        path = directory / "artifact.json"
        if not path.is_file():
            return artifact.to_dict()
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self, artifact_id: str) -> Artifact:
        directory = resolve_in_project(self.root, f"artifacts/{artifact_id}")
        path = directory / "artifact.json"
        if not path.is_file():
            raise DataIntegrityError(f"Unknown artifact {artifact_id}")
        return Artifact.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def exists(self, artifact_id: str) -> bool:
        try:
            directory = resolve_in_project(self.root, f"artifacts/{artifact_id}")
        except DataIntegrityError:
            return False
        return (directory / "artifact.json").is_file()

    # --------------------------------------------------------------- integrity
    def _hash_payload(self, path: Path, kind: ArtifactType) -> str:
        if kind in {ArtifactType.IMAGE, ArtifactType.FIELD}:
            return hash_array(self.read_tiff(path))
        if kind is ArtifactType.MASK:
            with np.load(path, allow_pickle=False) as archive:
                return hash_array(np.array(archive["mask"], copy=True))
        return hash_json(json.loads(path.read_text(encoding="utf-8")))

    def verify(self, artifact: Artifact) -> bool:
        path = self.path_for(artifact)
        if not path.is_file():
            return False
        return self._hash_payload(path, ArtifactType(artifact.artifact_type)) == artifact.content_hash

    def payload_sha256(self, artifact: Artifact) -> str:
        return "sha256:" + sha256_file(self.path_for(artifact))

    # ---------------------------------------------------------------- deletion
    def delete(self, artifact_id: str) -> bool:
        directory = resolve_in_project(self.root, f"artifacts/{artifact_id}")
        # resolve_in_project follows symlinks: a symlinked artifact dir would
        # make the recursive unlink below delete files outside artifacts/.
        if directory.is_symlink() or (
            self.base / artifact_id
        ).is_symlink():
            raise DataIntegrityError(f"Refusing to delete through symlink: {artifact_id}")
        if not directory.is_dir():
            return False
        if directory.resolve().parent != self.base.resolve():
            raise DataIntegrityError(f"Artifact directory escapes artifacts/: {artifact_id}")
        for child in sorted(directory.rglob("*"), reverse=True):
            if child.is_file():
                child.unlink(missing_ok=True)
            elif child.is_dir():
                child.rmdir()
        directory.rmdir()
        return True

    def disk_usage(self) -> int:
        if not self.base.exists():
            return 0
        return sum(path.stat().st_size for path in self.base.rglob("*") if path.is_file())

    def list_artifacts(self) -> list[Artifact]:
        if not self.base.exists():
            return []
        artifacts: list[Artifact] = []
        for directory in sorted(self.base.iterdir()):
            path = directory / "artifact.json"
            if path.is_file():
                try:
                    artifacts.append(Artifact.from_dict(json.loads(path.read_text(encoding="utf-8"))))
                except (OSError, ValueError, TypeError):
                    continue
        return artifacts
