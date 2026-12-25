"""Project repository: manifest, lock, journal and asset storage (§7)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pecha.domain.entities import ImageAsset, Project, StorageMode, utc_now_iso
from pecha.domain.errors import (
    DataIntegrityError,
    ProjectNotFoundError,
    UserInputError,
)
from pecha.infrastructure.persistence.atomic_io import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    copy_file_atomic,
    fsync_directory,
)
from pecha.infrastructure.persistence.artifact_store import ArtifactStore
from pecha.infrastructure.persistence.graph_store import GraphStore
from pecha.infrastructure.persistence.journal import JournalManager
from pecha.infrastructure.persistence.lock import LockInfo, ProjectLock, stale_lock_info
from pecha.infrastructure.persistence.manifest_codec import (
    dump_manifest,
    load_manifest,
    validate_manifest,
)
from pecha.infrastructure.persistence.migrations import migrate_manifest, upgrade_manifest
from pecha.infrastructure.persistence.path_guard import (
    resolve_in_project,
    safe_filename,
    to_posix,
    validate_project_name,
)
from pecha.infrastructure.persistence.workflow_store import WorkflowStore


@dataclass
class ProjectMeta:
    root: Path
    manifest_path: Path
    recovery_journal: Path | None = None
    stale_lock: LockInfo | None = None
    missing_assets: list[str] = field(default_factory=list)
    modified_assets: list[str] = field(default_factory=list)
    migrated: bool = False


class ProjectStore:
    """Filesystem implementation of the project repository port."""

    def __init__(self) -> None:
        self.root: Path | None = None
        self.manifest_path: Path | None = None
        self._lock: ProjectLock | None = None
        self._journals: JournalManager | None = None

    # ------------------------------------------------------------- lifecycle
    def create(self, parent: Path, name: str) -> Path:
        name = validate_project_name(name)
        parent = parent.expanduser().resolve()
        if not parent.is_dir():
            raise UserInputError(f"Parent folder does not exist: {parent}")
        target = parent / name
        if target.exists():
            if not target.is_dir():
                raise UserInputError(f"A file already exists at {target}")
            if any(target.iterdir()):
                raise UserInputError(f"Target folder is not empty: {target}")
        target.mkdir(parents=True, exist_ok=True)
        for relative in (
            "assets",
            "thumbnails",
            "analysis",
            "exports",
            "artifacts",
            "processing/graphs",
            "workflows/definitions",
            "workflows/runs",
            "biometric",
            ".pecha/journal",
            ".pecha/trash",
        ):
            (target / relative).mkdir(parents=True, exist_ok=True)
        project = Project(name=name)
        manifest = target / f"{name}.pechaproj"
        atomic_write_text(manifest, dump_manifest(project.to_dict()))
        self.root = target
        self.manifest_path = manifest
        self._journals = JournalManager(target)
        return target

    def load(self, path: Path) -> tuple[Project, ProjectMeta]:
        root, manifest = self._resolve_project(path)
        stale = stale_lock_info(root)
        journals = JournalManager(root)
        recovery = journals.latest_newer_than(manifest) if stale else None

        lock = ProjectLock(root)
        lock.acquire()  # raises ProjectLockedError when another process is live
        self.root, self.manifest_path, self._lock = root, manifest, lock
        self._journals = journals

        migrated = False
        try:
            data = load_manifest(manifest)
            data, migrated = migrate_manifest(data)
            if migrated:
                backup = manifest.with_name(f"{manifest.name}.v{data['schema_version']}.bak")
                atomic_write_bytes(backup, manifest.read_bytes())
            project = Project.from_dict(data)
        except Exception:
            lock.release()
            self._lock = None
            self.root = None
            self.manifest_path = None
            self._journals = None
            raise

        meta = ProjectMeta(
            root=root,
            manifest_path=manifest,
            recovery_journal=recovery,
            stale_lock=stale,
            migrated=migrated,
        )
        self._restore_trashed_assets(project)
        for asset in project.assets:
            status = self._stat_asset(asset)
            if status == "missing":
                asset.status = "missing"
                meta.missing_assets.append(asset.asset_id)
            elif status == "modified":
                asset.status = "modified"
                meta.modified_assets.append(asset.asset_id)
            elif asset.status in {"missing", "modified"}:
                asset.status = "ready"
        if project.schema_version >= 2:
            try:
                self.ensure_v2_layout()
            except OSError:
                pass
        return project, meta

    def save(self, project: Project, *, make_backup: bool = True) -> None:
        if self.root is None or self.manifest_path is None:
            raise DataIntegrityError("No project is open")
        project.updated_at = utc_now_iso()
        payload = dump_manifest(project.to_dict())
        manifest = self.manifest_path
        if make_backup and manifest.exists():
            backup = manifest.with_name(manifest.name + ".bak")
            # Snapshot the exact bytes being replaced (single read), so a
            # concurrent external writer cannot tear the only backup.
            atomic_write_bytes(backup, manifest.read_bytes())
        atomic_write_text(manifest, payload)
        if self._journals is not None:
            self._journals.clear()
        self._purge_trash()
        fsync_directory(manifest.parent)

    def write_journal(self, project: Project) -> Path:
        if self._journals is None:
            raise DataIntegrityError("No project is open")
        return self._journals.write(project.to_dict())

    def latest_journal(self) -> Path | None:
        return self._journals.latest() if self._journals is not None else None

    def delete_journals(self) -> None:
        if self._journals is not None:
            self._journals.clear()

    def close(self) -> None:
        if self._journals is not None:
            try:
                self._journals.clear()
            except OSError:
                pass
        if self._lock is not None:
            self._lock.release()
            self._lock = None
        self.root = None
        self.manifest_path = None
        self._journals = None

    @property
    def lock_held(self) -> bool:
        return self._lock is not None and self._lock.held

    # --------------------------------------------------------------- recovery
    def backup_available(self) -> bool:
        if self.manifest_path is None:
            return False
        backup = self.manifest_path.with_name(self.manifest_path.name + ".bak")
        return backup.is_file()

    def restore_backup(self) -> None:
        if self.manifest_path is None:
            raise DataIntegrityError("No project is open")
        backup = self.manifest_path.with_name(self.manifest_path.name + ".bak")
        if not backup.is_file():
            raise DataIntegrityError("No backup manifest is available")
        payload = backup.read_bytes()
        try:
            data = json.loads(payload.decode("utf-8"))
            validate_manifest(data)
        except Exception as exc:
            raise DataIntegrityError(f"Backup manifest is invalid: {exc}") from exc
        try:
            current = load_manifest(self.manifest_path)
        except Exception:
            current = None
        if current is not None and str(data.get("project_id", "")) != str(
            current.get("project_id", "")
        ):
            raise DataIntegrityError("Backup belongs to a different project")
        atomic_write_bytes(self.manifest_path, payload)

    def load_journal(self, path: Path) -> Project:
        if self._journals is None:
            raise DataIntegrityError("No project is open")
        return Project.from_dict(self._journals.load(path))

    # ----------------------------------------------------------------- assets
    def asset_destination(self, asset_id: str, filename: str) -> Path:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        folder = self.root / "assets" / asset_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder / safe_filename(filename)

    def project_relative(self, path: Path) -> str:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        return to_posix(path, self.root)

    def asset_file(self, asset: ImageAsset) -> Path:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        if asset.storage_mode == StorageMode.LINK.value:
            return Path(asset.source_path)
        return resolve_in_project(self.root, asset.project_path)

    def copy_into_project(
        self, source: Path, asset_id: str, filename: str, *, cancel: Any = None
    ) -> tuple[Path, str]:
        destination = self.asset_destination(asset_id, filename)
        copy_file_atomic(source, destination, cancel=cancel)
        return destination, self.project_relative(destination)

    def queue_asset_for_deletion(self, asset: ImageAsset) -> None:
        """Move project-owned copies to trash; link sources are never touched."""
        if self.root is None or asset.storage_mode != StorageMode.COPY.value:
            return
        try:
            source = self.asset_file(asset)
        except DataIntegrityError:
            return
        if not source.exists():
            return
        trash = self.root / ".pecha" / "trash"
        trash.mkdir(parents=True, exist_ok=True)
        target = trash / f"{asset.asset_id}__{source.name}"
        counter = 1
        while target.exists():
            target = trash / f"{asset.asset_id}__{counter}__{source.name}"
            counter += 1
        try:
            os.replace(source, target)
        except OSError:
            pass

    def _purge_trash(self) -> None:
        if self.root is None:
            return
        trash = self.root / ".pecha" / "trash"
        if not trash.exists():
            return
        for entry in trash.iterdir():
            try:
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                pass

    def _stat_asset(self, asset: ImageAsset) -> str | None:
        try:
            path = self.asset_file(asset)
            stat = path.stat()
        except (OSError, DataIntegrityError):
            return "missing"
        if not path.is_file():
            return "missing"
        # Both link sources and copied assets record size/mtime; a corrupted
        # or replaced copy must not be silently accepted as ready.
        if (
            (asset.file_size and stat.st_size != asset.file_size)
            or (asset.mtime_ns and stat.st_mtime_ns != asset.mtime_ns)
        ):
            return "modified"
        return None

    def _restore_trashed_assets(self, project: Project) -> None:
        """Undo a deletion queued before a crash but never committed by save().

        queue_asset_for_deletion moves the file to trash immediately; the
        manifest only drops it at the next save() (which purges trash). If we
        crashed in between, the manifest still references the asset, so move
        the trashed file back instead of losing it permanently.
        """
        trash = (self.root / ".pecha" / "trash") if self.root else None
        if trash is None or not trash.is_dir() or trash.is_symlink():
            return
        for asset in project.assets:
            if asset.storage_mode != StorageMode.COPY.value or not asset.project_path:
                continue
            try:
                destination = self.asset_file(asset)
            except DataIntegrityError:
                continue
            if destination.exists():
                continue
            candidate = trash / f"{asset.asset_id}__{Path(asset.project_path).name}"
            if candidate.is_file() and not candidate.is_symlink():
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(candidate, destination)
                except OSError:
                    pass

    # --------------------------------------------------------------- analysis
    def analysis_directory(self, asset_id: str) -> Path:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        directory = self.root / "analysis" / asset_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def write_analysis_json(self, asset_id: str, filename: str, payload: dict[str, Any]) -> str:
        directory = self.analysis_directory(asset_id)
        path = directory / safe_filename(filename)
        atomic_write_json(path, payload)
        return self.project_relative(path)

    def write_histogram_npz(
        self, asset_id: str, filename: str, arrays: dict[str, np.ndarray]
    ) -> str:
        directory = self.analysis_directory(asset_id)
        path = directory / safe_filename(filename)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        atomic_write_bytes(path, buffer.getvalue())
        return self.project_relative(path)

    def read_json_ref(self, relative: str) -> dict[str, Any]:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        import json

        path = resolve_in_project(self.root, relative)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataIntegrityError(f"Cannot read analysis result: {exc}") from exc

    def thumbnail_path(self, checksum: str, size: int, version: int = 1) -> Path:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        directory = self.root / "thumbnails"
        directory.mkdir(parents=True, exist_ok=True)
        core = checksum.removeprefix("sha256:")
        if re.fullmatch(r"[0-9a-fA-F]{8,64}", core or ""):
            token = core[:32].lower()
        else:
            # Never let separators/traversal from a crafted manifest checksum
            # escape thumbnails/: fall back to hashing the raw string.
            token = hashlib.sha256(checksum.encode("utf-8", "surrogatepass")).hexdigest()[:32]
        return directory / f"{token}_{int(size)}_v{int(version)}.png"

    def exports_directory(self) -> Path:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        directory = self.root / "exports"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    # ------------------------------------------------------- schema 2 services
    def ensure_v2_layout(self) -> None:
        """Create the additive schema-2 folders without touching 1.0 assets."""
        if self.root is None:
            raise DataIntegrityError("No project is open")
        for relative in ("artifacts", "processing/graphs", "workflows/definitions", "workflows/runs", "biometric"):
            (self.root / relative).mkdir(parents=True, exist_ok=True)

    def biometric_gallery_path(self) -> Path:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        return self.root / "biometric" / "gallery.enc.json"

    def artifact_store(self) -> ArtifactStore:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        self.ensure_v2_layout()
        return ArtifactStore(self.root)

    def graph_store(self) -> GraphStore:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        self.ensure_v2_layout()
        return GraphStore(self.root)

    def workflow_store(self) -> WorkflowStore:
        if self.root is None:
            raise DataIntegrityError("No project is open")
        self.ensure_v2_layout()
        return WorkflowStore(self.root)

    def upgrade_project(self, project: Project) -> bool:
        """Upgrade an in-memory project to schema 2. Returns whether it changed.

        The caller owns the commit point (``save``) so that a failed upgrade
        never partially rewrites the project.
        """
        if self.root is None:
            raise DataIntegrityError("No project is open")
        changed = project.upgrade_schema()
        self.ensure_v2_layout()
        return changed

    def upgrade_manifest_on_disk(self) -> bool:
        """Explicitly migrate the manifest file from 1.0 to schema 2."""
        if self.root is None or self.manifest_path is None:
            raise DataIntegrityError("No project is open")
        data = load_manifest(self.manifest_path)
        upgraded, changed = upgrade_manifest(data)
        if not changed:
            self.ensure_v2_layout()
            return False
        backup = self.manifest_path.with_name(f"{self.manifest_path.name}.v1.bak")
        atomic_write_bytes(backup, self.manifest_path.read_bytes())
        atomic_write_text(self.manifest_path, dump_manifest(upgraded))
        self.ensure_v2_layout()
        return True

    # ----------------------------------------------------------------- helpers
    def _resolve_project(self, path: Path) -> tuple[Path, Path]:
        path = path.expanduser()
        if path.is_file():
            if path.suffix != ".pechaproj":
                # Common mistake: picking a file inside a project (e.g. a
                # processing-graph JSON). Point at the containing project.
                for parent in path.parents:
                    manifests = sorted(parent.glob("*.pechaproj"))
                    if len(manifests) == 1:
                        raise ProjectNotFoundError(
                            f"{path.name} is not a project file. "
                            f"It looks like part of the project at {manifests[0].parent}; "
                            f"open {manifests[0]} instead."
                        )
                    if manifests:
                        break
                raise ProjectNotFoundError(f"Not a Pecha project: {path}")
            root = path.parent
            manifest = path
        elif path.is_dir():
            root = path
            preferred = root / f"{root.name}.pechaproj"
            if preferred.is_file():
                manifest = preferred
            else:
                candidates = sorted(root.glob("*.pechaproj"))
                if not candidates:
                    raise ProjectNotFoundError(f"No project manifest in {root}")
                if len(candidates) > 1:
                    raise DataIntegrityError(
                        f"Multiple project manifests in {root}; open one explicitly"
                    )
                manifest = candidates[0]
        else:
            raise ProjectNotFoundError(f"Project does not exist: {path}")
        return root, manifest

    def validate_snapshot(self, data: dict[str, Any]) -> None:
        validate_manifest(data)
