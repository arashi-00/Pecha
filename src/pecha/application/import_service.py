"""Multi-image import pipeline (FR-003, §6.9)."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pecha.application.project_service import ProjectService
from pecha.application.task_coordinator import (
    BACKGROUND,
    NORMAL,
    TaskCoordinator,
)
from pecha.domain.entities import ImageAsset, StorageMode
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.atomic_io import sha256_file
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.import")


@dataclass
class _Batch:
    batch_id: str
    total: int
    storage_mode: str
    duplicate_policy: str
    pending: set[str] = field(default_factory=set)
    completed: int = 0
    imported: int = 0
    skipped: int = 0
    failed: int = 0
    cancelled: int = 0
    active_progress: float = 0.0
    messages: list[str] = field(default_factory=list)


class ImportService(QObject):
    asset_imported = Signal(object)  # ImageAsset
    asset_skipped = Signal(str, str)  # filename, reason
    import_failed = Signal(str, str)  # filename, message
    batch_progress = Signal(str, float, str)
    batch_finished = Signal(object)  # summary dict
    thumbnail_ready = Signal(str, str)  # asset_id, path
    status = Signal(str)

    def __init__(
        self,
        registry: ReaderRegistry,
        project_service: ProjectService,
        coordinator: TaskCoordinator,
        thumbnails: ThumbnailGenerator,
        settings: Any,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.registry = registry
        self.project_service = project_service
        self.coordinator = coordinator
        self.thumbnails = thumbnails
        self.settings = settings
        self._batches: dict[str, _Batch] = {}
        self._batch_counter = 0
        self._import_tasks: dict[str, tuple[str, Path, str]] = {}
        self._thumbnail_tasks: dict[str, str] = {}
        self._import_roots: dict[str, Path] = {}
        coordinator.task_finished.connect(self._on_finished)
        coordinator.task_failed.connect(self._on_failed)
        coordinator.task_cancelled.connect(self._on_cancelled)
        coordinator.task_progress.connect(self._on_progress)

    # --------------------------------------------------------------- public API
    def import_paths(
        self,
        paths: list[Path],
        *,
        storage_mode: str | None = None,
        recursive: bool = False,
        duplicate_policy: str = "skip",
    ) -> str | None:
        if self.project_service.project is None:
            self.status.emit("Open or create a project before importing images")
            return None
        mode = storage_mode or self.settings.default_storage_mode()
        mode = mode if mode in {"copy", "link"} else "copy"
        files = self._expand(paths, recursive)
        if not files:
            self.status.emit("No importable files were selected")
            return None
        self._batch_counter += 1
        batch = _Batch(
            batch_id=f"batch_{self._batch_counter}",
            total=len(files),
            storage_mode=mode,
            duplicate_policy=duplicate_policy,
        )
        self._batches[batch.batch_id] = batch
        for source in files:
            if self.project_service.project is None:
                break
            asset_id = self.project_service.allocate_asset_id()
            task_id = self.coordinator.submit(
                f"import.{batch.batch_id}",
                self._import_job,
                priority=NORMAL,
                estimate_bytes=64 * 1024 * 1024,
                source=source,
                asset_id=asset_id,
                storage_mode=mode,
                # Capture the store at submit time: the job must copy into the
                # project it was submitted for, not whatever is open later.
                store=self.project_service.store,
            )
            batch.pending.add(task_id)
            self._import_tasks[task_id] = (batch.batch_id, source, asset_id)
            if self.project_service.store.root is not None:
                self._import_roots[task_id] = self.project_service.store.root
        self.status.emit(f"Importing {len(files)} file(s)…")
        log.info("Import batch %s started (%d files, %s)", batch.batch_id, len(files), mode)
        return batch.batch_id

    def cancel_batch(self, batch_id: str) -> None:
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        for task_id in list(batch.pending):
            self.coordinator.cancel(task_id)
        batch.messages.append("Cancellation requested")

    def cancel_all(self) -> None:
        for batch in list(self._batches.values()):
            self.cancel_batch(batch.batch_id)

    def request_thumbnail(self, asset: ImageAsset) -> None:
        """Request a thumbnail from any presentation surface (deduplicated)."""
        if asset.asset_id in self._thumbnail_tasks.values():
            return
        self._submit_thumbnail(asset)

    # --------------------------------------------------------------- worker job
    def _import_job(
        self,
        token: Any,
        progress: Any,
        *,
        source: Path,
        asset_id: str,
        storage_mode: str,
        store: Any = None,
    ) -> dict[str, Any]:
        token.raise_if_cancelled()
        progress(0.05, "Validating")
        if not source.exists() or not source.is_file():
            raise FileNotFoundError(str(source))
        if source.stat().st_size == 0:
            raise ValueError("File is empty")
        progress(0.15, "Probing")
        probe = self.registry.probe(source)
        token.raise_if_cancelled()
        progress(0.35, "Checksum")
        checksum = sha256_file(source, cancel=token.is_cancelled)
        token.raise_if_cancelled()
        project_path = ""
        if storage_mode == StorageMode.COPY.value:
            progress(0.55, "Copying")
            _, project_path = (store or self.project_service.store).copy_into_project(
                source, asset_id, source.name, cancel=token.is_cancelled
            )
        token.raise_if_cancelled()
        progress(0.8, "Metadata")
        metadata = self.registry.read_metadata(source)
        stat = source.stat()
        warnings = list(metadata.warnings)
        if probe.frames > 1:
            warnings.append(f"Only the first frame of {probe.frames} was imported")
        progress(0.95, "Registering")
        return {
            "asset_id": asset_id,
            "filename": source.name,
            "storage_mode": storage_mode,
            "project_path": project_path,
            "source_path": str(source.resolve()),
            "format": probe.format,
            "width": probe.width,
            "height": probe.height,
            "channels": probe.channels,
            "dtype": probe.dtype,
            "source_bit_depth": probe.source_bit_depth,
            "color_mode": probe.color_model,
            "has_alpha": probe.has_alpha,
            "icc_present": probe.icc_present,
            "file_size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "checksum": "sha256:" + checksum,
            "status": "ready",
            "warnings": warnings,
        }

    # --------------------------------------------------------------- callbacks
    def _on_progress(self, task_id: str, fraction: float, message: str) -> None:
        if task_id not in self._import_tasks:
            return
        batch_id, _, _ = self._import_tasks[task_id]
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        batch.active_progress = fraction
        overall = (batch.completed + fraction) / max(1, batch.total)
        self.batch_progress.emit(batch_id, overall, message)

    def _on_finished(self, task_id: str, result: Any) -> None:
        if task_id in self._thumbnail_tasks:
            asset_id = self._thumbnail_tasks.pop(task_id)
            if isinstance(result, str):
                self.thumbnail_ready.emit(asset_id, result)
            return
        entry = self._import_tasks.pop(task_id, None)
        if entry is None:
            return
        batch_id, source, asset_id = entry
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        asset = ImageAsset.from_dict(result)
        project = self.project_service.project
        duplicate = bool(project and asset.checksum in project.checksums())
        if duplicate and batch.duplicate_policy == "skip":
            try:
                self.project_service.store.queue_asset_for_deletion(asset)
            except Exception:
                pass
            batch.skipped += 1
            batch.messages.append(f"Skipped duplicate: {source.name}")
            self.asset_skipped.emit(source.name, "Duplicate (SHA-256)")
            log.info("Duplicate skipped: %s", source.name)
        elif project is not None:
            self.project_service.add_asset(asset)
            batch.imported += 1
            self.asset_imported.emit(asset)
            self._submit_thumbnail(asset)
            log.info(
                "Imported %s (%s, %dx%d %s, %s)",
                asset.filename,
                asset.format,
                asset.width,
                asset.height,
                asset.dtype,
                asset.storage_mode,
            )
        else:
            batch.cancelled += 1
            # Project closed mid-import: remove the orphaned copied file.
            self._cleanup(asset_id, self._import_roots.get(task_id))
        self._task_complete(batch, task_id)

    def _on_failed(self, task_id: str, detail: str) -> None:
        if task_id in self._thumbnail_tasks:
            self._thumbnail_tasks.pop(task_id)
            return
        entry = self._import_tasks.pop(task_id, None)
        if entry is None:
            return
        batch_id, source, asset_id = entry
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        batch.failed += 1
        message = detail.strip().splitlines()[-1] if detail.strip() else "Import failed"
        batch.messages.append(f"Failed: {source.name}: {message}")
        self.import_failed.emit(source.name, message)
        if detail.startswith("Traceback"):
            log.error("Import failed for %s: %s", source.name, detail)
        else:
            log.warning("Import failed for %s: %s", source.name, message)
        self._cleanup(asset_id, self._import_roots.get(task_id))
        self._task_complete(batch, task_id)

    def _on_cancelled(self, task_id: str) -> None:
        if task_id in self._thumbnail_tasks:
            self._thumbnail_tasks.pop(task_id)
            return
        entry = self._import_tasks.pop(task_id, None)
        if entry is None:
            return
        batch_id, source, asset_id = entry
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        batch.cancelled += 1
        batch.messages.append(f"Cancelled: {source.name}")
        self._cleanup(asset_id, self._import_roots.get(task_id))
        self._task_complete(batch, task_id)

    def _task_complete(self, batch: _Batch, task_id: str) -> None:
        self._import_roots.pop(task_id, None)
        batch.pending.discard(task_id)
        batch.completed += 1
        batch.active_progress = 0.0
        if not batch.pending:
            summary = {
                "batch_id": batch.batch_id,
                "total": batch.total,
                "imported": batch.imported,
                "skipped": batch.skipped,
                "failed": batch.failed,
                "cancelled": batch.cancelled,
                "messages": list(batch.messages),
                "storage_mode": batch.storage_mode,
            }
            self._batches.pop(batch.batch_id, None)
            self.batch_finished.emit(summary)
            self.status.emit(
                f"Import finished: {batch.imported} imported, {batch.skipped} skipped, "
                f"{batch.failed} failed, {batch.cancelled} cancelled"
            )
            log.info("Import batch finished: %s", summary)
        else:
            self.batch_progress.emit(
                batch.batch_id, batch.completed / max(1, batch.total), "Importing"
            )

    def _submit_thumbnail(self, asset: ImageAsset) -> None:
        if self.project_service.project is None:
            return
        try:
            path = self.project_service.asset_path(asset)
        except Exception:
            return
        size = self.settings.thumbnail_size()
        asset_id = asset.asset_id
        checksum = asset.checksum
        generator = self.thumbnails

        def job(token: Any, progress: Any) -> str:
            result = generator.generate(asset_id, path, checksum, size, cancel=token)
            return str(result)

        task_id = self.coordinator.submit(
            f"thumbnail.{asset_id}",
            job,
            priority=BACKGROUND,
            estimate_bytes=32 * 1024 * 1024,
        )
        self._thumbnail_tasks[task_id] = asset_id

    def _cleanup(self, asset_id: str, captured_root: Path | None = None) -> None:
        # Prefer the root captured at submit time (correct project even after
        # a switch); fall back to the currently open store.
        root = captured_root or self.project_service.store.root
        if root is None:
            return
        shutil.rmtree(root / "assets" / asset_id, ignore_errors=True)

    def _expand(self, paths: list[Path], recursive: bool) -> list[Path]:
        files: list[Path] = []
        seen: set[Path] = set()
        for path in paths:
            path = Path(path)
            if path.is_dir():
                iterator = path.rglob("*") if recursive else path.glob("*")
                for child in iterator:
                    if child.is_file() and child not in seen:
                        files.append(child)
                        seen.add(child)
            elif path.is_file() and path not in seen:
                files.append(path)
                seen.add(path)
        files.sort(key=lambda item: item.name.lower())
        return files
