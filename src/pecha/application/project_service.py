"""Project lifecycle service (FR-002)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.entities import (
    AnalysisRun,
    ImageAsset,
    Project,
    RegionOfInterest,
    StorageMode,
    utc_now_iso,
)
from pecha.domain.errors import DataIntegrityError
from pecha.infrastructure.persistence.project_store import ProjectMeta, ProjectStore
from pecha.infrastructure.persistence.path_guard import resolve_in_project
from pecha.qtcore import QObject, QTimer, Signal

log = logging.getLogger("pecha.application.project")


class ProjectService(QObject):
    project_opened = Signal(object)  # Project
    project_closed = Signal()
    project_created = Signal(object)
    dirty_changed = Signal(bool)
    recent_changed = Signal(list)
    recovery_available = Signal(object)  # ProjectMeta
    asset_added = Signal(object)  # ImageAsset
    asset_removed = Signal(str)
    roi_added = Signal(object)
    roi_removed = Signal(str)
    analysis_added = Signal(object)
    error = Signal(str, str)
    status = Signal(str)

    def __init__(
        self,
        store: ProjectStore,
        settings: SettingsService,
        coordinator: TaskCoordinator,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.settings = settings
        self.coordinator = coordinator
        self.project: Project | None = None
        self.meta: ProjectMeta | None = None
        self.dirty = False
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self.autosave)
        self._autosave_timer.setInterval(settings.autosave_interval() * 1000)
        self._autosave_timer.start()

    # ------------------------------------------------------------------ lifecycle
    @property
    def root(self) -> Path | None:
        return self.store.root

    @property
    def is_open(self) -> bool:
        return self.project is not None

    def create_project(self, parent: Path, name: str) -> Project:
        self.close_project(save=False)
        root = self.store.create(parent, name)
        project, meta = self.store.load(root)
        self._activate(project, meta)
        self.settings.add_recent_project(str(root))
        self.recent_changed.emit(self.settings.recent_projects())
        self.project_created.emit(project)
        self.status.emit(f"Created project {project.name}")
        return project

    def open_project(self, path: Path) -> Project:
        self.close_project(save=False)
        project, meta = self.store.load(path)
        self._activate(project, meta)
        self.settings.add_recent_project(str(meta.root))
        self.recent_changed.emit(self.settings.recent_projects())
        self.project_opened.emit(project)
        if meta.recovery_journal is not None:
            self.recovery_available.emit(meta)
        if meta.migrated:
            self.mark_dirty()
            self.status.emit("Project schema migrated; save to commit")
        self.status.emit(f"Opened project {project.name}")
        return project

    def _activate(self, project: Project, meta: ProjectMeta) -> None:
        self.project = project
        self.meta = meta
        self._set_dirty(False)
        self._autosave_timer.setInterval(self.settings.autosave_interval() * 1000)

    def close_project(self, *, save: bool = False) -> None:
        if self.project is None:
            return
        if save and self.dirty:
            self.save()
        try:
            self.store.close()
        except Exception as exc:
            log.warning("Error closing project store: %s", exc)
        self.project = None
        self.meta = None
        self._set_dirty(False)
        self.project_closed.emit()
        self.status.emit("Project closed")

    def save(self) -> None:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        self.store.save(self.project)
        self._set_dirty(False)
        self.status.emit("Project saved")
        log.info("Project saved: %s", self.store.manifest_path)

    def mark_dirty(self) -> None:
        self._set_dirty(True)

    def _set_dirty(self, value: bool) -> None:
        if self.dirty != value:
            self.dirty = value
            self.dirty_changed.emit(value)

    def snapshot(self) -> dict[str, Any]:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        return self.project.to_dict()

    # ------------------------------------------------------------------ autosave
    def autosave(self) -> None:
        if self.project is None or not self.dirty:
            return
        snapshot = self.project.to_dict()
        store = self.store

        def job(token: Any, progress: Any) -> str:
            project = Project.from_dict(snapshot)
            path = store.write_journal(project)
            return str(path)

        self.coordinator.submit(
            "autosave",
            job,
            priority=2,
            estimate_bytes=16 * 1024 * 1024,
        )

    def set_autosave_interval(self, seconds: int) -> None:
        self._autosave_timer.setInterval(max(30, min(600, seconds)) * 1000)

    # ------------------------------------------------------------------ recovery
    def recover_from_journal(self, path: Path) -> Project:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        recovered = self.store.load_journal(path)
        self.project = recovered
        self.mark_dirty()
        self.status.emit("Recovered unsaved project state from autosave journal")
        self.project_opened.emit(recovered)
        return recovered

    def discard_recovery(self) -> None:
        self.store.delete_journals()
        self.status.emit("Recovery journal discarded")


    def _populate_copy(
        self,
        creator: ProjectStore,
        new_store: ProjectStore,
        new_project: Project,
        source_project: Project,
        source_root: Path,
    ) -> None:
        """Fill ``new_project`` from ``source_project``, remapping asset ids.

        Assets are renumbered compactly (asset_000001, ...) in the copy, so
        every asset reference (ROIs, analysis, artifacts, faces, inference
        runs) must be remapped through the same old->new map or it dangles
        or points at the wrong asset.
        """
        id_map: dict[str, str] = {}
        for asset in source_project.assets:
            old_id = asset.asset_id
            new_id = new_project.next_asset_id()
            id_map[old_id] = new_id
            if asset.storage_mode == StorageMode.COPY.value and asset.project_path:
                source = resolve_in_project(source_root, asset.project_path)
                if source.is_file():
                    destination = new_store.asset_destination(new_id, asset.filename)
                    shutil.copy2(source, destination)
                    asset.project_path = new_store.project_relative(destination)
            asset.asset_id = new_id
            new_project.add_asset(asset)

        def remap(value: str) -> str:
            return id_map.get(value, value)

        new_project.rois = list(source_project.rois)
        for roi in new_project.rois:
            roi.asset_id = remap(roi.asset_id)
        new_project.analysis_index = list(source_project.analysis_index)
        for run in new_project.analysis_index:
            run.asset_id = remap(run.asset_id)
        new_project.artifacts = list(source_project.artifacts)
        for artifact in new_project.artifacts:
            if artifact.source_asset_id:
                artifact.source_asset_id = remap(artifact.source_asset_id)
        new_project.faces = list(source_project.faces)
        for face in new_project.faces:
            face.asset_id = remap(face.asset_id)
        new_project.inference_runs = list(source_project.inference_runs)
        for run in new_project.inference_runs:
            run.asset_id = remap(run.asset_id)
        new_project.settings = dict(source_project.settings)
        new_project.facial_settings = dict(source_project.facial_settings)

    def save_recovered_as_copy(self, parent: Path, name: str) -> Project:
        """Create a new project containing the recovered state and copied assets."""
        if self.project is None or self.store.root is None:
            raise DataIntegrityError("No project is open")
        source_root = self.store.root
        snapshot = self.project.to_dict()
        # Throwaway creator store: never mutate the live (open) store, whose
        # root/lock must keep pointing at the current project until the swap.
        creator = ProjectStore()
        target = creator.create(parent, name)
        new_store = ProjectStore()
        new_project, _ = new_store.load(target)
        try:
            current = Project.from_dict(snapshot)
            self._populate_copy(creator, new_store, new_project, current, source_root)
            new_store.save(new_project)
        except Exception:
            new_store.close()
            raise
        # Only now, with the copy committed, swap the open project over.
        self.store.close()
        self.store = new_store
        self.project = new_project
        self.meta = ProjectMeta(root=target, manifest_path=new_store.manifest_path or target)
        self._set_dirty(False)
        self.settings.add_recent_project(str(target))
        self.project_opened.emit(new_project)
        return new_project

    # ------------------------------------------------------------------ assets
    def allocate_asset_id(self) -> str:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        asset_id = self.project.next_asset_id()
        self.mark_dirty()
        return asset_id

    def add_asset(self, asset: ImageAsset) -> None:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        self.project.add_asset(asset)
        self.mark_dirty()
        self.asset_added.emit(asset)
        log.info("Asset registered: %s (%s)", asset.filename, asset.asset_id)

    def remove_asset(self, asset_id: str) -> ImageAsset | None:
        if self.project is None:
            return None
        asset = self.project.find_asset(asset_id)
        if asset is None:
            return None
        self.store.queue_asset_for_deletion(asset)
        self.project.remove_asset(asset_id)
        self.mark_dirty()
        self.asset_removed.emit(asset_id)
        log.info("Asset removed: %s (%s)", asset.filename, asset_id)
        return asset

    def asset_path(self, asset: ImageAsset) -> Path:
        return self.store.asset_file(asset)

    def relink_asset(self, asset_id: str, new_source: Path) -> None:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        asset = self.project.find_asset(asset_id)
        if asset is None:
            raise DataIntegrityError("Asset not found")
        from pecha.infrastructure.persistence.atomic_io import sha256_file

        asset.source_path = str(new_source.resolve())
        asset.checksum = "sha256:" + sha256_file(new_source)
        stat = new_source.stat()
        asset.file_size = stat.st_size
        asset.mtime_ns = stat.st_mtime_ns
        asset.status = "ready"
        self.mark_dirty()

    # -------------------------------------------------------------------- rois
    def add_roi(self, roi: RegionOfInterest) -> None:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        self.project.add_roi(roi)
        self.mark_dirty()
        self.roi_added.emit(roi)

    def update_roi(self, roi: RegionOfInterest) -> None:
        if self.project is None:
            return
        roi.updated_at = utc_now_iso()
        self.mark_dirty()
        self.roi_added.emit(roi)

    def remove_roi(self, roi_id: str) -> RegionOfInterest | None:
        if self.project is None:
            return None
        roi = self.project.remove_roi(roi_id)
        if roi is not None:
            self.mark_dirty()
            self.roi_removed.emit(roi_id)
        return roi

    def add_analysis(self, run: AnalysisRun) -> None:
        if self.project is None:
            raise DataIntegrityError("No project is open")
        self.project.add_analysis(run)
        self.mark_dirty()
        self.analysis_added.emit(run)

    # ------------------------------------------------------------------ recent
    def recent_projects(self) -> list[str]:
        return self.settings.recent_projects()

    def clear_recent(self) -> None:
        self.settings.clear_recent_projects()
        self.recent_changed.emit([])

    # ------------------------------------------------------------------ save as
    def save_as_copy(self, parent: Path, name: str) -> Project:
        """Copy the project (manifest, analysis, copy-mode assets) to a new folder.

        The live store is never mutated: the copy is built in throwaway
        stores, so a subsequent save() still writes the original project to
        its own folder (previously the live store was repointed at the copy
        and the next save overwrote the copy with the original project).
        """
        if self.project is None or self.store.root is None:
            raise DataIntegrityError("No project is open")
        old_root = self.store.root
        snapshot = self.project.to_dict()
        creator = ProjectStore()
        target = creator.create(parent, name)
        new_store = ProjectStore()
        new_project, _ = new_store.load(target)
        try:
            source_project = Project.from_dict(snapshot)
            self._populate_copy(creator, new_store, new_project, source_project, old_root)
            new_store.save(new_project)
            log.info("Project saved as copy: %s", target)
            return new_project
        finally:
            new_store.close()
