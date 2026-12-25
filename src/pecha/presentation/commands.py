"""Undoable commands for ROI and asset mutations (FR-014)."""

from __future__ import annotations

from typing import Any

from pecha.application.project_service import ProjectService
from pecha.domain.entities import ImageAsset, RegionOfInterest
from pecha.presentation.qt import QUndoCommand


class AddRoiCommand(QUndoCommand):
    def __init__(
        self,
        service: ProjectService,
        roi: RegionOfInterest,
        on_change: Any,
    ) -> None:
        super().__init__(f"Add ROI {roi.name}")
        self.service = service
        self.roi = roi
        self.on_change = on_change

    def redo(self) -> None:
        self.service.add_roi(self.roi)
        self.on_change("add", self.roi)

    def undo(self) -> None:
        self.service.remove_roi(self.roi.roi_id)
        self.on_change("remove", self.roi)


class RemoveRoiCommand(QUndoCommand):
    def __init__(
        self,
        service: ProjectService,
        roi: RegionOfInterest,
        on_change: Any,
    ) -> None:
        super().__init__(f"Delete ROI {roi.name}")
        self.service = service
        self.roi = roi
        self.on_change = on_change

    def redo(self) -> None:
        self.service.remove_roi(self.roi.roi_id)
        self.on_change("remove", self.roi)

    def undo(self) -> None:
        self.service.add_roi(self.roi)
        self.on_change("add", self.roi)


class UpdateRoiCommand(QUndoCommand):
    def __init__(
        self,
        service: ProjectService,
        before: RegionOfInterest,
        after: RegionOfInterest,
        on_change: Any,
    ) -> None:
        super().__init__(f"Edit ROI {after.name}")
        self.service = service
        self.before = _copy_roi(before)
        self.after = _copy_roi(after)
        self.on_change = on_change

    def redo(self) -> None:
        _apply(self.service, self.after)
        self.on_change("update", self.after)

    def undo(self) -> None:
        _apply(self.service, self.before)
        self.on_change("update", self.before)


class AddAssetsCommand(QUndoCommand):
    def __init__(
        self,
        service: ProjectService,
        assets: list[ImageAsset],
        on_change: Any,
    ) -> None:
        super().__init__(f"Add {len(assets)} image(s)")
        self.service = service
        self.assets = assets
        self.on_change = on_change

    def redo(self) -> None:
        for asset in self.assets:
            self.service.add_asset(asset)
            self.on_change("add", asset)

    def undo(self) -> None:
        for asset in reversed(self.assets):
            self.service.remove_asset(asset.asset_id)
            self.on_change("remove", asset)


class RemoveAssetsCommand(QUndoCommand):
    def __init__(
        self,
        service: ProjectService,
        assets: list[ImageAsset],
        on_change: Any,
    ) -> None:
        super().__init__(f"Remove {len(assets)} image(s)")
        self.service = service
        self.assets = list(assets)
        self.on_change = on_change
        self._excluded: list[RegionOfInterest] = []
        self._runs: list[Any] = []

    def redo(self) -> None:
        project = self.service.project
        if project is None:
            return
        ids = {asset.asset_id for asset in self.assets}
        self._excluded = [roi for roi in project.rois if roi.asset_id in ids]
        self._runs = [run for run in project.analysis_index if run.asset_id in ids]
        for asset in self.assets:
            self.service.remove_asset(asset.asset_id)
            self.on_change("remove", asset)

    def undo(self) -> None:
        project = self.service.project
        if project is None:
            return
        for asset in self.assets:
            self.service.add_asset(asset)
            self.on_change("add", asset)
        for roi in self._excluded:
            project.add_roi(roi)
        for run in self._runs:
            project.add_analysis(run)
        self.service.mark_dirty()
        self.on_change("restored", None)


def _copy_roi(roi: RegionOfInterest) -> RegionOfInterest:
    return RegionOfInterest.from_dict(roi.to_dict())


def _apply(service: ProjectService, roi: RegionOfInterest) -> None:
    project = service.project
    if project is None:
        return
    current = project.find_roi(roi.roi_id)
    if current is None:
        return
    for field_name in ("name", "x", "y", "width", "height", "updated_at"):
        setattr(current, field_name, getattr(roi, field_name))
    service.mark_dirty()
