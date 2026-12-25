"""Shared workspace context (PCH-UI-001 §12).

One typed, signalled context holds the current selection so panels never
keep independent conflicting copies of project / asset / analysis state.
Worker results carry ``(asset_id, generation)`` stamps; a result whose
stamp no longer matches the current context is stale and must not update
the displayed image (§12.3).
"""

from __future__ import annotations

from typing import Any

from pecha.presentation.qt import QObject, Signal


class WorkspaceContext(QObject):
    context_changed = Signal(object)  # snapshot dict
    asset_changed = Signal(str)  # selected asset id ("" when none)
    derived_asset_changed = Signal(str)
    workspace_page_changed = Signal(str)
    inspector_tab_changed = Signal(int)
    layout_changed = Signal(str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.project_id: str | None = None
        self.selected_asset_id: str | None = None
        self.selected_derived_asset_id: str | None = None
        self.active_analysis_id: str | None = None
        self.active_workflow_run_id: str | None = None
        self.active_task_id: str | None = None
        self.current_workspace_page: str = "viewer"
        self.current_inspector_tab: int = 0
        self.current_layout_id: str | None = None
        self.generation: int = 0

    # -- staleness guard -------------------------------------------------
    def stamp(self) -> tuple[str | None, int]:
        """Token to attach to an async job for the current asset."""
        return (self.selected_asset_id, self.generation)

    def is_current(self, stamp: tuple[Any, int]) -> bool:
        asset_id, generation = stamp
        return generation == self.generation and asset_id == self.selected_asset_id

    # -- mutators --------------------------------------------------------
    def _emit(self) -> None:
        self.context_changed.emit(self.snapshot())

    def set_project(self, project_id: str | None) -> None:
        self.project_id = project_id
        self._emit()

    def set_selected_asset(
        self, asset_id: str | None, *, derived_asset_id: str | None = None
    ) -> None:
        if asset_id != self.selected_asset_id:
            self.selected_asset_id = asset_id
            self.generation += 1  # invalidate in-flight results (§12.3)
            self.asset_changed.emit(asset_id or "")
        if derived_asset_id != self.selected_derived_asset_id:
            self.selected_derived_asset_id = derived_asset_id
            self.derived_asset_changed.emit(derived_asset_id or "")
        self._emit()

    def set_selected_derived_asset(self, derived_asset_id: str | None) -> None:
        if derived_asset_id != self.selected_derived_asset_id:
            self.selected_derived_asset_id = derived_asset_id
            self.derived_asset_changed.emit(derived_asset_id or "")
            self._emit()

    def set_active_analysis(self, analysis_id: str | None) -> None:
        self.active_analysis_id = analysis_id
        self._emit()

    def set_active_workflow_run(self, run_id: str | None) -> None:
        self.active_workflow_run_id = run_id
        self._emit()

    def set_active_task(self, task_id: str | None) -> None:
        self.active_task_id = task_id
        self._emit()

    def set_workspace_page(self, page: str) -> None:
        if page != self.current_workspace_page:
            self.current_workspace_page = page
            self.workspace_page_changed.emit(page)
            self._emit()

    def set_inspector_tab(self, index: int) -> None:
        index = int(index)
        if index != self.current_inspector_tab:
            self.current_inspector_tab = index
            self.inspector_tab_changed.emit(index)
            self._emit()

    def set_layout(self, layout_id: str | None) -> None:
        if layout_id != self.current_layout_id:
            self.current_layout_id = layout_id
            self.layout_changed.emit(layout_id or "")
            self._emit()

    # -- persistence -----------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "selected_asset_id": self.selected_asset_id,
            "selected_derived_asset_id": self.selected_derived_asset_id,
            "active_analysis_id": self.active_analysis_id,
            "active_workflow_run_id": self.active_workflow_run_id,
            "active_task_id": self.active_task_id,
            "current_workspace_page": self.current_workspace_page,
            "current_inspector_tab": self.current_inspector_tab,
            "current_layout_id": self.current_layout_id,
            "generation": self.generation,
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.project_id = data.get("project_id")
        self.selected_asset_id = data.get("selected_asset_id")
        self.selected_derived_asset_id = data.get("selected_derived_asset_id")
        self.active_analysis_id = data.get("active_analysis_id")
        self.active_workflow_run_id = data.get("active_workflow_run_id")
        self.active_task_id = data.get("active_task_id")
        self.current_workspace_page = str(data.get("current_workspace_page") or "viewer")
        self.current_inspector_tab = int(data.get("current_inspector_tab") or 0)
        self.current_layout_id = data.get("current_layout_id")
        self._emit()
