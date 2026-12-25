"""Phase 2 panel smoke tests (FR-016, FR-018, FR-023.., FR-027, FR-029)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.main_window import MainWindow
from pecha.presentation.theme import ThemeManager


@pytest.fixture()
def window(tmp_path: Path, qapp: Any) -> Any:
    settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
    coordinator = TaskCoordinator(max_workers=2)
    store = ProjectStore()
    projects = ProjectService(store, settings, coordinator)
    registry = ReaderRegistry()
    imports = ImportService(registry, projects, coordinator, ThumbnailGenerator(store, registry), settings)
    analysis = AnalysisService(registry, store, projects, coordinator)
    logging_service = LoggingService()
    logging_service.setup("WARNING")
    theme = ThemeManager(qapp)
    theme.apply("dark")
    win = MainWindow(settings, coordinator, projects, imports, analysis,
                     ExportService(), logging_service, theme, registry)
    projects.create_project(tmp_path, "P2GUI")
    yield win, projects, imports, coordinator
    win.close()
    coordinator.shutdown(2000)


def test_phase2_docks_and_panels_exist(window: Any) -> None:
    win, _p, _i, _c = window
    for attr in ("tools_panel", "history_panel", "matrix_panel",
                 "facial_panel", "studio_panel", "workflow_panel"):
        assert getattr(win, attr) is not None, attr
    assert win.tools_dock.objectName() == "dock.tools"
    assert win.tools_panel.visible_operation_count() >= 20
    # Searching narrows the catalogue (FR-016-02) and selection still works.
    win.tools_panel.search.setText("sobel")
    assert win.tools_panel.visible_operation_count() >= 1
    assert win.tools_panel.select_operation("edge.sobel")
    assert win.tools_panel._spec.operation_id == "edge.sobel"
    win.tools_panel.search.clear()


def test_phase2_panels_refresh_on_asset(window: Any, sample_png: Path, pump: Any) -> None:
    win, projects, imports, coordinator = window
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    assert win.browser.current_asset() is not None
    # Matrix inspector shows exact page values.
    assert win.matrix_panel._array is not None
    assert win.matrix_panel.table.rowCount() > 0
    # Facial panel reports opt-in state; studio/workflow panels constructed.
    assert "disabled" in win.facial_panel.consent_label.text().casefold()
    assert win.workflow_panel.defs.count() >= 1
    # Tools preview produces a preview pixmap without an asset error.
    win.tools_panel._spec = win.processing.operations.require("color.grayscale")
    win.tools_panel._build_form(win.tools_panel._spec.params.defaults())
    win.tools_panel._do_preview()
    assert not win.tools_panel.preview_label.pixmap().isNull()
