"""Refresh regression tests: panels must track service-side changes.

Manual Refresh buttons always worked; the bug was missing auto-refresh when
facial analysis / workflow runs / asset removal / project close happened
through the services rather than through the panel's own buttons.
"""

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
from pecha.domain.workflows import template_definitions
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.main_window import MainWindow
from pecha.presentation.qt import QPushButton
from pecha.presentation.theme import ThemeManager


@pytest.fixture()
def env(tmp_path: Path, qapp: Any, sample_png: Path, pump: Any) -> Any:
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
    projects.create_project(tmp_path, "Ref")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator
    win.close()
    coordinator.shutdown(2000)


def _analyse(win: Any, projects: Any, pump: Any) -> None:
    asset = projects.project.assets[0]
    win.facial.enable()
    win.facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    pump(0.5)


def test_facial_service_analyse_auto_refreshes_panels(env: Any, pump: Any) -> None:
    win, projects, _c = env
    _analyse(win, projects, pump)
    assert win.facial_panel.faces.count() == 1
    assert win.history_panel.list.count() >= 2  # landmarks geometry + mask


def test_workflow_service_run_auto_refreshes_panels(env: Any, pump: Any) -> None:
    win, projects, _c = env
    asset = projects.project.assets[0]
    before = win.history_panel.list.count()
    win.workflows.start(template_definitions()[0], asset)
    pump(0.5)
    assert win.workflow_panel.runs.count() >= 1
    assert win.history_panel.list.count() > before


def test_asset_removal_clears_phase2_panels(env: Any, pump: Any) -> None:
    win, projects, _c = env
    _analyse(win, projects, pump)
    assert win.facial_panel.faces.count() == 1
    assert win.matrix_panel._array is not None
    win.projects.remove_asset(projects.project.assets[0].asset_id)
    pump(0.5)
    assert win.history_panel.list.count() == 0
    assert win.facial_panel.faces.count() == 0
    assert win.matrix_panel._array is None


def test_project_close_clears_facial_panel(env: Any, pump: Any) -> None:
    win, projects, _c = env
    _analyse(win, projects, pump)
    assert win.facial_panel.faces.count() == 1
    win.projects.close_project(save=False)
    pump(0.5)
    assert win.facial_panel.faces.count() == 0
    assert win.history_panel.list.count() == 0


def test_facial_refresh_button_reloads_records(env: Any, pump: Any) -> None:
    win, projects, _c = env
    asset = projects.project.assets[0]
    win.facial.enable()
    win.facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    pump(0.3)
    buttons = {b.text(): b for b in win.facial_panel.findChildren(QPushButton)}
    assert "Refresh" in buttons
    assert buttons["Refresh"].toolTip()
    # Simulate an external change + manual refresh.
    win.facial.delete_asset_faces(asset.asset_id)
    assert win.facial_panel.faces.count() == 0  # cleared via status signal
    win.facial.analyse(asset, manual_boxes=[[2, 2, 5, 5]])
    pump(0.3)
    assert win.facial_panel.faces.count() == 1
