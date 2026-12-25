"""PCH-UI-001 acceptance tests: structure (§2, §20A), presets (§11),
state synchronization (§12, §20D) and persistence (§16, §20C)."""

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
from pecha.presentation.layouts import PRESET_NAMES, get_preset
from pecha.presentation.main_window import MainWindow
from pecha.presentation.qt import QDockWidget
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
    projects.create_project(tmp_path, "UI001")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    yield win, projects, coordinator, settings
    win.close()
    coordinator.shutdown(2000)


def test_exactly_five_docks_with_spec_object_names(env: Any) -> None:
    win, _p, _c, _s = env
    names = {d.objectName() for d in win.findChildren(QDockWidget)}
    assert names == {
        "dock.library", "dock.tools",
        "dock.inspector", "dock.activity_console", "dock.tasks",
    }
    # Left group tabified, bottom group tabified (§2.1, §20A).
    win.show()
    tabbed = {d.objectName() for d in win.tabifiedDockWidgets(win.library_dock)}
    assert {"dock.tools"} <= tabbed
    tabbed_bottom = {d.objectName() for d in win.tabifiedDockWidgets(win.console_dock)}
    assert "dock.tasks" in tabbed_bottom


def test_central_workspace_has_four_pages_in_order(env: Any) -> None:
    win, _p, _c, _s = env
    assert win.workspace_stack.count() == 4
    pages = [win.workspace_stack.widget(i) for i in range(4)]
    assert pages == [win.viewer, win.matrix_panel, win.history_panel, win.workflow_panel]
    assert [win.workspace_buttons[p].text() for p in ("viewer", "matrix", "results", "workflows")] == \
        ["Viewer", "Matrix", "Results", "Workflows"]


def test_inspector_has_four_tabs_in_fixed_order(env: Any) -> None:
    win, _p, _c, _s = env
    tabs = win.inspector_tabs
    assert tabs.count() == 4
    assert [tabs.tabText(i) for i in range(4)] == [
        "Information", "Facial", "ML/DL Studio", "Web Search",
    ]
    assert tabs.widget(0) is win.info
    assert tabs.widget(1) is win.facial_panel
    assert tabs.widget(2) is win.studio_panel
    assert tabs.widget(3) is win.websearch_panel
    assert win.info.count() == 5  # Overview/Meta/Stats/Histogram/ROI retained (§7.2)


def test_page_switching_preserves_selection(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    win.show()
    pump(0.3)
    asset = win.browser.current_asset()
    assert asset is not None
    win.show_workspace_page("matrix")
    pump(0.3)
    assert win.workspace_context.selected_asset_id == asset.asset_id
    assert win.viewer.current_asset_id() == asset.asset_id
    assert win.matrix_panel.isVisible()
    assert win.workspace_buttons["matrix"].isChecked()
    # Status bar adapts: pixel field hidden away from Viewer/Matrix (§9).
    win.show_workspace_page("workflows")
    assert not win.pixel_label.isVisible()
    win.show_workspace_page("viewer")
    assert win.pixel_label.isVisible()


def test_asset_selection_syncs_context_and_panels(env: Any, pump: Any) -> None:
    win, projects, _c, _s = env
    asset = projects.project.assets[0]
    win._on_asset_selected(asset)
    pump(0.5)
    assert win.workspace_context.selected_asset_id == asset.asset_id
    assert win.info.overview.title.text() == asset.filename
    assert win.matrix_panel._array is not None


def test_context_stale_stamp_after_asset_change(env: Any) -> None:
    win, _p, _c, _s = env
    stamp = win.workspace_context.stamp()
    assert win.workspace_context.is_current(stamp)
    win.workspace_context.set_selected_asset("some-other-asset")
    assert not win.workspace_context.is_current(stamp)  # §12.3 late-result guard


def test_double_click_activates_viewer_page(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    win.show_workspace_page("results")
    win.browser.asset_activated.emit(win.browser.current_asset())
    pump(0.2)
    assert win.current_workspace_page() == "viewer"


def test_presets_are_the_seven_spec_presets() -> None:
    assert PRESET_NAMES == (
        "General Analysis", "Image Processing", "Facial Analysis", "ML/DL Studio",
        "Matrix Inspection", "Workflow Management", "Results Review",
    )
    assert get_preset("Matrix Inspection").center_page == "matrix"
    assert get_preset("ML/DL Studio").inspector_tab == 2
    assert get_preset("Facial Analysis").inspector_tab == 1


def test_workspace_state_persists_and_restores(env: Any, pump: Any) -> None:
    win, _p, _c, settings = env
    win.show_workspace_page("matrix")
    win.show_inspector_tab(1)
    pump(0.2)
    win._save_window_state()
    assert int(settings.get("ui/layout_version")) == 2
    assert settings.get("ui/workspace_page") == "matrix"
    assert int(settings.get("ui/inspector_tab")) == 1
    win.show_workspace_page("viewer")
    win.show_inspector_tab(0)
    win._restore_workspace_state()
    assert win.current_workspace_page() == "matrix"
    assert win.current_inspector_tab() == 1


def test_pre_ui001_layout_state_falls_back_without_crash(env: Any) -> None:
    win, _p, _c, settings = env
    settings.set("ui/layout_version", 1)
    settings.set("ui/window_state", "deadbeef")  # incompatible old state
    win._restore_window_state()  # ignored, defaults remain usable
    assert win.library_dock is not None
    assert win.workspace_stack.count() == 4


def test_reset_layout_restores_default_preset(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    win.show()
    win.apply_layout_preset("ML/DL Studio")
    pump(0.3)
    win.reset_layout()
    pump(0.3)
    assert win.layout_combo.currentText() == "General Analysis"
    assert win.current_workspace_page() == "viewer"
    assert win.inspector_tabs.currentIndex() == 0
    assert win.library_dock.isVisible()
    assert win.inspector_dock.isVisible()
    assert win.console_dock.isVisible()
