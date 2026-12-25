"""Layout/alignment regression tests (dock sizing, scrolling, cell formatting)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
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
from pecha.presentation.phase2 import _cell_text
from pecha.presentation.qt import QScrollArea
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
    projects.create_project(tmp_path, "Layout")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    yield win, projects, coordinator
    win.close()
    coordinator.shutdown(2000)


def test_central_panel_is_named(env: Any, pump: Any) -> None:
    win, _p, _c = env
    win.show()
    pump(0.3)
    assert win.viewer.title_label.text() == "Image Viewer"
    assert win.viewer.title_label.isVisible()
    assert win.viewer.objectName() == "panel.image_viewer"
    assert win.viewer.accessibleName() == "Image Viewer"
    # The title sits above the file header at the top of the centre panel.
    assert win.viewer.title_label.y() < win.viewer.header.y()


def test_cell_text_has_no_numpy_repr() -> None:
    assert _cell_text(np.uint8(3)) == "3"
    assert _cell_text(np.array([1, 2, 3], dtype=np.uint8)) == "1,2,3"
    assert _cell_text(np.float32(1.5)) == repr(float(np.float32(1.5)))


def test_phase2_docks_have_sane_minimums(env: Any) -> None:
    # PCH-UI-001 §3.3 suggested minimum widths; Matrix is a central page now.
    win, _p, _c = env
    assert win.tools_dock.minimumWidth() >= 260
    assert win.inspector_dock.minimumWidth() >= 300
    assert win.library_dock.minimumWidth() >= 220
    assert not hasattr(win, "nav_dock")  # navigation lives on the top toolbar
    assert win.workspace_stack.count() == 4


def test_top_toolbar_carries_navigation_destinations(env: Any, pump: Any) -> None:
    win, _p, _c = env
    win.show()
    pump(0.3)
    # All six former-Navigate destinations are top-toolbar actions.
    toolbar_texts = [a.text() for a in win.primary_toolbar.actions()]
    for label in ("Projects", "Image Library", "Analysis", "Tasks", "Preferences…", "About"):
        assert label in toolbar_texts, label
    for label in ("Projects", "Image Library", "Analysis", "Tasks", "Settings", "About"):
        assert label in win.nav_actions
    # Settings/About reuse the single-sourced menu actions.
    assert win.nav_actions["Settings"] is win.act_preferences
    assert win.nav_actions["About"] is win.act_about
    # Behaviour parity with the old dock list (dialog destinations excluded).
    win.nav_actions["Projects"].trigger()
    assert win.library_tabs.currentWidget() is win.project_panel
    win.nav_actions["Image Library"].trigger()
    assert win.library_tabs.currentWidget() is win.browser
    win.nav_actions["Analysis"].trigger()
    assert win.info.currentWidget() is win.info.statistics
    win.nav_actions["Tasks"].trigger()
    assert win.tasks_dock.isVisible()
    # No Navigate dock exists anywhere in the window.
    assert not any(d.objectName() == "dock.navigate" for d in win.findChildren(type(win.library_dock)))


def test_tall_panels_scroll_instead_of_clipping(env: Any) -> None:
    win, _p, _c = env
    for panel in (win.tools_panel, win.facial_panel, win.studio_panel, win.workflow_panel):
        assert panel.findChildren(QScrollArea), f"{type(panel).__name__} has no scroll area"
    assert win.info.overview.findChildren(QScrollArea), "overview body is not scrollable"


def test_small_window_keeps_docks_usable(env: Any, pump: Any) -> None:
    win, _p, _c = env
    win.resize(800, 500)
    win.show()
    pump(1.0)
    assert win.width() <= 900
    assert win.viewer.canvas.width() > 40
    assert win.info_dock.width() >= 240
    assert win.library_dock.width() >= 240


def test_overview_long_checksum_wraps(env: Any) -> None:
    win, projects, _c = env
    asset = projects.project.assets[0]
    asset.checksum = "sha256:" + "ab" * 32
    win.info.overview.set_asset(asset)
    text = win.info.overview.body.text()
    # Grouped with spaces so the RichText label wraps inside the dock.
    assert "sha256: " in text
    assert "abababab" in text.replace(" ", "").replace("<br/>", "") or "ab ab" in text


def test_toolbar_actions_short_with_tooltips(env: Any) -> None:
    win, _p, _c = env
    assert win.act_new.text() == "New…"
    assert win.act_roi_mode.text() == "ROI Mode"
    assert win.act_fit.text() == "Fit"
    for action in (win.act_new, win.act_open, win.act_save, win.act_import,
                   win.act_run_analysis, win.act_roi_mode, win.act_fit, win.act_actual):
        assert action.toolTip(), action.text()


def test_info_tabs_short_with_full_tooltips(env: Any) -> None:
    win, _p, _c = env
    bar = win.info.tabBar()
    texts = [bar.tabText(i) for i in range(bar.count())]
    assert texts == ["Overview", "Meta", "Stats", "Histogram", "ROI"]
    assert bar.tabToolTip(4) == "ROI measurements"
    assert win.info.minimumSizeHint().width() <= 340


def test_phase2_buttons_carry_tooltips(env: Any) -> None:
    from pecha.presentation.qt import QPushButton

    win, _p, _c = env
    missing = []
    for panel in (win.tools_panel, win.history_panel, win.matrix_panel,
                  win.facial_panel, win.studio_panel, win.workflow_panel):
        for button in panel.findChildren(QPushButton):
            if button.isVisible() and not button.toolTip():
                missing.append(button.text())
    assert missing == [], f"buttons without tooltips: {missing}"


def test_tools_info_label_short_with_full_tooltip(env: Any, pump: Any) -> None:
    win, _p, _c = env
    tp = win.tools_panel
    assert tp.select_operation("denoise.gaussian")
    pump(0.3)
    assert len(tp.info.text()) < 60
    assert "gaussian" in tp.info.toolTip().casefold()


def test_matrix_controls_fixed_width_and_table_page(env: Any) -> None:
    win, _p, _c = env
    mp = win.matrix_panel
    assert mp.x_spin.width() <= 130
    assert mp._array is not None
    assert mp.table.horizontalHeaderItem(0).text() == "0"
    first = mp.table.item(0, 0).text()
    assert not first.startswith("np."), first
