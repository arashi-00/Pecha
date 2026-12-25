"""Keyboard-shortcut registry tests: no collisions, dialog stays in sync
with the QAction bindings assigned in MainWindow, and the shortcut
actions actually perform their operations."""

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
from pecha.presentation.dialogs import ShortcutsDialog
from pecha.presentation.main_window import MainWindow
from pecha.presentation.qt import QAction
from pecha.presentation.shortcuts import SHORTCUT_GROUPS, all_shortcuts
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
    projects.create_project(tmp_path, "Shortcuts")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.4)
    yield win, projects, coordinator, settings, tmp_path, sample_png
    win.close()
    coordinator.shutdown(2000)


def _assigned_shortcuts(win: Any) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for action in win.findChildren(QAction):
        text = action.shortcut().toString()
        if text:
            # Qt spells the Delete key "Del" in QKeySequence strings.
            text = "Delete" if text == "Del" else text.replace("+Del", "+Delete")
            found.setdefault(text, []).append(action.text() or action.toolTip())
    return found


def test_no_duplicate_shortcuts(env: Any) -> None:
    win = env[0]
    assigned = _assigned_shortcuts(win)
    duplicates = {key: val for key, val in assigned.items() if len(val) > 1}
    assert duplicates == {}, f"ambiguous shortcuts: {duplicates}"


def test_registry_matches_assigned_shortcuts(env: Any) -> None:
    """Every non-canvas documented shortcut must be really assigned, and
    every assigned shortcut must appear in the in-app list."""
    win = env[0]
    assigned = set(_assigned_shortcuts(win))
    documented_window = {
        shortcut for _cat, shortcut, _act, scope in all_shortcuts()
        if not scope.startswith("Canvas")
    }
    missing = documented_window - assigned
    assert not missing, f"documented but not assigned: {sorted(missing)}"
    undocumented = assigned - documented_window
    assert not undocumented, f"assigned but not documented: {sorted(undocumented)}"
    # Categories are non-empty and keyed uniquely enough for the dialog.
    for category, rows in SHORTCUT_GROUPS:
        assert category and rows


def test_shortcuts_dialog_lists_all_and_filters(env: Any, pump: Any) -> None:
    win = env[0]
    win.show()
    pump(0.3)
    dialog = ShortcutsDialog(win)
    assert dialog.windowTitle() == "Keyboard Shortcuts"
    assert dialog.table.rowCount() == len(all_shortcuts())
    assert dialog.visible_row_count() == len(all_shortcuts())
    dialog.search.setText("matrix")
    pump(0.2)
    visible = dialog.visible_row_count()
    assert 0 < visible < len(all_shortcuts())
    dialog.search.setText("zzzqqq-no-such-action")
    assert dialog.visible_row_count() == 0
    dialog.search.clear()
    assert dialog.visible_row_count() == len(all_shortcuts())
    dialog.deleteLater()


def test_page_and_inspector_shortcut_actions(env: Any, pump: Any) -> None:
    win = env[0]
    win.show()
    pump(0.3)
    win.workspace_actions["matrix"].trigger()
    pump(0.2)
    assert win.current_workspace_page() == "matrix"
    win.inspector_actions["Facial"].trigger()
    pump(0.2)
    assert win.current_inspector_tab() == 1
    assert win.inspector_actions["Facial"].isChecked()
    win.act_cycle_page.trigger()  # matrix -> results
    pump(0.2)
    assert win.current_workspace_page() == "results"
    win.act_cycle_page_prev.trigger()
    assert win.current_workspace_page() == "matrix"


def test_tool_and_focus_shortcuts(env: Any, pump: Any) -> None:
    win = env[0]
    win.show()
    pump(0.3)
    assert win.act_tool_preview.shortcut().toString() == "Ctrl+Alt+P"
    assert win.act_tool_apply.shortcut().toString() == "Ctrl+Return"
    assert "Ctrl+Enter" in win.tools_panel.apply_btn.toolTip()
    assert "Ctrl+Alt+P" in win.tools_panel.preview_btn.toolTip()
    win.act_focus_tool_search.trigger()
    pump(0.3)
    assert win.tools_dock.isVisible()
    win.act_focus_filter.trigger()
    pump(0.3)
    assert win.library_tabs.currentWidget() is win.browser
    win.act_focus_matrix_x.trigger()
    pump(0.2)
    assert win.current_workspace_page() == "matrix"


def test_relative_asset_navigation(env: Any, pump: Any) -> None:
    win, _p, _c, _s, tmp_path, sample_png = env
    # A byte-identical copy is de-duplicated on import; make a distinct image.
    from PIL import Image

    second = tmp_path / "second.png"
    Image.new("RGB", (8, 6), (200, 30, 30)).save(second)
    win.imports.import_paths([second], storage_mode="copy")
    pump(5.0, lambda: not env[2].active_tasks())
    pump(0.4)
    assert win.browser.list.count() >= 2
    win.browser.list.setCurrentRow(0)
    pump(0.3)
    first_id = win.browser.current_asset().asset_id
    win.act_next_asset.trigger()
    pump(0.3)
    assert win.browser.current_asset().asset_id != first_id
    win.act_prev_asset.trigger()
    pump(0.3)
    assert win.browser.current_asset().asset_id == first_id


def test_help_menu_exposes_shortcuts_dialog(env: Any) -> None:
    win = env[0]
    assert "Keyboard Shortcuts" in win.act_shortcuts.text()
    assert win.act_shortcuts.shortcut().toString() == "Ctrl+Alt+H"
    help_menu = win.menuBar().actions()[4].menu()  # File Edit View Analysis Help
    assert win.act_shortcuts in help_menu.actions()
