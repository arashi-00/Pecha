"""Blender-style layout preset tests: one-click switching, sync, persistence."""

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
    projects.create_project(tmp_path, "Presets")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, settings
    win.close()
    coordinator.shutdown(2000)


def test_all_presets_apply_without_error(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    win.show()
    pump(0.3)
    for name in PRESET_NAMES:
        win.apply_layout_preset(name)
        pump(0.3)
        assert win.layout_combo.currentText() == name
        assert win._layout_actions[name].isChecked()


def test_every_preset_activates_its_spec_arrangement(env: Any, pump: Any) -> None:
    """PCH-UI-001 §11: left dock, central page, Inspector tab, bottom tab."""
    win, _p, _c, _s = env
    win.show()
    pump(0.3)
    expected = {
        "General Analysis": ("library", "viewer", 0, "console"),
        "Image Processing": ("tools", "viewer", 0, "tasks"),
        "Facial Analysis": ("library", "viewer", 1, "tasks"),
        "ML/DL Studio": ("library", "viewer", 2, "tasks"),
        "Matrix Inspection": ("library", "matrix", 0, "console"),
        "Workflow Management": ("tools", "workflows", 0, "tasks"),
        "Results Review": ("library", "results", 0, "console"),
    }
    left = {"library": win.library_dock, "tools": win.tools_dock}
    bottom = {"console": win.console_dock, "tasks": win.tasks_dock}
    for name, (left_tab, center, inspector_tab, bottom_tab) in expected.items():
        win.apply_layout_preset(name)
        pump(0.3)
        assert left[left_tab].isVisible(), name
        assert win.current_workspace_page() == center, name
        assert win.inspector_tabs.currentIndex() == inspector_tab, name
        assert bottom[bottom_tab].isVisible(), name
        # Only the five docks exist; central pages are not docks and
        # navigation lives on the top toolbar (no Navigate dock).
        names = {d.objectName() for d in win.findChildren(type(win.library_dock))}
        assert names == {"dock.library", "dock.tools",
                         "dock.inspector", "dock.activity_console", "dock.tasks"}, names


def test_image_processing_preset_raises_tools(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    win.show()
    pump(0.3)
    win.apply_layout_preset("Image Processing")
    pump(0.4)
    assert win.tools_dock.isVisible()
    assert win.tools_panel.isVisible()
    assert win.tasks_dock.isVisible()  # Tasks is the raised bottom tab (§11.2)
    assert not win.matrix_panel.isVisible()


def test_matrix_preset_raises_matrix_page(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    win.show()
    pump(0.3)
    win.apply_layout_preset("Matrix Inspection")
    pump(0.4)
    assert win.current_workspace_page() == "matrix"
    assert win.matrix_panel.isVisible()
    assert win.inspector_tabs.currentIndex() == 0


def test_combo_switching_applies_preset(env: Any, pump: Any) -> None:
    win, _p, _c, settings = env
    win.show()
    pump(0.3)
    win.layout_combo.setCurrentText("Workflow Management")
    pump(0.4)
    assert win.workflow_panel.isVisible()
    assert settings.get("ui/layout_preset") == "Workflow Management"


def test_preset_specs_are_sane() -> None:
    for name in PRESET_NAMES:
        preset = get_preset(name)
        assert preset.completed if hasattr(preset, "completed") else True
        assert preset.left_width >= 200
        assert preset.right_width >= 250
        assert preset.bottom_height >= 100
    assert len(PRESET_NAMES) == 7
    assert get_preset("does-not-exist").name == "General Analysis"
    assert get_preset("Layout").name == "General Analysis"  # legacy alias
