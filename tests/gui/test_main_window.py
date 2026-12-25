"""GUI smoke and action-state tests for the main window (FR-013, FR-014)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.value_objects import Rect
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.dialogs import (
    AboutDialog,
    ExportDialog,
    HelpDialog,
    PreferencesDialog,
    RecoveryDialog,
)
from pecha.presentation.main_window import MainWindow
from pecha.presentation.theme import ThemeManager


class Harness:
    def __init__(self, tmp_path: Path, qapp: Any) -> None:
        self.settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
        self.coordinator = TaskCoordinator(max_workers=2)
        self.store = ProjectStore()
        self.projects = ProjectService(self.store, self.settings, self.coordinator)
        self.registry = ReaderRegistry()
        self.thumbnails = ThumbnailGenerator(self.store, self.registry)
        self.imports = ImportService(
            self.registry, self.projects, self.coordinator, self.thumbnails, self.settings
        )
        self.analysis = AnalysisService(
            self.registry, self.store, self.projects, self.coordinator
        )
        self.logging = LoggingService()
        self.logging.setup("WARNING")
        self.theme = ThemeManager(qapp)
        self.theme.apply("dark")
        self.window = MainWindow(
            self.settings,
            self.coordinator,
            self.projects,
            self.imports,
            self.analysis,
            ExportService(),
            self.logging,
            self.theme,
            self.registry,
        )
        self.project = self.projects.create_project(tmp_path, "GUI")

    def close(self) -> None:
        self.window.close()
        self.analysis.cancel_all()
        self.coordinator.shutdown(2000)


@pytest.fixture()
def harness(tmp_path: Path, qapp: Any) -> Any:
    bundle = Harness(tmp_path, qapp)
    yield bundle
    bundle.close()


def _idle(harness: Harness, pump: Callable[..., None]) -> None:
    pump(5.0, lambda: not harness.coordinator.active_tasks())


def test_window_starts_and_reflects_project(harness: Harness, sample_png: Path, pump: Any) -> None:
    window = harness.window
    assert window.project is harness.project
    assert window.act_save.isEnabled()
    harness.imports.import_paths([sample_png], storage_mode="copy")
    _idle(harness, pump)
    pump(0.5)

    assert window.browser.count() == 1
    asset = window.browser.current_asset()
    assert asset is not None
    assert window.viewer.current_asset_id() == asset.asset_id
    assert window.info.overview.title.text() == asset.filename
    assert window.viewer.canvas.has_image()
    assert window.pixel_label.text().startswith("X:")
    assert window.task_label.text().endswith("task(s)") or "0 tasks" in window.task_label.text()


def test_analysis_updates_panels(harness: Harness, sample_png: Path, pump: Any) -> None:
    harness.imports.import_paths([sample_png], storage_mode="copy")
    _idle(harness, pump)
    asset = harness.projects.project.assets[0]
    harness.analysis.run(asset, include_histogram=True)
    _idle(harness, pump)
    pump(0.5)
    stats = harness.window.info.statistics._result
    assert stats is not None
    assert stats.pixel_count == 120
    assert harness.window.info.histograms._result is not None


def test_roi_create_undo_redo_and_delete(harness: Harness, sample_png: Path, pump: Any) -> None:
    harness.imports.import_paths([sample_png], storage_mode="copy")
    _idle(harness, pump)
    window = harness.window
    window._on_roi_created(Rect(2, 2, 5, 4))
    pump(1.0)
    project = harness.projects.project
    assert len(project.rois) == 1
    roi = project.rois[0]
    assert (roi.x, roi.y, roi.width, roi.height) == (2, 2, 5, 4)
    assert window.undo_stack.canUndo()
    assert window.info.rois.list.rowCount() == 1

    window._undo()
    pump(0.2)
    assert project.rois == []
    window._redo()
    pump(1.0)
    assert len(project.rois) == 1

    window.rename_roi(roi.roi_id, "Renamed")
    pump(0.2)
    assert project.find_roi(roi.roi_id).name == "Renamed"

    window.update_roi_geometry(roi.roi_id, 1, 1, 8, 6)
    pump(1.0)
    updated = project.find_roi(roi.roi_id)
    assert (updated.x, updated.y, updated.width, updated.height) == (1, 1, 8, 6)

    stats, _, _ = harness.analysis.latest_result(project.assets[0].asset_id, roi.roi_id)
    assert stats is not None and stats.pixel_count == 48

    window.delete_roi(roi.roi_id)
    pump(0.2)
    assert project.rois == []
    window._undo()
    pump(0.2)
    assert len(project.rois) == 1


def test_preferences_round_trip(harness: Harness, qapp: Any) -> None:
    settings = harness.settings
    dialog = PreferencesDialog(settings)
    dialog._reset()
    dialog.theme_combo.setCurrentIndex(dialog.theme_combo.findData("light"))
    dialog.thumbnail_spin.setValue(192)
    dialog.autosave_spin.setValue(240)
    dialog.console_combo.setCurrentIndex(dialog.console_combo.findData("WARNING"))
    dialog._accept()
    assert settings.theme() == "light"
    assert settings.thumbnail_size() == 192
    assert settings.autosave_interval() == 240
    assert settings.console_min_level() == "WARNING"
    dialog.deleteLater()


def test_dialogs_construct(harness: Harness, tmp_path: Path) -> None:
    export = ExportDialog(tmp_path, has_selection=True)
    assert export.values()["scope"] in {"current", "selection", "all"}
    assert export.values()["statistics"] is True
    export.deleteLater()

    about = AboutDialog()
    about.deleteLater()

    help_dialog = HelpDialog()
    help_dialog.deleteLater()

    recovery = RecoveryDialog("Demo", "journal-000001.json")
    recovery._choose("recover")
    assert recovery.choice == "recover"
    recovery.deleteLater()


def test_theme_actions_sync(harness: Harness) -> None:
    window = harness.window
    window._set_theme("light")
    assert harness.settings.theme() == "light"
    assert window.theme_actions["light"].isChecked()


def test_architecture_layers_stay_qt_widgets_free() -> None:
    package = Path(__file__).resolve().parents[2] / "src" / "pecha"
    forbidden = ("QtWidgets", "QtGui", "QApplication")
    for folder in ("domain", "application"):
        for path in (package / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"{path} imports {token}"
