"""Tools panel redesign tests: tree, splitter, sliders, favourites, presets."""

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
from pecha.presentation.qt import Qt, QSlider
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
    projects.create_project(tmp_path, "Tools")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, settings
    win.close()
    coordinator.shutdown(2000)


def _top_level_texts(tp: Any) -> list[str]:
    return [tp.tree.topLevelItem(i).text(0) for i in range(tp.tree.topLevelItemCount())]


def test_tree_groups_by_category(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    tp = win.tools_panel
    win.tools_dock.show()
    win.resize(1200, 800)
    win.show()
    pump(0.5)
    texts = _top_level_texts(tp)
    assert "Color" in texts and "Denoise" in texts and "Edge" in texts
    assert tp.visible_operation_count() >= 27
    assert tp.tree.isVisible()


def test_splitter_resizes_tree_and_inspector(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    tp = win.tools_panel
    win.tools_dock.show()
    win.show()
    win.resize(1400, 1000)
    win.tools_dock.raise_()  # activate the tab, as a user click does
    pump(0.8)
    # Catalogue and inspector sit side by side (full dock height each).
    assert tp.splitter.orientation() == Qt.Orientation.Horizontal
    tp.splitter.setSizes([130, 800])
    pump(0.4)
    narrow = tp.tree.width()
    tp.splitter.setSizes([420, 200])
    pump(0.4)
    wide = tp.tree.width()
    # Dragging the handle grows/shrinks the catalogue, but neither column
    # may be squeezed below its usable minimum.
    assert wide > narrow
    assert narrow >= 150
    assert tp.splitter.sizes()[1] >= 240  # inspector never collapses
    assert tp.splitter.handleWidth() >= 6
    # Both columns keep the same (full) height in the horizontal layout.
    assert abs(tp.tree.height() - tp.splitter.height()) <= 10


def test_tree_and_inspector_share_full_dock_height(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    tp = win.tools_panel
    win.tools_dock.show()
    win.resize(1600, 1000)
    win.show()
    pump(0.8)
    dock_h = win.tools_dock.height()
    assert tp.splitter.height() >= int(dock_h * 0.7)
    # The inspector's parameter form is not squeezed into a short strip.
    assert tp.form_host.height() >= 60


def test_numeric_params_have_sliders(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    tp = win.tools_panel
    assert tp.select_operation("denoise.gaussian")
    pump(0.3)
    sliders = tp.findChildren(QSlider)
    # sigma_x / sigma_y are bounded floats -> slider + spin pairs.
    assert len(sliders) >= 2
    spin = tp._widgets["sigma_x"]
    slider = sliders[0]
    slider.setValue(slider.maximum())
    pump(0.2)
    assert float(spin.value()) == pytest.approx(float(spin.maximum()), abs=1e-6)


def test_favorite_toggle_persists_and_pins(env: Any, pump: Any) -> None:
    win, _p, _c, settings = env
    tp = win.tools_panel
    assert tp.select_operation("denoise.gaussian")
    pump(0.2)
    tp.fav_btn.setChecked(True)
    tp._toggle_favorite(True)
    pump(0.3)
    assert "denoise.gaussian" in tp._favorites
    assert "★ Favourites" in _top_level_texts(tp)
    # Persisted for the next session.
    assert "denoise.gaussian" in str(settings.get("tools/favorites"))


def test_preset_save_and_load(env: Any, pump: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import pecha.presentation.phase2 as p2

    win, _p, _c, _s = env
    tp = win.tools_panel
    assert tp.select_operation("denoise.gaussian")
    pump(0.2)
    tp._widgets["sigma_x"].setValue(3.25)
    monkeypatch.setattr(p2.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("Soft blur", True)))
    tp._save_preset()
    pump(0.2)
    assert tp.preset_combo.findText("Soft blur") >= 0
    # Change the value, then load the preset back.
    tp._widgets["sigma_x"].setValue(0.5)
    idx = tp.preset_combo.findText("Soft blur")
    tp.preset_combo.setCurrentIndex(idx)
    tp._load_preset(idx)  # activated() path (programmatic select emits no user signal)
    pump(0.2)
    assert float(tp._widgets["sigma_x"].value()) == pytest.approx(3.25)


def test_search_is_pinned_and_filters_tree(env: Any, pump: Any) -> None:
    win, _p, _c, _s = env
    tp = win.tools_panel
    win.tools_dock.show()
    win.show()
    pump(0.4)
    assert tp.search.isVisible()
    # Search stays pinned above the tree (compare in window coordinates).
    assert tp.search.mapToGlobal(tp.search.rect().topLeft()).y() < tp.tree.mapToGlobal(tp.tree.rect().topLeft()).y()
    tp.search.setText("median")
    pump(0.3)
    assert tp.visible_operation_count() == 1
    assert tp.select_operation("denoise.median")
