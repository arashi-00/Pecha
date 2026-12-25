"""Results master-detail panel tests: list/detail split, rendering, resizing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.facial.service import FacialService
from pecha.application.image_tools.service import ProcessingRequest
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
    projects.create_project(tmp_path, "Results")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, registry
    win.close()
    coordinator.shutdown(2000)


def _select_type(win: Any, projects: Any, artifact_type: str) -> bool:
    panel = win.history_panel
    panel.refresh()
    for row in range(panel.list.count()):
        art = projects.project.find_artifact(str(panel.list.item(row).data(0x0100)))
        if art is not None and art.artifact_type == artifact_type:
            panel.list.setCurrentRow(row)
            return True
    return False


def test_splitter_resizes_list_and_detail(env: Any, pump: Any) -> None:
    win, _p, _c, _r = env
    win.show_workspace_page("results")
    win.resize(1700, 900)  # wide enough for both results panes to resize
    win.show()
    pump(0.8)
    panel = win.history_panel
    # Swapped layout: splitter panes are list + composite preview (detail
    # pane is in the bottom layout slot). Show the preview so it has a pane.
    panel.preview_window.setVisible(True)
    pump(0.3)
    before = panel.list.width()
    panel.splitter.setSizes([180, 900])
    pump(0.4)
    assert panel.list.width() < before
    assert panel.preview_window.width() > panel.list.width()
    assert panel.splitter.indexOf(panel.detail_pane) == -1
    assert panel.layout().indexOf(panel.detail_pane) > panel.layout().indexOf(panel.splitter)
    # Handle is draggable-sized and the list pane is not collapsible to
    # nothing: even with an extreme size request it keeps a usable width.
    assert panel.splitter.handleWidth() >= 6
    panel.splitter.setSizes([10, 2000])
    pump(0.4)
    assert panel.list.width() >= 150


def test_table_result_rendered_as_table(env: Any, pump: Any) -> None:
    win, projects, coordinator, _r = env
    asset = projects.project.assets[0]
    win.processing.apply_now(asset, ProcessingRequest(
        asset_id=asset.asset_id, operation_id="quality.metrics",
        params={"include_luminance": True}))
    pump(0.4)
    assert _select_type(win, projects, "table")
    pump(0.3)
    panel = win.history_panel
    assert panel.stacked.currentWidget() is panel.table_view
    assert panel.table_view.rowCount() > 0
    headers = [panel.table_view.horizontalHeaderItem(c).text()
               for c in range(panel.table_view.columnCount())]
    assert "metric" in headers


def test_mask_result_rendered_as_preview(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    pump(0.4)
    assert _select_type(win, projects, "mask")
    pump(0.3)
    panel = win.history_panel
    assert panel.stacked.currentWidget() is panel.preview_label
    pixmap = panel.preview_label.pixmap()
    assert pixmap is not None and not pixmap.isNull()


def test_mask_export_png_is_a_real_png(env: Any, pump: Any, tmp_path: Path) -> None:
    win, projects, _c, registry = env
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    pump(0.4)
    assert _select_type(win, projects, "mask")
    artifact = projects.project.find_artifact(
        str(win.history_panel.list.currentItem().data(0x0100)))
    assert artifact is not None
    destination = tmp_path / "mask.png"
    win.results.export(artifact.artifact_id, destination, overwrite=True, facial=True)
    assert destination.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_geometry_result_rendered_as_readable_text(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    pump(0.4)
    assert _select_type(win, projects, "geometry")
    pump(0.3)
    panel = win.history_panel
    assert panel.stacked.currentWidget() is panel.text_view
    text = panel.text_view.toPlainText()
    assert "Landmarks" in text
    assert "pecha.lm5" in text
    # Provenance is shown as readable summary lines in the strip below.
    assert "Artifact:" in panel.detail.toPlainText()
    assert "Produced by:" in panel.detail.toPlainText()


def _row_of_type(win: Any, projects: Any, artifact_type: str) -> int:
    panel = win.history_panel
    for row in range(panel.list.count()):
        art = projects.project.find_artifact(str(panel.list.item(row).data(0x0100)))
        if art is not None and art.artifact_type == artifact_type:
            return row
    return -1


def test_composite_preview_multi_select_and_clear(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    win.show()
    win.show_workspace_page("results")
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    win.processing.apply_now(asset, ProcessingRequest(
        asset_id=asset.asset_id, operation_id="geom.crop",
        params={"x": 0, "y": 0, "width": 4, "height": 4}))
    pump(0.6)
    panel = win.history_panel
    panel.refresh()
    pump(0.3)
    # Hidden until something is selected.
    assert panel.preview_window.isVisible() is False
    # Swapped placement: preview occupies splitter slot 1 (right pane);
    # the detail pane (result itself) sits in the bottom layout slot.
    assert panel.splitter.indexOf(panel.preview_window) == 1
    assert panel.splitter.indexOf(panel.detail_pane) == -1
    assert panel.layout().indexOf(panel.splitter) < panel.layout().indexOf(panel.detail_pane)

    mask_row = _row_of_type(win, projects, "mask")
    assert mask_row >= 0
    panel.list.setCurrentRow(mask_row)
    pump(0.4)
    assert panel.preview_window.isVisible()
    assert "1 selected" in panel.preview_title.text()
    pixmap = panel.composite_view._pixmap_item.pixmap()
    assert pixmap is not None and not pixmap.isNull()
    # The Viewer tab is untouched by Results preview selection.
    assert win.current_workspace_page() == "results"
    assert win.viewer.canvas._overlay_items == []

    image_row = _row_of_type(win, projects, "image")
    assert image_row >= 0
    panel.list.item(image_row).setSelected(True)
    pump(0.4)
    assert "2 selected" in panel.preview_title.text()
    assert panel._selected_ids().__len__() == 2

    # Geometry results exercise the painter path (boxes/landmarks). This is
    # the regression test for the PyQt6 drawRect/drawLine float-overload crash.
    geometry_row = _row_of_type(win, projects, "geometry")
    assert geometry_row >= 0
    panel.list.item(geometry_row).setSelected(True)
    pump(0.4)
    assert "3 selected" in panel.preview_title.text()
    pixmap = panel.composite_view._pixmap_item.pixmap()
    assert pixmap is not None and not pixmap.isNull()

    # Zoom/pan in the composite preview (mouse wheel + drag in the app;
    # exercised here via the same zoom/scroll APIs the gestures drive).
    view = panel.composite_view
    fitted = view.zoom_percent()
    view.zoom_by(2.0)
    pump(0.2)
    assert view.zoom_percent() > fitted * 1.5
    assert panel.preview_zoom_label.text() != "100%" or view.zoom_percent() > 100
    hbar = view.horizontalScrollBar()
    if hbar.maximum() > 0:
        before = hbar.value()
        from pecha.presentation.qt import QGraphicsView as _GV, QKeyEvent, Qt as _Qt

        view.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, _Qt.Key.Key_Right, _Qt.KeyboardModifier.NoModifier))
        assert hbar.value() > before
    # Drag-pan is Qt ScrollHandDrag (same contract as the main Viewer).
    from pecha.presentation.qt import QGraphicsView

    assert view.dragMode() == QGraphicsView.DragMode.ScrollHandDrag
    view.actual_size()
    pump(0.2)
    assert view.zoom_percent() == pytest.approx(100.0)
    view.fit()
    pump(0.2)
    assert view.zoom_percent() == pytest.approx(fitted, rel=0.05)

    # Unselecting one removes only its layer from the composite title count.
    panel.list.item(mask_row).setSelected(False)
    pump(0.4)
    assert "2 selected" in panel.preview_title.text()
    assert panel.preview_window.isVisible()

    # Refresh button clears every visualization at once.
    panel.preview_refresh_btn.click()
    pump(0.3)
    assert panel.preview_window.isVisible() is False
    assert panel._selected_ids() == []
