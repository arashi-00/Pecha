"""Facial visualization tests: viewer overlays, extract, measurement display."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.facial.service import FacialService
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
from pecha.presentation.qt import (
    QGraphicsEllipseItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
)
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
    projects.create_project(tmp_path, "Vis")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    yield win, projects, coordinator, registry
    win.close()
    coordinator.shutdown(2000)


def _analyse(win: Any, projects: Any, registry: Any, pump: Any) -> Any:
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    faces = facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    assert faces
    win.facial_panel.refresh()
    pump(0.5)
    return asset


def test_detector_note_warns_when_haar_unavailable(
    env: Any, pump: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    win, _p, _c, _r = env
    from pecha.infrastructure.facial import detector as detector_module

    monkeypatch.setattr(detector_module.HaarDetector, "available", staticmethod(lambda: False))
    win.facial_panel.refresh()
    assert "OpenCV" in win.facial_panel.detector_note.text()
    assert "setup-env" in win.facial_panel.detector_note.text()


def test_region_labelled_landmark_overlay(env: Any, pump: Any) -> None:
    from pecha.domain.facial.measurements import region_recipes
    from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS
    from pecha.presentation.qt import QGraphicsSimpleTextItem

    win, _p, _c, _r = env
    win.show()
    pump(0.3)
    schema = DEFAULT_LANDMARK_SCHEMAS.require("ibug68")
    points = [[10.0 + (i % 8) * 12.0, 20.0 + (i // 8) * 9.0] for i in range(68)]
    win.viewer.set_face_overlays({
        "boxes": [],
        "landmarks": [{
            "points": points,
            "connectivity": [list(e) for e in schema.connectivity],
            "schema_id": "ibug68",
            "regions": region_recipes("ibug68"),
            "show_region_labels": True,
        }],
        "mask": None,
    })
    pump(0.2)
    items = win.viewer.canvas._overlay_items
    labels = [i.text() for i in items if isinstance(i, QGraphicsSimpleTextItem)]
    assert "Jawline" in labels and "Brow Left" in labels and "Lips Outer" in labels
    # Region polylines add segments beyond the schema connectivity lines.
    assert len(items) > len(schema.connectivity) + 68
    win.viewer.set_face_overlays({})


def test_unscored_faces_stay_selectable_and_clickable(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    _analyse(win, projects, registry, pump)
    panel = win.facial_panel
    fid = panel._selected_face_id()
    assert fid
    # Haar/manual faces have no score: raising Confidence must not hide them
    # (regression: they vanished, leaving nothing to enrol).
    panel.threshold.setValue(80)
    pump(0.3)
    assert panel.faces.count() == 1
    assert "no confidence score" in panel.threshold_note.text()
    # Clicking the face box overlay (signal path) selects the face.
    panel.faces.setCurrentRow(-1)
    assert panel._selected_face_id() is None
    win.viewer.canvas.face_selected.emit(fid)
    pump(0.3)
    assert panel._selected_face_id() == fid
    panel.threshold.setValue(0)


def test_matching_results_table_populates_and_opens(env: Any, pump: Any, tmp_path: Path) -> None:
    from types import SimpleNamespace

    win, projects, _c, registry = env
    win.show()
    win.show_inspector_tab(1)
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    folder = tmp_path / "probe"
    folder.mkdir()
    from PIL import Image
    import numpy as np

    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / "candidate.jpg")
    test_set = win.biometrics.import_test_set("Probe", [folder])
    image = test_set.images[0]
    run = SimpleNamespace(
        test_set_id=test_set.test_set_id,
        threshold=0.40,
        model_id="arcface",
        summary={"matched": 1, "total": 2, "no_match": 1, "no_face": 0, "failed": 0},
        results=[
            SimpleNamespace(test_image_id=image.test_image_id, filename="candidate.jpg",
                            status="matched", score=0.912, face_count=1, error=""),
            SimpleNamespace(test_image_id="other", filename="other.jpg",
                            status="no_match", score=0.103, face_count=2, error=""),
        ],
    )
    panel = win.facial_panel
    panel._bio_populate_match_results(run, "Reference Person")
    pump(0.3)
    assert panel.bio_match_table.isVisible()
    assert panel.bio_match_table.rowCount() == 2
    assert panel.bio_match_table.item(0, 1).text() == "candidate.jpg"
    assert panel.bio_match_table.item(0, 3).text() == "MATCH"
    assert panel.bio_match_table.item(1, 3).text() == "no match"
    assert "1/2 matched" in panel.bio_match_summary.text()
    opened: list[Any] = []
    panel.on_open_image = lambda p: opened.append(p)
    panel._bio_open_match_row(panel.bio_match_table.item(0, 1))
    assert opened and str(opened[0]).endswith("candidate.jpg")


def test_viewer_overlay_items_drawn_and_cleared(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    _analyse(win, projects, registry, pump)
    items = win.viewer.canvas._overlay_items
    assert any(isinstance(i, QGraphicsRectItem) for i in items), "face box not drawn"
    assert any(isinstance(i, QGraphicsEllipseItem) for i in items), "landmarks not drawn"
    assert any(isinstance(i, QGraphicsPixmapItem) for i in items), "mask not drawn"
    win.viewer.set_face_overlays({})
    assert win.viewer.canvas._overlay_items == []


def test_overlay_layer_toggles(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    _analyse(win, projects, registry, pump)
    panel = win.facial_panel
    panel.show_mask.setChecked(False)
    pump(0.3)
    items = win.viewer.canvas._overlay_items
    assert not any(isinstance(i, QGraphicsPixmapItem) for i in items)
    assert any(isinstance(i, QGraphicsRectItem) for i in items)
    panel.show_landmarks.setChecked(False)
    pump(0.3)
    items = win.viewer.canvas._overlay_items
    assert not any(isinstance(i, QGraphicsEllipseItem) for i in items)
    panel.show_boxes.setChecked(False)
    panel.show_landmarks.setChecked(True)
    panel.show_mask.setChecked(True)
    pump(0.3)
    items = win.viewer.canvas._overlay_items
    assert not any(isinstance(i, QGraphicsRectItem) for i in items)
    assert any(isinstance(i, QGraphicsEllipseItem) for i in items)


def test_measurements_shown_in_panel(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    _analyse(win, projects, registry, pump)
    panel = win.facial_panel
    assert panel.meas_table.rowCount() > 0
    names = [panel.meas_table.item(r, 0).text() for r in range(panel.meas_table.rowCount())]
    assert "interocular_distance" in names
    assert panel.lm_table.rowCount() == 5


def test_extract_selected_face_creates_and_shows_crop(env: Any, pump: Any) -> None:
    win, projects, coordinator, registry = env
    _analyse(win, projects, registry, pump)
    win.facial_panel._extract_face()
    pump(8.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    crops = [a for a in projects.project.artifacts if a.metadata.get("operation_id") == "face.extract"]
    assert crops, "no face.extract artifact created"
    # The applied crop is shown in the viewer by the processing-finished path.
    assert "Extract" in win.viewer.header.text() or "face" in win.viewer.header.text().casefold()


def test_overlay_mask_colorization_shape_mismatch_scales(env: Any, pump: Any) -> None:
    win, _p, _c, _r = env
    array = np.zeros((12, 10, 3), dtype=np.uint8)
    win.viewer.show_array(array, "test")
    mask = np.zeros((6, 5), dtype=np.uint8)
    mask[1:5, 1:4] = 1
    win.viewer.set_face_overlays({"mask": mask, "mask_opacity": 0.5})
    pixmaps = [i for i in win.viewer.canvas._overlay_items if isinstance(i, QGraphicsPixmapItem)]
    assert pixmaps and pixmaps[0].pixmap().width() == 10
