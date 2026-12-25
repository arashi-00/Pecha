"""Visual-result presentation tests (no raw JSON/code in panel results)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.facial.service import FacialService
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.workflows import DecisionRecord, WorkflowRun
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.main_window import MainWindow
from pecha.presentation.phase2 import _format_result_payload, _overlay_payload_from_result
from pecha.presentation.qt import QGraphicsEllipseItem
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
    projects.create_project(tmp_path, "Visual")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, registry
    win.close()
    coordinator.shutdown(2000)


def test_studio_model_card_is_table_not_json(env: Any, pump: Any) -> None:
    win, _p, _c, _r = env
    win.studio.create_card({
        "model_id": "det.visual", "name": "Visual Detector", "version": "1.0.0",
        "task": "face_detection", "output_schema": "pecha.faces.boxes.v1",
        "licence": "MIT", "licence_record": "lic-visual",
        "checksum": "sha256:" + "0" * 64, "source": "unit-test",
    })
    panel = win.studio_panel
    panel.refresh()
    # The model store is process-global across GUI tests; select our card explicitly.
    for row in range(panel.models.count()):
        if panel.models.item(row).data(0x0100) == "det.visual":
            panel.models.setCurrentRow(row)
            break
    pump(0.3)
    assert panel.card_table.rowCount() > 0
    fields = [panel.card_table.item(r, 0).text() for r in range(panel.card_table.rowCount())]
    assert "Licence" in fields and "Checksum" in fields
    values = [panel.card_table.item(r, 1).text() for r in range(panel.card_table.rowCount())]
    assert all(not v.startswith("{") for v in values)
    # Unapproved licence record surfaces as a readable problems line.
    assert not panel.card_problems.isHidden()
    assert "licence" in panel.card_problems.text().casefold()


def test_workflow_decisions_rendered_as_table(env: Any, pump: Any) -> None:
    win, _p, _c, _r = env
    run = WorkflowRun(workflow_id="wf.visual", workflow_version="1.0.0")
    decision = DecisionRecord(
        step_id="denoise", outcome="apply", metric="sharpness", value=12.5,
        rule_id="r1", rule_version="1.0", automation="assisted", reason="blurry",
    )
    win.workflows.store.workflow_store().save_run(run, [decision.to_dict()], [])
    panel = win.workflow_panel
    panel._show_run_by_id(run.run_id)
    pump(0.2)
    assert panel.decisions_table.rowCount() == 1
    assert panel.decisions_table.item(0, 0).text() == "denoise"
    assert panel.decisions_table.item(0, 1).text() == "apply"
    assert panel.decisions_table.item(0, 3).text() == "12.5"
    assert "blurry" in panel.decisions_table.item(0, 0).toolTip()


def test_console_table_view_and_copy(env: Any, qapp: Any, pump: Any) -> None:
    win, _p, _c, _r = env
    console = win.console
    console._records = [
        {"ts_utc": "2026-01-01T10:00:00Z", "level": "WARNING", "logger": "test.src",
         "message": f"message {i}", "context": {}}
        for i in range(5)
    ]
    console._rebuild()
    pump(0.2)
    assert console.table.rowCount() == 5
    assert console.table.item(2, 3).text() == "message 2"
    assert console.table.item(0, 1).text() == "WARNING"
    console.table.selectRow(1)
    console._copy()
    assert "message 1" in qapp.clipboard().text()


def test_geometry_artifact_view_draws_overlays(env: Any, pump: Any) -> None:
    win, projects, _c, registry = env
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    pump(0.4)
    geometry = [a for a in projects.project.artifacts if a.artifact_type == "geometry"][0]
    win._view_artifact(geometry)
    pump(0.3)
    items = win.viewer.canvas._overlay_items
    assert any(isinstance(i, QGraphicsEllipseItem) for i in items)


def test_overlay_helper_and_generic_payload_formatting() -> None:
    overlay = _overlay_payload_from_result(
        {"faces": [{"box": [1, 2, 30, 40], "score": 0.9}]}
    )
    assert overlay is not None
    assert overlay["boxes"][0]["label"] == "Face 1 · 0.90"
    assert overlay["boxes"][0]["source"] == "model"

    text = _format_result_payload({"custom": {"a": 1}, "items": [1, 2], "name": "x"})
    assert "custom:" in text and "name: x" in text
    assert not text.lstrip().startswith("{")
