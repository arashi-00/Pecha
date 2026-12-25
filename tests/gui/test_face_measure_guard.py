"""Regression tests for the face.measure-from-Tools failure (11:12 log).

Applying a Geometry-input operation to the source image must be refused
inline with a clear message — never a worker traceback — and the same
operation must work when applied to a geometry artifact via Results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.facial.service import FacialService
from pecha.application.image_tools.service import ProcessingRequest, ProcessingService
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.errors import UserInputError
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
    projects.create_project(tmp_path, "Guard")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, analysis, registry, store
    win.close()
    coordinator.shutdown(2000)


def test_apply_now_face_measure_refused_before_execution(env: Any) -> None:
    win, projects, coordinator, _a, registry, store = env
    asset = projects.project.assets[0]
    service = ProcessingService(registry, store, projects, coordinator,
                                  operations=win.processing.operations,
                                  resolver=win.processing.resolver)
    with pytest.raises(UserInputError, match="geometry"):
        service.apply_now(asset, ProcessingRequest(
            asset_id=asset.asset_id, operation_id="face.measure", params={}))
    # Nothing was created and no task is lingering.
    assert not any(a.metadata.get("operation_id") == "face.measure" for a in projects.project.artifacts)


def test_run_face_measure_refused_with_signal(env: Any, pump: Any) -> None:
    win, projects, coordinator, _a, _r, _s = env
    asset = projects.project.assets[0]
    failures: list[str] = []
    win.processing.processing_failed.connect(lambda _aid, msg: failures.append(msg))
    result = win.processing.run(ProcessingRequest(
        asset_id=asset.asset_id, operation_id="face.measure", params={}))
    assert result is None
    pump(0.3)
    assert failures and "geometry" in failures[0].casefold()
    assert not coordinator.active_tasks()


def test_tools_panel_apply_face_measure_inline_refusal(env: Any, pump: Any) -> None:
    win, projects, coordinator, _a, _r, _s = env
    tp = win.tools_panel
    assert tp.select_operation("face.measure")
    pump(0.3)
    assert tp._spec is not None and tp._spec.operation_id == "face.measure"
    tp.apply_btn.click()
    pump(0.3)
    assert "geometry" in tp.error_label.text().casefold()
    assert not coordinator.active_tasks()


def test_face_measure_from_geometry_artifact_via_history(env: Any, pump: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, projects, coordinator, _a, registry, _s = env
    asset = projects.project.assets[0]
    facial = FacialService(registry, win.projects.store, projects)
    facial.enable()
    faces = facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
    assert faces
    geometry = [a for a in projects.project.artifacts if a.artifact_type == "geometry"]
    assert geometry, "facial analysis should produce a geometry artifact"

    import pecha.presentation.phase2 as p2

    def fake_get_item(_parent: Any, _title: str, _label: str, items: list[str], editable: bool = False) -> tuple[str, bool]:
        return items[0], True

    monkeypatch.setattr(p2.QInputDialog, "getItem", staticmethod(fake_get_item))
    panel = win.history_panel
    panel.refresh()
    for row in range(panel.list.count()):
        if panel.list.item(row).data(0x0100) == geometry[0].artifact_id:
            panel.list.setCurrentRow(row)
            break
    panel._apply_operation()
    pump(8.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    tables = [a for a in projects.project.artifacts
              if a.metadata.get("operation_id") == "face.measure"]
    assert tables and tables[0].artifact_type == "table"


def test_coordinator_user_errors_have_no_traceback(env: Any, pump: Any) -> None:
    _win, _p, coordinator, _a, _r, _s = env
    failures: dict[str, str] = {}
    coordinator.task_failed.connect(lambda tid, detail: failures.__setitem__(tid, detail))

    def bad_input(token: Any, progress: Any) -> None:
        raise UserInputError("needs geometry input")

    def bug(token: Any, progress: Any) -> None:
        raise RuntimeError("boom")

    t1 = coordinator.submit("user.err", bad_input)
    t2 = coordinator.submit("real.bug", bug)
    pump(5.0, lambda: t1 in failures and t2 in failures)
    assert failures[t1] == "needs geometry input"
    assert failures[t2].startswith("Traceback")
