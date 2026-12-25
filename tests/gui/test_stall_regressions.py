"""Regression tests for the GUI-stall fixes (30 Sep-style log audit).

Covers: incremental/coalesced TaskPanel refresh, batched console rebuild,
latest-wins ROI measurement, and the helpful Open Project error.
"""

from __future__ import annotations

import time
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
from pecha.domain.entities import RegionOfInterest
from pecha.domain.errors import ProjectNotFoundError
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.console import ConsolePanel, TaskPanel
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
    projects.create_project(tmp_path, "Stalls")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, analysis, registry
    win.close()
    coordinator.shutdown(2000)


def test_taskpanel_progress_updates_reuse_row_widgets(env: Any, pump: Any) -> None:
    win, _p, coordinator, _a, _r = env
    panel: TaskPanel = win.tasks

    def job(token: Any, progress: Any) -> str:
        for i in range(6):
            token.raise_if_cancelled()
            progress((i + 1) / 6, f"step {i + 1}")
            time.sleep(0.05)
        return "done"

    task_id = coordinator.submit("slow.test", job)
    pump(2.0, lambda: any(t.task_id == task_id and t.state == "running" for t in coordinator.tasks()))
    pump(0.5)  # let the coalesced refresh run
    row = panel._rows.get(task_id)
    assert row is not None, "task row not shown"
    bar_before = panel.table.cellWidget(row, 2)
    assert bar_before is not None
    pump(1.5, lambda: not coordinator.active_tasks())
    pump(0.5)
    row = panel._rows.get(task_id)
    assert row is not None
    bar_after = panel.table.cellWidget(row, 2)
    # Same widget instance: progress updates patch in place, no rebuild.
    assert bar_after is bar_before


def test_taskpanel_refresh_is_coalesced(env: Any, pump: Any) -> None:
    win, _p, coordinator, _a, _r = env
    panel: TaskPanel = win.tasks
    calls = {"n": 0}
    original = panel.refresh

    def counting(*args: Any) -> None:
        calls["n"] += 1
        original(*args)

    panel._refresh_timer.timeout.disconnect()
    panel._refresh_timer.timeout.connect(counting)
    for _ in range(20):
        panel._schedule()
    pump(0.4)
    assert calls["n"] == 1


def test_console_rebuild_batches_many_records(env: Any) -> None:
    win, _p, _c, _a, _r = env
    console: ConsolePanel = win.console
    console._records = [
        {"ts_utc": "2026-01-01T00:00:00Z", "level": "INFO", "logger": "test",
         "message": f"record {i}", "context": {}}
        for i in range(3000)
    ]
    start = time.perf_counter()
    console._rebuild()
    elapsed = time.perf_counter() - start
    text = console.view.toPlainText()
    assert "record 2999" in text
    assert text.count("record ") >= 2900
    assert elapsed < 5.0  # batched: one appendHtml, not 3000


def test_roi_measure_latest_wins(env: Any, monkeypatch: pytest.MonkeyPatch, pump: Any) -> None:
    win, projects, coordinator, analysis, registry = env
    asset = projects.project.assets[0]
    roi = RegionOfInterest(roi_id="roi_drag", asset_id=asset.asset_id, name="R",
                           x=1, y=1, width=4, height=4)
    real_read = registry.read

    def slow_read(path: Any, **kwargs: Any) -> Any:
        time.sleep(0.25)
        return real_read(path, **kwargs)

    monkeypatch.setattr(registry, "read", slow_read)
    first = analysis.run(asset, roi=roi, include_histogram=False)
    second = analysis.run(asset, roi=roi, include_histogram=False)
    assert first and second and first != second
    info = next(t for t in coordinator.tasks() if t.task_id == first)
    assert info.state in ("cancelled", "cancelling"), info.state
    coordinator.cancel(second)
    pump(1.0, lambda: not coordinator.active_tasks())


def test_open_project_hint_for_file_inside_project(tmp_path: Path) -> None:
    store = ProjectStore()
    root = store.create(tmp_path, "HintProj")
    graph = root / "processing" / "graphs" / "graph_abc.json"
    graph.parent.mkdir(parents=True, exist_ok=True)
    graph.write_text("{}", encoding="utf-8")
    with pytest.raises(ProjectNotFoundError) as excinfo:
        ProjectStore().load(graph)
    message = str(excinfo.value)
    assert "HintProj.pechaproj" in message
    assert "open" in message.casefold()
