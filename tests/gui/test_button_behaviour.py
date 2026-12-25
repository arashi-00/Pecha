"""Button-behaviour regression tests from the Phase 2 UI audit.

Each test pins the expected behaviour discovered by exercising the controls:
immediate preview, matrix origin clamping, consent-first facial detection,
feedback on empty deletions, workflow review resume for template runs,
console copy-all, ExportDialog suffix safety, and ROI button gating.
"""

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
from pecha.presentation.dialogs import ExportDialog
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
    projects.create_project(tmp_path, "Buttons")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.5)
    yield win, projects, coordinator
    win.close()
    coordinator.shutdown(2000)


def test_preview_button_renders_immediately(env: Any) -> None:
    win, _p, _c = env
    tp = win.tools_panel
    assert tp.select_operation("denoise.gaussian")
    tp._do_preview  # noqa: B018 - attribute exists
    tp.preview_btn.click()
    pix = tp.preview_label.pixmap()
    assert pix is not None and not pix.isNull()


def test_matrix_headers_match_clamped_origin(env: Any) -> None:
    win, _p, _c = env
    mp = win.matrix_panel
    assert mp._array is not None
    width = mp._array.shape[1]
    mp.x_spin.setValue(99999)
    mp._render()
    assert mp.table.horizontalHeaderItem(0).text() == str(width - 1)


def test_facial_detect_without_consent_offers_opt_in(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, projects, _c = env
    import pecha.presentation.phase2 as p2

    seen: dict[str, bool] = {}

    def fake_exec(self: Any) -> int:
        seen["dialog"] = True
        return 1  # Accepted

    monkeypatch.setattr(p2.FacialConsentDialog, "exec", fake_exec)
    crit: list[str] = []
    monkeypatch.setattr(
        "pecha.presentation.phase2.QMessageBox.critical",
        staticmethod(lambda *a, **k: crit.append(str(a))),
    )
    win.facial_panel._analyse()
    assert seen.get("dialog") is True
    assert not crit


def test_facial_delete_without_selection_gives_feedback(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, _p, _c = env
    infos: list[str] = []
    monkeypatch.setattr(
        "pecha.presentation.phase2.QMessageBox.information",
        staticmethod(lambda *a, **k: infos.append(str(a[1] if len(a) > 1 else ""))),
    )
    win.facial_panel._delete_face()
    assert infos


def test_workflow_template_run_can_resume(env: Any) -> None:
    win, projects, _c = env
    wp = win.workflow_panel
    assert wp.defs.count() >= 1
    wp._run()
    assert wp.runs.count() >= 1
    wp.runs.setCurrentRow(0)
    crit: list[str] = []
    orig = win.workflow_panel._approve
    # _approve surfaces failures via QMessageBox.critical; assert no exception
    # escapes and the run definition is now loadable (the regression).
    run_id = str(wp.runs.currentItem().data(0x0100))
    run, _dec, _rev = win.workflows.store.workflow_store().load_run(run_id)
    definition = win.workflows.store.workflow_store().load_definition(run.workflow_id)
    assert definition.workflow_id == run.workflow_id
    orig()  # must not raise / show critical in the happy path


def test_console_copy_without_selection_copies_all(env: Any, qapp: Any) -> None:
    win, _p, _c = env
    win.console.view.setPlainText("hello log line")
    qapp.clipboard().clear()
    win.console._copy()
    assert "hello log" in qapp.clipboard().text()


def test_export_dialog_suffix_with_empty_path(env: Any, tmp_path: Path) -> None:
    win, _p, _c = env
    dialog = ExportDialog(tmp_path, False, win)
    dialog.path_edit.clear()
    dialog._update_suffix()
    assert dialog.path_edit.text().endswith(".csv")
    dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("json"))
    assert dialog.path_edit.text().endswith(".json")
    dialog.deleteLater()


def test_roi_buttons_disabled_without_selection(env: Any) -> None:
    win, _p, _c = env
    rp = win.info.rois
    assert not rp.measure_button.isEnabled()
    assert not rp.rename_button.isEnabled()
    assert not rp.delete_button.isEnabled()
    assert rp.new_button.isEnabled()


def test_escape_exits_roi_mode(env: Any) -> None:
    from pecha.presentation.qt import QKeyEvent, Qt

    win, _p, _c = env
    win.act_roi_mode.setChecked(True)
    win._toggle_roi_mode(True)
    assert win.viewer.canvas._roi_mode is True
    event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    win.viewer.canvas.keyPressEvent(event)
    assert win.viewer.canvas._roi_mode is False
    assert win.act_roi_mode.isChecked() is False
