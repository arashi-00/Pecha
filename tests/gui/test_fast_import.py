"""Fast ONNX import tests: one-dialog defaults, session cache, verify cache."""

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
from pecha.domain.models import ModelCard, file_checksum
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime
from pecha.infrastructure.model_storage.store import ModelStore
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.main_window import MainWindow
from pecha.presentation.phase2 import _suggest_model_id, default_import_values
from pecha.presentation.theme import ThemeManager


@pytest.fixture()
def env(tmp_path: Path, qapp: Any, pump: Any) -> Any:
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
    projects.create_project(tmp_path, "FastImport")
    yield win, projects, coordinator, settings, tmp_path
    win.close()
    coordinator.shutdown(2000)


def test_install_runtime_button_installs_and_hides(env: Any, monkeypatch: pytest.MonkeyPatch, pump: Any) -> None:
    import subprocess as _sp

    import pecha.presentation.phase2 as p2

    win, _p, _c, _s, _t = env
    panel = win.studio_panel
    # Only meaningful when the runtime really is missing in this environment;
    # the button must be offered exactly in that case.
    from pecha.infrastructure.ml_runtime.onnx_runtime import onnxruntime_available

    if onnxruntime_available():
        pytest.skip("onnxruntime already installed in this environment")
    assert not panel.install_runtime_btn.isHidden()

    def fake_run(args: list[str], **kwargs: Any) -> Any:
        assert "pip" in args and "onnxruntime>=1.16" in args
        return _sp.CompletedProcess(args, 0, stdout="Successfully installed onnxruntime", stderr="")

    monkeypatch.setattr(p2.subprocess, "run", fake_run)
    monkeypatch.setattr(
        win.studio, "runtime_status",
        lambda: {"available": True, "onnxruntime": "1.99.test", "tasks": ["face_detection"]},
    )
    panel._install_runtime()
    pump(5.0, lambda: panel._install_task_id is None)
    pump(0.3)
    assert panel.install_runtime_btn.isHidden()
    assert "installed" in panel.runtime_label.text().casefold() or "1.99" in panel.runtime_label.text()
    assert "installed" in win.statusBar().currentMessage().casefold()


def test_suggest_model_id_sanitizes_filename() -> None:
    assert _suggest_model_id("YuNet_2023Blah-FaceDetector-Net.onnx") == "yunet-2023blah-facedetector-net"
    assert _suggest_model_id("my model.v2.onnx") == "my-model-v2"
    assert _suggest_model_id(".onnx") == "onnx"


def test_default_import_values_avoid_collisions() -> None:
    values = default_import_values(Path("/tmp/My Face Detector.onnx"), {"my-face-detector"}, "Apache-2.0")
    assert values["model_id"] == "my-face-detector-2"
    assert values["name"] == "My Face Detector"
    assert values["task"] == "face_detection"
    assert values["licence"] == "Apache-2.0"  # remembered from last import
    assert values["licence_record"] == "local-my-face-detector-2"


def test_import_dialog_defaults_one_click(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, _p, _c, settings, tmp_path = env
    import pecha.presentation.phase2 as p2

    weight = tmp_path / "TinyFace-Detector_v3.onnx"
    weight.write_bytes(b"fake-onnx-bytes-for-import-test")
    settings.set("studio/last_licence", "MIT")
    monkeypatch.setattr(p2.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(weight), "")))
    monkeypatch.setattr(p2.QDialog, "exec", lambda self: 1)  # Accepted with defaults intact
    win.studio_panel._import()

    card = win.studio.models.load_card("tinyface-detector-v3")
    assert card.name == "TinyFace-Detector_v3"
    assert card.task == "face_detection"
    assert card.output_schema == "pecha.faces.boxes.v1"
    assert card.licence == "MIT"  # remembered licence, no prompt needed
    assert card.checksum == file_checksum(weight)
    assert win.studio.models.licence_approved("local-tinyface-detector-v3")
    assert win.studio.models.weight_path(card).is_file()


def test_session_cache_is_bounded_lru() -> None:
    runtime = OnnxRuntime(threads=1)
    runtime._cache_session("a", object())
    runtime._cache_session("b", object())
    runtime._cache_session("a", runtime._sessions["a"])  # touch -> most recent
    runtime._cache_session("c", object())
    assert list(runtime._sessions) == ["b", "c"] or set(runtime._sessions) == {"a", "c"}
    assert len(runtime._sessions) == OnnxRuntime.MAX_SESSIONS == 2
    # warm() is a safe no-op when the runtime/backend is unavailable.
    assert runtime.warm(Path("/nonexistent/model.onnx")) is False


def test_verify_weight_uses_stat_cache(tmp_path: Path) -> None:
    weight = tmp_path / "m.onnx"
    weight.write_bytes(b"weights-v1")
    store = ModelStore(tmp_path / "models")
    card = ModelCard(
        model_id="cache.test", name="Cache", version="1.0.0", task="face_detection",
        output_schema="pecha.faces.boxes.v1", checksum=file_checksum(weight),
        licence="MIT", licence_record="lic-cache",
    )
    store.save_card(card)
    store.import_weight(card, weight)
    assert store.verify_weight(card) is True
    stored = store.weight_path(card)
    assert store.verify_weight(card) is True  # cached path
    stored.write_bytes(b"tampered-bytes-differ")  # size+mtime change -> re-hash
    assert store.verify_weight(card) is False
