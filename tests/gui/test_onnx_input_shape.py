"""Fixed-input-size ONNX models must work without manual card editing.

Regression for: "Got 400 Expected: 480 / Got: 300 Expected: 640" — the card
had no input dimensions, so Pecha fed the image size to a fixed-size model.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.ml_studio.service import (
    _choose_detection_outputs,
    _detection_boxes_px,
    _effective_input_size,
    _is_nhwc,
    _nearest_resize_labels,
    _nms,
    _scale_outputs,
)
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.models import ModelCard, file_checksum
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime, SessionResult
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.main_window import MainWindow
from pecha.presentation.theme import ThemeManager


def _card(width: int = 0, height: int = 0, channels: int = 3) -> ModelCard:
    return ModelCard(
        model_id="t", name="T", version="1", task="face_detection",
        input_width=width, input_height=height, input_channels=channels,
    )


def test_effective_size_prefers_model_static_dims() -> None:
    # The reported failure: image 300x400, model fixed at 640x480, card empty.
    assert _effective_input_size(_card(), [1, 3, 480, 640], (400, 300, 3)) == (640, 480, 3)


def test_effective_size_falls_back_card_then_image() -> None:
    assert _effective_input_size(_card(320, 240), [None, 3, None, None], (400, 300, 3)) == (320, 240, 3)
    assert _effective_input_size(_card(), [None, None, None, None], (400, 300, 3)) == (300, 400, 3)
    assert _effective_input_size(_card(), None, (400, 300, 3)) == (300, 400, 3)


def test_effective_size_model_channel_wins() -> None:
    assert _effective_input_size(_card(channels=3), [1, 1, 224, 224], (400, 300, 3)) == (224, 224, 1)


def test_nhwc_detection() -> None:
    assert _is_nhwc([1, 480, 640, 3]) is True
    assert _is_nhwc([1, 3, 480, 640]) is False
    assert _is_nhwc(None) is False


def test_runtime_input_shape_from_session() -> None:
    runtime = OnnxRuntime(threads=1)
    fake_input = SimpleNamespace(name="input", shape=[1, 3, 480, 640])
    fake_session = SimpleNamespace(get_inputs=lambda: [fake_input])
    runtime._cache_session("fake-path", fake_session)
    # available uses real onnxruntime import; input_shape must still read cache.
    shape = runtime.input_shape(Path("fake-path")) if runtime.available else runtime._sessions["fake-path"].get_inputs()[0].shape
    assert list(shape) == [1, 3, 480, 640]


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
    projects.create_project(tmp_path, "Shapes")
    imports.import_paths([sample_png], storage_mode="copy")
    pump(5.0, lambda: not coordinator.active_tasks())
    pump(0.3)
    yield win, projects, coordinator, tmp_path
    win.close()
    coordinator.shutdown(2000)


def _import_dummy(win: Any, tmp_path: Path, model_id: str, monkeypatch: pytest.MonkeyPatch) -> ModelCard:
    weight = tmp_path / f"{model_id}.onnx"
    weight.write_bytes(b"dummy-onnx-for-shape-test")
    monkeypatch.setattr(win.studio.runtime, "input_shape", lambda path: [1, 3, 480, 640])
    win.studio.approve_licence(f"local-{model_id}", licence="MIT")
    return win.studio.import_model(weight, {
        "model_id": model_id, "name": model_id, "version": "1.0.0",
        "task": "face_detection", "runtime": "onnxruntime",
        "output_schema": "pecha.faces.boxes.v1", "checksum": file_checksum(weight),
        "licence": "MIT", "licence_record": f"local-{model_id}", "source": str(weight),
    })


def test_import_autofills_input_dimensions(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, _p, _c, tmp_path = env
    card = _import_dummy(win, tmp_path, "shape.probe", monkeypatch)
    assert (card.input_width, card.input_height, card.input_channels) == (640, 480, 3)


def test_infer_feeds_model_declared_size(env: Any, monkeypatch: pytest.MonkeyPatch, pump: Any) -> None:
    win, projects, _c, tmp_path = env
    card = _import_dummy(win, tmp_path, "shape.infer", monkeypatch)
    win.studio.admit(card.model_id)
    asset = projects.project.assets[0]  # 10x12 sample image

    captured: dict[str, Any] = {}

    def fake_run(path: Any, feeds: dict[str, np.ndarray], **kwargs: Any) -> SessionResult:
        captured["shape"] = next(iter(feeds.values())).shape
        return SessionResult(
            outputs={"out": np.zeros((0, 5), dtype=np.float32)},
            providers=("CPUExecutionProvider",), duration_ms=1.0,
        )

    monkeypatch.setattr(win.studio.runtime, "input_shape", lambda path: [1, 3, 480, 640])
    monkeypatch.setattr(win.studio.runtime, "input_names", lambda path: ["input"])
    monkeypatch.setattr(win.studio.runtime, "run", fake_run)
    _run_id, artifact = win.studio.infer(asset, card.model_id)
    assert captured["shape"] == (1, 3, 480, 640)
    assert artifact.artifact_type == "geometry"


def test_infer_face_embedding_writes_model_output_artifact(
    env: Any, monkeypatch: pytest.MonkeyPatch, pump: Any
) -> None:
    """Regression: embedding artifacts must be written with payload=, not
    geometry= ("model outputs need a typed payload")."""
    win, projects, _c, tmp_path = env
    win.facial.enable()
    weight = tmp_path / "emb.onnx"
    weight.write_bytes(b"dummy-arcface")
    monkeypatch.setattr(win.studio.runtime, "input_shape", lambda path: ["unk", 112, 112, 3])
    win.studio.approve_licence("local-emb.test", licence="MIT")
    card = win.studio.import_model(weight, {
        "model_id": "emb.test", "name": "emb.test", "version": "1.0.0",
        "task": "face_embedding", "runtime": "onnxruntime",
        "output_schema": "pecha.face.embedding.v1", "checksum": file_checksum(weight),
        "licence": "MIT", "licence_record": "local-emb.test", "source": str(weight),
    })
    win.studio.admit(card.model_id)
    asset = projects.project.assets[0]

    def fake_run(path: Any, feeds: dict[str, np.ndarray], **kwargs: Any) -> SessionResult:
        assert next(iter(feeds.values())).shape == (1, 112, 112, 3)  # NHWC aligned crop
        return SessionResult(
            outputs={"embedding": np.ones((1, 512), dtype=np.float32)},
            providers=("CPUExecutionProvider",), duration_ms=1.0,
        )

    monkeypatch.setattr(win.studio.runtime, "input_names", lambda path: ["input"])
    monkeypatch.setattr(win.studio.runtime, "run", fake_run)
    _run_id, artifact = win.studio.infer(asset, card.model_id)
    assert artifact.artifact_type == "model_output"
    payload = win.results.load(artifact.artifact_id)
    assert payload["embedding_dim"] == 512
    assert payload["model_id"] == "emb.test"
    assert len(payload["embedding_preview"]) == 16
    assert payload["embedding_preview"][0] == pytest.approx(0.044194, abs=1e-6)
    assert payload["embedding_stats"]["norm"] == pytest.approx(1.0, abs=1e-5)
    assert payload["points_role"] == "alignment_landmarks"
    assert len(payload["points"]) == 5
    # The vector itself is never persisted in the artifact payload.
    assert "embedding" not in payload
    # The stored alignment points are drawable via the overlay builder.
    from pecha.presentation.phase2 import _overlay_payload_from_result

    overlay = _overlay_payload_from_result(payload)
    assert overlay is not None
    assert len(overlay["landmarks"][0]["points"]) == 5


def test_scale_detection_boxes_from_input_frame() -> None:
    # Model input 640x480, image 300x400: boxes come back in input pixels.
    out = _scale_outputs(
        "face_detection", {"boxes": np.array([[64.0, 48.0, 64.0, 48.0, 0.9]])},
        640, 480, 300, 400,
    )
    assert out["boxes"][0, :4].tolist() == pytest.approx([30.0, 40.0, 30.0, 40.0])


def test_scale_detection_normalised_boxes() -> None:
    out = _scale_outputs(
        "face_detection", {"boxes": np.array([[0.5, 0.5, 0.25, 0.25]])},
        640, 480, 300, 400,
    )
    assert out["boxes"][0].tolist() == pytest.approx([150.0, 200.0, 75.0, 100.0])


def test_scale_landmarks_from_input_frame() -> None:
    points = np.array([[[320.0, 240.0], [160.0, 120.0]]], dtype=np.float64)
    out = _scale_outputs("face_landmarks", {"points": points}, 640, 480, 300, 400)
    assert out["points"].shape == points.shape
    assert out["points"][0, 0].tolist() == pytest.approx([150.0, 200.0])


def test_scale_outputs_noop_when_same_size_or_unknown_task() -> None:
    boxes = {"boxes": np.array([[1.0, 2.0, 3.0, 4.0]])}
    assert _scale_outputs("face_detection", boxes, 300, 400, 300, 400) is boxes
    assert _scale_outputs("face_parsing", boxes, 640, 480, 300, 400) is boxes


def test_nearest_resize_labels_preserves_classes() -> None:
    labels = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    resized = _nearest_resize_labels(labels, 4, 4)
    assert resized.shape == (4, 4)
    assert set(np.unique(resized)) == {0, 1, 2, 3}
    assert resized[0, 0] == 0 and resized[-1, -1] == 3


def test_infer_stores_boxes_in_image_coordinates(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, projects, _c, tmp_path = env
    card = _import_dummy(win, tmp_path, "shape.scale", monkeypatch)
    win.studio.admit(card.model_id)
    asset = projects.project.assets[0]  # 12x10 sample image (HxW)

    def fake_run(path: Any, feeds: dict[str, np.ndarray], **kwargs: Any) -> SessionResult:
        # A box in the 640x480 model frame, near its top-left quarter.
        return SessionResult(
            outputs={"boxes": np.array([[64.0, 48.0, 64.0, 48.0, 0.9]], dtype=np.float32)},
            providers=("CPUExecutionProvider",), duration_ms=1.0,
        )

    monkeypatch.setattr(win.studio.runtime, "input_shape", lambda path: [1, 3, 480, 640])
    monkeypatch.setattr(win.studio.runtime, "input_names", lambda path: ["input"])
    monkeypatch.setattr(win.studio.runtime, "run", fake_run)
    _run_id, artifact = win.studio.infer(asset, card.model_id)
    geometry = win.studio.store.artifact_store().read(artifact)
    box = geometry["faces"][0]["box"]
    assert box[0] == pytest.approx(10.0 * 64 / 640)   # image width 10
    assert box[1] == pytest.approx(12.0 * 48 / 480)   # image height 12


def test_choose_detection_outputs_scores_before_boxes() -> None:
    # version-RFB-640: scores is output 0, boxes is output 1.
    outputs = {
        "scores": np.array([[[0.9, 0.1], [0.2, 0.8]]], dtype=np.float32),
        "boxes": np.array([[[0, 0, 0.5, 0.5], [0.5, 0.5, 1, 1]]], dtype=np.float32),
    }
    boxes, scores, kind = _choose_detection_outputs(outputs)
    assert kind == "corners"
    assert boxes.shape == (2, 4)
    assert scores.tolist() == pytest.approx([0.1, 0.8])


def test_choose_detection_outputs_combined_and_single_boxes() -> None:
    combined = {"out": np.zeros((3, 6), dtype=np.float32)}
    boxes, scores, kind = _choose_detection_outputs(combined)
    assert (boxes.shape, scores.shape, kind) == ((3, 4), (3,), "combined")
    only_boxes = {"boxes": np.zeros((1, 3, 4), dtype=np.float32)}
    boxes, scores, kind = _choose_detection_outputs(only_boxes)
    assert (boxes.shape, scores, kind) == ((3, 4), None, "boxes")


def test_choose_detection_outputs_rejects_mismatched_counts() -> None:
    from pecha.domain.errors import UserInputError

    with pytest.raises(UserInputError, match="different detection counts"):
        _choose_detection_outputs({
            "scores": np.zeros((1, 4, 2), dtype=np.float32),
            "boxes": np.zeros((1, 5, 4), dtype=np.float32),
        })


def test_nms_suppresses_overlapping_boxes() -> None:
    boxes = np.array([
        [10, 10, 20, 20],
        [11, 11, 20, 20],   # heavy overlap with the first
        [100, 100, 20, 20], # separate
    ], dtype=np.float64)
    scores = np.array([0.9, 0.8, 0.7])
    keep = _nms(boxes, scores, 0.3)
    assert keep.tolist() == [0, 2]


def test_detection_corners_map_to_original_pixels() -> None:
    boxes = np.array([[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75]])
    px = _detection_boxes_px(boxes, "corners", 640, 480, 300, 400)
    assert px[0].tolist() == pytest.approx([0.0, 0.0, 150.0, 200.0])
    assert px[1][:2].tolist() == pytest.approx([75.0, 100.0])


def test_infer_decodes_scores_plus_boxes_and_filters(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, projects, _c, tmp_path = env
    card = _import_dummy(win, tmp_path, "shape.rfb", monkeypatch)
    win.studio.admit(card.model_id)
    asset = projects.project.assets[0]

    def fake_run(path: Any, feeds: dict[str, np.ndarray], **kwargs: Any) -> SessionResult:
        return SessionResult(
            outputs={
                "scores": np.array([[[0.1, 0.9], [0.9, 0.1]]], dtype=np.float32),
                "boxes": np.array([[[0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.2, 0.2]]], dtype=np.float32),
            },
            providers=("CPUExecutionProvider",), duration_ms=1.0,
        )

    monkeypatch.setattr(win.studio.runtime, "input_shape", lambda path: [1, 3, 480, 640])
    monkeypatch.setattr(win.studio.runtime, "input_names", lambda path: ["input"])
    monkeypatch.setattr(win.studio.runtime, "run", fake_run)
    _run_id, artifact = win.studio.infer(asset, card.model_id)
    geometry = win.studio.store.artifact_store().read(artifact)
    assert len(geometry["faces"]) == 1
    assert geometry["faces"][0]["box"] == pytest.approx([0.0, 0.0, 5.0, 6.0])
    assert geometry["faces"][0]["score"] == pytest.approx(0.9)


def test_infer_rejects_unknown_detection_shapes(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    win, projects, _c, tmp_path = env
    card = _import_dummy(win, tmp_path, "shape.bad", monkeypatch)
    win.studio.admit(card.model_id)
    asset = projects.project.assets[0]

    def fake_run(path: Any, feeds: dict[str, np.ndarray], **kwargs: Any) -> SessionResult:
        return SessionResult(
            outputs={"weird": np.zeros((1, 7, 3), dtype=np.float32)},
            providers=("CPUExecutionProvider",), duration_ms=1.0,
        )

    monkeypatch.setattr(win.studio.runtime, "input_shape", lambda path: [1, 3, 480, 640])
    monkeypatch.setattr(win.studio.runtime, "input_names", lambda path: ["input"])
    monkeypatch.setattr(win.studio.runtime, "run", fake_run)
    from pecha.domain.errors import UserInputError

    with pytest.raises(UserInputError, match="Unexpected detection output shape"):
        win.studio.infer(asset, card.model_id)
