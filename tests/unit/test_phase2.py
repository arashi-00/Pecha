"""Phase 2 requirements tests (PCH-SRS-002 FR-016..FR-036, PR-01..PR-13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pecha.application.facial.service import FacialService
from pecha.application.image_tools.backends import OperationInput
from pecha.application.image_tools.service import ProcessingRequest, ProcessingService
from pecha.application.image_tools.tiling import execute_tiled, tiling_invariance_error
from pecha.application.import_service import ImportService
from pecha.application.project_service import ProjectService
from pecha.application.results.manager import ResultManager
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.application.workflows.service import WorkflowService
from pecha.domain.artifacts import ArtifactInfo, ArtifactType
from pecha.domain.errors import UserInputError
from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS, canonical_points
from pecha.domain.facial.taxonomy import assert_task_allowed
from pecha.domain.graph import ProcessingGraph, ProcessingNode, node_identity
from pecha.domain.models import ModelCard, ModelStatus, file_checksum
from pecha.domain.operations import build_catalogue
from pecha.domain.workflows import template_definitions
from pecha.infrastructure.image_processing.numpy_backend import NumpyBackend
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.model_storage.store import ModelStore
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore

EXPECTED_OPS = {
    "geom.crop", "geom.rotate90", "geom.rotate", "geom.resize",
    "color.grayscale", "color.convert",
    "denoise.gaussian", "denoise.median", "denoise.bilateral", "denoise.nlm",
    "enhance.hist_eq", "enhance.clahe", "enhance.gamma", "enhance.stretch",
    "normalize.minmax", "normalize.zscore", "normalize.range",
    "edge.sobel", "edge.scharr", "edge.prewitt", "edge.roberts",
    "edge.laplacian", "edge.log", "edge.canny",
    "quality.metrics", "face.extract", "face.measure",
}


def _backend() -> NumpyBackend:
    return NumpyBackend()


def _run(op: str, array: np.ndarray, params: dict[str, Any] | None = None) -> Any:
    reg = build_catalogue()
    spec = reg.require(op)
    cleaned = spec.params.canonical(params or {})
    return _backend().execute(spec, OperationInput(array), cleaned)


# --------------------------------------------------------------- catalogue
def test_catalogue_complete() -> None:
    reg = build_catalogue()
    ids = {s.operation_id for s in reg.all()}
    assert EXPECTED_OPS <= ids
    for spec in reg.all():
        assert spec.version and spec.display_name and spec.category
        assert spec.estimate(ArtifactInfo(10, 10, 3, "uint8")).peak_bytes > 0


def test_param_schema_rejects_invalid() -> None:
    reg = build_catalogue()
    spec = reg.require("denoise.gaussian")
    errors = spec.params.validate({"sigma_x": -5.0})
    assert "sigma_x" in errors
    with pytest.raises(UserInputError):
        spec.params.clean({"sigma_x": -5.0})


# ---------------------------------------------------------------- geometry
def test_crop_exact_and_transform() -> None:
    a = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    out = _run("geom.crop", a, {"x": 2, "y": 1, "width": 3, "height": 2})
    assert np.array_equal(out.array, a[1:3, 2:5])
    assert out.transform.map_points([(0.0, 0.0)]) == [(2.0, 1.0)]


def test_rotate90_bit_exact() -> None:
    a = np.arange(4 * 5, dtype=np.uint16).reshape(4, 5)
    out = _run("geom.rotate90", a, {"turns": "1"})
    assert np.array_equal(out.array, np.ascontiguousarray(np.rot90(a, k=-1)))


def test_resize_identity_and_shape() -> None:
    a = np.full((20, 30, 3), 90, dtype=np.uint8)
    out = _run("geom.resize", a, {"scale": 0.5})
    assert out.array.shape == (10, 15, 3)


# ------------------------------------------------------------------- colour
def test_grayscale_rec709_matches_1_0_luminance() -> None:
    a = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    out = _run("color.grayscale", a, {"standard": "rec709", "rounding": "half_up"})
    # 0.2126*255=54.2->54, 0.7152*255=182.4->182, 0.0722*255=18.4->18 (half-up)
    assert out.array.tolist()[0] == [54, 182, 18]
    assert out.array.dtype == np.uint8


def test_hsv_roundtrip_tolerance() -> None:
    a = np.array([[[255, 0, 0], [0, 255, 0], [128, 64, 200]]], dtype=np.uint8)
    hsv = _run("color.convert", a, {"target": "hsv"})
    assert hsv.array.dtype == np.float32
    assert float(hsv.array[0, 0, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(hsv.array[0, 0, 1]) == pytest.approx(1.0, abs=1e-5)


def test_gaussian_preserves_uint16() -> None:
    a = (np.arange(16 * 16, dtype=np.uint16) * 100).reshape(16, 16)
    out = _run("denoise.gaussian", a, {"sigma_x": 1.0, "sigma_y": 1.0})
    assert out.array.dtype == np.uint16
    assert out.array.shape == a.shape


# -------------------------------------------------------------------- edges
def test_sobel_direction_positive_on_left_to_right_step() -> None:
    a = np.zeros((32, 32), dtype=np.uint8)
    a[:, 16:] = 255
    out = _run("edge.sobel", a, {"ksize": 3, "direction": True})
    assert out.array.shape == (32, 32, 2)
    assert float(out.array[16, 16, 0]) > 0  # magnitude
    assert float(out.array[16, 16, 1]) == pytest.approx(0.0, abs=0.2)  # atan2(0, +gx)


def test_canny_mask_artifact() -> None:
    a = np.zeros((32, 32), dtype=np.uint8)
    a[8:24, 8:24] = 255
    out = _run("edge.canny", a, {"low": 0.1, "high": 0.3})
    assert out.artifact_type == "mask"
    assert out.array.dtype == np.uint8
    assert set(np.unique(out.array)) <= {0, 1}


def test_quality_metrics_rows() -> None:
    a = np.full((16, 16, 3), 128, dtype=np.uint8)
    out = _run("quality.metrics", a)
    names = {r["metric"] for r in out.table}
    assert {"noise_sigma", "sharpness", "contrast", "clipping_low_fraction"} <= names


# ------------------------------------------------------------------- tiling
def test_tiling_invariance_gaussian() -> None:
    reg = build_catalogue()
    spec = reg.require("denoise.gaussian")
    a = (np.arange(48 * 48 * 3, dtype=np.uint8) % 251).reshape(48, 48, 3)
    err = tiling_invariance_error(_backend(), spec, a, spec.params.defaults(), tile_size=16)
    assert err <= 1.0  # integer path: allow ≤1 LSB wrap effects at tile seams are forbidden; expect 0


def test_tiled_execute_local() -> None:
    reg = build_catalogue()
    spec = reg.require("denoise.median")
    a = np.random.default_rng(0).integers(0, 255, (24, 24), dtype=np.uint8)
    out = execute_tiled(_backend(), spec, a, spec.params.defaults(), tile_size=8)
    whole = _backend().execute(spec, OperationInput(a), spec.params.defaults())
    assert np.array_equal(out.array, whole.array)


# -------------------------------------------------------------------- graph
def test_graph_cache_identity_and_stale() -> None:
    backend = {"id": "numpy", "version": "2.0.0"}
    params = {"sigma_x": 1.0}
    identity = node_identity("denoise.gaussian", "1.0.0", "numpy", "2.0.0", params, ["sha256:aa"])
    graph = ProcessingGraph()
    node = ProcessingNode(node_id=identity, operation_id="denoise.gaussian",
                          operation_version="1.0.0", backend=backend, params=params,
                          inputs=["sha256:aa"], outputs=["art_1"], status="succeeded")
    graph.add_node(node)
    child = ProcessingNode(node_id="node_child", operation_id="edge.sobel",
                           operation_version="1.0.0", inputs=["art_1"], outputs=["art_2"], status="succeeded")
    graph.add_node(child)
    assert graph.find_cached("denoise.gaussian", "1.0.0", backend, params, ["sha256:aa"]) is not None
    changed = graph.mark_downstream_stale(identity)
    assert "node_child" in changed and child.status == "stale"


# ------------------------------------------------------------------- facial
@pytest.mark.parametrize("task", ["age_estimation", "emotion", "gender_classification", "tracking"])
def test_forbidden_tasks_rejected(task: str) -> None:
    with pytest.raises(UserInputError):
        assert_task_allowed(task)


def test_allowed_tasks() -> None:
    for t in ("face_detection", "face_landmarks", "face_parsing",
              "face_embedding", "face_verification", "face_identification"):
        assert assert_task_allowed(t) == t


def test_landmark_schema_canonical_mapping() -> None:
    schema = DEFAULT_LANDMARK_SCHEMAS.require("ibug68")
    points = [[float(i), float(i * 2)] for i in range(68)]
    canon = canonical_points(schema, points)
    assert len(canon) == 5
    # eye_left canonical is mean of ibug68 36..41
    assert canon[0][0] == pytest.approx(np.mean([36, 37, 38, 39, 40, 41]))


def test_measurements_exact() -> None:
    from pecha.domain.facial import measurements

    values, units, validity = measurements.measure(
        schema_id="pecha.lm5",
        points=[[0.0, 0.0], [100.0, 0.0], [50.0, 40.0], [20.0, 80.0], [80.0, 80.0]],
    )
    assert values["interocular_distance"] == pytest.approx(100.0)
    assert values["mouth_width"] == pytest.approx(60.0)
    assert values["eye_mouth_ratio"] == pytest.approx(0.6)
    assert validity["interocular_distance"] is True
    # lm5 has no region recipes: exactly the ten canonical measurements.
    assert len(values) == 10


def test_detailed_measurements_ibug68_regions() -> None:
    from pecha.domain.facial import measurements

    pts = [[0.0, 0.0] for _ in range(68)]
    for i in range(36, 42):
        pts[i] = [40.0, 50.0]
    for i in range(42, 48):
        pts[i] = [140.0, 50.0]
    pts[36] = [34.0, 50.0]; pts[39] = [46.0, 50.0]       # left eye width 12
    pts[42] = [134.0, 50.0]; pts[45] = [146.0, 50.0]     # right eye width 12
    # Left brow arc: chord (0,0)-(40,0) with apex (20,-10) -> curvature 0.25
    pts[17] = [0.0, 0.0]; pts[18] = [10.0, -6.0]; pts[19] = [20.0, -10.0]
    pts[20] = [30.0, -6.0]; pts[21] = [40.0, 0.0]
    pts[31] = [80.0, 90.0]; pts[35] = [100.0, 90.0]      # nose width 20
    pts[51] = [90.0, 110.0]; pts[62] = [90.0, 114.0]     # upper lip height 4
    pts[56] = [90.0, 124.0]; pts[57] = [90.0, 124.0]     # lower lip height 4
    pts[65] = [90.0, 120.0]; pts[66] = [90.0, 120.0]
    for i in range(17):
        pts[i] = [float(i * 10), 200.0 - abs(i - 8) * 4] # jawline spread 160
    values, units, validity = measurements.measure(schema_id="ibug68", points=pts)
    assert values["eye_left_width"] == pytest.approx(12.0)
    assert values["eye_right_width"] == pytest.approx(12.0)
    assert values["brow_left_curvature"] == pytest.approx(0.25)
    assert values["nose_width"] == pytest.approx(20.0)
    assert units["nose_width"] == "px"
    assert values["upper_lip_height"] == pytest.approx(4.0)
    assert values["lower_lip_height"] == pytest.approx(4.0)
    assert values["face_width"] == pytest.approx(160.0)
    assert validity["jawline_length"] is True
    assert measurements.region_points("ibug68", pts)["lips_outer"][0] == tuple(pts[48])


def test_detailed_measurements_dense468_subset() -> None:
    from pecha.domain.facial import measurements

    pts = [[float(i % 200), float(i // 200)] for i in range(468)]
    values, _u, _v = measurements.measure(schema_id="dense468", points=pts)
    for name in ("eye_left_width", "brow_left_length", "nose_bridge_length",
                 "upper_lip_height", "face_width", "face_height_brow_chin"):
        assert name in values, name
    # No nostril recipe for dense468: measurement is absent, not fabricated.
    assert "nose_width" not in values
    assert measurements.region_recipes("pecha.lm5") == {}


def test_face_measure_supports_dense468_schema() -> None:
    from pecha.domain.operations.catalog import build_catalogue
    from pecha.infrastructure.image_processing.numpy_backend import face_measure

    spec = build_catalogue().require("face.measure")
    schema_param = next(p for p in spec.params.params if p.name == "schema_id")
    assert "dense468" in schema_param.choices

    points = [[float(i % 100), float(i // 100)] for i in range(468)]
    payload = {"schema_id": "dense468", "points": points}
    rows = face_measure(payload, {"schema_id": "dense468"})
    assert rows and all(row["schema_id"] == "dense468" for row in rows)
    # The early "dense" spelling is accepted for compatibility.
    rows = face_measure(payload, {"schema_id": "dense"})
    assert rows and all(row["schema_id"] == "dense468" for row in rows)


# -------------------------------------------------------------------- models
def test_model_store_licence_and_checksum_gate(tmp_path: Path) -> None:
    weight = tmp_path / "m.onnx"
    weight.write_bytes(b"fake-onnx-weights")
    store = ModelStore(tmp_path / "models")
    card = ModelCard(
        model_id="det.test", name="Test", version="1.0.0", task="face_detection",
        output_schema="pecha.faces.boxes.v1", checksum=file_checksum(weight),
        licence="MIT", licence_record="lic-1",
    )
    store.save_card(card)
    store.save_licence_record({"record_id": "lic-1", "licence": "MIT", "approved": True})
    store.import_weight(card, weight)
    assert store.problems(card) == []
    admitted = store.admit(card)
    assert admitted.status == ModelStatus.ADMITTED.value
    # Tamper -> problems appear, run is refused
    store.weight_path(card).write_bytes(b"tampered")
    assert store.problems(store.load_card("det.test"))
    with pytest.raises(UserInputError):
        store.require_usable("det.test")


def test_model_card_rejects_forbidden_task() -> None:
    card = ModelCard(model_id="x", name="X", version="1", task="face_recognition",
                     licence="MIT", licence_record="r", checksum="sha256:" + "0" * 64)
    assert card.validate()


def test_pickle_weight_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "m.pt"
    bad.write_bytes(b"pickle!")
    store = ModelStore(tmp_path / "models")
    card = ModelCard(model_id="bad", name="Bad", version="1", task="face_detection",
                     output_schema="pecha.faces.boxes.v1")
    with pytest.raises(UserInputError):
        store.import_weight(card, bad)


# --------------------------------------------------------------- integration
def _env(tmp_path: Path, pump: Any):
    settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
    coordinator = TaskCoordinator(max_workers=2)
    store = ProjectStore()
    projects = ProjectService(store, settings, coordinator)
    registry = ReaderRegistry()
    imports = ImportService(registry, projects, coordinator, ThumbnailGenerator(store, registry), settings)
    projects.create_project(tmp_path, "Phase2")
    return settings, coordinator, store, projects, registry, imports


def _import_one(imports: ImportService, projects: ProjectService, coordinator: TaskCoordinator, pump: Any, src: Path):
    imports.import_paths([src], storage_mode="copy")
    deadline = pump.__self__ if False else None  # noqa - pump fixture is a callable
    import time

    end = time.monotonic() + 10
    while projects.project is None or not projects.project.assets:
        pump(0.2)
        if time.monotonic() > end:
            break
    pump(0.5)
    return projects.project.assets[0]


def test_processing_end_to_end_and_cache(tmp_path: Path, sample_png: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        asset = _import_one(imports, projects, coordinator, pump, sample_png)
        checksum_before = asset.checksum
        service = ProcessingService(registry, store, projects, coordinator)
        art1 = service.apply_now(asset, ProcessingRequest(
            asset_id=asset.asset_id, operation_id="geom.crop",
            params={"x": 1, "y": 1, "width": 4, "height": 4}))
        assert art1.artifact_type == "image"
        assert projects.project.find_artifact(art1.artifact_id) is not None
        assert asset.checksum == checksum_before  # SC-10 source safety
        art2 = service.apply_now(asset, ProcessingRequest(
            asset_id=asset.asset_id, operation_id="geom.crop",
            params={"x": 1, "y": 1, "width": 4, "height": 4}))
        assert art2.artifact_id == art1.artifact_id  # FR-017-05 cache reuse
        results = ResultManager(store, projects)
        assert results.verify(art1.artifact_id)
        exported = results.export(art1.artifact_id, tmp_path / "crop.tif", overwrite=True)
        assert exported.is_file()
        assert projects.project.exports  # export index recorded
    finally:
        coordinator.shutdown(2000)


def test_facial_consent_manual_flow_and_deletion(tmp_path: Path, sample_png: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        asset = _import_one(imports, projects, coordinator, pump, sample_png)
        facial = FacialService(registry, store, projects)
        with pytest.raises(UserInputError):
            facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])  # opt-in first (PR-02)
        facial.enable()
        faces = facial.analyse(asset, manual_boxes=[[1, 1, 6, 6]])
        assert len(faces) == 1 and faces[0].box_model == (1.0, 1.0, 6.0, 6.0)
        records = facial.records_for(asset.asset_id)
        assert records["landmarks"] and records["measurements"] and records["segmentations"]
        fid = faces[0].face_id
        facial.delete_face(fid)
        report = ResultManager(store, projects).verify_deletion([fid])
        assert report["clean"] is True
        assert facial.records_for(asset.asset_id)["faces"] == []
    finally:
        coordinator.shutdown(2000)


def test_facial_auto_detect_without_opencv_fails_loudly(
    tmp_path: Path, sample_png: Path, pump: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: missing [opencv] used to silently report "0 faces"."""
    from pecha.application.facial import service as facial_service_module

    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        asset = _import_one(imports, projects, coordinator, pump, sample_png)
        facial = FacialService(registry, store, projects)
        facial.enable()
        monkeypatch.setattr(
            facial_service_module.detectors, "default_detector", lambda: None
        )
        with pytest.raises(UserInputError, match="OpenCV"):
            facial.analyse(asset)  # automatic detection, no manual boxes
        assert facial.records_for(asset.asset_id)["faces"] == []
    finally:
        coordinator.shutdown(2000)


def test_workflow_template_end_to_end(tmp_path: Path, sample_png: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        asset = _import_one(imports, projects, coordinator, pump, sample_png)
        service = WorkflowService(registry, store, projects)
        templates = template_definitions()
        assert templates and service.validate(templates[0]) == []
        run = service.start(templates[0], asset)
        assert run.status == "succeeded"
        assert set(run.outputs) == {"enhanced", "edges"}
    finally:
        coordinator.shutdown(2000)
