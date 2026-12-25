"""Biometric recognition tests: matching, encrypted gallery, service e2e.

Uses a deterministic stub embedder (content-hash-seeded vectors) — no model
weights needed. The real ArcFace plumbing is covered by embedder/alignment
unit tests below with shape/finiteness assertions on synthetic input.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pecha.application.biometrics.service import BiometricService
from pecha.application.facial.service import FacialService
from pecha.application.import_service import ImportService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.biometric.matching import (
    cosine_similarity,
    identify,
    verify_embeddings,
)
from pecha.domain.errors import UserInputError
from pecha.domain.facial.taxonomy import TASK_TAXONOMY, assert_task_allowed
from pecha.infrastructure.biometric import crypto
from pecha.infrastructure.biometric.alignment import ARCFACE_DST_112, align_face
from pecha.infrastructure.biometric.gallery_store import GalleryStore
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore

PASSPHRASE = "correct horse battery staple"


# --------------------------------------------------------------------- taxonomy
def test_recognition_tasks_allowed() -> None:
    for task in ("face_embedding", "face_verification", "face_identification"):
        assert assert_task_allowed(task) == task
        assert task in TASK_TAXONOMY


@pytest.mark.parametrize(
    "task",
    ["age_estimation", "gender_classification", "ethnicity", "emotion", "health", "tracking"],
)
def test_attribute_tasks_still_forbidden(task: str) -> None:
    with pytest.raises(UserInputError):
        assert_task_allowed(task)


# --------------------------------------------------------------------- matching
def test_cosine_and_verify() -> None:
    assert cosine_similarity([1.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert verify_embeddings([1.0, 0.0], [1.0, 0.0]).decision == "match"
    assert verify_embeddings([1.0, 0.0], [0.0, 1.0]).decision == "no_match"
    with pytest.raises(UserInputError):
        cosine_similarity([1.0, 0.0], [1.0])
    with pytest.raises(UserInputError):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])


def test_identify_ranks_and_filters() -> None:
    gallery = [
        ("person_bob", "Bob", "t2", [0.0, 1.0]),
        ("person_alice", "Alice", "t1", [0.9, 0.1]),
        ("person_alice", "Alice", "t1b", [1.0, 0.0]),
    ]
    result = identify([1.0, 0.0], gallery, threshold=0.4, top_k=5)
    assert [c.display_name for c in result] == ["Alice"]
    assert result[0].score == pytest.approx(1.0)
    with pytest.raises(UserInputError):
        identify([1.0, 0.0], gallery, threshold=1.5)


# ----------------------------------------------------------------------- crypto
def test_gallery_crypto_roundtrip_and_tamper() -> None:
    env = crypto.encrypt_gallery(
        crypto.dumps_vectors({"tmpl_a": [0.1, -0.2, 0.3]}), PASSPHRASE, iterations=1000
    )
    assert crypto.loads_vectors(crypto.decrypt_gallery(env, PASSPHRASE)) == {
        "tmpl_a": [0.1, -0.2, 0.3]
    }
    with pytest.raises(UserInputError):
        crypto.decrypt_gallery(env, "wrong passphrase")
    tampered = {**env, "ciphertext": env["ciphertext"][:-4] + "AAAA"}
    with pytest.raises(UserInputError):
        crypto.decrypt_gallery(tampered, PASSPHRASE)


def test_gallery_store_encrypts_at_rest(tmp_path: Path) -> None:
    store = GalleryStore(tmp_path)
    vectors = {"tmpl_secret": [0.123456789, -0.987654321]}
    store.save(PASSPHRASE, vectors)
    raw = store.path.read_bytes()
    assert b"tmpl_secret" not in raw
    assert b"0.123456789" not in raw
    assert store.load(PASSPHRASE) == vectors
    with pytest.raises(UserInputError):
        store.load("nope nope nope")


# -------------------------------------------------------------------- alignment
def test_alignment_identity_and_degenerate() -> None:
    rng = np.random.default_rng(7)
    img = (rng.random((112, 112, 3)) * 255).astype(np.uint8)
    aligned = align_face(img, ARCFACE_DST_112)
    assert aligned.shape == (112, 112, 3)
    assert float(abs(aligned - img).mean()) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(UserInputError):
        align_face(img, [[5.0, 5.0]] * 5)  # degenerate: zero spread


def test_typed_embedding_validation() -> None:
    from pecha.infrastructure.model_adapters.typed import (
        EMBEDDING_V1,
        embedding_from_array,
        validate_output_schema,
    )

    validate_output_schema("face_embedding", EMBEDDING_V1)
    with pytest.raises(UserInputError):
        validate_output_schema("face_embedding", "pecha.faces.boxes.v1")
    with pytest.raises(UserInputError):
        embedding_from_array(np.array([np.nan, 1.0]))
    assert embedding_from_array(np.array([[0.5, -0.5]])) == [0.5, -0.5]


def test_arcface_embedder_transposes_for_nchw_models(tmp_path: Path) -> None:
    from pecha.infrastructure.biometric.embedder import ArcFaceEmbedder
    from pecha.infrastructure.ml_runtime.onnx_runtime import SessionResult

    captured: dict[str, Any] = {}

    class FakeRuntime:
        def __init__(self, shape: list[Any]) -> None:
            self._shape = shape

        def input_shape(self, _path: Any) -> list[Any]:
            return self._shape

        def input_names(self, _path: Any) -> list[str]:
            return ["input"]

        def run(self, _path: Any, feeds: dict[str, np.ndarray]) -> SessionResult:
            captured["shape"] = next(iter(feeds.values())).shape
            return SessionResult(
                outputs={"emb": np.ones((1, 4), dtype=np.float32)},
                providers=("CPUExecutionProvider",), duration_ms=1.0,
            )

    img = np.zeros((112, 112, 3), dtype=np.uint8)
    lm5 = [[22.0, 40.0], [90.0, 40.0], [56.0, 68.0], [38.0, 92.0], [74.0, 92.0]]
    weights = tmp_path / "m.onnx"
    weights.write_bytes(b"fake")
    ArcFaceEmbedder(weights, runtime=FakeRuntime([1, 3, 112, 112])).embed(img, lm5)  # type: ignore[arg-type]
    assert captured["shape"] == (1, 3, 112, 112)
    ArcFaceEmbedder(weights, runtime=FakeRuntime(["unk", 112, 112, 3])).embed(img, lm5)  # type: ignore[arg-type]
    assert captured["shape"] == (1, 112, 112, 3)


# ----------------------------------------------------------------------- service
class StubEmbedder:
    """Content-addressed stub: same image -> identical vector, else ~orthogonal."""

    model_id = "stub.arcface"
    model_checksum = "sha256:" + "0" * 64

    def embed(self, image: np.ndarray, lm5_points: Any) -> np.ndarray:
        digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(64)
        return vec / float(np.linalg.norm(vec))


def _write_png(path: Path, offset: int) -> Path:
    from PIL import Image

    array = (np.arange(16 * 16 * 3, dtype=np.uint16).reshape(16, 16, 3) % 251 + offset).astype(
        np.uint8
    )
    Image.fromarray(array).save(path)
    return path


def _env(tmp_path: Path, pump: Any) -> Any:
    settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
    coordinator = TaskCoordinator(max_workers=2)
    store = ProjectStore()
    projects = ProjectService(store, settings, coordinator)
    registry = ReaderRegistry()
    imports = ImportService(
        registry, projects, coordinator, ThumbnailGenerator(store, registry), settings
    )
    projects.create_project(tmp_path, "Biometrics")
    return settings, coordinator, store, projects, registry, imports


def _import_and_face(imports: Any, projects: Any, pump: Any, facial: FacialService, src: Path) -> str:
    imports.import_paths([src], storage_mode="copy")
    pump(0.5)
    asset = [a for a in projects.project.assets if a.filename == src.name][0]
    faces = facial.analyse(asset, manual_boxes=[[1, 1, 8, 8]])
    assert len(faces) == 1
    return faces[0].face_id


def test_biometric_service_end_to_end(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        biometrics = BiometricService(registry, store, projects, embedder=StubEmbedder())
        facial.enable()  # geometry consent needed to create faces at all
        face_a = _import_and_face(
            imports, projects, pump, facial, _write_png(tmp_path / "a.png", 0)
        )
        face_b = _import_and_face(
            imports, projects, pump, facial, _write_png(tmp_path / "b.png", 137)
        )

        # Gates: consent first, then unlock. (Faces above needed consent for
        # geometry; disable it again to prove the biometric gate is separate.)
        facial.enable()
        face_a2 = face_a  # faces were created under consent above via analyse
        facial.disable()
        with pytest.raises(UserInputError, match="consent"):
            biometrics.enroll_person("Alice", face_a2)
        facial.enable()
        with pytest.raises(UserInputError, match="locked"):
            biometrics.enroll_person("Alice", face_a)
        biometrics.unlock(PASSPHRASE)

        template = biometrics.enroll_person("Alice", face_a)
        assert template.person_id
        assert biometrics.list_persons()[0]["templates"] == 1

        project = projects.project
        record = project.biometric_templates[0]
        assert record.to_dict()["vector_storage"] == "encrypted_gallery_only"
        gallery = GalleryStore(store.root)
        assert gallery.exists
        assert set(gallery.load(PASSPHRASE)) == {template.template_id}
        assert template.template_id.encode() not in gallery.path.read_bytes()

        # 1:1 — same person photo matches herself; other person does not.
        assert biometrics.verify_face_against_person(face_a, template.person_id).decision == "match"
        other = biometrics.verify_face_against_person(face_b, template.person_id)
        assert other.decision == "no_match"
        assert biometrics.verify_faces(face_a, face_a).decision == "match"

        # 1:N — probe finds Alice.
        candidates = biometrics.identify_face(face_a)
        assert candidates and candidates[0].person_id == template.person_id

        # Wrong passphrase cannot unlock a populated gallery.
        biometrics.lock()
        with pytest.raises(UserInputError):
            biometrics.unlock("definitely wrong passphrase")
        biometrics.unlock(PASSPHRASE)

        # Deleting the person removes metadata and (while unlocked) vectors.
        counts = biometrics.delete_person(template.person_id)
        assert counts == {"persons": 1, "templates": 1}
        assert projects.project.persons == []
        assert gallery.load(PASSPHRASE) == {}
    finally:
        coordinator.shutdown(2000)


def test_face_deletion_cascades_to_templates(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        biometrics = BiometricService(registry, store, projects, embedder=StubEmbedder())
        facial.enable()
        face_id = _import_and_face(
            imports, projects, pump, facial, _write_png(tmp_path / "c.png", 42)
        )
        biometrics.unlock(PASSPHRASE)
        template = biometrics.enroll_person("Carol", face_id)

        # Lock, then delete the underlying face: template metadata cascades,
        # and the orphaned vector is purged on the next unlock.
        biometrics.lock()
        facial.delete_face(face_id)
        assert projects.project.biometric_templates == []
        biometrics.unlock(PASSPHRASE)
        assert GalleryStore(store.root).load(PASSPHRASE) == {}
        assert template.template_id not in GalleryStore(store.root).load(PASSPHRASE)
        # Person profile remains but now has no templates.
        assert biometrics.list_persons()[0]["templates"] == 0
    finally:
        coordinator.shutdown(2000)


def test_model_card_embedding_admission(tmp_path: Path, pump: Any) -> None:
    """ArcFace-style cards validate/admit under face_embedding; attributes don't."""
    from pecha.domain.models import ModelCard

    card = ModelCard(
        model_id="arcface-test",
        name="ArcFace Test",
        version="1",
        task="face_embedding",
        output_schema="pecha.face.embedding.v1",
        checksum="sha256:" + "a" * 64,
        licence="MIT",
        licence_record="lic-test",
    )
    assert card.validate() == []
    bad = ModelCard(
        model_id="age-test",
        name="Age",
        version="1",
        task="age_estimation",
        output_schema="pecha.face.embedding.v1",
        checksum="sha256:" + "a" * 64,
        licence="MIT",
        licence_record="lic-test",
    )
    assert any("taxonomy" in p for p in bad.validate())


# ------------------------------------------------------------ matching test sets
class StubDetector:
    """Returns one whole-image face box (or none), for deterministic tests."""

    detector_id = "test.stub"
    version = "1"

    def __init__(self, boxes: bool = True) -> None:
        self.boxes = boxes

    def detect(self, array: np.ndarray) -> list[Any]:
        from pecha.infrastructure.facial.detector import FaceCandidate

        if not self.boxes:
            return []
        h, w = array.shape[:2]
        return [FaceCandidate((0.0, 0.0, float(w), float(h)), 0.99, self.detector_id, self.version)]


def test_import_test_set_copies_separately_and_skips_junk(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        facial.enable()
        biometrics = BiometricService(registry, store, projects, embedder=StubEmbedder())
        folder = tmp_path / "incoming"
        folder.mkdir()
        _write_png(folder / "one.png", 3)
        _write_png(folder / "two.png", 9)
        (folder / "notes.txt").write_text("not an image", encoding="utf-8")

        test_set = biometrics.import_test_set("Field photos", [folder])
        assert len(test_set.images) == 2
        assert len(test_set.warnings) == 1 and "notes.txt" in test_set.warnings[0]
        # Separate from the library: no assets were created.
        assert projects.project.assets == []
        for image in test_set.images:
            copied = store.root / image.project_path
            assert copied.is_file()
            assert copied.is_relative_to(store.root / "biometric" / "testsets")
        listed = biometrics.list_test_sets()
        assert listed[0]["image_count"] == 2
    finally:
        coordinator.shutdown(2000)


def test_run_matching_person_reference_persists_results(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        facial.enable()
        biometrics = BiometricService(
            registry, store, projects, embedder=StubEmbedder(), detector=StubDetector()
        )
        same_src = _write_png(tmp_path / "alice.png", 0)
        face_a = _import_and_face(imports, projects, pump, facial, same_src)
        biometrics.unlock(PASSPHRASE)
        person = biometrics.enroll_person("Alice", face_a)

        folder = tmp_path / "probe"
        folder.mkdir()
        _write_png(folder / "alice_again.png", 0)  # identical pixels to enrolment photo
        _write_png(folder / "someone_else.png", 137)
        test_set = biometrics.import_test_set("Probes", [folder])

        run = biometrics.run_matching(test_set.test_set_id, person_id=person.person_id)
        by_name = {r.filename: r for r in run.results}
        assert by_name["alice_again.png"].status == "matched"
        assert by_name["alice_again.png"].score == pytest.approx(1.0)
        assert by_name["someone_else.png"].score < 1.0
        assert by_name["someone_else.png"].status == (
            "matched" if by_name["someone_else.png"].score >= run.threshold else "no_match"
        )
        assert by_name["alice_again.png"].face_count == 1
        assert by_name["alice_again.png"].auxiliary["detector"] == "test.stub"
        assert "interocular_distance_px" in by_name["alice_again.png"].auxiliary

        # Persisted: manifest metadata + JSON report, scores only (no vectors).
        assert projects.project.find_match_run(run.run_id) is not None
        report = store.root / "biometric" / "runs" / f"{run.run_id}.json"
        assert report.is_file()
        payload = json.loads(report.read_text(encoding="utf-8"))
        assert payload["summary"]["matched"] >= 1
        assert "embedding" not in json.dumps(payload).replace("embedding_dim", "")
    finally:
        coordinator.shutdown(2000)


def test_run_matching_face_reference_and_no_face(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        facial.enable()
        src = _write_png(tmp_path / "ref.png", 5)
        face_ref = _import_and_face(imports, projects, pump, facial, src)
        folder = tmp_path / "probe2"
        folder.mkdir()
        _write_png(folder / "ref_copy.png", 5)
        _write_png(folder / "faceless.png", 77)

        # Face reference needs no unlocked gallery.
        biometrics = BiometricService(
            registry, store, projects, embedder=StubEmbedder(), detector=StubDetector()
        )
        test_set = biometrics.import_test_set("Probes2", [folder])
        run = biometrics.run_matching(test_set.test_set_id, face_id=face_ref)
        by_name = {r.filename: r for r in run.results}
        assert by_name["ref_copy.png"].status == "matched"

        # A detector that finds nothing yields a distinct no_face outcome.
        blind = BiometricService(
            registry, store, projects, embedder=StubEmbedder(),
            detector=StubDetector(boxes=False),
        )
        run2 = blind.run_matching(test_set.test_set_id, face_id=face_ref)
        assert all(r.status == "no_face" and r.score is None for r in run2.results)

        # Exactly-one-reference validation.
        with pytest.raises(UserInputError):
            biometrics.run_matching(test_set.test_set_id)
    finally:
        coordinator.shutdown(2000)


def test_delete_test_set_removes_copies_and_runs(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, imports = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        facial.enable()
        src = _write_png(tmp_path / "ref.png", 11)
        face_ref = _import_and_face(imports, projects, pump, facial, src)
        biometrics = BiometricService(
            registry, store, projects, embedder=StubEmbedder(), detector=StubDetector()
        )
        folder = tmp_path / "probe3"
        folder.mkdir()
        _write_png(folder / "x.png", 11)
        test_set = biometrics.import_test_set("Disposable", [folder])
        run = biometrics.run_matching(test_set.test_set_id, face_id=face_ref)
        report = store.root / "biometric" / "runs" / f"{run.run_id}.json"
        assert report.is_file()

        counts = biometrics.delete_test_set(test_set.test_set_id)
        assert counts == {"test_sets": 1, "images": 1, "runs": 1}
        assert projects.project.test_sets == []
        assert projects.project.match_runs == []
        assert not (store.root / "biometric" / "testsets" / test_set.test_set_id).exists()
        assert not report.exists()
    finally:
        coordinator.shutdown(2000)


def test_gallery_locks_on_project_close(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, _i = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        facial.enable()
        biometrics = BiometricService(registry, store, projects, embedder=StubEmbedder())
        biometrics.unlock(PASSPHRASE)
        assert biometrics.unlocked
        projects.close_project()
        assert not biometrics.unlocked
        assert biometrics._vectors == {}
    finally:
        coordinator.shutdown(2000)


def test_test_set_import_dedups_by_content(tmp_path: Path, pump: Any) -> None:
    _s, coordinator, store, projects, registry, _i = _env(tmp_path, pump)
    try:
        facial = FacialService(registry, store, projects)
        facial.enable()
        biometrics = BiometricService(
            registry, store, projects, embedder=StubEmbedder(), detector=StubDetector()
        )
        folder = tmp_path / "dupes"
        folder.mkdir()
        _write_png(folder / "one.png", 42)
        _write_png(folder / "copy.png", 42)
        _write_png(folder / "other.png", 43)
        (folder / "notes.txt").write_text("not an image")
        test_set = biometrics.import_test_set("Dupes", [folder])
        assert len(test_set.images) == 2
        assert any("duplicate" in w for w in test_set.warnings)
    finally:
        coordinator.shutdown(2000)


def test_landmark_provider_maps_crop_points(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from pecha.infrastructure.biometric.landmarks import OnnxLandmarkProvider
    from pecha.infrastructure.ml_runtime.onnx_runtime import SessionResult

    captured: dict[str, Any] = {}

    class FakeRuntime:
        def input_shape(self, _p: Any) -> list[Any]:
            return [1, 3, 112, 112]

        def input_names(self, _p: Any) -> list[str]:
            return ["input"]

        def run(self, _p: Any, feeds: dict[str, np.ndarray]) -> SessionResult:
            captured["shape"] = next(iter(feeds.values())).shape
            pts = np.array([[0.3, 0.4], [0.7, 0.4], [0.5, 0.55], [0.35, 0.75], [0.65, 0.75]], dtype=np.float32)
            return SessionResult(outputs={"pts": pts[None, :, :]}, providers=("CPU",), duration_ms=1.0)

    card = SimpleNamespace(
        model_id="lm.test", output_schema="pecha.lm5.v1",
        input_width=112, input_height=112, input_channels=3,
        mean=(0.0, 0.0, 0.0), scale=1.0, colour_order="RGB",
    )
    weights = tmp_path / "lm.onnx"; weights.write_bytes(b"fake")
    provider = OnnxLandmarkProvider(weights, card, runtime=FakeRuntime())  # type: ignore[arg-type]
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    lm5 = provider.landmarks_for_box(img, (50.0, 50.0, 100.0, 100.0))
    assert captured["shape"] == (1, 3, 112, 112)
    assert len(lm5) == 5
    # Centre point (0.5,0.55) of the expanded crop lands inside the image.
    assert 0 <= lm5[2][0] <= 200 and 0 <= lm5[2][1] <= 200
    assert provider.source == "onnx.landmarks:lm.test"
