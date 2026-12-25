"""Biometric recognition service: enrolment, 1:1 verification, 1:N identification.

Gate model (defence in depth, all must hold):
1. Facial analysis consent is enabled for the project (opt-in, existing gate).
2. The encrypted gallery is unlocked with the user's passphrase.
3. Templates are only ever compared within the same recognition model
   ``(model_id, model_checksum)`` — cross-model scores are meaningless.

Vectors exist in memory only while unlocked, and on disk only inside
``<project>/biometric/gallery.enc.json`` (AES-256-GCM). Deleting a person or
face removes manifest metadata immediately; any orphaned vectors are purged
from the gallery at the next unlock (reconciliation).
"""

from __future__ import annotations

import logging
import re
import shutil
import time
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from pecha import __version__
from pecha.application.project_service import ProjectService
from pecha.domain.biometric.matching import (
    DEFAULT_THRESHOLD,
    _check_threshold,
    cosine_similarity,
    identify as _identify,
    verify_against_templates,
    verify_embeddings,
)
from pecha.domain.biometric.records import (
    IdentificationCandidate,
    MatchResultRecord,
    MatchRunRecord,
    PersonProfile,
    TemplateRecord,
    TestImageRecord,
    TestSetRecord,
    VerificationResult,
    new_match_run_id,
    new_person_id,
    new_template_id,
    new_test_image_id,
    new_test_set_id,
)
from pecha.domain.entities import ImageAsset, utc_now_iso
from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.domain.facial.records import InferenceRun, new_run_id
from pecha.domain.facial import measurements as facial_measurements
from pecha.domain.facial.schemas import CANONICAL_SCHEMA_ID, DEFAULT_LANDMARK_SCHEMAS, canonical_points
from pecha.infrastructure.biometric.embedder import ArcFaceEmbedder, embedder_from_card
from pecha.infrastructure.biometric.gallery_store import GalleryStore
from pecha.domain.models import file_checksum
from pecha.infrastructure.facial import baseline
from pecha.infrastructure.facial import detector as face_detectors
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.persistence.atomic_io import atomic_write_json, copy_file_atomic
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.biometrics")

BASELINE_MODEL_ID = "pecha.baseline.geometry"


class FaceEmbedderProtocol(Protocol):
    model_id: str
    model_checksum: str

    def embed(self, image: np.ndarray, lm5_points: Sequence[Sequence[float]]) -> np.ndarray: ...


class BiometricService(QObject):
    """The only path to biometric templates and matches."""

    unlocked_changed = Signal(bool)
    gallery_changed = Signal()
    status = Signal(str)

    def __init__(
        self,
        readers: ReaderRegistry,
        store: ProjectStore,
        project_service: ProjectService,
        embedder: FaceEmbedderProtocol | None = None,
        embedder_factory: Callable[[], FaceEmbedderProtocol] | None = None,
        detector: Any | None = None,
        landmarks_provider: Any | None = None,
        landmarks_factory: Callable[[], Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.readers = readers
        self.store = store
        self.project_service = project_service
        self._embedder = embedder
        self._embedder_factory = embedder_factory
        self._detector = detector
        self._landmarks_provider = landmarks_provider
        self._landmarks_factory = landmarks_factory
        self._landmarks_resolved = landmarks_provider is not None
        self._passphrase: str | None = None
        self._vectors: dict[str, list[float]] = {}
        # The gallery must never stay unlocked across a project switch:
        # vectors belong to exactly one project's encrypted gallery.
        try:
            self.project_service.project_closed.connect(self.lock)
        except Exception:  # noqa: BLE001 - signal optional in test doubles
            pass

    # ------------------------------------------------------------------ gates
    @property
    def facial_enabled(self) -> bool:
        project = self.project_service.project
        return bool(project and project.facial_settings.get("enabled"))

    def require_facial_enabled(self) -> None:
        if not self.facial_enabled:
            raise UserInputError(
                "Biometric recognition needs facial consent: enable facial "
                "analysis for this project first (Facial panel)."
            )

    @property
    def unlocked(self) -> bool:
        return self._passphrase is not None

    def require_unlocked(self) -> None:
        if not self.unlocked:
            raise UserInputError(
                "The biometric gallery is locked. Unlock it with its passphrase first."
            )

    def _gallery_store(self) -> GalleryStore:
        if self.store.root is None:
            raise DataIntegrityError("No project is open")
        return GalleryStore(self.store.root)

    def _project(self) -> Any:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        return project

    def _landmarks_now(self) -> Any | None:
        """Resolved landmarks provider (cached), or None for baseline points."""
        if not self._landmarks_resolved:
            self._landmarks_resolved = True
            if self._landmarks_factory is not None:
                try:
                    self._landmarks_provider = self._landmarks_factory()
                except Exception:  # noqa: BLE001
                    self._landmarks_provider = None
        return self._landmarks_provider

    def _upgrade_points(
        self, array: np.ndarray, box: Any, points: Any, source: str
    ) -> tuple[Any, str]:
        """Replace baseline box points with measured landmarks when possible."""
        if source != "baseline.geometry" or box is None:
            return points, source
        provider = self._landmarks_now()
        if provider is None:
            return points, source
        try:
            upgraded = provider.landmarks_for_box(array, box)
            return upgraded, str(getattr(provider, "source", "onnx.landmarks"))
        except Exception as exc:  # noqa: BLE001 - baseline fallback, recorded
            log.warning("Landmarks model failed (%s); using baseline points", exc)
            return points, source

    def _embedder_now(self) -> FaceEmbedderProtocol:
        if self._embedder is not None:
            return self._embedder
        if self._embedder_factory is not None:
            return self._embedder_factory()
        raise UserInputError(
            "No face recognition model is configured. Import an ArcFace-style "
            "ONNX model in ML/DL Studio with task 'face_embedding', license it "
            "and admit it, then try again."
        )

    # ---------------------------------------------------------------- gallery
    def unlock(self, passphrase: str) -> None:
        """Unlock (or initialise) the encrypted gallery; reconciles orphans."""
        self.require_facial_enabled()
        if len(passphrase) < 8:
            raise UserInputError("Gallery passphrase must be at least 8 characters")
        gallery = self._gallery_store()
        vectors = gallery.load(passphrase) if gallery.exists else {}
        known = self._project().template_ids()
        orphans = [tid for tid in vectors if tid not in known]
        self._passphrase = passphrase
        self._vectors = vectors
        if orphans:
            for tid in orphans:
                vectors.pop(tid, None)
            gallery.save(passphrase, vectors)
            log.info("Purged %d orphaned template vector(s) at unlock", len(orphans))
        self.unlocked_changed.emit(True)
        self.status.emit(
            f"Biometric gallery unlocked ({len(vectors)} template(s))"
            if vectors
            else "Biometric gallery ready (empty; first enrolment creates it)"
        )

    def lock(self) -> None:
        self._passphrase = None
        self._vectors = {}
        self.unlocked_changed.emit(False)
        self.status.emit("Biometric gallery locked")

    def purge_orphan_vectors(self) -> int:
        """Drop in-memory vectors whose template metadata no longer exists.

        Called after facial deletions while unlocked: without this, the next
        gallery save would resurrect vectors of deleted faces.
        """
        if not self.unlocked:
            return 0
        project = self.project_service.project
        if project is None:
            return 0
        valid = {t.template_id for t in project.biometric_templates}
        orphans = [tid for tid in self._vectors if tid not in valid]
        for tid in orphans:
            del self._vectors[tid]
        if orphans:
            self._save_gallery()
            log.info("Purged %d orphaned template vector(s) after deletion", len(orphans))
        return len(orphans)

    def _save_gallery(self) -> None:
        if self._passphrase is None:
            raise UserInputError("The biometric gallery is locked")
        self._gallery_store().save(self._passphrase, self._vectors)

    # ---------------------------------------------------------------- persons
    def list_persons(self) -> list[dict[str, Any]]:
        """Metadata-only listing (safe while locked; never exposes vectors)."""
        project = self._project()
        counts: dict[str, int] = {}
        for template in project.biometric_templates:
            counts[template.person_id] = counts.get(template.person_id, 0) + 1
        # Templates comparable under the currently effective model (others
        # are stale: kept on disk, excluded from matching, flagged in UI).
        try:
            _emb = self._embedder_now()
            _mid = str(getattr(_emb, "model_id", ""))
            _mchk = str(getattr(_emb, "model_checksum", ""))
        except Exception:  # noqa: BLE001 - no model configured yet
            _mid = _mchk = ""
        current_counts: dict[str, int] = {}
        for template in project.biometric_templates:
            if _mid and (template.model_id, template.model_checksum) == (_mid, _mchk):
                current_counts[template.person_id] = current_counts.get(template.person_id, 0) + 1
        result = []
        for person in project.persons:
            row = person.to_dict()
            row["templates"] = counts.get(person.person_id, 0)
            row["current_model_templates"] = current_counts.get(person.person_id, 0)
            result.append(row)
        return result

    def delete_person(self, person_id: str) -> dict[str, int]:
        self.require_facial_enabled()
        project = self._project()
        counts = project.remove_person_cascade(person_id)
        if counts["persons"] and self.unlocked:
            doomed = [
                tid
                for tid, vec in list(self._vectors.items())
                if tid not in project.template_ids()
            ]
            for tid in doomed:
                self._vectors.pop(tid, None)
            self._save_gallery()
        self.project_service.mark_dirty()
        self.gallery_changed.emit()
        self.status.emit("Person and templates deleted")
        return counts

    def delete_template(self, template_id: str) -> bool:
        self.require_facial_enabled()
        project = self._project()
        template = project.find_template(template_id)
        if template is None:
            return False
        project.biometric_templates = [
            t for t in project.biometric_templates if t.template_id != template_id
        ]
        if self.unlocked:
            self._vectors.pop(template_id, None)
            self._save_gallery()
        self.project_service.mark_dirty()
        self.gallery_changed.emit()
        return True

    # ------------------------------------------------------------- face input
    def _face_context(
        self, face_id: str
    ) -> tuple[Any, Any, list[list[float]], str, str]:
        """Return (face, asset, lm5 points, landmark source, schema id)."""
        project = self._project()
        face = project.find_face(face_id)
        if face is None:
            raise DataIntegrityError(f"Unknown face {face_id!r}; run facial analysis first")
        asset = project.find_asset(face.asset_id)
        if asset is None:
            raise DataIntegrityError("Face belongs to a missing asset")
        record = project.landmarks_for(face_id)
        if record is not None:
            schema = DEFAULT_LANDMARK_SCHEMAS.get(record.schema_id)
            points = (
                [[float(x), float(y)] for x, y in canonical_points(schema, record.points)]
                if schema is not None
                else [[float(p[0]), float(p[1])] for p in record.points]
            )
            source = "baseline.geometry" if record.model_id == BASELINE_MODEL_ID else "model"
            return face, asset, points, source, record.schema_id
        box = face.effective_box
        if box is None:
            raise UserInputError("Face has no box; cannot derive alignment landmarks")
        return face, asset, baseline.derive_lm5(box), "baseline.geometry", "pecha.lm5"

    def embed_face(
        self, face_id: str, *, embedder: FaceEmbedderProtocol | None = None
    ) -> np.ndarray:
        """Ephemeral embedding for one face (nothing is persisted)."""
        self.require_facial_enabled()
        face, asset, points, source, _schema = self._face_context(face_id)
        array = self.readers.read(self.project_service.asset_path(asset)).array
        points, _src = self._upgrade_points(array, face.effective_box, points, source)
        return (embedder or self._embedder_now()).embed(array, points)

    # -------------------------------------------------------------- enrolment
    def enroll_person(self, display_name: str, face_id: str) -> TemplateRecord:
        """Create a new person and enrol the given face as their first template."""
        self.require_facial_enabled()
        self.require_unlocked()
        name = str(display_name or "").strip()
        if not name:
            raise UserInputError("A display name is required to enrol a person")
        person = PersonProfile(person_id=new_person_id(), display_name=name)
        return self._enroll(person, face_id, is_new=True)

    def enroll_face(self, person_id: str, face_id: str) -> TemplateRecord:
        """Add another template (photo) to an existing person."""
        self.require_facial_enabled()
        self.require_unlocked()
        project = self._project()
        person = project.find_person(person_id)
        if person is None:
            raise DataIntegrityError(f"Unknown person {person_id!r}")
        return self._enroll(person, face_id, is_new=False)

    def _enroll(self, person: PersonProfile, face_id: str, *, is_new: bool) -> TemplateRecord:
        started = time.perf_counter()
        face, asset, points, source, schema_id = self._face_context(face_id)
        embedder = self._embedder_now()
        array = self.readers.read(self.project_service.asset_path(asset)).array
        points, source = self._upgrade_points(array, face.effective_box, points, source)
        if source != "baseline.geometry":
            schema_id = CANONICAL_SCHEMA_ID
        vector = embedder.embed(array, points)
        template = TemplateRecord(
            template_id=new_template_id(),
            person_id=person.person_id,
            face_id=face.face_id,
            asset_id=asset.asset_id,
            model_id=str(getattr(embedder, "model_id", "")),
            model_checksum=str(getattr(embedder, "model_checksum", "")),
            embedding_dim=int(vector.size),
            landmark_schema_id=schema_id,
            landmark_source=source,
        )
        # Persist the encrypted vector first, then the manifest metadata; an
        # orphaned vector after a crash is reconciled at the next unlock.
        self._vectors[template.template_id] = [float(v) for v in vector]
        self._save_gallery()
        project = self._project()
        if is_new:
            project.add_person(person)
        project.add_template(template)
        project.add_inference_run(
            InferenceRun(
                run_id=new_run_id(),
                asset_id=asset.asset_id,
                image_checksum=asset.checksum,
                model_id=template.model_id,
                model_checksum=template.model_checksum,
                task="face_embedding",
                runtime="onnxruntime",
                parameters={
                    "landmark_source": source,
                    "landmark_schema_id": schema_id,
                    "embedding_dim": template.embedding_dim,
                },
                outputs={"template_id": template.template_id, "person_id": person.person_id},
                timings={"total_ms": (time.perf_counter() - started) * 1000.0},
                started_at=utc_now_iso(),
                completed_at=utc_now_iso(),
            )
        )
        self.project_service.mark_dirty()
        try:
            self.project_service.save()
        except Exception as exc:  # pragma: no cover - surfaced like facial service
            log.warning("Could not save enrolment metadata: %s", exc)
            raise UserInputError(
                "Enrolment could not be saved to the project — it will NOT "
                "survive restart. Fix the save problem and try again."
            ) from exc
        self.gallery_changed.emit()
        self.status.emit(f"Enrolled template for {person.display_name}")
        return template

    # ------------------------------------------------------------- matching
    def _gallery_rows(
        self, embedder: FaceEmbedderProtocol
    ) -> list[tuple[str, str, str, list[float]]]:
        self.require_unlocked()
        project = self._project()
        rows: list[tuple[str, str, str, list[float]]] = []
        for template in project.biometric_templates:
            if (template.model_id, template.model_checksum) != (
                str(getattr(embedder, "model_id", "")),
                str(getattr(embedder, "model_checksum", "")),
            ):
                continue  # cross-model comparison is meaningless; skip silently
            vector = self._vectors.get(template.template_id)
            if vector is None:
                log.warning("Template %s has metadata but no vector (skipped)", template.template_id)
                continue
            person = project.find_person(template.person_id)
            rows.append(
                (
                    template.person_id,
                    person.display_name if person else template.person_id,
                    template.template_id,
                    vector,
                )
            )
        return rows

    def verify_faces(
        self, face_id_a: str, face_id_b: str, *, threshold: float = DEFAULT_THRESHOLD
    ) -> VerificationResult:
        """Ephemeral 1:1 check between two faces (no gallery access needed)."""
        self.require_facial_enabled()
        embedder = self._embedder_now()
        result = verify_embeddings(
            self.embed_face(face_id_a),
            self.embed_face(face_id_b),
            threshold=threshold,
            model_id=str(getattr(embedder, "model_id", "")),
            model_checksum=str(getattr(embedder, "model_checksum", "")),
        )
        self.status.emit(
            f"Verification: {result.decision} (cosine {result.score:.3f} vs {result.threshold:.2f})"
        )
        return result

    def verify_face_against_person(
        self, face_id: str, person_id: str, *, threshold: float = DEFAULT_THRESHOLD
    ) -> VerificationResult:
        """1:1 check of a face against one enrolled person's templates."""
        self.require_facial_enabled()
        self.require_unlocked()
        project = self._project()
        if project.find_person(person_id) is None:
            raise DataIntegrityError(f"Unknown person {person_id!r}")
        embedder = self._embedder_now()
        templates = [
            vec
            for pid, _name, _tid, vec in self._gallery_rows(embedder)
            if pid == person_id
        ]
        if not templates:
            raise UserInputError(
                "That person has no templates from the current recognition model"
            )
        result = verify_against_templates(
            self.embed_face(face_id),
            templates,
            threshold=threshold,
            model_id=str(getattr(embedder, "model_id", "")),
            model_checksum=str(getattr(embedder, "model_checksum", "")),
        )
        self.status.emit(
            f"Verification vs {project.find_person(person_id).display_name}: "
            f"{result.decision} (cosine {result.score:.3f} vs {result.threshold:.2f})"
        )
        return result

    def identify_face(
        self,
        face_id: str,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        top_k: int = 5,
    ) -> list[IdentificationCandidate]:
        """1:N search of one face against the enrolled gallery."""
        self.require_facial_enabled()
        self.require_unlocked()
        embedder = self._embedder_now()
        rows = self._gallery_rows(embedder)
        if not rows:
            raise UserInputError(
                "The gallery has no templates from the current recognition model"
            )
        probe = self.embed_face(face_id)
        candidates = _identify(probe, rows, threshold=threshold, top_k=top_k)
        self.status.emit(
            "Identification: "
            + (
                ", ".join(f"{c.display_name} {c.score:.3f}" for c in candidates)
                if candidates
                else "no candidate at/above threshold"
            )
        )
        return candidates

    # ------------------------------------------------------- matching test sets
    def _project_root(self) -> Path:
        if self.store.root is None:
            raise DataIntegrityError("No project is open")
        return self.store.root

    def _testset_dir(self, test_set_id: str) -> Path:
        return self._project_root() / "biometric" / "testsets" / test_set_id

    def _runs_dir(self) -> Path:
        return self._project_root() / "biometric" / "runs"

    def _detector_now(self) -> Any:
        if self._detector is not None:
            return self._detector
        resolved = face_detectors.default_detector()
        if resolved is None:
            raise UserInputError(
                "Automatic face detection is unavailable for test images (the "
                "OpenCV Haar cascade from the [opencv] extra is not installed). "
                "Install it (./setup-env.sh, or: pip install -e '.[opencv]') and "
                "re-run the matching test."
            )
        return resolved

    def import_test_set(
        self, name: str, sources: Sequence[Path]
    ) -> TestSetRecord:
        """Import files/folders as a matching test set (separate from Library).

        Images are copied under ``biometric/testsets/<id>/`` and recorded in
        the manifest; they never become library assets. Undecodable files are
        skipped with a warning recorded on the returned set.
        """
        self.require_facial_enabled()
        root = self._project_root()
        image_suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
        biometric_root = (root / "biometric").resolve()
        expanded: list[Path] = []
        seen: set[Path] = set()
        truncated = 0
        skipped_nonimage: list[str] = []
        for source in sources:
            path = Path(source).expanduser()
            if path.is_dir():
                all_files = sorted(p for p in path.rglob("*") if p.is_file())
                candidates = []
                for p in all_files:
                    if p.suffix.casefold() in image_suffixes:
                        candidates.append(p)
                    else:
                        skipped_nonimage.append(p.name)
            else:
                candidates = [path]
            for candidate in candidates:
                key = candidate.resolve() if candidate.exists() else candidate
                # Never sweep the project's own biometric store into a test set.
                try:
                    key.relative_to(biometric_root)
                    continue
                except ValueError:
                    pass
                if key not in seen:
                    if len(expanded) >= 1000:
                        truncated += 1
                        continue
                    seen.add(key)
                    expanded.append(candidate)
        if not expanded:
            raise UserInputError("No image files were selected for the test set")

        test_set = TestSetRecord(
            test_set_id=new_test_set_id(), name=str(name or "").strip() or "Test set"
        )
        if truncated:
            test_set.warnings.append(f"Truncated at 1000 images ({truncated} more skipped)")
        for skipped_name in skipped_nonimage[:10]:
            test_set.warnings.append(f"Skipped {skipped_name}: unsupported file type")
        if len(skipped_nonimage) > 10:
            test_set.warnings.append(f"…and {len(skipped_nonimage) - 10} more non-image file(s)")
        folder = self._testset_dir(test_set.test_set_id)
        folder.mkdir(parents=True, exist_ok=True)
        seen_checksums: set[str] = set()
        try:
            for index, source in enumerate(expanded):
                try:
                    probe = self.readers.probe(source)
                    source_checksum = file_checksum(source)
                except Exception as exc:  # noqa: BLE001 - record and skip
                    test_set.warnings.append(f"Skipped {source.name}: {exc}")
                    continue
                if source_checksum in seen_checksums:
                    test_set.warnings.append(f"Skipped duplicate content: {source.name}")
                    continue
                seen_checksums.add(source_checksum)
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.name) or "image"
                destination = folder / f"{index:04d}_{safe_name}"
                copy_file_atomic(source, destination)
                test_set.images.append(
                    TestImageRecord(
                        test_image_id=new_test_image_id(),
                        test_set_id=test_set.test_set_id,
                        filename=source.name,
                        project_path=destination.relative_to(root).as_posix(),
                        source_name=str(source),
                        width=int(probe.width),
                        height=int(probe.height),
                        checksum=source_checksum,
                    )
                )
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if not test_set.images:
            shutil.rmtree(folder, ignore_errors=True)
            raise UserInputError(
                "No readable images in the test set. "
                + (" ".join(test_set.warnings) or "")
            )
        project = self._project()
        project.add_test_set(test_set)
        self.project_service.mark_dirty()
        try:
            self.project_service.save()
        except Exception as exc:  # pragma: no cover
            log.warning("Could not save test set metadata: %s", exc)
            raise UserInputError(
                "Test set could not be saved to the project — it will NOT "
                "survive restart. Fix the save problem and try again."
            ) from exc
        self.gallery_changed.emit()
        self.status.emit(
            f"Test set '{test_set.name}' imported: {len(test_set.images)} image(s)"
            + (f" ({len(test_set.warnings)} skipped)" if test_set.warnings else "")
        )
        return test_set

    def list_test_sets(self) -> list[dict[str, Any]]:
        project = self._project()
        result = []
        for test_set in project.test_sets:
            row = test_set.to_dict()
            row["image_count"] = len(test_set.images)
            result.append(row)
        return result

    def delete_test_set(self, test_set_id: str) -> dict[str, int]:
        self.require_facial_enabled()
        project = self._project()
        run_ids = [r.run_id for r in project.match_runs if r.test_set_id == test_set_id]
        removed = project.remove_test_set(test_set_id)
        if removed is None:
            return {"test_sets": 0, "images": 0, "runs": 0}
        shutil.rmtree(self._testset_dir(test_set_id), ignore_errors=True)
        for run_id in run_ids:
            report = self._runs_dir() / f"{run_id}.json"
            if report.is_file():
                report.unlink()
        self.project_service.mark_dirty()
        self.gallery_changed.emit()
        self.status.emit(f"Test set '{removed.name}' deleted")
        return {"test_sets": 1, "images": len(removed.images), "runs": len(run_ids)}

    def delete_match_run(self, run_id: str) -> bool:
        self.require_facial_enabled()
        removed = self._project().remove_match_run(run_id)
        if removed is None:
            return False
        report = self._runs_dir() / f"{run_id}.json"
        if report.is_file():
            report.unlink()
        self.project_service.mark_dirty()
        self.gallery_changed.emit()
        return True

    def run_matching(
        self,
        test_set_id: str,
        *,
        person_id: str | None = None,
        face_id: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        progress_callback: Any | None = None,
    ) -> MatchRunRecord:
        """Match every test-set image against one reference (person or face).

        Reference embeddings come from the enrolled person's gallery
        templates (unlock required) or from one library face (ephemeral).
        Each test image is detected + embedded on the fly; the best-scoring
        face wins. Test embeddings are discarded after the run — only scores
        and supporting detector/measurement outputs are persisted.
        """
        self.require_facial_enabled()
        threshold = _check_threshold(threshold)
        if bool(person_id) == bool(face_id):
            raise UserInputError("Choose exactly one reference: a person or a single face")
        embedder = self._embedder_now()
        project = self._project()
        test_set = project.find_test_set(test_set_id)
        if test_set is None:
            raise DataIntegrityError(f"Unknown test set {test_set_id!r}")

        reference_name = ""
        if person_id:
            self.require_unlocked()
            person = project.find_person(person_id)
            if person is None:
                raise DataIntegrityError(f"Unknown person {person_id!r}")
            references = [
                vec for pid, _n, _t, vec in self._gallery_rows(embedder) if pid == person_id
            ]
            if not references:
                raise UserInputError(
                    "That person has no templates from the current recognition model"
                )
            reference_name = person.display_name
        else:
            assert face_id is not None
            references = [list(map(float, self.embed_face(face_id, embedder=embedder)))]
            face = project.find_face(face_id)
            asset = project.find_asset(face.asset_id) if face else None
            reference_name = (
                f"{asset.filename} face {face.face_id[:8]}" if face and asset else face_id
            )

        detector = self._detector_now()
        landmarks_provider = self._landmarks_now()
        root = self._project_root()
        results: list[MatchResultRecord] = []
        total_images = len(test_set.images)
        for image_index, image in enumerate(test_set.images):
            try:
                array = self.readers.read(root / image.project_path).array
                candidates = detector.detect(array)
                # Quality gate: tiny Haar boxes stretched to 112x112 are
                # unreliable probes and false-positive factories. A candidate
                # passes with an absolute 48px size, or by covering at least
                # half the image (whole-frame faces in small test images).
                _ih, _iw = array.shape[:2]
                usable = [
                    c for c in candidates
                    if (float(c.box[2]) >= 48 and float(c.box[3]) >= 48)
                    or (float(c.box[2]) >= 0.5 * _iw and float(c.box[3]) >= 0.5 * _ih)
                ]
                if not usable:
                    results.append(
                        MatchResultRecord(
                            test_image_id=image.test_image_id,
                            filename=image.filename,
                            status="no_face",
                            face_count=len(candidates),
                        )
                    )
                    continue
                best_score: float | None = None
                best_index = -1
                best_aux: dict[str, Any] = {}
                candidate_errors: list[str] = []
                for index, candidate in enumerate(usable):
                    try:
                        points = baseline.derive_lm5(candidate.box)
                        probe_source = "baseline.geometry"
                        if landmarks_provider is not None:
                            try:
                                points = landmarks_provider.landmarks_for_box(array, candidate.box)
                                probe_source = str(
                                    getattr(landmarks_provider, "source", "onnx.landmarks")
                                )
                            except Exception:  # noqa: BLE001 - baseline fallback below
                                points = baseline.derive_lm5(candidate.box)
                        vector = embedder.embed(array, points)
                        score = max(cosine_similarity(vector, ref) for ref in references)
                    except Exception as exc:  # noqa: BLE001 - skip only this candidate
                        candidate_errors.append(str(exc))
                        continue
                    if best_score is None or score > best_score:
                        values, _units, validity = facial_measurements.measure(
                            schema_id=CANONICAL_SCHEMA_ID, points=points
                        )
                        interocular = values.get("interocular_distance")
                        best_score = score
                        best_index = index
                        best_aux = {
                            "detector": str(getattr(detector, "detector_id", "")),
                            "probe_landmark_source": probe_source,
                            "best_face_box": [float(v) for v in candidate.box[:4]],
                            "detection_score": (
                                float(candidate.score) if candidate.score is not None else None
                            ),
                            "interocular_distance_px": (
                                float(interocular)
                                if validity.get("interocular_distance") and interocular == interocular
                                else None
                            ),
                        }
                if best_score is None:
                    results.append(
                        MatchResultRecord(
                            test_image_id=image.test_image_id,
                            filename=image.filename,
                            status="failed",
                            face_count=len(candidates),
                            error=candidate_errors[0] if candidate_errors else "no usable face candidate",
                        )
                    )
                    continue
                results.append(
                    MatchResultRecord(
                        test_image_id=image.test_image_id,
                        filename=image.filename,
                        status="matched" if best_score >= float(threshold) else "no_match",
                        score=float(best_score),
                        face_count=len(candidates),
                        best_face_index=best_index,
                        auxiliary=best_aux,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - per-image failure, keep going
                log.warning("Matching failed for %s: %s", image.filename, exc)
                results.append(
                    MatchResultRecord(
                        test_image_id=image.test_image_id,
                        filename=image.filename,
                        status="failed",
                        error=str(exc),
                    )
                )
            if progress_callback is not None:
                try:
                    progress_callback((image_index + 1) / max(total_images, 1), image.filename)
                except Exception:  # noqa: BLE001 - progress must never abort a run
                    pass

        # A systemic failure (broken model/runtime) must abort loudly rather
        # than persist a "completed" run in which every image failed.
        if results and all(r.status == "failed" for r in results):
            raise UserInputError(
                "Matching failed for every test image — the recognition model "
                f"or runtime is likely broken. First error: {results[0].error}"
            )

        run = MatchRunRecord(
            run_id=new_match_run_id(),
            test_set_id=test_set.test_set_id,
            reference_kind="person" if person_id else "face",
            reference_person_id=person_id or "",
            reference_person_name=reference_name if person_id else "",
            reference_face_id=face_id or "",
            model_id=str(getattr(embedder, "model_id", "")),
            model_checksum=str(getattr(embedder, "model_checksum", "")),
            threshold=float(threshold),
            results=results,
        )
        # Persist the JSON report first; manifest metadata second (runs are
        # also listed in the manifest so they survive project reload).
        self._runs_dir().mkdir(parents=True, exist_ok=True)
        atomic_write_json(self._runs_dir() / f"{run.run_id}.json", run.to_dict())
        project.add_match_run(run)
        self.project_service.mark_dirty()
        try:
            self.project_service.save()
        except Exception as exc:  # pragma: no cover
            log.warning("Could not save matching run metadata: %s", exc)
            raise UserInputError(
                "Matching run could not be saved to the project — results "
                "will NOT survive restart. Fix the save problem and re-run."
            ) from exc
        self.gallery_changed.emit()
        summary = run.summary
        self.status.emit(
            f"Matching test finished: {summary['matched']}/{summary['total']} matched "
            f"(no_match {summary['no_match']}, no_face {summary['no_face']}, "
            f"failed {summary['failed']})"
        )
        return run

    # ------------------------------------------------------------------ misc
    def asset_path_for(self, asset: ImageAsset) -> Any:  # pragma: no cover - thin delegate
        return self.project_service.asset_path(asset)


def arcface_embedder_factory(models: Any, runtime: Any) -> Callable[[], ArcFaceEmbedder]:
    """Factory resolving the most recently created admitted ``face_embedding`` card."""

    def _factory() -> ArcFaceEmbedder:
        admitted = [
            card
            for card in models.load_cards()
            if card.task == "face_embedding" and card.status == "admitted"
        ]
        if not admitted:
            raise UserInputError(
                "No admitted face_embedding model. In ML/DL Studio, import the "
                "ArcFace ONNX file (e.g. Models/arcface.onnx) with task "
                "'face_embedding', record its licence, and admit it."
            )
        card = sorted(admitted, key=lambda c: str(getattr(c, "created_at", "") or ""))[-1]
        _card, weight_path = models.require_usable(card.model_id)
        return embedder_from_card(card, weight_path, runtime=runtime)

    return _factory


__all__ = ["BiometricService", "FaceEmbedderProtocol", "arcface_embedder_factory"]
