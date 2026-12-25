"""Opt-in facial workflow: detection, landmarks, parsing and measurement (§5.9)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Sequence

import numpy as np

from pecha import __version__
from pecha.application.project_service import ProjectService
from pecha.domain.artifacts import Artifact, ArtifactType
from pecha.domain.entities import ImageAsset, utc_now_iso
from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.domain.facial import measurements
from pecha.domain.facial.records import (
    FaceRecord,
    InferenceRun,
    LandmarkRecord,
    MeasurementRecord,
    ReviewRecord,
    ReviewStatus,
    SegmentationRecord,
    new_run_id,
)
from pecha.domain.facial.schemas import CANONICAL_SCHEMA_ID
from pecha.domain.facial.taxonomy import DEFAULT_TAXONOMY
from pecha.infrastructure.facial import detector as detectors
from pecha.infrastructure.facial import baseline
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.facial")

CONSENT_VERSION = "2"
TASKS = (
    "face_detection",
    "face_landmarks",
    "face_parsing",
    "face_embedding",
    "face_verification",
    "face_identification",
)


class FacialService(QObject):
    """The only path to facial records. Refuses to do anything without consent."""

    facial_enabled = Signal()
    facial_disabled = Signal()
    faces_ready = Signal(str, list)  # asset_id, face dicts
    facial_failed = Signal(str, str)
    status = Signal(str)

    def __init__(
        self,
        readers: ReaderRegistry,
        store: ProjectStore,
        project_service: ProjectService,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.readers = readers
        self.store = store
        self.project_service = project_service

    # ------------------------------------------------------------------ consent
    @property
    def enabled(self) -> bool:
        project = self.project_service.project
        return bool(project and project.facial_settings.get("enabled"))

    def enable(self, *, note: str = "") -> None:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        project.facial_settings = {
            "enabled": True,
            "consent_version": CONSENT_VERSION,
            "enabled_at": utc_now_iso(),
            "note": note,
            "tasks": list(TASKS),
            "taxonomy_id": DEFAULT_TAXONOMY.taxonomy_id,
        }
        project.upgrade_schema()
        self.project_service.mark_dirty()
        self.facial_enabled.emit()
        self.status.emit("Facial analysis enabled for this project")

    def disable(self) -> None:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        project.facial_settings["enabled"] = False
        project.facial_settings["disabled_at"] = utc_now_iso()
        self.project_service.mark_dirty()
        self.facial_disabled.emit()
        self.status.emit("Facial analysis disabled; existing records were kept")

    def require_enabled(self) -> None:
        if not self.enabled:
            raise UserInputError(
                "Facial analysis is opt-in. Enable it for this project before running a facial task."
            )

    def detectors(self) -> list[dict[str, Any]]:
        return detectors.detector_information()

    # ----------------------------------------------------------------- analysis
    def analyse(
        self,
        asset: ImageAsset,
        *,
        manual_boxes: Sequence[Sequence[float]] | None = None,
        detect: bool = True,
        parse: bool = True,
    ) -> list[FaceRecord]:
        self.require_enabled()
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        started = time.perf_counter()
        data = self.readers.read(self.project_service.asset_path(asset))
        array = data.array

        box_source = "manual"
        if manual_boxes:
            detector: detectors.FaceDetector = detectors.ManualDetector(manual_boxes)
        elif detect:
            resolved = detectors.default_detector()
            if resolved is None:
                # Never silently report "0 faces" when no automatic detector
                # exists: the Haar cascade needs the [opencv] extra. Failing
                # loudly here is what makes a missing install diagnosable.
                message = (
                    "Automatic face detection is unavailable: the OpenCV "
                    "Haar cascade ([opencv] extra) is not installed. Install "
                    "it (./setup-env.sh, or: pip install -e '.[opencv]') and "
                    "try again — or use ML/DL Studio with an admitted ONNX "
                    "face_detection model."
                )
                log.warning(message)
                self.status.emit(message)
                raise UserInputError(message)
            detector = resolved
            box_source = "model" if detector.detector_id != "pecha.manual" else "manual"
        else:
            detector = detectors.ManualDetector([])
        candidates = detector.detect(array)
        if detector.detector_id == "pecha.haar.cascade":
            # Quality gates Haar lacks: drop tiny/aspect-implausible boxes and
            # near-duplicate overlaps before they become face records.
            gated: list[detectors.FaceCandidate] = []
            for cand in candidates:
                _x, _y, _w, _h = (float(v) for v in cand.box[:4])
                if _w < 48 or _h < 48 or not (0.4 <= _w / max(_h, 1e-9) <= 2.5):
                    continue
                def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
                    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
                    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
                    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
                    inter = iw * ih
                    union = a[2] * a[3] + b[2] * b[3] - inter
                    return inter / union if union > 0 else 0.0

                if any(_iou(tuple(float(v) for v in cand.box[:4]), tuple(float(v) for v in kept.box[:4])) > 0.5 for kept in gated):
                    continue
                gated.append(cand)
            if len(gated) != len(candidates):
                log.info("Haar quality gate: %d -> %d candidate(s)", len(candidates), len(gated))
            candidates = gated

        run = InferenceRun(
            run_id=new_run_id(),
            asset_id=asset.asset_id,
            image_checksum=asset.checksum,
            model_id=detector.detector_id,
            model_checksum="baseline",
            task="face_detection",
            runtime="harness",
            provider="cpu",
            parameters={
                "min_size": 24, "source": box_source,
                "scale_factor": getattr(detector, "scale_factor", None),
                "min_neighbours": getattr(detector, "min_neighbours", None),
            },
            started_at=utc_now_iso(),
        )
        faces: list[FaceRecord] = []
        for candidate in candidates:
            face = FaceRecord(
                face_id="face_" + uuid.uuid4().hex[:12],
                run_id=run.run_id,
                asset_id=asset.asset_id,
                box_model=tuple(float(v) for v in candidate.box),
                score=candidate.score,
                detector=detector.detector_id,
                detector_version=detector.version,
                scale_factors={
                    "scale_factor": float(getattr(detector, "scale_factor", 1.0)),
                    "min_neighbours": float(getattr(detector, "min_neighbours", 0)),
                },
            )
            project.add_face(face)
            faces.append(face)
            landmarks = self._derive_landmarks(face)
            if parse:
                self._derive_parsing(face, array.shape[:2])
            self._derive_measurements(face, landmarks)
        run.completed_at = utc_now_iso()
        run.timings = {"total_ms": (time.perf_counter() - started) * 1000.0}
        run.outputs = {"faces": len(faces), "assets": 1, "software_version": __version__}
        project.add_inference_run(run)
        self.project_service.mark_dirty()
        try:
            self.project_service.save()
        except Exception as exc:  # pragma: no cover - commit failures are surfaced
            log.warning("Could not save facial results: %s", exc)
        self.faces_ready.emit(asset.asset_id, [face.to_dict() for face in faces])
        self.status.emit(
            "Facial analysis complete: "
            f"{len(faces)} face(s) in {run.timings['total_ms'] / 1000.0:.2f} s"
        )
        return faces

    def _derive_landmarks(self, face: FaceRecord) -> LandmarkRecord:
        project = self.project_service.project
        assert project is not None
        box = face.effective_box
        if box is None:
            raise UserInputError("Face has no box")
        schema = baseline.baseline_schema()
        points = baseline.derive_lm5(box)
        # Baseline points are box-proportional estimates, not observations:
        # confidence 0 / visibility False keeps that honest downstream.
        payload = baseline.landmark_geometry_payload(
            face.face_id, schema.schema_id, points,
            confidence=[0.0] * len(points),
            visibility=[False] * len(points),
        )
        artifact = Artifact(
            artifact_id="",
            artifact_type=ArtifactType.GEOMETRY.value,
            content_hash="",
            source_asset_id=face.asset_id,
            produced_by="face.landmarks@baseline",
            metadata={
                "label": "Facial landmarks",
                "face_id": face.face_id,
                "schema_id": schema.schema_id,
                "provenance": "pecha.baseline.geometry",
                "coordinate_convention": "pecha.corner.v1",
            },
        )
        self.store.artifact_store().write(artifact, geometry=payload)
        project.add_artifact(artifact)
        record = LandmarkRecord(
            record_id="lm_" + uuid.uuid4().hex[:12],
            face_id=face.face_id,
            schema_id=schema.schema_id,
            points=points,
            confidence=[0.0] * len(points),
            visibility=[False] * len(points),
            model_id="pecha.baseline.geometry",
            model_checksum="baseline",
        )
        project.add_landmarks(record)
        return record

    def _derive_parsing(self, face: FaceRecord, shape: tuple[int, int]) -> SegmentationRecord:
        project = self.project_service.project
        assert project is not None
        box = face.effective_box
        record = project.landmarks_for(face.face_id)
        if box is None or record is None:
            raise UserInputError("Landmarks are required before parsing")
        mapping, legend = baseline.label_map_from_lm5(shape, box, record.points)
        artifact = Artifact(
            artifact_id="",
            artifact_type=ArtifactType.MASK.value,
            content_hash="",
            source_asset_id=face.asset_id,
            produced_by="face.parsing@baseline",
            label_legend=legend,
            metadata={
                "label": "Facial component mask",
                "face_id": face.face_id,
                "taxonomy_id": DEFAULT_TAXONOMY.taxonomy_id,
                "provenance": "pecha.baseline.geometry",
            },
        )
        self.store.artifact_store().write(artifact, array=mapping)
        project.add_artifact(artifact)
        segmentation = SegmentationRecord(
            record_id="seg_" + uuid.uuid4().hex[:12],
            face_id=face.face_id,
            taxonomy_id=DEFAULT_TAXONOMY.taxonomy_id,
            label_map_artifact_id=artifact.artifact_id,
            task="semantic",
            architecture="baseline.geometry",
            model_id="pecha.baseline.geometry",
            per_label_confidence=baseline.label_map_statistics(mapping),
        )
        project.add_segmentation(segmentation)
        return segmentation

    def _derive_measurements(
        self, face: FaceRecord, landmark: LandmarkRecord
    ) -> MeasurementRecord:
        project = self.project_service.project
        assert project is not None
        values, units, validity = measurements.measure(
            schema_id=CANONICAL_SCHEMA_ID, points=landmark.points
        )
        kept = {
            name: float(value)
            for name, value in values.items()
            if validity.get(name) and value == value
        }
        record = MeasurementRecord(
            record_id="meas_" + uuid.uuid4().hex[:12],
            face_id=face.face_id,
            landmark_record_id=landmark.record_id,
            measurements=kept,
            units={name: units[name] for name in kept},
            validity={name: bool(validity.get(name)) for name in kept},
        )
        project.add_measurement(record)
        return record

    # ------------------------------------------------------------------ review
    def review_face(
        self,
        face_id: str,
        *,
        box: Sequence[float] | None = None,
        outcome: str = ReviewStatus.CORRECTED.value,
        note: str = "",
    ) -> FaceRecord:
        self.require_enabled()
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        face = project.find_face(face_id)
        if face is None:
            raise DataIntegrityError("Unknown face")
        previous = face.to_dict()
        if box is not None:
            face.box_reviewed = tuple(float(value) for value in box[:4])
        face.review_status = outcome
        project.add_review(
            ReviewRecord(
                target_id=face_id,
                outcome=outcome,
                previous=previous,
                new=face.to_dict(),
                note=note,
            )
        )
        if face.box_reviewed is not None:
            project.add_landmarks(self._rebuild_landmarks(face))
            self._derive_parsing(
                face,
                (project.find_asset(face.asset_id).height, project.find_asset(face.asset_id).width)
                if project.find_asset(face.asset_id)
                else (0, 0),
            )
            record = project.landmarks_for(face_id)
            if record is not None:
                self._derive_measurements(face, record)
        self.project_service.mark_dirty()
        return face

    def _rebuild_landmarks(self, face: FaceRecord) -> LandmarkRecord:
        box = face.effective_box
        assert box is not None
        points = baseline.derive_lm5(box)
        record = LandmarkRecord(
            record_id="lm_" + uuid.uuid4().hex[:12],
            face_id=face.face_id,
            schema_id=CANONICAL_SCHEMA_ID,
            points=points,
            confidence=[0.0] * len(points),
            visibility=[False] * len(points),
            model_id="pecha.baseline.geometry",
            model_checksum="baseline",
        )
        # Replace the geometry artifact so Results/face.measure cannot keep
        # measuring pre-correction coordinates: write the new artifact and
        # delete the stale geometry artifacts for this face.
        payload = baseline.landmark_geometry_payload(
            face.face_id, CANONICAL_SCHEMA_ID, points,
            confidence=[0.0] * len(points),
            visibility=[False] * len(points),
        )
        artifact = Artifact(
            artifact_id="",
            artifact_type=ArtifactType.GEOMETRY.value,
            content_hash="",
            source_asset_id=face.asset_id,
            produced_by="face.landmarks@baseline",
            metadata={
                "label": "Facial landmarks",
                "face_id": face.face_id,
                "schema_id": CANONICAL_SCHEMA_ID,
                "provenance": "pecha.baseline.geometry",
                "coordinate_convention": "pecha.corner.v1",
            },
        )
        self.store.artifact_store().write(artifact, geometry=payload)
        project = self.project_service.project
        if project is not None:
            project.add_artifact(artifact)
            for old in list(project.artifacts):
                if (
                    old.artifact_id != artifact.artifact_id
                    and old.metadata.get("face_id") == face.face_id
                    and old.artifact_type == ArtifactType.GEOMETRY.value
                    and str(old.produced_by or "").startswith("face.landmarks@")
                ):
                    self.store.artifact_store().delete(old.artifact_id)
                    project.artifacts.remove(old)
        return record

    # ------------------------------------------------------------------ delete
    def delete_face(self, face_id: str) -> dict[str, int]:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        artifact_ids = [
            item.artifact_id
            for item in project.artifacts
            if item.metadata.get("face_id") == face_id
        ]
        counts = project.remove_face_cascade(face_id)
        for artifact_id in artifact_ids:
            self.store.artifact_store().delete(artifact_id)
        # Prune processing-graph references so no dangling nodes point at the
        # deleted artifacts.
        try:
            graph_store = self.store.graph_store()
            deleted = set(artifact_ids)
            for graph in graph_store.list_graphs():
                changed = False
                for node_id, node in list(graph.nodes.items()):
                    if deleted & set(node.inputs) or deleted & set(node.outputs):
                        del graph.nodes[node_id]
                        changed = True
                for node in graph.nodes.values():
                    kept_inputs = [a for a in node.inputs if a not in deleted]
                    kept_outputs = [a for a in node.outputs if a not in deleted]
                    if kept_inputs != node.inputs or kept_outputs != node.outputs:
                        node.inputs, node.outputs = kept_inputs, kept_outputs
                        changed = True
                if changed:
                    graph_store.save(graph)
        except Exception as exc:  # noqa: BLE001 - graph pruning must not block deletion
            log.warning("Could not prune processing graphs after face deletion: %s", exc)
        self.project_service.mark_dirty()
        self.status.emit("Facial records and derived artefacts deleted")
        return {**counts, "artifacts": len(artifact_ids)}

    def delete_asset_faces(self, asset_id: str) -> int:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        removed = 0
        for face_id in list(project.face_ids_for(asset_id)):
            self.delete_face(face_id)
            removed += 1
        return removed

    def records_for(self, asset_id: str) -> dict[str, Any]:
        project = self.project_service.project
        if project is None:
            return {"faces": [], "landmarks": [], "segmentations": [], "measurements": []}
        faces = [face for face in project.faces if face.asset_id == asset_id]
        face_ids = {face.face_id for face in faces}
        return {
            "faces": [face.to_dict() for face in faces],
            "landmarks": [
                record.to_dict() for record in project.landmarks if record.face_id in face_ids
            ],
            "segmentations": [
                record.to_dict()
                for record in project.segmentations
                if record.face_id in face_ids
            ],
            "measurements": [
                record.to_dict()
                for record in project.measurements
                if record.face_id in face_ids
            ],
        }

    def measurement_catalogue(self) -> list[dict[str, object]]:
        return measurements.catalogue()

    def taxonomy(self) -> dict[str, Any]:
        return DEFAULT_TAXONOMY.to_dict()
