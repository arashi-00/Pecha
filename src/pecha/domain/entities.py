"""Persisted domain entities (PCH-SRS-001 §7.2).

Everything here is plain Python and JSON-round-trippable; no Qt, no I/O.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pecha import DEFAULT_PROJECT_SCHEMA_VERSION, __version__
from pecha.domain.artifacts import Artifact
from pecha.domain.biometric.records import (
    MatchRunRecord,
    PersonProfile,
    TemplateRecord,
    TestSetRecord,
)
from pecha.domain.facial.records import (
    FaceRecord,
    InferenceRun,
    LandmarkRecord,
    MeasurementRecord,
    ReviewRecord,
    SegmentationRecord,
)
from pecha.domain.value_objects import Rect


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_id() -> str:
    return str(uuid.uuid4())


class StorageMode(str, Enum):
    COPY = "copy"
    LINK = "link"


class AssetStatus(str, Enum):
    PENDING = "pending"
    IMPORTING = "importing"
    READY = "ready"
    FAILED = "failed"
    MISSING = "missing"
    MODIFIED = "modified"
    ANALYSIS_STALE = "analysis_stale"


class RunStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class ImageAsset:
    asset_id: str
    filename: str
    storage_mode: str = StorageMode.COPY.value
    project_path: str = ""
    source_path: str = ""
    format: str = ""
    width: int = 0
    height: int = 0
    channels: int = 1
    dtype: str = "uint8"
    source_bit_depth: int = 8
    color_mode: str = "L"
    has_alpha: bool = False
    icc_present: bool = False
    file_size: int = 0
    mtime_ns: int = 0
    checksum: str = ""
    imported_at: str = field(default_factory=utc_now_iso)
    status: str = AssetStatus.PENDING.value
    warnings: list[str] = field(default_factory=list)

    @property
    def checksum_hex(self) -> str:
        return self.checksum.removeprefix("sha256:")

    @property
    def checksum_display(self) -> str:
        return self.checksum if self.checksum else "—"

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "filename": self.filename,
            "storage_mode": self.storage_mode,
            "project_path": self.project_path,
            "source_path": self.source_path,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "dtype": self.dtype,
            "source_bit_depth": self.source_bit_depth,
            "color_mode": self.color_mode,
            "has_alpha": self.has_alpha,
            "icc_present": self.icc_present,
            "file_size": self.file_size,
            "mtime_ns": self.mtime_ns,
            "checksum": self.checksum,
            "imported_at": self.imported_at,
            "status": self.status,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageAsset":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)


@dataclass(slots=True)
class RegionOfInterest:
    roi_id: str
    asset_id: str
    name: str
    x: int
    y: int
    width: int
    height: int
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @property
    def rect(self) -> Rect:
        return Rect(self.x, self.y, self.width, self.height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "roi_id": self.roi_id,
            "asset_id": self.asset_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegionOfInterest":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(slots=True)
class AnalysisRun:
    analysis_id: str
    asset_id: str
    asset_checksum: str
    method: str
    method_version: str = "1"
    roi_id: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    results_ref: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    started_at: str = field(default_factory=utc_now_iso)
    completed_at: str = ""
    duration_ms: int = 0
    status: str = RunStatus.SUCCEEDED.value
    error: str = ""
    software_version: str = __version__
    library_versions: dict[str, str] = field(default_factory=dict)

    def is_stale_for(self, asset: ImageAsset) -> bool:
        return bool(self.asset_checksum) and self.asset_checksum != asset.checksum

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "asset_id": self.asset_id,
            "asset_checksum": self.asset_checksum,
            "roi_id": self.roi_id,
            "method": self.method,
            "method_version": self.method_version,
            "parameters": dict(self.parameters),
            "results_ref": self.results_ref,
            "summary": dict(self.summary),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "software_version": self.software_version,
            "library_versions": dict(self.library_versions),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisRun":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(slots=True)
class Project:
    name: str
    project_id: str = field(default_factory=new_id)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    schema_version: int = DEFAULT_PROJECT_SCHEMA_VERSION
    created_with_version: str = __version__
    saved_with_version: str = __version__
    settings: dict[str, Any] = field(
        default_factory=lambda: {"default_storage_mode": "copy", "thumbnail_size": 128}
    )
    asset_counter: int = 0
    assets: list[ImageAsset] = field(default_factory=list)
    rois: list[RegionOfInterest] = field(default_factory=list)
    analysis_index: list[AnalysisRun] = field(default_factory=list)
    # ---------------------------------------------------- schema v2 (additive)
    artifacts: list[Artifact] = field(default_factory=list)
    graphs: list[dict[str, Any]] = field(default_factory=list)
    inference_runs: list[InferenceRun] = field(default_factory=list)
    workflows: list[dict[str, Any]] = field(default_factory=list)
    workflow_runs: list[dict[str, Any]] = field(default_factory=list)
    model_refs: list[dict[str, Any]] = field(default_factory=list)
    faces: list[FaceRecord] = field(default_factory=list)
    landmarks: list[LandmarkRecord] = field(default_factory=list)
    segmentations: list[SegmentationRecord] = field(default_factory=list)
    measurements: list[MeasurementRecord] = field(default_factory=list)
    reviews: list[ReviewRecord] = field(default_factory=list)
    exports: list[dict[str, Any]] = field(default_factory=list)
    facial_settings: dict[str, Any] = field(default_factory=dict)
    # Biometric recognition (metadata only; vectors live in the encrypted
    # gallery under <project>/biometric/gallery.enc.json).
    persons: list[PersonProfile] = field(default_factory=list)
    biometric_templates: list[TemplateRecord] = field(default_factory=list)
    # Matching test sets/runs: locally imported test images (separate from
    # library assets) and persisted per-image match results (scores only).
    test_sets: list[TestSetRecord] = field(default_factory=list)
    match_runs: list[MatchRunRecord] = field(default_factory=list)

    @property
    def has_v2_content(self) -> bool:
        return bool(
            self.artifacts
            or self.graphs
            or self.inference_runs
            or self.workflows
            or self.workflow_runs
            or self.model_refs
            or self.faces
            or self.landmarks
            or self.segmentations
            or self.measurements
            or self.reviews
            or self.exports
            or self.facial_settings
            or self.persons
            or self.biometric_templates
            or self.test_sets
            or self.match_runs
        )

    def upgrade_schema(self) -> bool:
        """Upgrade additively to schema v2; returns whether the version changed."""
        if self.schema_version >= 2:
            return False
        self.schema_version = 2
        self.updated_at = utc_now_iso()
        return True

    def next_asset_id(self) -> str:
        self.asset_counter += 1
        return f"asset_{self.asset_counter:06d}"

    def find_asset(self, asset_id: str) -> ImageAsset | None:
        return next((a for a in self.assets if a.asset_id == asset_id), None)

    def find_roi(self, roi_id: str) -> RegionOfInterest | None:
        return next((r for r in self.rois if r.roi_id == roi_id), None)

    def rois_for(self, asset_id: str) -> list[RegionOfInterest]:
        return [r for r in self.rois if r.asset_id == asset_id]

    def analysis_for(self, asset_id: str, method: str | None = None) -> list[AnalysisRun]:
        return [
            run
            for run in self.analysis_index
            if run.asset_id == asset_id and (method is None or run.method == method)
        ]

    def latest_analysis(self, asset_id: str, method: str | None = None) -> AnalysisRun | None:
        runs = self.analysis_for(asset_id, method)
        return runs[-1] if runs else None

    def checksums(self) -> set[str]:
        return {a.checksum for a in self.assets if a.checksum}

    def add_asset(self, asset: ImageAsset) -> None:
        self.assets.append(asset)
        self.updated_at = utc_now_iso()

    def remove_asset(self, asset_id: str) -> ImageAsset | None:
        asset = self.find_asset(asset_id)
        if asset is None:
            return None
        self.assets.remove(asset)
        self.rois = [r for r in self.rois if r.asset_id != asset_id]
        self.analysis_index = [r for r in self.analysis_index if r.asset_id != asset_id]
        artifact_ids = {item.artifact_id for item in self.artifacts if item.source_asset_id == asset_id}
        self.artifacts = [item for item in self.artifacts if item.source_asset_id != asset_id]
        self.graphs = [
            item for item in self.graphs if str(item.get("root_asset_id", "")) != asset_id
        ]
        face_ids = {face.face_id for face in self.faces if face.asset_id == asset_id}
        for face_id in face_ids:
            self.remove_face_cascade(face_id)
        self.inference_runs = [
            run for run in self.inference_runs if run.asset_id != asset_id
        ]
        self.artifacts = [
            item
            for item in self.artifacts
            if item.artifact_id not in artifact_ids and item.source_asset_id != asset_id
        ]
        self.updated_at = utc_now_iso()
        return asset

    def add_roi(self, roi: RegionOfInterest) -> None:
        self.rois.append(roi)
        self.updated_at = utc_now_iso()

    def remove_roi(self, roi_id: str) -> RegionOfInterest | None:
        roi = self.find_roi(roi_id)
        if roi is not None:
            self.rois.remove(roi)
            self.analysis_index = [r for r in self.analysis_index if r.roi_id != roi_id]
            self.updated_at = utc_now_iso()
        return roi

    def add_analysis(self, run: AnalysisRun) -> None:
        self.analysis_index.append(run)
        self.updated_at = utc_now_iso()

    # ------------------------------------------------------- derived artifacts
    def add_artifact(self, artifact: Artifact) -> None:
        existing = self.find_artifact(artifact.artifact_id)
        if existing is not None:
            return
        self.artifacts.append(artifact)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def find_artifact(self, artifact_id: str) -> Artifact | None:
        return next((item for item in self.artifacts if item.artifact_id == artifact_id), None)

    def artifacts_for(self, asset_id: str) -> list[Artifact]:
        return [item for item in self.artifacts if item.source_asset_id == asset_id]

    def remove_artifact(self, artifact_id: str) -> Artifact | None:
        artifact = self.find_artifact(artifact_id)
        if artifact is not None:
            self.artifacts.remove(artifact)
            self.updated_at = utc_now_iso()
        return artifact

    def upsert_graph(self, graph: dict[str, Any]) -> None:
        graph_id = str(graph.get("graph_id", ""))
        self.graphs = [item for item in self.graphs if str(item.get("graph_id")) != graph_id]
        self.graphs.append(graph)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def upsert_workflow(self, workflow: dict[str, Any]) -> None:
        workflow_id = str(workflow.get("workflow_id", ""))
        self.workflows = [
            item for item in self.workflows if str(item.get("workflow_id")) != workflow_id
        ]
        self.workflows.append(workflow)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def upsert_workflow_run(self, run: dict[str, Any]) -> None:
        run_id = str(run.get("run_id", ""))
        self.workflow_runs = [
            item for item in self.workflow_runs if str(item.get("run_id")) != run_id
        ]
        self.workflow_runs.append(run)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def add_inference_run(self, run: InferenceRun) -> None:
        self.inference_runs.append(run)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def add_model_ref(self, model_id: str, checksum: str) -> None:
        self.model_refs = [item for item in self.model_refs if item.get("model_id") != model_id]
        self.model_refs.append({"model_id": model_id, "checksum": checksum})
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    # -------------------------------------------------------------- facial data
    def add_face(self, face: FaceRecord) -> None:
        self.faces.append(face)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def face_ids_for(self, asset_id: str) -> list[str]:
        return [face.face_id for face in self.faces if face.asset_id == asset_id]

    def find_face(self, face_id: str) -> FaceRecord | None:
        return next((face for face in self.faces if face.face_id == face_id), None)

    def add_landmarks(self, record: LandmarkRecord) -> None:
        self.landmarks = [
            item for item in self.landmarks if item.face_id != record.face_id
        ]
        self.landmarks.append(record)
        self.updated_at = utc_now_iso()

    def landmarks_for(self, face_id: str) -> LandmarkRecord | None:
        return next((item for item in self.landmarks if item.face_id == face_id), None)

    def add_segmentation(self, record: SegmentationRecord) -> None:
        self.segmentations = [
            item for item in self.segmentations if item.face_id != record.face_id
        ]
        self.segmentations.append(record)
        self.updated_at = utc_now_iso()

    def segmentations_for(self, face_id: str) -> list[SegmentationRecord]:
        return [item for item in self.segmentations if item.face_id == face_id]

    def add_measurement(self, record: MeasurementRecord) -> None:
        self.measurements = [
            item for item in self.measurements if item.face_id != record.face_id
        ]
        self.measurements.append(record)
        self.updated_at = utc_now_iso()

    def measurement_for(self, face_id: str) -> MeasurementRecord | None:
        return next((item for item in self.measurements if item.face_id == face_id), None)

    def add_review(self, record: ReviewRecord) -> None:
        self.reviews.append(record)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    # --------------------------------------------------- biometric identities
    def add_person(self, person: PersonProfile) -> None:
        self.persons.append(person)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def find_person(self, person_id: str) -> PersonProfile | None:
        return next((p for p in self.persons if p.person_id == person_id), None)

    def add_template(self, template: TemplateRecord) -> None:
        self.biometric_templates.append(template)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def find_template(self, template_id: str) -> TemplateRecord | None:
        return next((t for t in self.biometric_templates if t.template_id == template_id), None)

    def templates_for(self, person_id: str) -> list[TemplateRecord]:
        return [t for t in self.biometric_templates if t.person_id == person_id]

    def template_ids(self) -> set[str]:
        return {t.template_id for t in self.biometric_templates}

    def remove_person_cascade(self, person_id: str) -> dict[str, int]:
        """Remove a person and all their template metadata (vectors are
        purged from the encrypted gallery by the biometric service, or by
        reconciliation at the next unlock)."""
        person = self.find_person(person_id)
        if person is None:
            return {"persons": 0, "templates": 0}
        templates = self.templates_for(person_id)
        self.persons = [p for p in self.persons if p.person_id != person_id]
        self.biometric_templates = [
            t for t in self.biometric_templates if t.person_id != person_id
        ]
        self.updated_at = utc_now_iso()
        return {"persons": 1, "templates": len(templates)}

    # ------------------------------------------------- matching test sets/runs
    def add_test_set(self, test_set: TestSetRecord) -> None:
        self.test_sets.append(test_set)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def find_test_set(self, test_set_id: str) -> TestSetRecord | None:
        return next((s for s in self.test_sets if s.test_set_id == test_set_id), None)

    def remove_test_set(self, test_set_id: str) -> TestSetRecord | None:
        test_set = self.find_test_set(test_set_id)
        if test_set is None:
            return None
        self.test_sets = [s for s in self.test_sets if s.test_set_id != test_set_id]
        self.match_runs = [r for r in self.match_runs if r.test_set_id != test_set_id]
        self.updated_at = utc_now_iso()
        return test_set

    def add_match_run(self, run: MatchRunRecord) -> None:
        self.match_runs.append(run)
        self.upgrade_schema()
        self.updated_at = utc_now_iso()

    def find_match_run(self, run_id: str) -> MatchRunRecord | None:
        return next((r for r in self.match_runs if r.run_id == run_id), None)

    def remove_match_run(self, run_id: str) -> MatchRunRecord | None:
        run = self.find_match_run(run_id)
        if run is None:
            return None
        self.match_runs = [r for r in self.match_runs if r.run_id != run_id]
        self.updated_at = utc_now_iso()
        return run

    def remove_face_cascade(self, face_id: str) -> dict[str, int]:
        """Remove every record and reference that belongs to one face."""
        face = self.find_face(face_id)
        if face is None:
            return {"faces": 0, "landmarks": 0, "segmentations": 0, "measurements": 0, "reviews": 0}
        counts = {"faces": 1, "landmarks": 0, "segmentations": 0, "measurements": 0, "reviews": 0, "artifacts": 0, "biometric_templates": 0}
        removed_templates = [t for t in self.biometric_templates if t.face_id == face_id]
        counts["biometric_templates"] = len(removed_templates)
        self.biometric_templates = [t for t in self.biometric_templates if t.face_id != face_id]
        self.faces = [item for item in self.faces if item.face_id != face_id]
        landmarks = [item for item in self.landmarks if item.face_id == face_id]
        counts["landmarks"] = len(landmarks)
        self.landmarks = [item for item in self.landmarks if item.face_id != face_id]
        segmentations = [item for item in self.segmentations if item.face_id == face_id]
        counts["segmentations"] = len(segmentations)
        self.segmentations = [item for item in self.segmentations if item.face_id != face_id]
        measurements = [item for item in self.measurements if item.face_id == face_id]
        counts["measurements"] = len(measurements)
        self.measurements = [item for item in self.measurements if item.face_id != face_id]
        reviews = [item for item in self.reviews if item.target_id == face_id]
        counts["reviews"] = len(reviews)
        self.reviews = [item for item in self.reviews if item.target_id != face_id]
        # PR-08 cascade: also drop artifact-index entries owned by this face
        # (landmark geometry / parsing masks carry metadata["face_id"]).
        face_artifacts = [a for a in self.artifacts if a.metadata.get("face_id") == face_id]
        counts["artifacts"] = len(face_artifacts)
        self.artifacts = [a for a in self.artifacts if a.metadata.get("face_id") != face_id]
        # Exports referencing removed artifacts lose their index row too.
        removed_ids = {a.artifact_id for a in face_artifacts}
        self.exports = [e for e in self.exports if e.get("artifact_id") not in removed_ids]
        self.updated_at = utc_now_iso()
        return counts

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "format": "pecha.project",
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "created_with_version": self.created_with_version,
            "saved_with_version": self.saved_with_version,
            "settings": dict(self.settings),
            "asset_counter": self.asset_counter,
            "assets": [a.to_dict() for a in self.assets],
            "rois": [r.to_dict() for r in self.rois],
            "analysis_index": [r.to_dict() for r in self.analysis_index],
        }
        if self.schema_version >= 2 or self.has_v2_content:
            data.update(
                {
                    "artifacts": [item.to_dict() for item in self.artifacts],
                    "graphs": [dict(item) for item in self.graphs],
                    "inference_runs": [run.to_dict() for run in self.inference_runs],
                    "workflows": [dict(item) for item in self.workflows],
                    "workflow_runs": [dict(item) for item in self.workflow_runs],
                    "model_refs": [dict(item) for item in self.model_refs],
                    "faces": [face.to_dict() for face in self.faces],
                    "landmarks": [record.to_dict() for record in self.landmarks],
                    "segmentations": [record.to_dict() for record in self.segmentations],
                    "measurements": [record.to_dict() for record in self.measurements],
                    "reviews": [record.to_dict() for record in self.reviews],
                    "exports": [dict(item) for item in self.exports],
                    "facial_settings": dict(self.facial_settings),
                    "persons": [person.to_dict() for person in self.persons],
                    "biometric_templates": [t.to_dict() for t in self.biometric_templates],
                    "test_sets": [s.to_dict() for s in self.test_sets],
                    "match_runs": [r.to_dict() for r in self.match_runs],
                }
            )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        project = cls(
            name=str(data.get("name", "Untitled")),
            project_id=str(data.get("project_id", new_id())),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            schema_version=int(data.get("schema_version", DEFAULT_PROJECT_SCHEMA_VERSION)),
            created_with_version=str(data.get("created_with_version", __version__)),
            saved_with_version=str(data.get("saved_with_version", __version__)),
            settings=dict(data.get("settings") or {}),
            asset_counter=int(data.get("asset_counter", 0)),
            assets=[ImageAsset.from_dict(a) for a in data.get("assets", [])],
            rois=[RegionOfInterest.from_dict(r) for r in data.get("rois", [])],
            analysis_index=[AnalysisRun.from_dict(r) for r in data.get("analysis_index", [])],
            artifacts=[Artifact.from_dict(item) for item in data.get("artifacts", [])],
            graphs=[dict(item) for item in data.get("graphs", [])],
            inference_runs=[InferenceRun.from_dict(item) for item in data.get("inference_runs", [])],
            workflows=[dict(item) for item in data.get("workflows", [])],
            workflow_runs=[dict(item) for item in data.get("workflow_runs", [])],
            model_refs=[dict(item) for item in data.get("model_refs", [])],
            faces=[FaceRecord.from_dict(item) for item in data.get("faces", [])],
            landmarks=[LandmarkRecord.from_dict(item) for item in data.get("landmarks", [])],
            segmentations=[
                SegmentationRecord.from_dict(item) for item in data.get("segmentations", [])
            ],
            measurements=[
                MeasurementRecord.from_dict(item) for item in data.get("measurements", [])
            ],
            reviews=[ReviewRecord.from_dict(item) for item in data.get("reviews", [])],
            exports=[dict(item) for item in data.get("exports", [])],
            facial_settings=dict(data.get("facial_settings") or {}),
            persons=[PersonProfile.from_dict(p) for p in data.get("persons", [])],
            biometric_templates=[
                TemplateRecord.from_dict(t) for t in data.get("biometric_templates", [])
            ],
            test_sets=[TestSetRecord.from_dict(s) for s in data.get("test_sets", [])],
            match_runs=[MatchRunRecord.from_dict(r) for r in data.get("match_runs", [])],
        )
        if project.asset_counter < len(project.assets):
            project.asset_counter = len(project.assets)
        return project
