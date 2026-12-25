"""Facial-analysis data model (ADR-033).

Model output, manual corrections and reviewed results are distinct kinds and
are never merged. Face identifiers are scoped to one run and one image.
Persistent person identities exist only as explicit biometric enrollments
(:mod:`pecha.domain.biometric.records`) created by the operator inside the
encrypted gallery — geometry records themselves carry no identity.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_run_id() -> str:
    return "run_" + uuid.uuid4().hex[:12]


class ReviewStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    ACCEPTED = "accepted"
    CORRECTED = "corrected"
    REJECTED = "rejected"


class BoxSource(str, Enum):
    MODEL = "model"
    MANUAL = "manual"
    REVIEWED = "reviewed"


class OutputKind(str, Enum):
    BOX = "box"
    LANDMARKS = "landmarks"
    MASK = "mask"


@dataclass(slots=True)
class FaceRecord:
    face_id: str
    run_id: str
    asset_id: str
    input_artifact_id: str = ""
    box_model: tuple[float, float, float, float] | None = None
    box_reviewed: tuple[float, float, float, float] | None = None
    score: float | None = None
    review_status: str = ReviewStatus.UNREVIEWED.value
    detector: str = ""
    detector_version: str = ""
    scale_factors: dict[str, float] = field(default_factory=dict)
    coordinate_convention: str = "pecha.corner.v1"
    created_at: str = field(default_factory=_utc_now)

    @property
    def effective_box(self) -> tuple[float, float, float, float] | None:
        return self.box_reviewed or self.box_model

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_id": self.face_id,
            "run_id": self.run_id,
            "asset_id": self.asset_id,
            "input_artifact_id": self.input_artifact_id,
            "box_model": list(self.box_model) if self.box_model else None,
            "box_reviewed": list(self.box_reviewed) if self.box_reviewed else None,
            "score": self.score,
            "review_status": self.review_status,
            "detector": self.detector,
            "detector_version": self.detector_version,
            "scale_factors": dict(self.scale_factors),
            "coordinate_convention": self.coordinate_convention,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FaceRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key in known:
            if key not in data:
                continue
            value = data[key]
            if key in {"box_model", "box_reviewed"}:
                kwargs[key] = tuple(float(v) for v in value) if value else None
            elif key == "scale_factors":
                kwargs[key] = dict(value or {})
            else:
                kwargs[key] = value
        return cls(**kwargs)


@dataclass(slots=True)
class LandmarkRecord:
    record_id: str
    face_id: str
    schema_id: str
    points: list[list[float]]
    confidence: list[float] = field(default_factory=list)
    visibility: list[bool] = field(default_factory=list)
    model_id: str = ""
    model_checksum: str = ""
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "face_id": self.face_id,
            "schema_id": self.schema_id,
            "points": [list(map(float, point)) for point in self.points],
            "confidence": list(self.confidence),
            "visibility": list(self.visibility),
            "model_id": self.model_id,
            "model_checksum": self.model_checksum,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LandmarkRecord":
        return cls(
            record_id=str(data.get("record_id", "lm_" + uuid.uuid4().hex[:8])),
            face_id=str(data.get("face_id", "")),
            schema_id=str(data.get("schema_id", "pecha.lm5")),
            points=[[float(v) for v in point] for point in data.get("points", [])],
            confidence=[float(v) for v in data.get("confidence", [])],
            visibility=[bool(v) for v in data.get("visibility", [])],
            model_id=str(data.get("model_id", "")),
            model_checksum=str(data.get("model_checksum", "")),
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(slots=True)
class SegmentationRecord:
    record_id: str
    face_id: str
    taxonomy_id: str
    label_map_artifact_id: str
    task: str = "semantic"
    architecture: str = ""
    model_id: str = ""
    per_label_confidence: dict[str, float] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "face_id": self.face_id,
            "taxonomy_id": self.taxonomy_id,
            "label_map_artifact_id": self.label_map_artifact_id,
            "task": self.task,
            "architecture": self.architecture,
            "model_id": self.model_id,
            "per_label_confidence": dict(self.per_label_confidence),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SegmentationRecord":
        return cls(
            record_id=str(data.get("record_id", "seg_" + uuid.uuid4().hex[:8])),
            face_id=str(data.get("face_id", "")),
            taxonomy_id=str(data.get("taxonomy_id", "pecha.facelabels.v1")),
            label_map_artifact_id=str(data.get("label_map_artifact_id", "")),
            task=str(data.get("task", "semantic")),
            architecture=str(data.get("architecture", "")),
            model_id=str(data.get("model_id", "")),
            per_label_confidence={k: float(v) for k, v in (data.get("per_label_confidence") or {}).items()},
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(slots=True)
class MeasurementRecord:
    record_id: str
    face_id: str
    landmark_record_id: str
    measurements: dict[str, float]
    units: dict[str, str] = field(default_factory=dict)
    validity: dict[str, bool] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "face_id": self.face_id,
            "landmark_record_id": self.landmark_record_id,
            "measurements": dict(self.measurements),
            "units": dict(self.units),
            "validity": dict(self.validity),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeasurementRecord":
        return cls(
            record_id=str(data.get("record_id", "meas_" + uuid.uuid4().hex[:8])),
            face_id=str(data.get("face_id", "")),
            landmark_record_id=str(data.get("landmark_record_id", "")),
            measurements={k: float(v) for k, v in (data.get("measurements") or {}).items()},
            units={k: str(v) for k, v in (data.get("units") or {}).items()},
            validity={k: bool(v) for k, v in (data.get("validity") or {}).items()},
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(slots=True)
class InferenceRun:
    run_id: str
    asset_id: str
    image_checksum: str
    model_id: str
    model_checksum: str
    task: str
    runtime: str = ""
    provider: str = "cpu"
    threads: int = 1
    parameters: dict[str, Any] = field(default_factory=dict)
    input_conversions: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    started_at: str = field(default_factory=_utc_now)
    completed_at: str = ""
    status: str = "succeeded"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "asset_id": self.asset_id,
            "image_checksum": self.image_checksum,
            "model_id": self.model_id,
            "model_checksum": self.model_checksum,
            "task": self.task,
            "runtime": self.runtime,
            "provider": self.provider,
            "threads": self.threads,
            "parameters": dict(self.parameters),
            "input_conversions": list(self.input_conversions),
            "timings": dict(self.timings),
            "outputs": dict(self.outputs),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InferenceRun":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key in known:
            if key not in data:
                continue
            value = data[key]
            if key in {"parameters", "timings"}:
                kwargs[key] = {str(k): float(v) if key == "timings" else v for k, v in (value or {}).items()}
            elif key == "input_conversions":
                kwargs[key] = list(value or [])
            elif key == "outputs":
                kwargs[key] = dict(value or {})
            else:
                kwargs[key] = value
        return cls(**kwargs)


@dataclass(slots=True)
class ReviewRecord:
    target_id: str
    outcome: str
    timestamp: str = field(default_factory=_utc_now)
    previous: dict[str, Any] = field(default_factory=dict)
    new: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "outcome": self.outcome,
            "timestamp": self.timestamp,
            "previous": dict(self.previous),
            "new": dict(self.new),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewRecord":
        return cls(
            target_id=str(data.get("target_id", "")),
            outcome=str(data.get("outcome", "")),
            timestamp=str(data.get("timestamp", _utc_now())),
            previous=dict(data.get("previous") or {}),
            new=dict(data.get("new") or {}),
            note=str(data.get("note", "")),
        )
