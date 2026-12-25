"""Biometric recognition records (rescope: face templates + persons).

A ``TemplateRecord`` is *metadata only*: the embedding vector itself is a
biometric template and lives exclusively in the project's encrypted gallery
(see :mod:`pecha.infrastructure.biometric.gallery_store`). The manifest
therefore never contains a raw embedding. Person display names are stored in
the manifest and are project-local PII; treat the project folder accordingly.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_person_id() -> str:
    return "person_" + uuid.uuid4().hex[:12]


def new_template_id() -> str:
    return "tmpl_" + uuid.uuid4().hex[:12]


@dataclass(slots=True)
class PersonProfile:
    """An enrolled identity inside one project (never shared across projects)."""

    person_id: str
    display_name: str
    created_at: str = field(default_factory=_utc_now)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "display_name": self.display_name,
            "created_at": self.created_at,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonProfile":
        return cls(
            person_id=str(data.get("person_id", new_person_id())),
            display_name=str(data.get("display_name", "")),
            created_at=str(data.get("created_at", _utc_now())),
            note=str(data.get("note", "")),
        )


@dataclass(slots=True)
class TemplateRecord:
    """Provenance metadata for one encrypted template vector.

    ``landmark_source`` records how the alignment landmarks were obtained
    (``model`` / ``baseline.geometry`` / ``manual``); baseline-derived points
    are proportional estimates, so templates carry a lower expected quality.
    """

    template_id: str
    person_id: str
    face_id: str = ""
    asset_id: str = ""
    model_id: str = ""
    model_checksum: str = ""
    embedding_dim: int = 0
    landmark_schema_id: str = "pecha.lm5"
    landmark_source: str = "baseline.geometry"
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "person_id": self.person_id,
            "face_id": self.face_id,
            "asset_id": self.asset_id,
            "model_id": self.model_id,
            "model_checksum": self.model_checksum,
            "embedding_dim": int(self.embedding_dim),
            "landmark_schema_id": self.landmark_schema_id,
            "landmark_source": self.landmark_source,
            "created_at": self.created_at,
            "vector_storage": "encrypted_gallery_only",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemplateRecord":
        return cls(
            template_id=str(data.get("template_id", new_template_id())),
            person_id=str(data.get("person_id", "")),
            face_id=str(data.get("face_id", "")),
            asset_id=str(data.get("asset_id", "")),
            model_id=str(data.get("model_id", "")),
            model_checksum=str(data.get("model_checksum", "")),
            embedding_dim=int(data.get("embedding_dim", 0) or 0),
            landmark_schema_id=str(data.get("landmark_schema_id", "pecha.lm5")),
            landmark_source=str(data.get("landmark_source", "baseline.geometry")),
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """1:1 decision: cosine similarity against a threshold."""

    score: float
    threshold: float
    decision: str  # "match" | "no_match"
    model_id: str = ""
    model_checksum: str = ""

    @property
    def matched(self) -> bool:
        return self.decision == "match"

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": float(self.score),
            "threshold": float(self.threshold),
            "decision": self.decision,
            "model_id": self.model_id,
            "model_checksum": self.model_checksum,
        }


@dataclass(frozen=True, slots=True)
class IdentificationCandidate:
    """One ranked 1:N candidate (best template of that person)."""

    person_id: str
    display_name: str
    score: float
    template_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "display_name": self.display_name,
            "score": float(self.score),
            "template_id": self.template_id,
        }


# ---------------------------------------------------------- matching test sets
def new_test_set_id() -> str:
    return "testset_" + uuid.uuid4().hex[:12]


def new_test_image_id() -> str:
    return "testimg_" + uuid.uuid4().hex[:12]


def new_match_run_id() -> str:
    return "matchrun_" + uuid.uuid4().hex[:12]


@dataclass(slots=True)
class TestImageRecord:
    """One image in a matching test set (separate from library assets).

    ``project_path`` is relative to the project root; copies live under
    ``biometric/testsets/<test_set_id>/`` and never appear in the Library.
    """

    test_image_id: str
    test_set_id: str
    filename: str
    project_path: str = ""
    source_name: str = ""
    width: int = 0
    height: int = 0
    checksum: str = ""
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_image_id": self.test_image_id,
            "test_set_id": self.test_set_id,
            "filename": self.filename,
            "project_path": self.project_path,
            "source_name": self.source_name,
            "width": int(self.width),
            "height": int(self.height),
            "checksum": self.checksum,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TestImageRecord":
        return cls(
            test_image_id=str(data.get("test_image_id", new_test_image_id())),
            test_set_id=str(data.get("test_set_id", "")),
            filename=str(data.get("filename", "")),
            project_path=str(data.get("project_path", "")),
            source_name=str(data.get("source_name", "")),
            width=int(data.get("width", 0) or 0),
            height=int(data.get("height", 0) or 0),
            checksum=str(data.get("checksum", "")),
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(slots=True)
class TestSetRecord:
    """A named, separately-imported set of images used only for matching runs."""

    test_set_id: str
    name: str
    images: list[TestImageRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_set_id": self.test_set_id,
            "name": self.name,
            "images": [img.to_dict() for img in self.images],
            "warnings": list(self.warnings),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TestSetRecord":
        return cls(
            test_set_id=str(data.get("test_set_id", new_test_set_id())),
            name=str(data.get("name", "Test set")),
            images=[TestImageRecord.from_dict(i) for i in data.get("images", [])],
            warnings=[str(w) for w in data.get("warnings", [])],
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(slots=True)
class MatchResultRecord:
    """Per-test-image outcome of one matching run (score only, no vector).

    ``status`` is ``matched`` | ``no_match`` | ``no_face`` | ``failed``.
    ``auxiliary`` carries supporting detector/measurement outputs for the
    best-scoring face (detector id/score, box, interocular distance).
    """

    test_image_id: str
    filename: str
    status: str
    score: float | None = None
    face_count: int = 0
    best_face_index: int = -1
    auxiliary: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_image_id": self.test_image_id,
            "filename": self.filename,
            "status": self.status,
            "score": float(self.score) if self.score is not None else None,
            "face_count": int(self.face_count),
            "best_face_index": int(self.best_face_index),
            "auxiliary": dict(self.auxiliary),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatchResultRecord":
        score = data.get("score")
        return cls(
            test_image_id=str(data.get("test_image_id", "")),
            filename=str(data.get("filename", "")),
            status=str(data.get("status", "failed")),
            score=float(score) if score is not None else None,
            face_count=int(data.get("face_count", 0) or 0),
            best_face_index=int(data.get("best_face_index", -1)),
            auxiliary=dict(data.get("auxiliary", {}) or {}),
            error=str(data.get("error", "")),
        )


@dataclass(slots=True)
class MatchRunRecord:
    """A persisted matching run: reference, model, threshold and results."""

    run_id: str
    test_set_id: str
    reference_kind: str  # "person" | "face"
    threshold: float
    reference_person_id: str = ""
    reference_person_name: str = ""
    reference_face_id: str = ""
    model_id: str = ""
    model_checksum: str = ""
    results: list[MatchResultRecord] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)

    @property
    def summary(self) -> dict[str, int]:
        counts = {"total": len(self.results), "matched": 0, "no_match": 0, "no_face": 0, "failed": 0}
        for r in self.results:
            if r.status in counts:
                counts[r.status] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "test_set_id": self.test_set_id,
            "reference_kind": self.reference_kind,
            "reference_person_id": self.reference_person_id,
            "reference_person_name": self.reference_person_name,
            "reference_face_id": self.reference_face_id,
            "model_id": self.model_id,
            "model_checksum": self.model_checksum,
            "threshold": float(self.threshold),
            "summary": self.summary,
            "results": [r.to_dict() for r in self.results],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatchRunRecord":
        return cls(
            run_id=str(data.get("run_id", new_match_run_id())),
            test_set_id=str(data.get("test_set_id", "")),
            reference_kind=str(data.get("reference_kind", "face")),
            threshold=float(data.get("threshold", 0.4) or 0.4),
            reference_person_id=str(data.get("reference_person_id", "")),
            reference_person_name=str(data.get("reference_person_name", "")),
            reference_face_id=str(data.get("reference_face_id", "")),
            model_id=str(data.get("model_id", "")),
            model_checksum=str(data.get("model_checksum", "")),
            results=[MatchResultRecord.from_dict(r) for r in data.get("results", [])],
            created_at=str(data.get("created_at", _utc_now())),
        )
