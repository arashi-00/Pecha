"""Typed, content-addressed derived artifacts (ADR-027).

Everything a computation produces is an :class:`Artifact`: images, gradient
fields, masks, geometry, tables and typed model outputs. Artifacts are
immutable, identified by the SHA-256 of their canonical payload, and carry a
coordinate transform back to the source they were derived from.
"""

from pecha.domain.artifacts.types import (
    Artifact,
    ArtifactInfo,
    ArtifactType,
    CoordinateTransform,
    DtypePolicy,
    ExecClass,
    artifact_id_for,
    hash_array,
    hash_json,
)

__all__ = [
    "Artifact",
    "ArtifactInfo",
    "ArtifactType",
    "CoordinateTransform",
    "DtypePolicy",
    "ExecClass",
    "artifact_id_for",
    "hash_array",
    "hash_json",
]
