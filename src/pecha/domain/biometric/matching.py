"""Embedding comparison math: cosine similarity, 1:1 verify, 1:N identify.

Pure functions over plain sequences (no I/O, no Qt, no model knowledge).
Embeddings must be finite, non-zero and share a dimension; callers compare
only templates produced by the same model ``(model_id, model_checksum)`` —
the service layer enforces that, these helpers enforce shape sanity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pecha.domain.biometric.records import IdentificationCandidate, VerificationResult
from pecha.domain.errors import UserInputError

# Cosine threshold for ArcFace-style embeddings. This is a starting point,
# NOT a validated operating point for any particular population or camera;
# operators must calibrate it on their own authorised data. See
# docs/biometric-recognition.md.
DEFAULT_THRESHOLD = 0.40


def _as_unit_vector(values: Sequence[float], *, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise UserInputError(f"{label} embedding is empty")
    if not np.all(np.isfinite(vector)):
        raise UserInputError(f"{label} embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise UserInputError(f"{label} embedding is a zero vector")
    return vector / norm


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1] (inputs are unit-normalised internally)."""
    va = _as_unit_vector(a, label="first")
    vb = _as_unit_vector(b, label="second")
    if va.shape != vb.shape:
        raise UserInputError(
            f"embedding dimensions differ ({va.size} vs {vb.size}); "
            "templates from different models cannot be compared"
        )
    return float(np.dot(va, vb))


def _check_threshold(threshold: float) -> float:
    value = float(threshold)
    if not -1.0 <= value <= 1.0:
        raise UserInputError(f"threshold must be within [-1, 1], got {value}")
    return value


def verify_embeddings(
    a: Sequence[float],
    b: Sequence[float],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    model_id: str = "",
    model_checksum: str = "",
) -> VerificationResult:
    """1:1 verification decision for two embeddings."""
    limit = _check_threshold(threshold)
    score = cosine_similarity(a, b)
    return VerificationResult(
        score=score,
        threshold=limit,
        decision="match" if score >= limit else "no_match",
        model_id=model_id,
        model_checksum=model_checksum,
    )


def verify_against_templates(
    probe: Sequence[float],
    templates: Sequence[Sequence[float]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    model_id: str = "",
    model_checksum: str = "",
) -> VerificationResult:
    """1:1 verify a probe against one person's templates (max score wins)."""
    limit = _check_threshold(threshold)
    if not templates:
        raise UserInputError("no templates to verify against")
    score = max(cosine_similarity(probe, template) for template in templates)
    return VerificationResult(
        score=score,
        threshold=limit,
        decision="match" if score >= limit else "no_match",
        model_id=model_id,
        model_checksum=model_checksum,
    )


def identify(
    probe: Sequence[float],
    gallery: Sequence[tuple[str, str, str, Sequence[float]]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = 5,
) -> list[IdentificationCandidate]:
    """1:N identification ranking.

    ``gallery`` rows are ``(person_id, display_name, template_id, embedding)``.
    Each person's score is the maximum cosine over their templates; only
    candidates at or above ``threshold`` are returned, best first.
    """
    limit = _check_threshold(threshold)
    if top_k <= 0:
        raise UserInputError("top_k must be positive")
    best: dict[str, IdentificationCandidate] = {}
    for person_id, display_name, template_id, embedding in gallery:
        score = cosine_similarity(probe, embedding)
        current = best.get(person_id)
        if current is None or score > current.score:
            best[person_id] = IdentificationCandidate(
                person_id=person_id,
                display_name=display_name,
                score=score,
                template_id=template_id,
            )
    ranked = sorted(
        (c for c in best.values() if c.score >= limit),
        key=lambda c: c.score,
        reverse=True,
    )
    return ranked[: int(top_k)]
