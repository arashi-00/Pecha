"""Face-lane pipeline: download candidates, embed faces, FAISS re-rank.

Reuses Pecha's existing biometric chain — detector → lm5 landmarks
(baseline box geometry, upgraded by an admitted ONNX landmarks model
when present) → ArcFace embedder — and ranks candidates with the
Phase-0 ``VectorIndex``. Scores are cosine similarities against an
*uncalibrated* default threshold (see ``docs/biometric-recognition.md``);
they are investigative leads, not identification proof.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from pecha.domain.errors import PechaError, UserInputError
from pecha.infrastructure.facial import baseline
from pecha.infrastructure.facial.detector import FaceCandidate, default_detector
from pecha.infrastructure.vector_index import VectorIndex
from pecha.infrastructure.websearch.client import WebImageResult
from pecha.infrastructure.websearch.downloader import decode_image, fetch_all

log = logging.getLogger("pecha.application.websearch.faces")

ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True, slots=True)
class ScoredWebResult:
    """A web image result with its face-similarity score (None = no face)."""

    result: WebImageResult
    score: float | None
    face_count: int = 0


class FaceSearchPipeline:
    """Embeds faces in downloaded candidates and ranks them by probe."""

    def __init__(
        self,
        *,
        embedder_factory: Callable[[], Any] | None = None,
        landmarks_factory: Callable[[], Any] | None = None,
        detector: Any | None = None,
        allow_private_downloads: bool = False,
    ) -> None:
        self._embedder_factory = embedder_factory
        self._landmarks_factory = landmarks_factory
        self._detector = detector
        self._embedder: Any = None
        self._landmarks_provider: Any = None
        self._landmarks_resolved = False
        self.allow_private_downloads = allow_private_downloads

    # -- component resolution (mirrors BiometricService) ----------------------

    def _detector_now(self) -> Any:
        if self._detector is not None:
            return self._detector
        resolved = default_detector()
        if resolved is None:
            raise UserInputError(
                "Face detection is unavailable (install the `opencv` extra: "
                "pip install -e '.[opencv]'). Web candidates need automatic "
                "detection."
            )
        self._detector = resolved
        return resolved

    def _embedder_now(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        if self._embedder_factory is not None:
            self._embedder = self._embedder_factory()
            return self._embedder
        raise UserInputError(
            "No face recognition model is configured. Import an ArcFace-style "
            "ONNX model in ML/DL Studio with task 'face_embedding', license "
            "it and admit it, then try again."
        )

    def _landmarks_now(self) -> Any | None:
        if not self._landmarks_resolved:
            self._landmarks_resolved = True
            if self._landmarks_factory is not None:
                try:
                    self._landmarks_provider = self._landmarks_factory()
                except Exception:  # noqa: BLE001 - baseline fallback, recorded
                    self._landmarks_provider = None
        return self._landmarks_provider

    # -- embedding --------------------------------------------------------------

    def _embed_candidates(
        self, array: np.ndarray
    ) -> list[tuple[FaceCandidate, np.ndarray]]:
        detector = self._detector_now()
        embedder = self._embedder_now()
        provider = self._landmarks_now()
        embedded: list[tuple[FaceCandidate, np.ndarray]] = []
        for candidate in detector.detect(array):
            if candidate.landmarks:
                points = [list(point) for point in candidate.landmarks]
                try:
                    vector = np.asarray(embedder.embed(array, points), dtype=np.float64)
                except Exception as exc:  # noqa: BLE001 - one bad face must not sink the batch
                    log.warning("Face embedding failed for one candidate: %s", exc)
                    continue
                if vector.size and np.all(np.isfinite(vector)):
                    embedded.append((candidate, vector))
                continue
            points = baseline.derive_lm5(candidate.box)
            if provider is not None:
                try:
                    points = provider.landmarks_for_box(array, candidate.box)
                except Exception as exc:  # noqa: BLE001 - baseline fallback
                    log.warning("Landmarks model failed; using baseline points: %s", exc)
            try:
                vector = np.asarray(embedder.embed(array, points), dtype=np.float64)
            except Exception as exc:  # noqa: BLE001 - one bad face must not sink the batch
                log.warning("Face embedding failed for one candidate: %s", exc)
                continue
            if vector.size and np.all(np.isfinite(vector)):
                embedded.append((candidate, vector))
        return embedded

    def embed_faces(self, array: np.ndarray) -> list[np.ndarray]:
        """All face embeddings found in one decoded image."""
        return [vector for _, vector in self._embed_candidates(array)]

    def embed_probe(self, array: np.ndarray) -> np.ndarray:
        """Embedding of the most prominent face in a probe image."""
        embedded = self._embed_candidates(array)
        if not embedded:
            raise UserInputError(
                "No face found in the probe image. Use a clear, front-facing "
                "photo and try again (detection quality depends on the detector model)."
            )

        def prominence(item: tuple[FaceCandidate, np.ndarray]) -> tuple[float, float]:
            candidate = item[0]
            score = float(candidate.score) if candidate.score is not None else 0.0
            area = float(candidate.box[2] * candidate.box[3])
            return (score, area)

        return max(embedded, key=prominence)[1]

    # -- ranking ------------------------------------------------------------------

    def rank(
        self,
        results: Sequence[WebImageResult],
        probe_vector: np.ndarray,
        *,
        token: Any = None,
        progress: ProgressFn | None = None,
    ) -> list[ScoredWebResult]:
        """Score every result by best-face cosine against ``probe_vector``.

        Downloads are sequential and bounded (downloader caps). Results
        with no detectable/embedding face score ``None`` and sort last.
        """
        probe = np.asarray(probe_vector, dtype=np.float64).reshape(-1)
        if probe.size == 0 or not np.all(np.isfinite(probe)):
            raise UserInputError("probe embedding is empty or non-finite")

        per_result: list[list[np.ndarray]] = [[] for _ in results]
        total = max(1, len(results))
        urls = [
            (index, result.thumbnail_url or result.image_url)
            for index, result in enumerate(results)
            if result.thumbnail_url or result.image_url
        ]
        if token is not None:
            token.raise_if_cancelled()
        fetched = fetch_all(urls, allow_private=self.allow_private_downloads)
        failures = len(urls) - len(fetched)
        for index in range(len(results)):
            if token is not None:
                token.raise_if_cancelled()
            data = fetched.get(index)
            if data is not None:
                try:
                    per_result[index] = self.embed_faces(decode_image(data))
                except PechaError as exc:
                    failures += 1
                    log.warning("Web candidate skipped: %s", exc)
            if progress is not None:
                progress(
                    (index + 1) / total,
                    f"Matching faces in {index + 1}/{len(results)} images",
                )
        if failures:
            log.info("Web face search: %d candidate(s) failed to download/decode", failures)

        scored: list[ScoredWebResult] = [
            ScoredWebResult(result, None, 0) for result in results
        ]
        flat_ids: list[str] = []
        flat_vectors: list[np.ndarray] = []
        owner: dict[str, int] = {}
        for index, vectors in enumerate(per_result):
            for face_index, vector in enumerate(vectors):
                if vector.size != probe.size:
                    continue
                vid = f"r{index}f{face_index}"
                flat_ids.append(vid)
                flat_vectors.append(vector)
                owner[vid] = index
        if flat_ids:
            index = VectorIndex(int(probe.size))
            index.add(flat_ids, np.stack(flat_vectors))
            for hit in index.search(probe, top_k=len(flat_ids)):
                result_index = owner[hit.vector_id]
                current = scored[result_index]
                if current.score is None or hit.score > current.score:
                    scored[result_index] = ScoredWebResult(
                        current.result, hit.score, len(per_result[result_index])
                    )
        scored.sort(
            key=lambda item: (item.score is None, -(item.score or 0.0), item.result.rank)
        )
        return scored
