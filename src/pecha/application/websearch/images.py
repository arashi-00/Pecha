"""General-image lane: CLIP-style embeddings rank web candidates.

Mirrors the face lane's download/rank skeleton, but embeds the whole
image (and optionally the query text) instead of faces. Vectors here are
general vision embeddings — never biometric templates — so they are not
subject to the encrypted-gallery rules. Typical CLIP cosine scores for
related pairs sit around 0.20–0.35; the panel threshold is exposed so
operators can calibrate per query.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from pecha.application.websearch.faces import ScoredWebResult
from pecha.domain.errors import UserInputError
from pecha.infrastructure.vector_index import VectorIndex
from pecha.infrastructure.websearch.client import WebImageResult
from pecha.infrastructure.websearch.downloader import decode_image, fetch_all

log = logging.getLogger("pecha.application.websearch.images")

ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True, slots=True)
class _EmbedderBundle:
    image_embedder: Any
    text_embedder: Any


class ImageSearchPipeline:
    """Embeds candidate images and ranks them against a probe vector."""

    def __init__(
        self,
        *,
        image_embedder_factory: Callable[[], Any] | None = None,
        text_embedder_factory: Callable[[], Any] | None = None,
        allow_private_downloads: bool = False,
    ) -> None:
        self._image_factory = image_embedder_factory
        self._text_factory = text_embedder_factory
        self._bundle: _EmbedderBundle | None = None
        self.allow_private_downloads = allow_private_downloads

    # -- component resolution ---------------------------------------------------

    def _image_embedder(self) -> Any:
        if self._bundle is not None and self._bundle.image_embedder is not None:
            return self._bundle.image_embedder
        if self._image_factory is None:
            raise UserInputError(
                "Image search is not configured. Import a CLIP-style ONNX "
                "image model in ML/DL Studio with task 'image_embedding', "
                "license it and admit it, then try again."
            )
        embedder = self._image_factory()
        if embedder is None:
            raise UserInputError(
                "No admitted 'image_embedding' model. Import a CLIP-style "
                "ONNX image model in ML/DL Studio, license it and admit it."
            )
        text = self._bundle.text_embedder if self._bundle else None
        self._bundle = _EmbedderBundle(embedder, text)
        return embedder

    def _text_embedder(self) -> Any:
        if self._bundle is not None and self._bundle.text_embedder is not None:
            return self._bundle.text_embedder
        if self._text_factory is None:
            raise UserInputError(
                "Text ranking needs an admitted 'text_embedding' CLIP model "
                "(plus tokenizer.json beside its weights)."
            )
        embedder = self._text_factory()
        if embedder is None:
            raise UserInputError(
                "No admitted 'text_embedding' model. Import a CLIP-style ONNX "
                "text model in ML/DL Studio, license it and admit it."
            )
        image = self._bundle.image_embedder if self._bundle else None
        self._bundle = _EmbedderBundle(image, embedder)
        return embedder

    @property
    def configured(self) -> bool:
        if self._bundle is not None and self._bundle.image_embedder is not None:
            return True
        try:
            if self._image_factory is None:
                return False
            embedder = self._image_factory()
            if embedder is None:
                return False
            # Cache it: probing must not construct a fresh embedder per call.
            text = self._bundle.text_embedder if self._bundle else None
            self._bundle = _EmbedderBundle(embedder, text)
            return True
        except Exception:  # noqa: BLE001 - status probes must not raise
            return False

    # -- embedding --------------------------------------------------------------

    def embed_image(self, array: np.ndarray) -> np.ndarray:
        return np.asarray(self._image_embedder().embed(array), dtype=np.float64)

    def embed_text(self, text: str) -> np.ndarray:
        return np.asarray(self._text_embedder().embed(text), dtype=np.float64)

    def embed_image_file(self, path: Path) -> np.ndarray:
        from pecha.infrastructure.imaging.readers import ReaderRegistry

        return self.embed_image(ReaderRegistry().read(Path(path)).array)

    # -- ranking ------------------------------------------------------------------

    def rank(
        self,
        results: Sequence[WebImageResult],
        probe_vector: np.ndarray,
        *,
        token: Any = None,
        progress: ProgressFn | None = None,
    ) -> list[ScoredWebResult]:
        """Score every result by image-embedding cosine against the probe."""
        embedder = self._image_embedder()
        probe = np.asarray(probe_vector, dtype=np.float64).reshape(-1)
        if probe.size == 0 or not np.all(np.isfinite(probe)):
            raise UserInputError("probe embedding is empty or non-finite")

        vectors: dict[int, np.ndarray] = {}
        total = max(1, len(results))
        urls = [
            (index, result.thumbnail_url or result.image_url)
            for index, result in enumerate(results)
            if result.thumbnail_url or result.image_url
        ]
        if token is not None:
            token.raise_if_cancelled()
        fetched = fetch_all(urls, allow_private=self.allow_private_downloads)
        for index in range(len(results)):
            if token is not None:
                token.raise_if_cancelled()
            data = fetched.get(index)
            if data is not None:
                try:
                    vector = np.asarray(
                        embedder.embed(decode_image(data)), dtype=np.float64
                    ).reshape(-1)
                    if vector.size == probe.size and np.all(np.isfinite(vector)):
                        vectors[index] = vector
                except Exception as exc:  # noqa: BLE001 - one bad candidate must not sink the batch
                    log.warning("Web candidate skipped: %s", exc)
            if progress is not None:
                progress((index + 1) / total, f"Comparing {index + 1}/{len(results)} images")

        scored: list[ScoredWebResult] = [
            ScoredWebResult(result, None, 0) for result in results
        ]
        if vectors:
            index = VectorIndex(int(probe.size))
            index.add(
                [f"r{i}" for i in sorted(vectors)],
                np.stack([vectors[i] for i in sorted(vectors)]),
            )
            for hit in index.search(probe, top_k=len(vectors)):
                result_index = int(hit.vector_id[1:])
                scored[result_index] = ScoredWebResult(
                    scored[result_index].result, hit.score, 1
                )
        scored.sort(
            key=lambda item: (item.score is None, -(item.score or 0.0), item.result.rank)
        )
        return scored
