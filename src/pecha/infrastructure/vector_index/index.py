"""Fast cosine-similarity search over unit-normalised embedding vectors.

Phase 0 of the web vector-search plan (``docs/web-vector-search.md``):
exact ``IndexFlatIP`` search via FAISS when the optional ``vector`` extra
is installed, an HNSW index above a size threshold, and a pure-numpy
exact fallback otherwise. All backends share one contract — L2-normalised
rows in, cosine (= inner product) scores out — so results are identical
for exact backends and callers never branch on availability.

The index is rebuild-on-write: mutations invalidate the FAISS index and
it is rebuilt lazily on the next search. That keeps batch ``add`` calls
cheap and the two exact backends trivially consistent.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pecha.domain.errors import UserInputError

try:  # optional extra: pip install -e '.[vector]'
    import faiss as _faiss
except ImportError:  # pragma: no cover - exercised only without the extra
    _faiss = None  # type: ignore[assignment]

BackendName = Literal["auto", "faiss", "numpy"]
ResolvedBackend = Literal["faiss-flat", "faiss-hnsw", "numpy"]

#: Above this many vectors the FAISS backend switches to HNSW (approximate).
DEFAULT_HNSW_THRESHOLD = 50_000


@dataclass(frozen=True, slots=True)
class ScoredVector:
    """One search hit: the stored id and its cosine score in [-1, 1]."""

    vector_id: str
    score: float


def _unit_rows(vectors: np.ndarray, *, label: str) -> np.ndarray:
    """Validate a 2-D float array and L2-normalise each row (float32 out)."""
    array = np.asarray(vectors, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] == 0:
        raise UserInputError(f"{label} must be a 2-D array with a non-zero dimension")
    if not np.all(np.isfinite(array)):
        raise UserInputError(f"{label} contains non-finite values")
    norms = np.linalg.norm(array, axis=1)
    if np.any(norms <= 0.0):
        raise UserInputError(f"{label} contains a zero vector")
    return (array / norms[:, None]).astype(np.float32)


def _unit_vector(values: Sequence[float] | np.ndarray, *, label: str) -> np.ndarray:
    """Validate one probe vector and L2-normalise it (float32 out)."""
    return _unit_rows(np.asarray(values, dtype=np.float64).reshape(1, -1), label=label)[0]


class VectorIndex:
    """Cosine-similarity index over string-keyed embedding vectors.

    ``backend="auto"`` prefers FAISS when importable and falls back to
    numpy; ``backend="faiss"`` errors if FAISS is missing (fail fast for
    deployments that require it). Adding an id that already exists
    replaces its vector.
    """

    def __init__(
        self,
        dim: int,
        *,
        backend: BackendName = "auto",
        hnsw_threshold: int = DEFAULT_HNSW_THRESHOLD,
        hnsw_m: int = 16,
        ef_search: int = 64,
    ) -> None:
        if dim <= 0:
            raise UserInputError(f"dim must be positive, got {dim}")
        if hnsw_threshold <= 0:
            raise UserInputError(f"hnsw_threshold must be positive, got {hnsw_threshold}")
        if backend == "faiss" and _faiss is None:
            raise UserInputError(
                "FAISS backend requested but faiss is not installed; "
                "install the 'vector' extra or use backend='numpy'"
            )
        self.dim = int(dim)
        self._backend: BackendName = backend
        self._hnsw_threshold = int(hnsw_threshold)
        self._hnsw_m = int(hnsw_m)
        self._ef_search = int(ef_search)
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._rows: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._faiss_index: Any = None
        self._resolved: ResolvedBackend = "numpy"
        self._lock = threading.Lock()

    # -- introspection ----------------------------------------------------

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def backend(self) -> ResolvedBackend:
        """Backend of the most recently built index (numpy until built)."""
        with self._lock:
            self._ensure_built()
            return self._resolved

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._ids)

    def get(self, vector_id: str) -> np.ndarray | None:
        """Return the stored unit vector for ``vector_id``, if present."""
        with self._lock:
            pos = self._pos.get(vector_id)
            if pos is None:
                return None
            return self._rows[pos].astype(np.float64)

    # -- mutation ----------------------------------------------------------

    def add(self, vector_ids: Sequence[str], vectors: np.ndarray) -> None:
        """Add (or replace) vectors under ``vector_ids``; rows are normalised."""
        rows = _unit_rows(vectors, label="vectors")
        if rows.shape[1] != self.dim:
            raise UserInputError(
                f"vector dimension {rows.shape[1]} does not match index dim {self.dim}"
            )
        if len(vector_ids) != rows.shape[0]:
            raise UserInputError(
                f"got {len(vector_ids)} ids for {rows.shape[0]} vectors"
            )
        with self._lock:
            for vector_id, row in zip(vector_ids, rows, strict=True):
                pos = self._pos.get(vector_id)
                if pos is None:
                    self._pos[vector_id] = len(self._ids)
                    self._ids.append(vector_id)
                    self._rows.append(np.ascontiguousarray(row))
                else:
                    self._rows[pos] = np.ascontiguousarray(row)
            self._invalidate()

    def add_one(self, vector_id: str, vector: Sequence[float]) -> None:
        """Add (or replace) a single vector."""
        self.add([vector_id], np.asarray(vector, dtype=np.float64).reshape(1, -1))

    def remove(self, vector_ids: Sequence[str]) -> int:
        """Remove ids that exist; returns how many were actually removed."""
        with self._lock:
            doomed = {vid for vid in vector_ids if vid in self._pos}
            if not doomed:
                return 0
            keep = [i for i, vid in enumerate(self._ids) if vid not in doomed]
            self._ids = [self._ids[i] for i in keep]
            self._rows = [self._rows[i] for i in keep]
            self._pos = {vid: i for i, vid in enumerate(self._ids)}
            self._invalidate()
            return len(doomed)

    def clear(self) -> None:
        with self._lock:
            self._ids = []
            self._pos = {}
            self._rows = []
            self._invalidate()

    # -- search ------------------------------------------------------------

    def search(
        self,
        probe: Sequence[float] | np.ndarray,
        *,
        top_k: int = 10,
        threshold: float | None = None,
    ) -> list[ScoredVector]:
        """Return the ``top_k`` vectors most cosine-similar to ``probe``.

        Best first. When ``threshold`` is given, only scores >= it are
        returned (same convention as ``domain.biometric.matching``).
        """
        if top_k <= 0:
            raise UserInputError(f"top_k must be positive, got {top_k}")
        unit = _unit_vector(probe, label="probe")
        if unit.shape[0] != self.dim:
            raise UserInputError(
                f"probe dimension {unit.shape[0]} does not match index dim {self.dim}"
            )
        with self._lock:
            self._ensure_built()
            if not self._ids:
                return []
            k = min(int(top_k), len(self._ids))
            if self._faiss_index is not None:
                hits = self._search_faiss(unit, k)
            else:
                hits = self._search_numpy(unit, k)
        results = [ScoredVector(self._ids[i], float(s)) for i, s in hits]
        if threshold is not None:
            results = [r for r in results if r.score >= threshold]
        return results

    def search_grouped(
        self,
        probe: Sequence[float] | np.ndarray,
        groups: Mapping[str, str],
        *,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> list[tuple[str, ScoredVector]]:
        """Best hit per group, mirroring ``matching.identify`` semantics.

        ``groups`` maps vector_id -> group key (e.g. person_id). Each group
        keeps its maximum-scoring vector; groups are ranked best first.
        Ids missing from ``groups`` are ignored.
        """
        if top_k <= 0:
            raise UserInputError(f"top_k must be positive, got {top_k}")
        # Exact backends: scoring everything is required for a correct max
        # per group, so request all vectors then aggregate.
        with self._lock:
            count = len(self._ids)
        if count == 0:
            return []
        hits = self.search(probe, top_k=count)
        best: dict[str, ScoredVector] = {}
        for hit in hits:
            group = groups.get(hit.vector_id)
            if group is None:
                continue
            current = best.get(group)
            if current is None or hit.score > current.score:
                best[group] = hit
        ranked = sorted(best.values(), key=lambda r: r.score, reverse=True)
        if threshold is not None:
            ranked = [r for r in ranked if r.score >= threshold]
        return [(groups[r.vector_id], r) for r in ranked[:top_k]]

    # -- persistence ---------------------------------------------------------

    def save(self, path: Path) -> None:
        """Persist ids + unit vectors as ``.npz`` (backend-agnostic)."""
        with self._lock:
            self._ensure_built()
            matrix = (
                self._matrix
                if self._matrix is not None
                else np.empty((0, self.dim), np.float32)
            )
            ids = np.asarray(self._ids, dtype=str)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            ids=ids,
            matrix=np.ascontiguousarray(matrix),
            dim=np.asarray(self.dim, dtype=np.int64),
        )

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        backend: BackendName = "auto",
        hnsw_threshold: int = DEFAULT_HNSW_THRESHOLD,
    ) -> VectorIndex:
        """Load an index saved with :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as data:
            ids = [str(v) for v in data["ids"].tolist()]
            matrix = np.asarray(data["matrix"], dtype=np.float64)
            if "dim" in data.files:
                dim = int(data["dim"])
            else:
                dim = matrix.shape[1] if matrix.size else 0
        if dim <= 0:
            raise UserInputError(f"saved index at {path} has no dimension")
        index = cls(dim, backend=backend, hnsw_threshold=hnsw_threshold)
        if ids:
            index.add(ids, matrix)
        return index

    # -- internals -----------------------------------------------------------

    def _invalidate(self) -> None:
        self._matrix = None
        self._faiss_index = None
        self._resolved = "numpy"

    def _ensure_built(self) -> None:
        if self._matrix is not None:
            return
        if self._rows:
            self._matrix = np.ascontiguousarray(np.stack(self._rows).astype(np.float32))
        else:
            self._matrix = np.empty((0, self.dim), dtype=np.float32)
        self._faiss_index = None
        self._resolved = "numpy"
        if _faiss is None or self._backend == "numpy" or len(self._ids) == 0:
            return
        if len(self._ids) >= self._hnsw_threshold:
            # IndexHNSWFlat defaults to L2; cosine needs inner product.
            hnsw = _faiss.IndexHNSWFlat(self.dim, self._hnsw_m, _faiss.METRIC_INNER_PRODUCT)
            hnsw.hnsw.efConstruction = 40
            hnsw.hnsw.efSearch = self._ef_search
            hnsw.add(self._matrix)
            self._faiss_index = hnsw
            self._resolved = "faiss-hnsw"
        else:
            flat = _faiss.IndexFlatIP(self.dim)
            flat.add(self._matrix)
            self._faiss_index = flat
            self._resolved = "faiss-flat"

    def _search_faiss(self, probe: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores, indices = self._faiss_index.search(
            probe.astype(np.float32).reshape(1, -1), k
        )
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0].tolist(), scores[0].tolist(), strict=True)
            if idx >= 0
        ]

    def _search_numpy(self, probe: np.ndarray, k: int) -> list[tuple[int, float]]:
        assert self._matrix is not None
        scores = self._matrix @ probe.astype(np.float32)
        if k >= len(self._ids):
            order = np.argsort(-scores, kind="stable")
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            order = part[np.argsort(-scores[part], kind="stable")]
        return [(int(i), float(scores[i])) for i in order.tolist()]
