"""VectorIndex parity tests: FAISS/numpy backends vs the brute-force oracle.

The oracle is ``pecha.domain.biometric.matching`` (cosine via numpy) plus a
direct matrix-multiply reference — the index backends must agree with both.
"""

from __future__ import annotations

import numpy as np
import pytest

from pecha.domain.biometric.matching import cosine_similarity, identify
from pecha.domain.errors import UserInputError
from pecha.infrastructure.vector_index import VectorIndex

faiss = pytest.importorskip("faiss", reason="faiss-cpu extra not installed")


def _reference_topk(
    vectors: np.ndarray, probe: np.ndarray, top_k: int
) -> list[tuple[int, float]]:
    """Exact cosine top-k by brute force (independent of VectorIndex code)."""
    unit_probe = probe / np.linalg.norm(probe)
    scores = []
    for i, row in enumerate(vectors):
        unit_row = row / np.linalg.norm(row)
        scores.append((i, float(unit_row @ unit_probe)))
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:top_k]


@pytest.mark.parametrize("backend", ["numpy", "faiss", "auto"])
def test_search_matches_brute_force_oracle(backend: str) -> None:
    rng = np.random.default_rng(42)
    dim, count = 512, 300  # ArcFace dimension, realistic gallery size
    vectors = rng.standard_normal((count, dim))
    probe = rng.standard_normal(dim)
    ids = [f"vec-{i}" for i in range(count)]

    index = VectorIndex(dim, backend=backend)  # type: ignore[arg-type]
    index.add(ids, vectors)
    hits = index.search(probe, top_k=10)
    expected = _reference_topk(vectors, probe, top_k=10)

    assert [h.vector_id for h in hits] == [ids[i] for i, _ in expected]
    assert [h.score for h in hits] == pytest.approx([s for _, s in expected], abs=1e-5)
    # Scores agree with the domain cosine helper as well.
    assert hits[0].score == pytest.approx(
        cosine_similarity(probe, vectors[expected[0][0]]), abs=1e-5
    )


def test_backend_resolution() -> None:
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((5, 16))
    ids = [f"v{i}" for i in range(5)]

    numpy_index = VectorIndex(16, backend="numpy")
    numpy_index.add(ids, vectors)
    numpy_index.search(vectors[0])
    assert numpy_index.backend == "numpy"

    faiss_index = VectorIndex(16, backend="faiss")
    faiss_index.add(ids, vectors)
    faiss_index.search(vectors[0])
    assert faiss_index.backend == "faiss-flat"


def test_hnsw_backend_above_threshold() -> None:
    rng = np.random.default_rng(7)
    dim, count = 64, 200
    vectors = rng.standard_normal((count, dim))
    probe = vectors[3] + 0.01 * rng.standard_normal(dim)

    index = VectorIndex(dim, backend="faiss", hnsw_threshold=50, hnsw_m=16, ef_search=200)
    index.add([f"v{i}" for i in range(count)], vectors)
    hits = index.search(probe, top_k=10)

    assert index.backend == "faiss-hnsw"
    assert hits[0].vector_id == "v3"  # near-duplicate must be the top hit
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    # Returned scores are true cosines even though order is approximate.
    for hit in hits[:3]:
        row = vectors[int(hit.vector_id[1:])]
        assert hit.score == pytest.approx(cosine_similarity(probe, row), abs=1e-4)


def test_grouped_search_matches_domain_identify() -> None:
    rng = np.random.default_rng(123)
    dim = 512
    gallery: list[tuple[str, str, str, list[float]]] = []
    groups: dict[str, str] = {}
    for person in range(8):
        for template in range(3):
            tid = f"tmpl-{person}-{template}"
            vector = rng.standard_normal(dim)
            gallery.append((f"person-{person}", f"Person {person}", tid, vector.tolist()))
            groups[tid] = f"person-{person}"
    # Probe is a noisy copy of person-3's first template: a clear winner.
    probe = np.asarray(gallery[9][3]) + 0.05 * rng.standard_normal(dim)

    index = VectorIndex(dim, backend="faiss")
    index.add([tid for _, _, tid, _ in gallery], np.asarray([v for *_, v in gallery]))
    grouped = index.search_grouped(probe, groups, top_k=3)

    expected = identify(probe.tolist(), gallery, threshold=-1.0, top_k=3)
    assert [(g, round(hit.score, 6)) for g, hit in grouped] == [
        (c.person_id, round(c.score, 6)) for c in expected
    ]


def test_threshold_and_top_k() -> None:
    rng = np.random.default_rng(9)
    vectors = rng.standard_normal((50, 32))
    index = VectorIndex(32, backend="numpy")
    index.add([f"v{i}" for i in range(50)], vectors)
    probe = vectors[0]

    assert index.search(probe, top_k=5)[0].vector_id == "v0"
    assert all(h.score >= 0.99 for h in index.search(probe, threshold=0.99))
    assert index.search(probe, top_k=10_000).__len__() == 50
    with pytest.raises(UserInputError):
        index.search(probe, top_k=0)


def test_replace_remove_and_clear() -> None:
    index = VectorIndex(4, backend="numpy")
    index.add_one("a", [1.0, 0.0, 0.0, 0.0])
    index.add_one("b", [0.0, 1.0, 0.0, 0.0])
    index.add_one("a", [0.0, 0.0, 1.0, 0.0])  # replace
    assert len(index) == 2
    assert index.search([0.0, 0.0, 2.0, 0.0], top_k=1)[0].vector_id == "a"

    assert index.remove(["a", "missing"]) == 1
    assert index.ids == ("b",)
    index.clear()
    assert len(index) == 0
    assert index.search([1.0, 0.0, 0.0, 0.0]) == []


def test_validation_errors() -> None:
    index = VectorIndex(4, backend="numpy")
    with pytest.raises(UserInputError, match="dimension"):
        index.add(["x"], np.ones((1, 5)))
    with pytest.raises(UserInputError, match="non-finite"):
        index.add(["x"], np.array([[1.0, np.nan, 0.0, 0.0]]))
    with pytest.raises(UserInputError, match="zero vector"):
        index.add(["x"], np.zeros((1, 4)))
    with pytest.raises(UserInputError, match="ids for"):
        index.add(["x", "y"], np.ones((1, 4)))
    index.add_one("ok", [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(UserInputError, match="does not match"):
        index.search([1.0, 0.0])
    with pytest.raises(UserInputError, match="zero"):
        index.search([0.0, 0.0, 0.0, 0.0])


def test_save_load_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((20, 64))
    index = VectorIndex(64, backend="faiss")
    index.add([f"v{i}" for i in range(20)], vectors)
    path = tmp_path / "index.npz"
    index.save(path)

    loaded = VectorIndex.load(path, backend="numpy")
    assert loaded.dim == 64
    assert loaded.ids == index.ids
    probe = vectors[7]
    loaded_hits = loaded.search(probe, top_k=3)
    original_hits = index.search(probe, top_k=3)
    assert [h.vector_id for h in loaded_hits] == [h.vector_id for h in original_hits]
    assert [h.score for h in loaded_hits] == pytest.approx(
        [h.score for h in original_hits], abs=1e-5
    )


def test_empty_index_roundtrip_dim(tmp_path) -> None:  # type: ignore[no-untyped-def]
    index = VectorIndex(16, backend="numpy")
    path = tmp_path / "empty.npz"
    index.save(path)
    loaded = VectorIndex.load(path)
    assert loaded.dim == 16
    assert len(loaded) == 0
