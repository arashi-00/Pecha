"""Vector index infrastructure: FAISS-backed ANN with a numpy fallback.

Vectors are L2-normalised on the way in, so inner product equals cosine
similarity (the same convention as ``pecha.domain.biometric.matching``).
This package owns no biometric semantics: callers decide what an id means
(a template, a candidate image, ...) and any grouping/threshold policy.
"""

from pecha.infrastructure.vector_index.index import (
    BackendName,
    ScoredVector,
    VectorIndex,
)

__all__ = ["BackendName", "ScoredVector", "VectorIndex"]
