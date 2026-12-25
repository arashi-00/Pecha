"""Artifact value objects, hashing and coordinate transforms (ADR-027/ADR-030)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np

COORDINATE_CONVENTION = "pecha.corner.v1"


class ArtifactType(str, Enum):
    IMAGE = "image"
    FIELD = "field"
    MASK = "mask"
    GEOMETRY = "geometry"
    TABLE = "table"
    MODEL_OUTPUT = "model_output"


class DtypePolicy(str, Enum):
    PRESERVE = "preserve"
    FLOAT32 = "float32"
    EXPLICIT = "explicit"


class ExecClass(str, Enum):
    POINTWISE = "pointwise"
    LOCAL = "local"
    TWO_PASS = "two_pass"
    GEOMETRIC = "geometric"
    WHOLE_IMAGE = "whole_image"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def hash_array(array: np.ndarray) -> str:
    """Canonical SHA-256 of an array's dtype, shape and contiguous bytes.

    Floats use their platform IEEE-754 representation. NaN payloads are
    canonicalised so that the same logical result hashes identically across
    creation paths (a NaN is still a NaN).
    """
    data = np.ascontiguousarray(array)
    if data.dtype.kind == "f":
        data = data.copy()
        data[np.isnan(data)] = np.nan
    digest = hashlib.sha256()
    digest.update(str(data.dtype).encode("ascii"))
    digest.update(b"|")
    digest.update(str(tuple(int(v) for v in data.shape)).encode("ascii"))
    digest.update(b"|")
    digest.update(data.tobytes(order="C"))
    return "sha256:" + digest.hexdigest()


def hash_json(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def artifact_id_for(content_hash: str) -> str:
    token = content_hash.removeprefix("sha256:")[:16]
    return f"art_{token}"


@dataclass(frozen=True, slots=True)
class ArtifactInfo:
    """Lightweight shape/dtype description used by validation and cost models."""

    width: int = 0
    height: int = 0
    channels: int = 1
    dtype: str = "uint8"
    artifact_type: ArtifactType = ArtifactType.IMAGE

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    @property
    def megapixels(self) -> float:
        return self.pixel_count / 1_000_000.0

    @classmethod
    def from_array(
        cls,
        array: np.ndarray,
        artifact_type: ArtifactType = ArtifactType.IMAGE,
    ) -> "ArtifactInfo":
        height, width = int(array.shape[0]), int(array.shape[1])
        channels = 1 if array.ndim == 2 else int(array.shape[2])
        return cls(width, height, channels, str(array.dtype), artifact_type)


@dataclass(frozen=True, slots=True)
class CoordinateTransform:
    """Mapping from a derived artifact's coordinates to its source.

    The convention is ``pecha.corner.v1``: the top-left corner of the
    top-left pixel is (0, 0); the centre of pixel (i, j) is (i + 0.5, j + 0.5).
    Affine matrices are stored as a 2x3 float64 row tuple ``(a, b, tx, c, d, ty)``.
    """

    kind: str = "identity"
    matrix: tuple[float, float, float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    convention: str = COORDINATE_CONVENTION

    @staticmethod
    def identity() -> "CoordinateTransform":
        return CoordinateTransform()

    @staticmethod
    def translation(tx: float, ty: float) -> "CoordinateTransform":
        return CoordinateTransform("translation", (1.0, 0.0, float(tx), 0.0, 1.0, float(ty)))

    @staticmethod
    def affine(matrix: Sequence[float]) -> "CoordinateTransform":
        values = tuple(float(value) for value in matrix)
        if len(values) != 6:
            raise ValueError("an affine transform needs six values (a, b, tx, c, d, ty)")
        return CoordinateTransform("affine", values)  # type: ignore[arg-type]

    @property
    def is_identity(self) -> bool:
        return self.matrix == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    def map_points(self, points: Iterable[Sequence[float]]) -> list[tuple[float, float]]:
        a, b, tx, c, d, ty = self.matrix
        result: list[tuple[float, float]] = []
        for point in points:
            x, y = float(point[0]), float(point[1])
            result.append((a * x + b * y + tx, c * x + d * y + ty))
        return result

    def map_box(self, box: Sequence[float]) -> tuple[float, float, float, float]:
        x, y, width, height = (float(v) for v in box[:4])
        corners = self.map_points(
            [(x, y), (x + width, y), (x, y + height), (x + width, y + height)]
        )
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)

    def compose(self, inner: "CoordinateTransform") -> "CoordinateTransform":
        """Return ``self ∘ inner``: apply ``inner`` first, then ``self``."""
        if self.is_identity:
            return inner
        if inner.is_identity:
            return self
        a1, b1, tx1, c1, d1, ty1 = self.matrix
        a2, b2, tx2, c2, d2, ty2 = inner.matrix
        return CoordinateTransform.affine(
            (
                a1 * a2 + b1 * c2,
                a1 * b2 + b1 * d2,
                a1 * tx2 + b1 * ty2 + tx1,
                c1 * a2 + d1 * c2,
                c1 * b2 + d1 * d2,
                c1 * tx2 + d1 * ty2 + ty1,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "matrix": list(self.matrix),
            "convention": self.convention,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CoordinateTransform":
        if not data:
            return cls.identity()
        matrix = data.get("matrix")
        if matrix is None:
            kind = str(data.get("type", "identity"))
            if kind == "translation":
                return cls.translation(float(data.get("x", 0.0)), float(data.get("y", 0.0)))
            return cls.identity()
        values = tuple(float(v) for v in matrix)
        if len(values) != 6:
            return cls.identity()
        return cls(
            kind=str(data.get("type", "affine")),
            matrix=values,  # type: ignore[arg-type]
            convention=str(data.get("convention", COORDINATE_CONVENTION)),
        )


@dataclass(slots=True)
class Artifact:
    """A persisted, typed and lineage-tracked output."""

    artifact_id: str
    artifact_type: str
    content_hash: str
    relative_path: str = ""
    source_asset_id: str = ""
    produced_by: str = ""
    transform: CoordinateTransform = field(default_factory=CoordinateTransform.identity)
    dtype: str = "uint8"
    shape: tuple[int, ...] = ()
    channel_names: tuple[str, ...] = ()
    effective_range: tuple[float, float] | None = None
    label_legend: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)
    status: str = "committed"
    ephemeral: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            "content_hash": self.content_hash,
            "path": self.relative_path,
            "source_asset_id": self.source_asset_id,
            "produced_by": self.produced_by,
            "transform": self.transform.to_dict(),
            "dtype": self.dtype,
            "shape": list(self.shape),
            "channel_names": list(self.channel_names),
            "effective_range": list(self.effective_range) if self.effective_range else None,
            "label_legend": dict(self.label_legend),
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "status": self.status,
            "ephemeral": self.ephemeral,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Artifact":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key in known:
            if key not in data:
                continue
            value = data[key]
            if key == "transform":
                kwargs[key] = CoordinateTransform.from_dict(value)
            elif key == "shape":
                kwargs[key] = tuple(int(v) for v in value or ())
            elif key == "channel_names":
                kwargs[key] = tuple(str(v) for v in value or ())
            elif key == "effective_range":
                kwargs[key] = tuple(float(v) for v in value) if value else None
            elif key in {"label_legend", "metadata"}:
                kwargs[key] = dict(value or {})
            else:
                kwargs[key] = value
        if "transform" not in kwargs:
            kwargs["transform"] = CoordinateTransform.identity()
        # to_dict emits the on-disk key "path"; accept it as alias.
        if "relative_path" not in kwargs and data.get("path"):
            kwargs["relative_path"] = data["path"]
        return cls(**kwargs)

    @property
    def info(self) -> ArtifactInfo:
        height = int(self.shape[0]) if self.shape else 0
        width = int(self.shape[1]) if len(self.shape) > 1 else 0
        channels = int(self.shape[2]) if len(self.shape) > 2 else 1
        return ArtifactInfo(
            width=width,
            height=height,
            channels=channels,
            dtype=self.dtype,
            artifact_type=ArtifactType(self.artifact_type),
        )
