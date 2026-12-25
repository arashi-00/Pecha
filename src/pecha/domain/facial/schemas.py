"""Declarative landmark schemas (PCH-SRS-002 §5.9.2).

A schema names every point, groups points and defines the canonical
``pecha.lm5`` subset used by the measurement catalogue. Coordinates use the
corner convention of :mod:`pecha.domain.artifacts`: pixel centres are at
``(i + 0.5, j + 0.5)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from pecha.domain.errors import UserInputError

CANONICAL_SCHEMA_ID = "pecha.lm5"


@dataclass(frozen=True, slots=True)
class LandmarkPoint:
    index: int
    name: str
    group: str = ""


@dataclass(frozen=True, slots=True)
class LandmarkSchema:
    schema_id: str
    version: str
    points: tuple[LandmarkPoint, ...]
    groups: tuple[str, ...] = ()
    connectivity: tuple[tuple[int, int], ...] = ()
    # Each canonical point is the mean of one or more indices in this schema.
    canonical_lm5: tuple[tuple[int, ...], ...] = ()
    description: str = ""

    @property
    def point_count(self) -> int:
        return len(self.points)

    def validate_points(self, points: Sequence[Sequence[float]]) -> None:
        if len(points) != self.point_count:
            raise UserInputError(
                f"{self.schema_id} needs {self.point_count} points, got {len(points)}"
            )
        for point in points:
            if len(point) < 2:
                raise UserInputError(f"{self.schema_id} points must have x and y")
            for value in point[:2]:
                if not isinstance(value, (int, float)):
                    raise UserInputError(f"{self.schema_id} coordinates must be numeric")
                if value != value or abs(float(value)) == float("inf"):
                    raise UserInputError(f"{self.schema_id} coordinates must be finite")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "version": self.version,
            "description": self.description,
            "points": [
                {"index": point.index, "name": point.name, "group": point.group}
                for point in self.points
            ],
            "groups": list(self.groups),
            "connectivity": [list(edge) for edge in self.connectivity],
            "canonical_lm5": [list(recipe) for recipe in self.canonical_lm5],
        }


def _names(prefix: str, count: int, group: str = "") -> tuple[LandmarkPoint, ...]:
    return tuple(
        LandmarkPoint(index, f"{prefix}{index:03d}", group) for index in range(count)
    )


_IBUG68_NAMES = (
    "jaw_000", "jaw_001", "jaw_002", "jaw_003", "jaw_004", "jaw_005", "jaw_006",
    "jaw_007", "jaw_008", "jaw_009", "jaw_010", "jaw_011", "jaw_012", "jaw_013",
    "jaw_014", "jaw_015", "jaw_016",
    "brow_left_017", "brow_left_018", "brow_left_019", "brow_left_020", "brow_left_021",
    "brow_right_022", "brow_right_023", "brow_right_024", "brow_right_025", "brow_right_026",
    "nose_027", "nose_028", "nose_029", "nose_030", "nose_031", "nose_032", "nose_033",
    "nose_034", "nose_035",
    "eye_left_036", "eye_left_037", "eye_left_038", "eye_left_039", "eye_left_040", "eye_left_041",
    "eye_right_042", "eye_right_043", "eye_right_044", "eye_right_045", "eye_right_046", "eye_right_047",
    "mouth_048", "mouth_049", "mouth_050", "mouth_051", "mouth_052", "mouth_053", "mouth_054",
    "mouth_055", "mouth_056", "mouth_057", "mouth_058", "mouth_059",
    "mouth_060", "mouth_061", "mouth_062", "mouth_063", "mouth_064", "mouth_065", "mouth_066",
    "mouth_067",
)

_IBUG68_GROUPS = (
    tuple(range(0, 17)),
    tuple(range(17, 22)),
    tuple(range(22, 27)),
    tuple(range(27, 36)),
    tuple(range(36, 42)),
    tuple(range(42, 48)),
    tuple(range(48, 60)),
    tuple(range(60, 68)),
)

_IBUG68_CONNECTIVITY = (
    tuple((index, index + 1) for index in range(0, 16))
    + tuple((index, index + 1) for index in range(17, 21))
    + tuple((index, index + 1) for index in range(22, 26))
    + tuple((index, index + 1) for index in range(27, 30))
    + tuple((index, index + 1) for index in range(31, 35))
    + ((36, 37), (37, 38), (38, 39), (39, 40), (40, 41), (41, 36))
    + ((42, 43), (43, 44), (44, 45), (45, 46), (46, 47), (47, 42))
    + tuple((index, index + 1) for index in range(48, 59))
    + tuple((index, index + 1) for index in range(60, 67))
    + ((48, 60), (54, 64))
)

IBUG68 = LandmarkSchema(
    schema_id="ibug68",
    version="1.0.0",
    description="The 68-point iBUG multi-purpose facial landmark layout.",
    points=tuple(
        LandmarkPoint(index, name, "ibug68")
        for index, name in enumerate(_IBUG68_NAMES)
    ),
    groups=("jaw", "brow_left", "brow_right", "nose", "eye_left", "eye_right", "mouth_outer", "mouth_inner"),
    connectivity=_IBUG68_CONNECTIVITY,
    canonical_lm5=(
        (36, 37, 38, 39, 40, 41),
        (42, 43, 44, 45, 46, 47),
        (30,),
        (48,),
        (54,),
    ),
)

PECHA_LM5 = LandmarkSchema(
    schema_id=CANONICAL_SCHEMA_ID,
    version="1.0.0",
    description="Canonical five-point subset: eyes, nose tip and mouth corners.",
    points=(
        LandmarkPoint(0, "eye_left", "eyes"),
        LandmarkPoint(1, "eye_right", "eyes"),
        LandmarkPoint(2, "nose_tip", "nose"),
        LandmarkPoint(3, "mouth_left", "mouth"),
        LandmarkPoint(4, "mouth_right", "mouth"),
    ),
    groups=("eyes", "nose", "mouth"),
    connectivity=((3, 4),),
    canonical_lm5=((0,), (1,), (2,), (3,), (4,)),
)

# Dense layout compatible with 468-point face-mesh style models. Names are
# synthetic but stable; the canonical mapping uses the conventional indices.
DENSE468 = LandmarkSchema(
    schema_id="dense468",
    version="1.0.0",
    description="468-point dense mesh layout with a canonical five-point mapping.",
    points=_names("mesh_", 468, "mesh"),
    groups=("mesh",),
    connectivity=(),
    # Canonical eyes are ring centroids (consistent with ibug68), NOT single
    # corner points: 33/133 are the two corners of one eye, 362/263 of the other.
    canonical_lm5=(
        (33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173),
        (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
        (1,),
        (61,),
        (291,),
    ),
)


class LandmarkSchemaRegistry:
    def __init__(self, schemas: Iterable[LandmarkSchema] = ()) -> None:
        self._schemas: dict[str, LandmarkSchema] = {}
        for schema in schemas:
            self.register(schema)

    def register(self, schema: LandmarkSchema) -> LandmarkSchema:
        if schema.schema_id in self._schemas:
            raise ValueError(f"landmark schema {schema.schema_id} is already registered")
        if len(schema.canonical_lm5) != 5:
            raise ValueError(f"{schema.schema_id} needs five canonical recipes")
        if any(not (0 <= index < schema.point_count) for recipe in schema.canonical_lm5 for index in recipe):
            raise ValueError(f"{schema.schema_id} has out-of-range canonical indices")
        self._schemas[schema.schema_id] = schema
        return schema

    def get(self, schema_id: str) -> LandmarkSchema | None:
        return self._schemas.get(schema_id)

    def require(self, schema_id: str) -> LandmarkSchema:
        schema = self.get(schema_id)
        if schema is None:
            raise KeyError(f"unknown landmark schema {schema_id}")
        return schema

    def ids(self) -> list[str]:
        return sorted(self._schemas)

    def __len__(self) -> int:
        return len(self._schemas)


DEFAULT_LANDMARK_SCHEMAS = LandmarkSchemaRegistry((IBUG68, PECHA_LM5, DENSE468))


def canonical_points(
    schema: LandmarkSchema,
    points: Sequence[Sequence[float]],
) -> list[tuple[float, float]]:
    """Reduce any supported schema to the five canonical points."""
    schema.validate_points(points)
    result: list[tuple[float, float]] = []
    for recipe in schema.canonical_lm5:
        xs = [float(points[index][0]) for index in recipe]
        ys = [float(points[index][1]) for index in recipe]
        result.append((sum(xs) / len(xs), sum(ys) / len(ys)))
    return result


def validate_landmark_payload(payload: Mapping[str, Any]) -> None:
    schema_id = str(payload.get("schema_id", ""))
    schema = DEFAULT_LANDMARK_SCHEMAS.get(schema_id)
    if schema is None:
        raise UserInputError(f"Unknown landmark schema: {schema_id}")
    schema.validate_points(payload.get("points", []))
    confidence = payload.get("confidence") or []
    visibility = payload.get("visibility") or []
    if confidence and len(confidence) != schema.point_count:
        raise UserInputError("confidence must have one value per landmark")
    if visibility and len(visibility) != schema.point_count:
        raise UserInputError("visibility must have one value per landmark")
