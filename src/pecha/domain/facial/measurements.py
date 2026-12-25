"""Named 2-D facial measurements (FR-026).

Every measurement declares its formula, required canonical points, unit and
normalisation. Values are image-plane geometry only; no identity or attribute
statement is produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from pecha.domain.errors import UserInputError
from pecha.domain.facial.schemas import (
    DEFAULT_LANDMARK_SCHEMAS,
    LandmarkSchema,
    canonical_points,
)

Point = tuple[float, float]
Formula = Callable[[Mapping[str, Point]], float | None]


@dataclass(frozen=True, slots=True)
class MeasurementSpec:
    name: str
    label: str
    unit: str
    required: tuple[str, ...]
    formula: Formula
    description: str = ""
    normalisation: str = ""

    def compute(self, points: Mapping[str, Point]) -> float | None:
        if any(name not in points for name in self.required):
            return None
        value = self.formula(points)
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or abs(denominator) < 1e-12:
        return None
    return numerator / denominator


def _midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _interocular(points: Mapping[str, Point]) -> float:
    return _distance(points["eye_left"], points["eye_right"])


def _mouth_width(points: Mapping[str, Point]) -> float:
    return _distance(points["mouth_left"], points["mouth_right"])


def _eye_to_nose(points: Mapping[str, Point]) -> float:
    return _distance(points["nose_tip"], _midpoint(points["eye_left"], points["eye_right"]))


def _nose_to_mouth(points: Mapping[str, Point]) -> float:
    return _distance(
        points["nose_tip"], _midpoint(points["mouth_left"], points["mouth_right"])
    )


def _eye_mouth_ratio(points: Mapping[str, Point]) -> float | None:
    return _safe_ratio(_mouth_width(points), _interocular(points))


def _eye_nose_ratio(points: Mapping[str, Point]) -> float | None:
    return _safe_ratio(_eye_to_nose(points), _interocular(points))


def _nose_mouth_ratio(points: Mapping[str, Point]) -> float | None:
    return _safe_ratio(_nose_to_mouth(points), _eye_to_nose(points))


def _mouth_asymmetry(points: Mapping[str, Point]) -> float | None:
    centre = points["nose_tip"]
    left = _distance(points["mouth_left"], centre)
    right = _distance(points["mouth_right"], centre)
    if left + right <= 0:
        return None
    return abs(left - right) / (left + right)


def _eye_height_asymmetry(points: Mapping[str, Point]) -> float | None:
    denom = _interocular(points)
    if denom <= 0:
        return None
    left = points["eye_left"][1]
    right = points["eye_right"][1]
    return abs(left - right) / denom


def _mouth_angle(points: Mapping[str, Point]) -> float | None:
    dx = points["mouth_right"][0] - points["mouth_left"][0]
    dy = points["mouth_right"][1] - points["mouth_left"][1]
    if dx == 0 and dy == 0:
        return None
    return math.degrees(math.atan2(dy, dx))


MEASUREMENTS: tuple[MeasurementSpec, ...] = (
    MeasurementSpec(
        "interocular_distance",
        "Interocular distance",
        "px",
        ("eye_left", "eye_right"),
        _interocular,
        "Euclidean distance between the two eye centres.",
    ),
    MeasurementSpec(
        "mouth_width",
        "Mouth width",
        "px",
        ("mouth_left", "mouth_right"),
        _mouth_width,
        "Distance between the mouth corners.",
    ),
    MeasurementSpec(
        "eye_to_nose",
        "Eye–nose distance",
        "px",
        ("eye_left", "eye_right", "nose_tip"),
        _eye_to_nose,
        "Distance from the interocular midpoint to the nose tip.",
    ),
    MeasurementSpec(
        "nose_to_mouth",
        "Nose–mouth distance",
        "px",
        ("nose_tip", "mouth_left", "mouth_right"),
        _nose_to_mouth,
        "Distance from the nose tip to the mouth midpoint.",
    ),
    MeasurementSpec(
        "eye_mouth_ratio",
        "Eye–mouth ratio",
        "ratio",
        ("eye_left", "eye_right", "mouth_left", "mouth_right"),
        _eye_mouth_ratio,
        "Mouth width divided by interocular distance.",
        "interocular distance",
    ),
    MeasurementSpec(
        "eye_nose_ratio",
        "Eye–nose ratio",
        "ratio",
        ("eye_left", "eye_right", "nose_tip"),
        _eye_nose_ratio,
        "Eye–nose distance divided by interocular distance.",
        "interocular distance",
    ),
    MeasurementSpec(
        "nose_mouth_ratio",
        "Nose–mouth ratio",
        "ratio",
        ("nose_tip", "eye_left", "eye_right", "mouth_left", "mouth_right"),
        _nose_mouth_ratio,
        "Nose–mouth distance divided by eye–nose distance.",
        "eye–nose distance",
    ),
    MeasurementSpec(
        "mouth_asymmetry",
        "Mouth asymmetry",
        "ratio",
        ("nose_tip", "mouth_left", "mouth_right"),
        _mouth_asymmetry,
        "Normalised difference between the two mouth-corner distances to the nose.",
    ),
    MeasurementSpec(
        "eye_height_asymmetry",
        "Eye-height asymmetry",
        "ratio",
        ("eye_left", "eye_right"),
        _eye_height_asymmetry,
        "Absolute vertical eye offset relative to interocular distance.",
    ),
    MeasurementSpec(
        "mouth_angle",
        "Mouth angle",
        "deg",
        ("mouth_left", "mouth_right"),
        _mouth_angle,
        "Orientation of the mouth line in image coordinates (y down).",
    ),
)

MEASUREMENT_BY_NAME = {spec.name: spec for spec in MEASUREMENTS}


def canonical_from_schema(
    schema: LandmarkSchema,
    points: Sequence[Sequence[float]],
) -> dict[str, Point]:
    canonical = canonical_points(schema, points)
    names = ("eye_left", "eye_right", "nose_tip", "mouth_left", "mouth_right")
    return dict(zip(names, canonical, strict=True))


def measure(
    *,
    schema_id: str,
    points: Sequence[Sequence[float]],
    names: Sequence[str] | None = None,
) -> tuple[dict[str, float], dict[str, str], dict[str, bool]]:
    try:
        schema = DEFAULT_LANDMARK_SCHEMAS.require(schema_id)
    except KeyError as exc:
        raise UserInputError(f"Unknown landmark schema {schema_id!r}") from exc
    canonical = canonical_from_schema(schema, points)
    chosen = list(names) if names is not None else [spec.name for spec in MEASUREMENTS]
    canonical_names = [n for n in chosen if n in MEASUREMENT_BY_NAME]
    detailed_requested = [n for n in chosen if n not in MEASUREMENT_BY_NAME]
    values: dict[str, float] = {}
    units: dict[str, str] = {}
    validity: dict[str, bool] = {}
    for name in canonical_names:
        spec = MEASUREMENT_BY_NAME[name]
        value = spec.compute(canonical)
        validity[name] = value is not None
        units[name] = spec.unit
        values[name] = float(value) if value is not None else float("nan")
    # Detailed region measurements (eyebrows, nose, lips, jawline, face
    # proportions) are computed from the schema's own points when available;
    # they are added by default and can also be requested by name.
    det_values, det_units, det_validity = detailed_measure(
        schema_id=schema_id, points=points, canonical=canonical
    )
    want_detailed = det_values if names is None else {
        n: det_values[n] for n in detailed_requested if n in det_values
    }
    unknown = [n for n in detailed_requested if n not in DETAILED_MEASUREMENT_UNITS]
    if unknown:
        raise UserInputError(f"unknown measurement {unknown[0]!r}")
    for name, value in want_detailed.items():
        values[name] = value
        units[name] = det_units[name]
        validity[name] = det_validity[name]
    if names is not None:
        # Known-but-unavailable detailed names are explicit invalid rows,
        # matching canonical failure semantics (not silently omitted).
        for name in detailed_requested:
            if name not in values:
                values[name] = float("nan")
                units[name] = DETAILED_MEASUREMENT_UNITS[name]
                validity[name] = False
    return values, units, validity


def catalogue() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = [
        {
            "name": spec.name,
            "label": spec.label,
            "unit": spec.unit,
            "required": list(spec.required),
            "description": spec.description,
            "normalisation": spec.normalisation,
            "schema_variants": DEFAULT_LANDMARK_SCHEMAS.ids(),
        }
        for spec in MEASUREMENTS
    ]
    # Detailed region measurements are part of the catalogue measure() can
    # return, with their real per-schema availability.
    for entry in detailed_catalogue():
        rows.append({
            "name": entry["name"],
            "label": str(entry["name"]).replace("_", " ").title(),
            "unit": entry["unit"],
            "required": [],
            "description": entry.get("description", "Detailed region measurement (see Appendix B)."),
            "normalisation": "",
            "schema_variants": entry["schemas"],
        })
    return rows


# ---------------------------------------------------------------------------
# Detailed region measurements (PR-03 geometry only — no identity/embeddings)
#
# Region recipes name the schema points that make up each facial structure.
# They are deliberately limited to indices whose meaning is fixed by the
# schema definitions above (ibug68 naming) or by the conventional dense-mesh
# layout this product declares compatibility with. Schemas without a recipe
# for a structure simply do not produce that measurement.

REGION_RECIPES: dict[str, dict[str, tuple[int, ...]]] = {
    "ibug68": {
        "jawline": tuple(range(0, 17)),
        "brow_left": tuple(range(17, 22)),
        "brow_right": tuple(range(22, 27)),
        "nose_bridge": (27, 28, 29, 30),
        "nose_bottom": (31, 32, 33, 34, 35),
        "eye_left": tuple(range(36, 42)),
        "eye_right": tuple(range(42, 48)),
        "lips_outer": tuple(range(48, 60)),
        "lips_inner": tuple(range(60, 68)),
    },
    "dense468": {
        "eye_left": (33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173),
        "eye_right": (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
        "brow_left": (70, 63, 105, 66, 107),
        "brow_right": (336, 296, 334, 293, 300),
        "nose_bridge": (168, 6, 197, 195, 5, 4, 1),
        "lips_outer": (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146),
        "lips_inner": (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95),
    },
}

# (inner-corner, outer-corner) eye indices per schema.
EYE_CORNERS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "ibug68": ((36, 39), (42, 45)),
    "dense468": ((133, 33), (362, 263)),
}

# (upper-outer-mid, upper-inner-mid, lower-outer-mid, lower-inner-mid,
#  mouth-opening upper-inner, mouth-opening lower-inner) per schema. For
# ibug68 the outer-lower midpoint is the centroid of points 56-57, handled
# by the multi-index entries below via _centroid_of.
LIP_POINTS: dict[str, dict[str, tuple[int, ...]]] = {
    "ibug68": {
        "upper_outer": (51,), "upper_inner": (62,),
        "lower_outer": (56, 57), "lower_inner": (65, 66),
    },
    "dense468": {
        "upper_outer": (0,), "upper_inner": (13,),
        "lower_outer": (17,), "lower_inner": (14,),
    },
}

DETAILED_MEASUREMENT_UNITS: dict[str, str] = {
    "eye_left_width": "px", "eye_right_width": "px", "eye_width_asymmetry": "ratio",
    "brow_left_length": "px", "brow_right_length": "px",
    "brow_left_curvature": "ratio", "brow_right_curvature": "ratio",
    "brow_eye_distance_left": "px", "brow_eye_distance_right": "px",
    "nose_bridge_length": "px", "nose_width": "px", "nose_width_ratio": "ratio",
    "upper_lip_height": "px", "lower_lip_height": "px", "mouth_opening_height": "px",
    "jawline_length": "px", "face_width": "px", "face_height_brow_chin": "px",
    "face_width_height_ratio": "ratio", "mouth_to_face_width_ratio": "ratio",
}


def region_recipes(schema_id: str) -> dict[str, list[int]]:
    """Region → point indices for a schema (empty when not defined)."""
    return {name: list(idxs) for name, idxs in REGION_RECIPES.get(schema_id, {}).items()}


def region_points(
    schema_id: str, points: Sequence[Sequence[float]]
) -> dict[str, list[Point]]:
    """Extract named facial-structure polylines from schema points."""
    schema = DEFAULT_LANDMARK_SCHEMAS.require(schema_id)
    schema.validate_points(points)
    pts: list[Point] = [(float(p[0]), float(p[1])) for p in points]
    return {
        name: [pts[i] for i in idxs]
        for name, idxs in REGION_RECIPES.get(schema_id, {}).items()
    }


def _centroid(region: Sequence[Point]) -> Point:
    return (
        sum(p[0] for p in region) / len(region),
        sum(p[1] for p in region) / len(region),
    )


def _polyline_length(region: Sequence[Point]) -> float:
    return sum(_distance(region[i], region[i + 1]) for i in range(len(region) - 1))


def _curvature_ratio(region: Sequence[Point]) -> float | None:
    """Max distance of interior points from the chord, over chord length."""
    if len(region) < 3:
        return None
    a, b = region[0], region[-1]
    chord = _distance(a, b)
    if chord <= 1e-12:
        return None
    ux, uy = (b[0] - a[0]) / chord, (b[1] - a[1]) / chord
    peak = 0.0
    for p in region[1:-1]:
        dist = abs((p[0] - a[0]) * uy - (p[1] - a[1]) * ux)
        peak = max(peak, dist)
    return peak / chord


def detailed_measure(
    *,
    schema_id: str,
    points: Sequence[Sequence[float]],
    canonical: Mapping[str, Point] | None = None,
) -> tuple[dict[str, float], dict[str, str], dict[str, bool]]:
    """Eyebrow/nose/lip/jawline/face-proportion measurements when the schema
    provides those regions. Missing structures are simply absent."""
    schema = DEFAULT_LANDMARK_SCHEMAS.require(schema_id)
    schema.validate_points(points)
    pts: list[Point] = [(float(p[0]), float(p[1])) for p in points]
    if canonical is None:
        canonical = canonical_from_schema(schema, points)
    regions = region_points(schema_id, points)
    values: dict[str, float] = {}
    units: dict[str, str] = {}
    validity: dict[str, bool] = {}

    def put(name: str, value: float | None) -> None:
        if value is None or not math.isfinite(value):
            return
        values[name] = float(value)
        units[name] = DETAILED_MEASUREMENT_UNITS[name]
        validity[name] = True

    def at(indices: Sequence[int]) -> Point:
        return _centroid([pts[i] for i in indices])

    interocular = _distance(canonical["eye_left"], canonical["eye_right"])

    corners = EYE_CORNERS.get(schema_id)
    if corners:
        wl = _distance(pts[corners[0][0]], pts[corners[0][1]])
        wr = _distance(pts[corners[1][0]], pts[corners[1][1]])
        put("eye_left_width", wl)
        put("eye_right_width", wr)
        put("eye_width_asymmetry", _safe_ratio(abs(wl - wr), interocular))

    for side in ("left", "right"):
        brow = regions.get(f"brow_{side}")
        eye = regions.get(f"eye_{side}")
        if brow:
            put(f"brow_{side}_length", _polyline_length(brow))
            put(f"brow_{side}_curvature", _curvature_ratio(brow))
            if eye:
                put(f"brow_eye_distance_{side}", _distance(_centroid(brow), _centroid(eye)))

    bridge = regions.get("nose_bridge")
    if bridge:
        put("nose_bridge_length", _polyline_length(bridge))
    if schema_id == "ibug68":
        put("nose_width", _distance(pts[31], pts[35]))
        put("nose_width_ratio", _safe_ratio(values.get("nose_width"), interocular))

    lip_pts = LIP_POINTS.get(schema_id)
    if lip_pts:
        put("upper_lip_height", _distance(at(lip_pts["upper_outer"]), at(lip_pts["upper_inner"])))
        put("lower_lip_height", _distance(at(lip_pts["lower_outer"]), at(lip_pts["lower_inner"])))
        put("mouth_opening_height", _distance(at(lip_pts["upper_inner"]), at(lip_pts["lower_inner"])))

    if schema_id == "ibug68":
        jaw = regions["jawline"]
        put("jawline_length", _polyline_length(jaw))
        # Horizontal jaw-endpoint distance (points 0..16): a width, unlike a
        # max-pairwise diagonal which can run corner-to-chin.
        put("face_width", _distance(jaw[0], jaw[-1]))
        put(
            "face_height_brow_chin",
            _distance(_midpoint(pts[19], pts[24]), pts[8]),
        )
    elif schema_id == "dense468":
        put("face_width", _distance(pts[234], pts[454]))
        put(
            "face_height_brow_chin",
            _distance(_midpoint(pts[105], pts[334]), pts[152]),
        )

    if "face_width" in values and "face_height_brow_chin" in values:
        put(
            "face_width_height_ratio",
            _safe_ratio(values["face_width"], values["face_height_brow_chin"]),
        )
        put(
            "mouth_to_face_width_ratio",
            _safe_ratio(_mouth_width(canonical), values["face_width"]),
        )
    return values, units, validity


def detailed_catalogue() -> list[dict[str, object]]:
    both = ["dense468", "ibug68"]
    only_ibug = {"nose_width", "nose_width_ratio", "jawline_length"}
    descriptions = {
        "eye_left_width": "Distance between left-eye corner points.",
        "eye_right_width": "Distance between right-eye corner points.",
        "eye_width_asymmetry": "|left-right eye width| / interocular distance.",
        "brow_left_length": "Polyline length along left brow points.",
        "brow_right_length": "Polyline length along right brow points.",
        "brow_left_curvature": "Max deviation of left brow from its chord / chord length.",
        "brow_right_curvature": "Max deviation of right brow from its chord / chord length.",
        "brow_eye_distance_left": "Left brow centroid to left eye centroid.",
        "brow_eye_distance_right": "Right brow centroid to right eye centroid.",
        "nose_bridge_length": "Polyline length along nose-bridge points.",
        "nose_width": "Distance between nostril corners (points 31-35).",
        "nose_width_ratio": "Nose width / interocular distance.",
        "upper_lip_height": "Outer-to-inner upper lip boundary at the midline.",
        "lower_lip_height": "Outer-to-inner lower lip boundary at the midline.",
        "mouth_opening_height": "Inner upper-to-lower lip distance at the midline.",
        "jawline_length": "Polyline length along jawline points 0-16.",
        "face_width": "ibug68: jaw endpoints (0-16); dense468: cheek-extreme distance.",
        "face_height_brow_chin": "Brow midpoint to chin point (visible face height).",
        "face_width_height_ratio": "Face width / brow-to-chin height.",
        "mouth_to_face_width_ratio": "Mouth width / face width.",
    }
    return [
        {
            "name": name,
            "unit": unit,
            "schemas": ["ibug68"] if name in only_ibug else both,
            "description": descriptions.get(name, ""),
        }
        for name, unit in DETAILED_MEASUREMENT_UNITS.items()
    ]


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))
