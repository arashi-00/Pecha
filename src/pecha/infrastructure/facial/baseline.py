"""Deterministic landmark and label-map derivation for the baseline pipeline.

The baseline is geometry, not a learned face model: it derives five canonical
points from a reviewed box and paints a closed-taxonomy label map. Any region it
cannot justify is left as ``background`` rather than guessed.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from pecha.domain.facial.schemas import PECHA_LM5, LandmarkSchema
from pecha.domain.facial.taxonomy import DEFAULT_TAXONOMY


def derive_lm5(box: Sequence[float]) -> list[list[float]]:
    """Standard proportional five-point layout inside a face box.

    Coordinates are image-plane pixel centres using ``pecha.corner.v1``.
    """
    x, y, width, height = (float(value) for value in box[:4])
    if width <= 0 or height <= 0:
        raise ValueError("face box must have a positive size")
    return [
        [x + width * 0.32, y + height * 0.38],  # left eye (image left)
        [x + width * 0.68, y + height * 0.38],  # right eye
        [x + width * 0.50, y + height * 0.60],  # nose tip
        [x + width * 0.32, y + height * 0.78],  # mouth left
        [x + width * 0.68, y + height * 0.78],  # mouth right
    ]


def baseline_schema() -> LandmarkSchema:
    return PECHA_LM5


def _ellipse_mask(
    shape: tuple[int, int], centre: tuple[float, float], radii: tuple[float, float]
) -> np.ndarray:
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    cx, cy = centre
    rx, ry = max(1e-6, radii[0]), max(1e-6, radii[1])
    return ((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2 <= 1.0


def _disc_mask(shape: tuple[int, int], centre: tuple[float, float], radius: float) -> np.ndarray:
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    return (xx + 0.5 - centre[0]) ** 2 + (yy + 0.5 - centre[1]) ** 2 <= max(0.5, radius) ** 2


def label_map_from_lm5(
    shape: tuple[int, int],
    box: Sequence[float],
    points: Sequence[Sequence[float]],
) -> tuple[np.ndarray, dict[str, str]]:
    """Paint a closed-taxonomy label map from a face box and five points."""
    height, width = shape
    labels = DEFAULT_TAXONOMY
    mapping = np.zeros((height, width), dtype=np.uint8)
    x, y, box_w, box_h = (float(value) for value in box[:4])

    skin = _ellipse_mask(shape, (x + box_w / 2.0, y + box_h / 2.0), (box_w * 0.46, box_h * 0.50))
    mapping[skin] = labels.index_for("skin")

    left_eye, right_eye, nose, mouth_left, mouth_right = points
    eye_radius = max(1.0, min(box_w, box_h) * 0.06)
    mapping[_disc_mask(shape, left_eye, eye_radius)] = labels.index_for("eye_left")
    mapping[_disc_mask(shape, right_eye, eye_radius)] = labels.index_for("eye_right")
    mapping[_disc_mask(shape, nose, eye_radius * 0.8)] = labels.index_for("nose")

    # Mouth: a band between the two corners, clipped to the face ellipse.
    yy, xx = np.ogrid[:height, :width]
    band = (
        np.abs((xx + 0.5) - (mouth_left[0] + mouth_right[0]) / 2.0)
        <= abs(mouth_right[0] - mouth_left[0]) / 2.0
    ) & (
        np.abs((yy + 0.5) - (mouth_left[1] + mouth_right[1]) / 2.0)
        <= max(1.0, box_h * 0.06)
    )
    mapping[band & skin] = labels.index_for("mouth")
    return mapping, labels.legend()


def label_map_statistics(mapping: np.ndarray) -> dict[str, float]:
    total = max(1, int(mapping.size))
    values, counts = np.unique(mapping, return_counts=True)
    labels = DEFAULT_TAXONOMY.label_ids
    result: dict[str, float] = {}
    for value, count in zip(values, counts, strict=False):
        if 0 <= int(value) < len(labels):
            result[labels[int(value)]] = float(count) / total
    return result


def landmark_geometry_payload(
    face_id: str,
    schema_id: str,
    points: Sequence[Sequence[float]],
    *,
    confidence: Sequence[float] | None = None,
    visibility: Sequence[bool] | None = None,
) -> dict[str, Any]:
    return {
        "face_id": face_id,
        "schema_id": schema_id,
        "points": [[float(value) for value in point] for point in points],
        "confidence": [float(value) for value in (confidence or [])],
        "visibility": [bool(value) for value in (visibility or [])],
        "convention": "pecha.corner.v1",
        "provenance": "pecha.baseline.geometry",
    }
