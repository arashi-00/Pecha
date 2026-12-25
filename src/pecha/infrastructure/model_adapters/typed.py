"""Typed output schemas for admitted models (ADR-032, §5.10).

A model output is never handed to the UI as bare arrays: it is validated
against a declared schema id and converted into an explicit domain payload.
Only the closed facial task taxonomy is representable; embeddings are
validated here but persisted only in the encrypted biometric gallery.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from pecha.domain.errors import UserInputError
from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS
from pecha.domain.facial.taxonomy import assert_task_allowed
from pecha.domain.vision.taxonomy import is_vision_task

FACES_BOXES_V1 = "pecha.faces.boxes.v1"
LANDMARKS_SCHEMA_SUFFIX = ".v1"
MASK_LABELS_V1 = "pecha.mask.labels.v1"
EMBEDDING_V1 = "pecha.face.embedding.v1"
# General-vision (non-biometric) embedding schemas for the web-search lane.
IMAGE_EMBEDDING_V1 = "pecha.image.embedding.v1"
TEXT_EMBEDDING_V1 = "pecha.text.embedding.v1"
OUTPUT_SCHEMAS = (
    FACES_BOXES_V1,
    MASK_LABELS_V1,
    EMBEDDING_V1,
    IMAGE_EMBEDDING_V1,
    TEXT_EMBEDDING_V1,
)


def validate_output_schema(task: str, output_schema: str) -> None:
    if is_vision_task(task):
        normalised = task.strip().casefold().replace("-", "_").replace(" ", "_")
        expected = (
            IMAGE_EMBEDDING_V1 if normalised == "image_embedding" else TEXT_EMBEDDING_V1
        )
        if output_schema != expected:
            raise UserInputError(
                f"{normalised} outputs must use {expected}, got {output_schema!r}"
            )
        return
    task = assert_task_allowed(task)
    if task == "face_detection" and output_schema != FACES_BOXES_V1:
        raise UserInputError(
            f"face_detection outputs must use {FACES_BOXES_V1}, got {output_schema!r}"
        )
    if task == "face_parsing" and output_schema != MASK_LABELS_V1:
        raise UserInputError(
            f"face_parsing outputs must use {MASK_LABELS_V1}, got {output_schema!r}"
        )
    if task == "face_embedding" and output_schema != EMBEDDING_V1:
        raise UserInputError(
            f"face_embedding outputs must use {EMBEDDING_V1}, got {output_schema!r}"
        )
    if task in {"face_verification", "face_identification"}:
        raise UserInputError(
            f"{task} is a matching decision, not a model output schema; "
            "run it through the biometric service instead"
        )
    if task == "face_landmarks":
        if not output_schema.endswith(LANDMARKS_SCHEMA_SUFFIX):
            raise UserInputError("face_landmarks outputs must name a landmark schema")
        schema_id = output_schema[: -len(LANDMARKS_SCHEMA_SUFFIX)]
        if DEFAULT_LANDMARK_SCHEMAS.get(schema_id) is None:
            raise UserInputError(f"Unknown landmark schema {schema_id!r}")


def faces_from_boxes(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, box in enumerate(boxes):
        if len(box) < 4:
            raise UserInputError("A face box needs x, y, width and height")
        x, y, width, height = (float(value) for value in box[:4])
        if width <= 0 or height <= 0:
            raise UserInputError("A face box must have positive dimensions")
        result.append(
            {
                "box": [x, y, width, height],
                "score": float(scores[index]) if scores and index < len(scores) else None,
            }
        )
    return result


def landmarks_from_array(
    points: np.ndarray, *, schema_id: str
) -> list[list[float]]:
    schema = DEFAULT_LANDMARK_SCHEMAS.get(schema_id)
    if schema is None:
        raise UserInputError(f"Unknown landmark schema {schema_id!r}")
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if array.shape[0] != schema.point_count:
        raise UserInputError(
            f"{schema_id} expects {schema.point_count} points, model returned {array.shape[0]}"
        )
    schema.validate_points(array.tolist())
    return [[float(x), float(y)] for x, y in array]


def embedding_from_array(array: np.ndarray, *, expected_dim: int | None = None) -> list[float]:
    """Validate a raw recognition-model output as one finite embedding."""
    data = np.asarray(array, dtype=np.float64).reshape(-1)
    if data.size == 0:
        raise UserInputError("recognition model returned an empty embedding")
    if expected_dim is not None and data.size != expected_dim:
        raise UserInputError(
            f"embedding dimension {data.size} does not match expected {expected_dim}"
        )
    if not np.all(np.isfinite(data)):
        raise UserInputError("embedding contains non-finite values")
    if float(np.linalg.norm(data)) <= 0.0:
        raise UserInputError("embedding is a zero vector")
    return [float(value) for value in data]


def label_map_from_logits(logits: np.ndarray, *, label_count: int) -> np.ndarray:
    data = np.asarray(logits)
    # Common ONNX segmentation output is batched (1, C, H, W); squeeze a
    # leading batch of 1 instead of rejecting the standard shape.
    if data.ndim == 4 and data.shape[0] == 1:
        data = data[0]
    elif data.ndim == 4:
        raise UserInputError(
            f"label-map logits with batch > 1 are not supported; got shape {data.shape}"
        )
    if data.ndim == 3 and data.shape[0] == label_count:
        data = np.transpose(data, (1, 2, 0))
    if data.ndim != 3 or data.shape[2] != label_count:
        raise UserInputError(
            f"label-map logits must have {label_count} classes; got shape {data.shape}"
        )
    return np.argmax(data, axis=-1).astype(np.uint8)
