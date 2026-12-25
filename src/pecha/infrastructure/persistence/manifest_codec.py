"""Manifest JSON Schema, validation and canonical codec (ADR-010, ADR-022)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pecha import SCHEMA_VERSION
from pecha.domain.errors import DataIntegrityError
from pecha.infrastructure.persistence.atomic_io import canonical_json

MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 32
MAX_STRING = 4096
SUPPORTED_SCHEMA_VERSION = SCHEMA_VERSION

MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Pecha project manifest",
    "type": "object",
    "required": [
        "format",
        "schema_version",
        "project_id",
        "name",
        "created_at",
        "updated_at",
        "asset_counter",
        "assets",
        "rois",
        "analysis_index",
    ],
    "properties": {
        "format": {"const": "pecha.project"},
        "schema_version": {"type": "integer", "minimum": 1},
        "project_id": {"type": "string", "minLength": 1},
        "name": {"type": "string", "minLength": 1, "maxLength": 128},
        "created_at": {"type": "string"},
        "updated_at": {"type": "string"},
        "created_with_version": {"type": "string"},
        "saved_with_version": {"type": "string"},
        "settings": {
            "type": "object",
            "properties": {
                "default_storage_mode": {"enum": ["copy", "link"]},
                "thumbnail_size": {"type": "integer", "minimum": 64, "maximum": 256},
            },
        },
        "asset_counter": {"type": "integer", "minimum": 0},
        "assets": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["asset_id", "filename", "storage_mode", "status"],
                "properties": {
                    "asset_id": {"type": "string", "pattern": "^asset_[0-9]{6,}$"},
                    "filename": {"type": "string", "minLength": 1},
                    "storage_mode": {"enum": ["copy", "link"]},
                    "status": {"type": "string"},
                    "checksum": {"type": "string"},
                    "width": {"type": "integer", "minimum": 0},
                    "height": {"type": "integer", "minimum": 0},
                    "channels": {"type": "integer", "minimum": 0},
                },
            },
        },
        "rois": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["roi_id", "asset_id", "name", "x", "y", "width", "height"],
                "properties": {
                    "roi_id": {"type": "string"},
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "x": {"type": "integer", "minimum": 0},
                    "y": {"type": "integer", "minimum": 0},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                },
            },
        },
        "analysis_index": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["analysis_id", "asset_id", "method", "status"],
                "properties": {
                    "analysis_id": {"type": "string"},
                    "asset_id": {"type": "string"},
                    "method": {"type": "string"},
                    "status": {"type": "string"},
                    "results_ref": {"type": "string"},
                },
            },
        },
        # ------------------------------------------------- schema 2 (additive)
        # These indexes are optional so that a 1.0 manifest still validates.
        "artifacts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["artifact_id", "artifact_type", "content_hash"],
                "properties": {
                    "artifact_id": {"type": "string", "pattern": "^art_[0-9a-f]+$"},
                    "artifact_type": {
                        "enum": ["image", "field", "mask", "geometry", "table", "model_output"]
                    },
                    "content_hash": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
                    "path": {"type": "string"},
                    "source_asset_id": {"type": "string"},
                    "produced_by": {"type": "string"},
                    "status": {"type": "string"},
                },
            },
        },
        "graphs": {"type": "array", "items": {"type": "object"}},
        "inference_runs": {"type": "array", "items": {"type": "object"}},
        "workflows": {"type": "array", "items": {"type": "object"}},
        "workflow_runs": {"type": "array", "items": {"type": "object"}},
        "model_refs": {"type": "array", "items": {"type": "object"}},
        "faces": {"type": "array", "items": {"type": "object"}},
        "landmarks": {"type": "array", "items": {"type": "object"}},
        "segmentations": {"type": "array", "items": {"type": "object"}},
        "measurements": {"type": "array", "items": {"type": "object"}},
        "reviews": {"type": "array", "items": {"type": "object"}},
        "exports": {"type": "array", "items": {"type": "object"}},
        "facial_settings": {"type": "object"},
        # Biometric metadata only — embedding vectors are never in the manifest.
        "persons": {"type": "array", "items": {"type": "object"}},
        "biometric_templates": {"type": "array", "items": {"type": "object"}},
        "test_sets": {"type": "array", "items": {"type": "object"}},
        "match_runs": {"type": "array", "items": {"type": "object"}},
    },
    "additionalProperties": True,
}

_VALIDATOR = Draft202012Validator(MANIFEST_SCHEMA)


def _check_limits(value: Any, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise DataIntegrityError("Manifest nesting is too deep")
    if isinstance(value, str) and len(value) > MAX_STRING:
        raise DataIntegrityError("Manifest contains an over-long string")
    if isinstance(value, dict):
        for key, item in value.items():
            _check_limits(str(key), depth + 1)
            _check_limits(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_limits(item, depth + 1)


def validate_manifest(data: Any) -> None:
    if not isinstance(data, dict):
        raise DataIntegrityError("Manifest root must be a JSON object")
    _check_limits(data)
    errors = sorted(_VALIDATOR.iter_errors(data), key=lambda error: list(error.path))
    if errors:
        first = errors[0]
        location = "/".join(str(part) for part in first.path) or "<root>"
        raise DataIntegrityError(f"Invalid manifest at {location}: {first.message}")
    version = int(data["schema_version"])
    if version > SUPPORTED_SCHEMA_VERSION:
        raise DataIntegrityError(
            f"Project schema version {version} is newer than supported version "
            f"{SUPPORTED_SCHEMA_VERSION}; please upgrade Pecha"
        )


def parse_manifest(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataIntegrityError(f"Manifest is not valid JSON: {exc}") from exc
    validate_manifest(data)
    return data


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise DataIntegrityError(f"Cannot read manifest: {exc}") from exc
    if size > MAX_MANIFEST_BYTES:
        raise DataIntegrityError("Manifest exceeds the 64 MB limit")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataIntegrityError(f"Cannot decode manifest: {exc}") from exc
    return parse_manifest(text)


def dump_manifest(data: dict[str, Any]) -> str:
    validate_manifest(data)
    return canonical_json(data)
