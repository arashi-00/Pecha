"""Path containment, filename safety and manifest limits (§7.7, §7.9)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.infrastructure.persistence.manifest_codec import (
    MAX_DEPTH,
    dump_manifest,
    parse_manifest,
    validate_manifest,
)
from pecha.infrastructure.persistence.path_guard import (
    resolve_in_project,
    safe_filename,
    validate_project_name,
)


def _minimal_manifest() -> dict[str, object]:
    return {
        "format": "pecha.project",
        "schema_version": 1,
        "project_id": "3f1b0a34-0000-4000-8000-000000000000",
        "name": "Demo",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "asset_counter": 0,
        "assets": [],
        "rois": [],
        "analysis_index": [],
    }


@pytest.mark.parametrize(
    "name",
    ["", "   ", ".", "..", "a/b", "a\\b", "CON", "lpt1.txt", "x" * 129],
)
def test_invalid_project_names_are_rejected(name: str) -> None:
    with pytest.raises(UserInputError):
        validate_project_name(name)


def test_valid_project_name_is_normalised() -> None:
    # NFD input is converted to NFC (the stored form).
    assert validate_project_name("  Cafe\u0301  ") == "Caf\u00e9"


@pytest.mark.parametrize(
    "filename",
    ["../../etc/passwd", "a\\b.png", "CON.png", ".hidden", "x" * 400],
)
def test_safe_filename_is_one_component(filename: str) -> None:
    result = safe_filename(filename)
    assert "/" not in result and "\\" not in result
    assert result not in {"", ".", ".."}
    assert len(result) <= 200
    assert not result.upper().startswith("CON")


@pytest.mark.parametrize("relative", ["", ".", "..", "../x", "/etc/passwd", "a/../../x", "a\\b"])
def test_project_path_escape_is_rejected(tmp_path: Path, relative: str) -> None:
    with pytest.raises(DataIntegrityError):
        resolve_in_project(tmp_path, relative)


def test_project_path_resolves_inside_root(tmp_path: Path) -> None:
    target = resolve_in_project(tmp_path, "assets/asset_000001/a.png")
    assert target == (tmp_path / "assets" / "asset_000001" / "a.png").resolve()


def test_project_path_through_symlink_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    link = tmp_path / "link"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    with pytest.raises(DataIntegrityError):
        resolve_in_project(tmp_path, "link/secret.png")


def test_manifest_round_trip_and_version_guard() -> None:
    data = _minimal_manifest()
    validate_manifest(data)
    assert parse_manifest(dump_manifest(data))["project_id"] == data["project_id"]
    with pytest.raises(DataIntegrityError, match="JSON"):
        parse_manifest("{not json")

    newer = dict(data, schema_version=99)
    with pytest.raises(DataIntegrityError, match="newer"):
        validate_manifest(newer)

    missing = dict(data)
    del missing["name"]
    with pytest.raises(DataIntegrityError, match="name"):
        validate_manifest(missing)


def test_manifest_depth_limit() -> None:
    deep: dict[str, object] = {}
    cursor: dict[str, object] = deep
    for _ in range(MAX_DEPTH + 2):
        child: dict[str, object] = {}
        cursor["x"] = child
        cursor = child
    data = _minimal_manifest()
    data["extra"] = deep
    with pytest.raises(DataIntegrityError, match="deep"):
        validate_manifest(data)
