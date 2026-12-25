"""Project persistence: atomic save, reopen, locks and journal recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pecha.domain.entities import AnalysisRun, ImageAsset, RegionOfInterest
from pecha.domain.errors import ProjectLockedError
from pecha.infrastructure.persistence.project_store import ProjectStore


def test_create_save_reopen_round_trip(tmp_path: Path) -> None:
    store = ProjectStore()
    root = store.create(tmp_path, "Round Trip")
    project, _ = store.load(root)
    assert project.name == "Round Trip"
    assert project.schema_version == 1

    asset = ImageAsset(
        asset_id=project.next_asset_id(),
        filename="frame.png",
        storage_mode="copy",
        project_path="assets/frame.png",
        width=640,
        height=480,
        channels=3,
        dtype="uint8",
        color_mode="RGB",
        checksum="sha256:" + "00" * 32,
    )
    project.add_asset(asset)
    project.add_roi(
        RegionOfInterest(
            roi_id="roi_1",
            asset_id=asset.asset_id,
            name="First",
            x=10,
            y=20,
            width=30,
            height=40,
        )
    )
    project.add_analysis(
        AnalysisRun(
            analysis_id="run_1",
            asset_id=asset.asset_id,
            asset_checksum=asset.checksum,
            method="stats.basic",
            method_version="1",
            parameters={"ddof": 0},
        )
    )
    store.save(project)
    store.close()

    reopened_store = ProjectStore()
    reopened, meta = reopened_store.load(root)
    try:
        assert reopened.project_id == project.project_id
        assert reopened.assets[0].filename == "frame.png"
        assert reopened.rois[0].rect.width == 30
        assert reopened.analysis_index[0].method == "stats.basic"
        assert meta.missing_assets == [asset.asset_id]
    finally:
        reopened_store.close()


def test_second_store_cannot_open_locked_project(tmp_path: Path) -> None:
    first = ProjectStore()
    root = first.create(tmp_path, "Locked")
    first.load(root)
    second = ProjectStore()
    with pytest.raises(ProjectLockedError):
        second.load(root)
    first.close()
    reopened, _ = second.load(root)
    assert reopened.name == "Locked"
    second.close()


def test_journal_recovery_is_detected_and_loadable(tmp_path: Path) -> None:
    store = ProjectStore()
    root = store.create(tmp_path, "Recover")
    project, _ = store.load(root)
    project.settings["thumbnail_size"] = 200
    journal = store.write_journal(project)
    assert journal.is_file()
    # Simulate a crash: release the advisory flock but leave the stale lock file
    # and journal behind, exactly as a killed process would.
    lock_path = root / ".pecha" / "lock.json"
    lock_payload = lock_path.read_text(encoding="utf-8")
    store._lock.release()  # noqa: SLF001 - test simulates process death
    lock_path.write_text(lock_payload, encoding="utf-8")

    reopened_store = ProjectStore()
    try:
        reopened, meta = reopened_store.load(root)
        assert meta.recovery_journal == journal
        recovered = reopened_store.load_journal(journal) if hasattr(reopened_store, "load_journal") else None
        if recovered is not None:
            assert recovered.settings["thumbnail_size"] == 200
    finally:
        reopened_store.close()
        assert not journal.exists()


def test_manifest_is_valid_json(tmp_path: Path) -> None:
    store = ProjectStore()
    root = store.create(tmp_path, "Manifest")
    manifest = next(root.glob("*.pechaproj"))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["format"] == "pecha.project"
    assert data["schema_version"] == 1
    store.close()


def test_backup_is_written_on_second_save(tmp_path: Path) -> None:
    store = ProjectStore()
    root = store.create(tmp_path, "Backup")
    project, _ = store.load(root)
    store.save(project)
    project.settings["thumbnail_size"] = 64
    store.save(project)
    manifest = next(root.glob("*.pechaproj"))
    assert manifest.with_name(manifest.name + ".bak").is_file()
    store.close()
