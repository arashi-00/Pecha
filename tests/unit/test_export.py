"""CSV/JSON export format and injection hardening (FR-009)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from pecha.application.export_service import ExportService, collect_records
from pecha.domain.analysis.histogram import compute_histogram
from pecha.domain.analysis.statistics import compute_statistics
from pecha.domain.entities import ImageAsset, Project, RegionOfInterest
from pecha.infrastructure.export.exporters import format_number, sanitize_text


def _asset() -> ImageAsset:
    return ImageAsset(
        asset_id="asset_000001",
        filename="=evil.png",
        width=4,
        height=4,
        checksum="sha256:" + "ab" * 32,
    )


def _project(asset: ImageAsset) -> Project:
    project = Project(project_id="project_1", name="Test")
    project.assets.append(asset)
    project.rois.append(
        RegionOfInterest(
            roi_id="roi_1", asset_id=asset.asset_id, name="ROI 1", x=0, y=0, width=2, height=2
        )
    )
    return project


def test_sanitize_neutralises_formulas() -> None:
    assert sanitize_text("=1+1") == "'=1+1"
    assert sanitize_text("+cmd") == "'+cmd"
    assert sanitize_text("@import") == "'@import"
    assert sanitize_text("plain") == "plain"


def test_number_formatting_round_trips() -> None:
    assert format_number(1) == "1"
    assert format_number(1.5) == "1.5"
    assert format_number(float("nan")) == "NaN"
    assert format_number(None) == ""


def test_records_and_csv_round_trip(tmp_path: Path) -> None:
    asset = _asset()
    project = _project(asset)
    values = np.arange(4 * 4, dtype=np.uint8).reshape(4, 4)
    stats = compute_statistics(values, color_model="L")
    hist = compute_histogram(values, color_model="L")
    roi = project.rois[0]
    roi_stats = compute_statistics(values[0:2, 0:2], color_model="L")
    service = ExportService()
    records = collect_records(
        service,
        project,
        stats={asset.asset_id: stats, f"{asset.asset_id}:{roi.roi_id}": roi_stats},
        histograms={asset.asset_id: hist},
        rois=project.rois,
        include_statistics=True,
        include_histograms=True,
        include_rois=True,
    )
    assert {record["record_type"] for record in records} == {"statistics", "histograms", "roi"}

    csv_path = tmp_path / "export.csv"
    service.export(csv_path, records, scope="all")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][0] == "record_type"
    # The evil filename is neutralised (no cell starts with the raw formula).
    assert all(
        not cell.startswith("=evil.png")
        for row in rows
        for cell in row
    )
    assert any("'=evil.png" in cell for row in rows for cell in row)


def test_json_schema_and_unicode(tmp_path: Path) -> None:
    asset = _asset()
    service = ExportService()
    values = np.zeros((2, 2), dtype=np.uint8)
    records = [
        service.build_statistics_record(
            asset, compute_statistics(values, color_model="L")
        )
    ]
    path = tmp_path / "export.json"
    service.export(path, records, scope="current")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "pecha.export/1"
    assert payload["records"][0]["image_id"] == asset.asset_id
    assert payload["records"][0]["measurements"]["Gray"]["count"] == 4


def test_histogram_counts_optional() -> None:
    asset = _asset()
    service = ExportService()
    hist = compute_histogram(np.zeros((2, 2), dtype=np.uint8), color_model="L")
    with_counts = service.build_histogram_record(asset, hist, include_counts=True)
    without = service.build_histogram_record(asset, hist, include_counts=False)
    assert "counts" in with_counts["channels"]["Gray"]
    assert "counts" not in without["channels"]["Gray"]


def test_collect_records_ignores_missing_results() -> None:
    asset = _asset()
    project = _project(asset)
    service = ExportService()
    assert collect_records(service, project, stats={}, histograms={}, rois=project.rois) == []
