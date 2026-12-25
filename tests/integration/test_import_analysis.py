"""End-to-end import, thumbnails, analysis and export against real files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService, collect_records
from pecha.application.import_service import ImportService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.analysis.statistics import compute_statistics
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore


class Services:
    def __init__(self, tmp_path: Path) -> None:
        self.settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
        self.coordinator = TaskCoordinator(max_workers=2)
        self.store = ProjectStore()
        self.projects = ProjectService(self.store, self.settings, self.coordinator)
        self.registry = ReaderRegistry()
        self.thumbnails = ThumbnailGenerator(self.store, self.registry)
        self.imports = ImportService(
            self.registry, self.projects, self.coordinator, self.thumbnails, self.settings
        )
        self.analysis = AnalysisService(
            self.registry, self.store, self.projects, self.coordinator
        )
        self.export = ExportService()
        self.project = self.projects.create_project(tmp_path, "Integration")

    def close(self) -> None:
        self.analysis.cancel_all()
        self.coordinator.shutdown(2000)
        self.projects.close_project(save=False)


@pytest.fixture()
def services(tmp_path: Path, qapp: Any, pump: Callable[..., None]) -> Any:
    bundle = Services(tmp_path)
    yield bundle
    bundle.close()


def _wait_idle(bundle: Services, pump: Callable[..., None]) -> None:
    pump(5.0, lambda: not bundle.coordinator.active_tasks())


def test_import_png_and_png16(services: Services, sample_png: Path, sample_png16: Path, pump: Any) -> None:
    summary: dict[str, Any] = {}
    services.imports.batch_finished.connect(summary.update)
    services.imports.import_paths([sample_png, sample_png16], storage_mode="copy")
    _wait_idle(services, pump)

    assert summary.get("imported") == 2
    assert len(services.project.assets) == 2
    depths = {asset.filename: asset.source_bit_depth for asset in services.project.assets}
    assert depths == {"sample.png": 8, "sample16.png": 16}
    for asset in services.project.assets:
        path = services.projects.asset_path(asset)
        assert path.is_file()
        assert services.store.asset_file(asset).is_file()
        assert asset.checksum.startswith("sha256:")
        assert asset.status == "ready"


def test_duplicate_policy_skips_second_copy(services: Services, sample_png: Path, pump: Any) -> None:
    services.imports.import_paths([sample_png], storage_mode="copy")
    _wait_idle(services, pump)
    summary: dict[str, Any] = {}
    services.imports.batch_finished.connect(summary.update)
    services.imports.import_paths([sample_png], storage_mode="copy", duplicate_policy="skip")
    _wait_idle(services, pump)
    assert len(services.project.assets) == 1
    assert summary.get("skipped") == 1


def test_analysis_matches_domain_oracle(services: Services, sample_png: Path, pump: Any) -> None:
    services.imports.import_paths([sample_png], storage_mode="copy")
    _wait_idle(services, pump)
    asset = services.project.assets[0]
    payload: dict[str, Any] = {}
    services.analysis.analysis_ready.connect(lambda _id, value: payload.update(value))
    services.analysis.run(asset, include_histogram=True)
    _wait_idle(services, pump)

    expected = compute_statistics(
        services.registry.read(services.projects.asset_path(asset)).array,
        color_model=asset.color_mode,
    )
    stats, histograms, run = services.analysis.latest_result(asset.asset_id)
    assert stats is not None and histograms is not None and run is not None
    assert stats.pixel_count == expected.pixel_count
    for actual, oracle in zip(stats.channels, expected.channels, strict=True):
        assert actual.minimum == oracle.minimum
        assert actual.maximum == oracle.maximum
        assert actual.mean == pytest.approx(oracle.mean)
        assert actual.stddev == pytest.approx(oracle.stddev)
        assert actual.count == oracle.count
    assert run.method in {"stats.basic", "roi.measure"}
    assert run.asset_checksum == asset.checksum


def test_roi_analysis_and_export(services: Services, sample_png: Path, pump: Any) -> None:
    from pecha.domain.entities import RegionOfInterest

    services.imports.import_paths([sample_png], storage_mode="copy")
    _wait_idle(services, pump)
    asset = services.project.assets[0]
    roi = RegionOfInterest(
        roi_id="roi_test", asset_id=asset.asset_id, name="ROI 1", x=2, y=3, width=4, height=5
    )
    services.projects.add_roi(roi)
    services.analysis.run(asset, include_histogram=True)
    _wait_idle(services, pump)
    services.analysis.run(asset, roi=roi, include_histogram=False)
    _wait_idle(services, pump)

    roi_stats, _, run = services.analysis.latest_result(asset.asset_id, roi.roi_id)
    assert roi_stats is not None and run is not None
    assert roi_stats.pixel_count == 20

    stats, histograms, _ = services.analysis.latest_result(asset.asset_id)
    records = collect_records(
        services.export,
        services.project,
        stats={asset.asset_id: stats, f"{asset.asset_id}:{roi.roi_id}": roi_stats},
        histograms={asset.asset_id: histograms},
        rois=services.project.rois,
        include_statistics=True,
        include_histograms=True,
        include_rois=True,
    )
    assert len(records) == 3
    out = Path(services.store.exports_directory()) / "result.json"
    services.export.export(out, records, scope="all")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "pecha.export/1"
    assert len(data["records"]) == 3


def test_results_survive_save_and_reopen(
    services: Services, sample_png: Path, pump: Any, tmp_path: Path
) -> None:
    services.imports.import_paths([sample_png], storage_mode="copy")
    _wait_idle(services, pump)
    asset = services.project.assets[0]
    services.analysis.run(asset, include_histogram=True)
    _wait_idle(services, pump)
    services.projects.save()
    root = services.store.root
    services.projects.close_project()

    reopened_store = ProjectStore()
    reopened = ProjectService(
        reopened_store, services.settings, services.coordinator
    )
    reopened_analysis = AnalysisService(
        services.registry, reopened_store, reopened, services.coordinator
    )
    try:
        project = reopened.open_project(root)
        assert len(project.analysis_index) >= 1
        run = project.analysis_index[0]
        assert run.results_ref, "analysis result paths must be persisted"
        asset = project.assets[0]
        stats, histograms, loaded_run = reopened_analysis.latest_result(asset.asset_id)
        assert stats is not None and histograms is not None and loaded_run is not None
        assert stats.pixel_count == 120
        assert int(histograms.channels[0].counts.sum()) == 120
        assert loaded_run.asset_checksum == asset.checksum
    finally:
        reopened.close_project()
