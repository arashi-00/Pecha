"""Analysis orchestration and provenance (FR-007, FR-008, §7.3)."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from pecha import __version__
from pecha.application.project_service import ProjectService
from pecha.application.task_coordinator import NORMAL, TaskCoordinator
from pecha.domain.analysis import compute_histogram, compute_statistics
from pecha.domain.analysis.roi import measure_roi
from pecha.domain.entities import AnalysisRun, ImageAsset, utc_now_iso
from pecha.domain.errors import DataIntegrityError
from pecha.domain.value_objects import (
    ChannelStatistics,
    Histogram,
    HistogramResult,
    ImageData,
    Rect,
    StatisticsResult,
)
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.analysis")


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stats_to_dict(result: StatisticsResult) -> dict[str, Any]:
    def channel_dict(channel: ChannelStatistics) -> dict[str, Any]:
        return {
            "name": channel.name,
            "min": channel.minimum,
            "max": channel.maximum,
            "mean": channel.mean,
            "median": channel.median,
            "stddev": channel.stddev,
            "count": channel.count,
            "nan_count": channel.nan_count,
            "inf_count": channel.inf_count,
            "approximate_median": channel.approximate_median,
        }

    return {
        "width": result.width,
        "height": result.height,
        "pixel_count": result.pixel_count,
        "channels": [channel_dict(channel) for channel in result.channels],
        "luminance": channel_dict(result.luminance) if result.luminance else None,
    }


def stats_from_dict(data: dict[str, Any]) -> StatisticsResult:
    def channel(item: dict[str, Any]) -> ChannelStatistics:
        return ChannelStatistics(
            name=str(item.get("name", "")),
            minimum=item.get("min"),
            maximum=item.get("max"),
            mean=item.get("mean"),
            median=item.get("median"),
            stddev=item.get("stddev"),
            count=int(item.get("count", 0)),
            nan_count=int(item.get("nan_count", 0)),
            inf_count=int(item.get("inf_count", 0)),
            approximate_median=bool(item.get("approximate_median", False)),
        )

    return StatisticsResult(
        channels=tuple(channel(item) for item in data.get("channels", [])),
        width=int(data.get("width", 0)),
        height=int(data.get("height", 0)),
        pixel_count=int(data.get("pixel_count", 0)),
        luminance=channel(data["luminance"]) if data.get("luminance") else None,
    )


class AnalysisService(QObject):
    analysis_ready = Signal(str, object)  # asset_id, payload
    analysis_failed = Signal(str, str)
    analysis_started = Signal(str, str)  # task_id, asset_id
    analysis_finished = Signal(str)  # task_id
    status = Signal(str)

    def __init__(
        self,
        registry: ReaderRegistry,
        store: ProjectStore,
        project_service: ProjectService,
        coordinator: TaskCoordinator,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.registry = registry
        self.store = store
        self.project_service = project_service
        self.coordinator = coordinator
        self._tasks: dict[str, tuple[str, str | None, float]] = {}
        self._stats_cache: dict[str, StatisticsResult] = {}
        self._hist_cache: dict[str, HistogramResult] = {}
        coordinator.task_finished.connect(self._on_finished)
        coordinator.task_failed.connect(self._on_failed)
        coordinator.task_cancelled.connect(self._on_cancelled)

    # ------------------------------------------------------------------ public
    def run(
        self,
        asset: ImageAsset,
        *,
        roi: Any | None = None,
        include_histogram: bool = True,
    ) -> str | None:
        if self.project_service.project is None:
            return None
        if asset.status not in {"ready", "analysis_stale"}:
            self.analysis_failed.emit(asset.asset_id, f"Asset status is {asset.status}")
            return None
        path = self.project_service.asset_path(asset)
        color_model = asset.color_mode
        rect = roi.rect if roi is not None else None
        project = self.project_service.project

        def job(token: Any, progress: Any) -> dict[str, Any]:
            started = _timestamp()
            started_clock = time.perf_counter()
            progress(0.05, "Reading image")
            data: ImageData = self.registry.read(path, cancel=token)
            token.raise_if_cancelled()
            progress(0.35, "Statistics")
            subset = data.array
            if rect is not None:
                subset = data.array[
                    rect.y : rect.y + rect.height, rect.x : rect.x + rect.width
                ]
                stats = measure_roi(
                    data.array,
                    Rect(rect.x, rect.y, rect.width, rect.height),
                    color_model=data.color_model or color_model,
                    cancel=token.is_cancelled,
                    progress=lambda fraction, message: progress(0.35 + fraction * 0.3, message),
                )
            else:
                stats = compute_statistics(
                    data.array,
                    color_model=data.color_model or color_model,
                    cancel=token.is_cancelled,
                    progress=lambda fraction, message: progress(0.2 + fraction * 0.5, message),
                )
            token.raise_if_cancelled()
            histograms: HistogramResult | None = None
            if include_histogram:
                progress(0.75, "Histograms")
                histograms = compute_histogram(
                    subset,
                    color_model=data.color_model or color_model,
                    cancel=token.is_cancelled,
                    progress=lambda fraction, message: progress(0.75 + fraction * 0.22, message),
                )
            token.raise_if_cancelled()
            return {
                "stats": stats,
                "histograms": histograms,
                "width": stats.width,
                "height": stats.height,
                "started_at": started,
                "completed_at": utc_now_iso(),
                "duration_ms": int((time.perf_counter() - started_clock) * 1000),
                "library_versions": self._versions(),
            }

        if roi is not None:
            # Latest-wins while dragging an ROI: supersede pending/running
            # measures for the same ROI instead of queueing every tick.
            for old_id, (old_asset, old_roi, _t) in list(self._tasks.items()):
                if old_asset == asset.asset_id and old_roi == roi.roi_id:
                    self.coordinator.cancel(old_id)
        task_id = self.coordinator.submit(
            f"analysis.{asset.asset_id}",
            job,
            priority=NORMAL,
            estimate_bytes=max(64 * 1024 * 1024, asset.width * asset.height * 8 * 3),
        )
        self._tasks[task_id] = (asset.asset_id, getattr(roi, "roi_id", None), time.perf_counter())
        self.analysis_started.emit(task_id, asset.asset_id)
        self.status.emit(f"Analysing {asset.filename}…")
        log.info("Analysis started: %s (%s)", asset.filename, task_id)
        return task_id

    def run_batch(self, assets: list[ImageAsset], *, include_histogram: bool = True) -> None:
        for asset in assets:
            self.run(asset, include_histogram=include_histogram)

    def cancel_all(self) -> None:
        for task_id in list(self._tasks):
            self.coordinator.cancel(task_id)

    def is_stale(self, asset: ImageAsset, run: AnalysisRun) -> bool:
        return run.is_stale_for(asset)

    def latest_result(
        self, asset_id: str, roi_id: str | None = None
    ) -> tuple[StatisticsResult | None, HistogramResult | None, AnalysisRun | None]:
        key = f"{asset_id}:{roi_id}" if roi_id else asset_id
        stats = self._stats_cache.get(key)
        hist = self._hist_cache.get(key)
        project = self.project_service.project
        if project is None:
            return stats, hist, None
        method = "roi.measure" if roi_id else "stats.basic"
        runs = [
            run
            for run in project.analysis_index
            if run.asset_id == asset_id
            and run.method == method
            and (run.roi_id == roi_id)
            and run.status == "succeeded"
        ]
        run = runs[-1] if runs else None
        if run is None:
            return stats, hist, None
        if stats is None and run.results_ref:
            try:
                payload = self.store.read_json_ref(run.results_ref)
                stats = stats_from_dict(payload.get("statistics", {}))
                self._stats_cache[key] = stats
                hist_payload = payload.get("histogram")
                if hist and hist_payload is None:
                    pass
                if hist is None and hist_payload:
                    npz_ref = hist_payload.get("npz_ref")
                    if npz_ref:
                        hist = self._load_histogram(run, hist_payload, npz_ref)
                        if hist is not None:
                            self._hist_cache[key] = hist
            except DataIntegrityError:
                return None, None, run
        return stats, hist, run

    # --------------------------------------------------------------- callbacks
    def _on_finished(self, task_id: str, payload: Any) -> None:
        entry = self._tasks.pop(task_id, None)
        if entry is None:
            return
        asset_id, roi_id, _ = entry
        self.analysis_finished.emit(task_id)
        project = self.project_service.project
        if project is None or not isinstance(payload, dict):
            return
        asset = project.find_asset(asset_id)
        if asset is None:
            return
        stats: StatisticsResult = payload["stats"]
        histograms: HistogramResult | None = payload.get("histograms")
        analysis_id = str(uuid.uuid4())
        method = "roi.measure" if roi_id else "stats.basic"
        run = AnalysisRun(
            analysis_id=analysis_id,
            asset_id=asset_id,
            asset_checksum=asset.checksum,
            method=method,
            method_version="1",
            roi_id=roi_id,
            parameters={"width": payload["width"], "height": payload["height"], "ddof": 0},
            started_at=payload["started_at"],
            completed_at=payload["completed_at"],
            duration_ms=int(payload["duration_ms"]),
            status="succeeded",
            software_version=__version__,
            library_versions=dict(payload.get("library_versions", {})),
        )
        histogram_payload: dict[str, Any] | None = None
        try:
            if histograms is not None:
                npz_ref = self.store.write_histogram_npz(
                    asset_id,
                    f"hist_{analysis_id}.npz",
                    {
                        histogram.name: histogram.counts
                        for histogram in (
                            list(histograms.channels)
                            + ([histograms.luminance] if histograms.luminance else [])
                        )
                    },
                )
                histogram_payload = {
                    "npz_ref": npz_ref,
                    "channels": {
                        histogram.name: {
                            "bin_min": histogram.bin_min,
                            "bin_width": histogram.bin_width,
                            "bins": histogram.bins,
                            "finite_count": int(histogram.counts.sum()),
                        }
                        for histogram in (
                            list(histograms.channels)
                            + ([histograms.luminance] if histograms.luminance else [])
                        )
                    },
                }
            payload_json: dict[str, Any] = {
                "analysis_id": analysis_id,
                "asset_id": asset_id,
                "asset_checksum": asset.checksum,
                "method": method,
                "roi_id": roi_id,
                "statistics": stats_to_dict(stats),
                "parameters": run.parameters,
                "software_version": __version__,
                "library_versions": run.library_versions,
                "completed_at": run.completed_at,
            }
            if histogram_payload is not None:
                payload_json["histogram"] = histogram_payload
            run.results_ref = self.store.write_analysis_json(
                asset_id, f"run_{analysis_id}.json", payload_json
            )
        except Exception as exc:
            run.status = "failed"
            run.error = str(exc)
            log.error("Failed to store analysis results: %s", exc)
            self.analysis_failed.emit(asset_id, f"Could not store results: {exc}")
            return

        run.summary = {
            "channel_count": len(stats.channels),
            "pixel_count": stats.pixel_count,
            "duration_ms": run.duration_ms,
        }
        self.project_service.add_analysis(run)
        key = f"{asset_id}:{roi_id}" if roi_id else asset_id
        self._stats_cache[key] = stats
        if histograms is not None:
            self._hist_cache[key] = histograms
        asset.status = "ready"
        self.analysis_ready.emit(
            asset_id,
            {
                "asset_id": asset_id,
                "roi_id": roi_id,
                "stats": stats,
                "histograms": histograms,
                "run": run,
            },
        )
        self.status.emit(
            f"Analysis complete for {asset.filename} ({run.duration_ms} ms)"
        )
        log.info(
            "Analysis finished: %s method=%s duration_ms=%s",
            asset.filename,
            method,
            run.duration_ms,
        )

    def _on_failed(self, task_id: str, detail: str) -> None:
        entry = self._tasks.pop(task_id, None)
        if entry is None:
            return
        asset_id, roi_id, _ = entry
        self.analysis_finished.emit(task_id)
        message = detail.strip().splitlines()[-1] if detail.strip() else "Analysis failed"
        project = self.project_service.project
        if project is not None:
            asset = project.find_asset(asset_id)
            if asset is not None:
                run = AnalysisRun(
                    analysis_id=str(uuid.uuid4()),
                    asset_id=asset_id,
                    asset_checksum=asset.checksum,
                    method="roi.measure" if roi_id else "stats.basic",
                    roi_id=roi_id,
                    status="failed",
                    error=message,
                    completed_at=utc_now_iso(),
                )
                try:
                    self.project_service.add_analysis(run)
                except Exception:
                    pass
        self.analysis_failed.emit(asset_id, message)
        if detail.startswith("Traceback"):
            log.error("Analysis failed for %s: %s", asset_id, detail)
        else:
            log.warning("Analysis failed for %s: %s", asset_id, message)

    def _on_cancelled(self, task_id: str) -> None:
        entry = self._tasks.pop(task_id, None)
        if entry is None:
            return
        asset_id, _, _ = entry
        self.analysis_finished.emit(task_id)
        self.status.emit("Analysis cancelled")
        log.info("Analysis cancelled: %s", asset_id)

    # ----------------------------------------------------------------- helpers
    def _load_histogram(
        self, run: AnalysisRun, payload: dict[str, Any], npz_ref: str
    ) -> HistogramResult | None:
        try:
            relative = npz_ref
            from pecha.infrastructure.persistence.path_guard import resolve_in_project

            path = resolve_in_project(self.store.root, relative)  # type: ignore[arg-type]
            with np.load(path, allow_pickle=False) as archive:
                channels = []
                luminance = None
                for name, meta in payload.get("channels", {}).items():
                    counts = archive[name]
                    histogram = Histogram(
                        name=name,
                        counts=counts,
                        bin_min=float(meta["bin_min"]),
                        bin_width=float(meta["bin_width"]),
                        native_bins=int(meta["bins"]),
                        finite_count=int(meta.get("finite_count", counts.sum())),
                    )
                    if name == "Luminance":
                        luminance = histogram
                    else:
                        channels.append(histogram)
            project = self.project_service.project
            asset = project.find_asset(run.asset_id) if project else None
            return HistogramResult(
                tuple(channels),
                asset.width if asset else 0,
                asset.height if asset else 0,
                luminance,
            )
        except Exception as exc:
            log.warning("Cannot load histogram %s: %s", npz_ref, exc)
            return None

    def _versions(self) -> dict[str, str]:
        import platform

        import PIL

        versions = {
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "python": platform.python_version(),
        }
        try:
            import tifffile

            versions["tifffile"] = getattr(tifffile, "__version__", "unknown")
        except ImportError:
            versions["tifffile"] = "not installed"
        return versions
