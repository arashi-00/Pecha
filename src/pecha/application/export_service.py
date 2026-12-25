"""Export service: provenance-rich CSV and JSON (FR-009)."""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import PIL

from pecha import __version__
from pecha.domain.entities import ImageAsset, Project, RegionOfInterest
from pecha.domain.value_objects import (
    HistogramResult,
    ImageMetadata,
    StatisticsResult,
)
from pecha.infrastructure.export.exporters import (
    CSV_COLUMNS,
    format_number,
    sanitize_text,
    write_csv,
    write_json,
)

try:
    import tifffile

    TIFFFILE_VERSION = getattr(tifffile, "__version__", "unknown")
except ImportError:  # pragma: no cover
    TIFFFILE_VERSION = "not installed"


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _library_versions() -> dict[str, str]:
    return {
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "tifffile": TIFFFILE_VERSION,
        "python": platform.python_version(),
    }


def _common(asset: ImageAsset, method: str, method_version: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "image_id": asset.asset_id,
        "filename": asset.filename,
        "sha256": asset.checksum,
        "method": method,
        "method_version": method_version,
        "parameters": parameters,
        "timestamp_utc": _timestamp(),
        "app_version": __version__,
        "library_versions": _library_versions(),
    }


class ExportService:
    def build_statistics_record(
        self, asset: ImageAsset, stats: StatisticsResult
    ) -> dict[str, Any]:
        measurements: dict[str, Any] = {}
        for channel in stats.channels:
            prefix = channel.name
            measurements[prefix] = {
                "min": channel.minimum,
                "max": channel.maximum,
                "mean": channel.mean,
                "median": channel.median,
                "stddev_population": channel.stddev,
                "count": channel.count,
                "nan_count": channel.nan_count,
                "inf_count": channel.inf_count,
                "approximate_median": channel.approximate_median,
            }
        if stats.luminance is not None:
            lum = stats.luminance
            measurements["Luminance"] = {
                "min": lum.minimum,
                "max": lum.maximum,
                "mean": lum.mean,
                "median": lum.median,
                "stddev_population": lum.stddev,
                "count": lum.count,
                "nan_count": lum.nan_count,
                "inf_count": lum.inf_count,
                "approximate_median": lum.approximate_median,
            }
        record = _common(
            asset,
            "stats.basic",
            "1",
            {"width": stats.width, "height": stats.height, "ddof": 0},
        )
        record["record_type"] = "statistics"
        record["pixel_count"] = stats.pixel_count
        record["measurements"] = measurements
        return record

    def build_histogram_record(
        self, asset: ImageAsset, histograms: HistogramResult, *, include_counts: bool = True
    ) -> dict[str, Any]:
        channels: dict[str, Any] = {}
        all_histograms = list(histograms.channels)
        if histograms.luminance is not None:
            all_histograms.append(histograms.luminance)
        for histogram in all_histograms:
            item: dict[str, Any] = {
                "bin_min": histogram.bin_min,
                "bin_width": histogram.bin_width,
                "bins": histogram.bins,
                "finite_count": int(histogram.counts.sum()),
            }
            if include_counts:
                item["counts"] = [int(value) for value in histogram.counts]
            channels[histogram.name] = item
        record = _common(asset, "histograms", "1", {"width": histograms.width, "height": histograms.height})
        record["record_type"] = "histograms"
        record["channels"] = channels
        return record

    def build_roi_record(
        self, asset: ImageAsset, roi: RegionOfInterest, stats: StatisticsResult
    ) -> dict[str, Any]:
        record = self.build_statistics_record(asset, stats)
        record["record_type"] = "roi"
        record["roi_id"] = roi.roi_id
        record["roi_name"] = roi.name
        record["roi_rect"] = {"x": roi.x, "y": roi.y, "width": roi.width, "height": roi.height}
        record["method"] = "roi.measure"
        record["parameters"] = {
            "rect": record["roi_rect"],
            "ddof": 0,
        }
        return record

    def build_metadata_record(self, asset: ImageAsset, metadata: ImageMetadata) -> dict[str, Any]:
        record = _common(asset, "metadata.extract", "1", {})
        record["record_type"] = "metadata"
        record["metadata"] = {
            "format": metadata.format,
            "file_size": metadata.file_size,
            "width": metadata.width,
            "height": metadata.height,
            "color_mode": metadata.color_mode,
            "bit_depth": metadata.bit_depth,
            "channels": metadata.channels,
            "has_alpha": metadata.has_alpha,
            "icc_present": metadata.icc_present,
            "icc_description": metadata.icc_description,
            "exif": metadata.exif,
            "raw": metadata.raw,
        }
        return record

    # ------------------------------------------------------------------ writing
    def export_json(self, path: Path, records: list[dict[str, Any]], *, scope: str) -> None:
        payload = {
            "schema": "pecha.export/1",
            "application": {"name": "Pecha", "version": __version__},
            "generated_at": _timestamp(),
            "scope": scope,
            "records": records,
        }
        write_json(Path(path), payload)

    def export_csv(self, path: Path, records: list[dict[str, Any]], *, scope: str) -> None:
        rows: list[list[Any]] = []
        for record in records:
            rows.extend(self._flatten_record(record))
        write_csv(Path(path), CSV_COLUMNS, rows)

    def export(self, path: Path, records: list[dict[str, Any]], *, scope: str) -> None:
        if Path(path).suffix.lower() == ".json":
            self.export_json(path, records, scope=scope)
        else:
            self.export_csv(path, records, scope=scope)

    def _flatten_record(self, record: dict[str, Any]) -> list[list[Any]]:
        base = {
            "image_id": record.get("image_id", ""),
            "filename": record.get("filename", ""),
            "sha256": record.get("sha256", ""),
            "roi_id": record.get("roi_id", ""),
            "roi_name": record.get("roi_name", ""),
            "timestamp_utc": record.get("timestamp_utc", ""),
            "app_version": record.get("app_version", ""),
            "method": record.get("method", ""),
            "method_version": record.get("method_version", ""),
            "parameters": record.get("parameters", {}),
        }
        versions = record.get("library_versions", {})
        rows: list[list[Any]] = []

        def emit(**kwargs: Any) -> None:
            values = {
                "record_type": record.get("record_type", ""),
                "channel": "",
                "metric": "",
                "value": "",
                "bin_start": "",
                "bin_end": "",
                "numpy_version": versions.get("numpy", ""),
                "pillow_version": versions.get("pillow", ""),
                "python_version": versions.get("python", ""),
            }
            values.update(base)
            values.update(kwargs)
            row = []
            for column in CSV_COLUMNS:
                value = values.get(column, "")
                if column in {"value", "bin_start", "bin_end"}:
                    row.append(format_number(value) if value != "" else "")
                elif column == "parameters":
                    row.append(sanitize_text(__import__("json").dumps(value, ensure_ascii=False, default=str)))
                else:
                    row.append(sanitize_text(value))
            rows.append(row)

        record_type = record.get("record_type", "")
        if record_type in {"statistics", "roi"}:
            for channel, metrics in record.get("measurements", {}).items():
                for metric, value in metrics.items():
                    emit(channel=channel, metric=metric, value=value)
        elif record_type == "histograms":
            for channel, histogram in record.get("channels", {}).items():
                counts = histogram.get("counts", [])
                bin_min = histogram.get("bin_min", 0)
                width = histogram.get("bin_width", 1)
                for index, count in enumerate(counts):
                    start = bin_min + index * width
                    emit(
                        channel=channel,
                        metric="bin_count",
                        value=count,
                        bin_start=start,
                        bin_end=start + width,
                    )
        elif record_type == "metadata":
            metadata = record.get("metadata", {})
            for key, value in metadata.items():
                if key == "exif":
                    for group, tags in value.items():
                        for tag, tag_value in tags.items():
                            emit(channel=group, metric=tag, value=tag_value)
                elif key == "raw":
                    for tag, tag_value in value.items():
                        emit(channel="raw", metric=tag, value=tag_value)
                elif isinstance(value, (str, int, float, bool)):
                    emit(metric=key, value=value)
        else:
            emit(metric="record", value="")
        return rows


def collect_records(
    service: ExportService,
    project: Project,
    *,
    stats: dict[str, StatisticsResult] | None = None,
    histograms: dict[str, HistogramResult] | None = None,
    metadata: dict[str, ImageMetadata] | None = None,
    rois: list[RegionOfInterest] | None = None,
    include_statistics: bool = True,
    include_histograms: bool = False,
    include_metadata: bool = False,
    include_rois: bool = True,
    include_histogram_counts: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    asset_ids = {asset.asset_id for asset in project.assets}
    for asset in project.assets:
        if (
            include_statistics
            and stats
            and stats.get(asset.asset_id) is not None
        ):
            records.append(service.build_statistics_record(asset, stats[asset.asset_id]))
        if (
            include_histograms
            and histograms
            and histograms.get(asset.asset_id) is not None
        ):
            records.append(
                service.build_histogram_record(
                    asset,
                    histograms[asset.asset_id],
                    include_counts=include_histogram_counts,
                )
            )
        if (
            include_metadata
            and metadata
            and metadata.get(asset.asset_id) is not None
        ):
            records.append(service.build_metadata_record(asset, metadata[asset.asset_id]))
    if include_rois and rois:
        for roi in rois:
            if roi.asset_id not in asset_ids:
                continue
            asset = project.find_asset(roi.asset_id)
            if asset is None:
                continue
            # ROI measurements are recomputed by the caller and supplied via stats
            # keyed as "<asset_id>:<roi_id>".
            key = f"{roi.asset_id}:{roi.roi_id}"
            if stats and stats.get(key) is not None:
                records.append(service.build_roi_record(asset, roi, stats[key]))
    return records
