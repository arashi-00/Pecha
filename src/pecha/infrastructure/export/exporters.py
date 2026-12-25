"""CSV/JSON export writers (FR-009, §7.3)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from pecha.infrastructure.persistence.atomic_io import atomic_write_bytes, atomic_write_text

_FORMULA_PREFIXES = ("=", "+", "-", "@")


_NUMERIC_TOKEN = __import__("re").compile(
    r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(inf|infinity|nan)$", __import__("re").IGNORECASE
)


def sanitize_text(value: Any) -> str:
    """Neutralise spreadsheet formula injection and control characters."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return format_number(value)
    text = str(value)
    text = "".join(ch if ch.isprintable() or ch in "\t" else " " for ch in text)
    stripped = text.lstrip()
    # A leading +/- on a genuine number ("-1.5", "+3", "-Inf") is data, not a
    # formula; quoting it corrupts every negative numeric cell in the CSV.
    if stripped[:1] in ("+", "-") and _NUMERIC_TOKEN.match(stripped):
        return text
    if stripped.startswith(_FORMULA_PREFIXES):
        return "'" + text
    return text


def format_number(value: Any) -> str:
    """Round-trip, locale-independent numeric formatting."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value in (float("inf"), float("-inf")):
            return "Inf" if value > 0 else "-Inf"
        return repr(value)
    return sanitize_text(value)


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow([sanitize_text(cell) for cell in header])
    for row in rows:
        writer.writerow([sanitize_text(cell) for cell in row])
    payload = stream.getvalue().encode("utf-8")
    atomic_write_bytes(Path(path), payload)


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats (invalid in strict JSON) with tagged strings."""
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value == float("inf"):
            return "Inf"
        if value == float("-inf"):
            return "-Inf"
        return value
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_text(Path(path), text + "\n")

CSV_COLUMNS = [
    "record_type",
    "image_id",
    "filename",
    "sha256",
    "roi_id",
    "roi_name",
    "channel",
    "metric",
    "value",
    "bin_start",
    "bin_end",
    "method",
    "method_version",
    "timestamp_utc",
    "app_version",
    "numpy_version",
    "pillow_version",
    "python_version",
    "parameters",
]
