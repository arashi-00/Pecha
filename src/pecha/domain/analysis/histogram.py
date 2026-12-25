"""Pure histogram engine (PCH-SRS-001 §6.7, FR-007-05)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pecha.domain.analysis.statistics import (
    _REC709,
    _check_cancel,
    _report,
    channel_names,
)
from pecha.domain.value_objects import Histogram, HistogramResult

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]

_NATIVE_BINS = {np.dtype(np.uint8): 256, np.dtype(np.uint16): 65536}
_FLOAT_BINS = 1024
_BAND_ROWS = 2048


def _histogram_channel(values: np.ndarray, name: str) -> Histogram:
    flat = values.reshape(-1)
    if flat.dtype == np.bool_:
        flat = flat.astype(np.uint8)
    dtype = flat.dtype
    if dtype in _NATIVE_BINS:
        bins = _NATIVE_BINS[dtype]
        counts = np.bincount(flat, minlength=bins).astype(np.int64)
        return Histogram(name, counts, 0.0, 1.0, bins, int(counts.sum()))
    if np.issubdtype(dtype, np.floating):
        finite = flat[np.isfinite(flat)]
        if finite.size == 0:
            return Histogram(name, np.zeros(_FLOAT_BINS, dtype=np.int64), 0.0, 1.0, _FLOAT_BINS, 0)
        minimum = float(finite.min())
        maximum = float(finite.max())
        if maximum <= minimum:
            counts = np.zeros(_FLOAT_BINS, dtype=np.int64)
            counts[0] = int(finite.size)
            return Histogram(name, counts, minimum, 1.0, _FLOAT_BINS, int(finite.size))
        counts, edges = np.histogram(finite, bins=_FLOAT_BINS, range=(minimum, maximum))
        return Histogram(
            name,
            counts.astype(np.int64),
            float(edges[0]),
            float(edges[1] - edges[0]),
            _FLOAT_BINS,
            int(finite.size),
        )
    # Other integer widths: 65,536 bins over the observed range.
    if flat.size == 0:
        return Histogram(name, np.zeros(65536, dtype=np.int64), 0.0, 1.0, 65536, 0)
    minimum = int(flat.min())
    maximum = int(flat.max())
    if maximum <= minimum:
        counts = np.zeros(65536, dtype=np.int64)
        counts[0] = int(flat.size)
        return Histogram(name, counts, float(minimum), 1.0, 65536, int(flat.size))
    counts, edges = np.histogram(flat, bins=65536, range=(minimum, maximum + 1))
    return Histogram(
        name,
        counts.astype(np.int64),
        float(edges[0]),
        float(edges[1] - edges[0]),
        65536,
        int(flat.size),
    )


def _luminance_integer_histogram(rgb: np.ndarray, source_max: int) -> Histogram:
    counts = np.zeros(source_max + 1, dtype=np.int64)
    weights = np.array(_REC709, dtype=np.float64)
    for r0 in range(0, rgb.shape[0], _BAND_ROWS):
        band = rgb[r0 : r0 + _BAND_ROWS].astype(np.float64)
        lum = band @ weights
        rounded = np.floor(lum + 0.5).astype(np.int64)
        np.clip(rounded, 0, source_max, out=rounded)
        counts += np.bincount(rounded.reshape(-1), minlength=source_max + 1)
    return Histogram("Luminance", counts, 0.0, 1.0, source_max + 1, int(counts.sum()))


def _luminance_float_histogram(rgb: np.ndarray, cancel: CancelCallback | None) -> Histogram:
    weights = np.array(_REC709, dtype=np.float64)
    minimum = float("inf")
    maximum = float("-inf")
    finite_total = 0
    for r0 in range(0, rgb.shape[0], _BAND_ROWS):
        _check_cancel(cancel)
        lum = rgb[r0 : r0 + _BAND_ROWS].astype(np.float64) @ weights
        finite = lum[np.isfinite(lum)]
        if finite.size:
            finite_total += int(finite.size)
            minimum = min(minimum, float(finite.min()))
            maximum = max(maximum, float(finite.max()))
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        return Histogram("Luminance", np.zeros(_FLOAT_BINS, dtype=np.int64), 0.0, 1.0, _FLOAT_BINS, 0)
    if maximum <= minimum:
        counts = np.zeros(_FLOAT_BINS, dtype=np.int64)
        counts[0] = finite_total
        return Histogram("Luminance", counts, minimum, 1.0, _FLOAT_BINS, finite_total)
    counts = np.zeros(_FLOAT_BINS, dtype=np.int64)
    for r0 in range(0, rgb.shape[0], _BAND_ROWS):
        _check_cancel(cancel)
        lum = rgb[r0 : r0 + _BAND_ROWS].astype(np.float64) @ weights
        finite = lum[np.isfinite(lum)]
        if finite.size:
            hist, _ = np.histogram(finite, bins=_FLOAT_BINS, range=(minimum, maximum))
            counts += hist
    return Histogram(
        "Luminance",
        counts,
        minimum,
        (maximum - minimum) / _FLOAT_BINS,
        _FLOAT_BINS,
        int(counts.sum()),
    )


def compute_histogram(
    array: np.ndarray,
    *,
    color_model: str = "RGB",
    cancel: CancelCallback | None = None,
    progress: ProgressCallback | None = None,
    include_luminance: bool = True,
) -> HistogramResult:
    """Compute native-precision histograms for every channel.

    Counts always sum to the number of finite samples in the channel.
    """
    if array.ndim == 2:
        volume = array[:, :, np.newaxis]
        names: tuple[str, ...] = ("Gray",)
    elif array.ndim == 3:
        volume = array
        names = channel_names(color_model, array.shape[2], array.shape[2] in (2, 4))
    else:
        raise ValueError("array must be 2-D or 3-D")

    height, width = int(array.shape[0]), int(array.shape[1])
    histograms: list[Histogram] = []
    total_steps = len(names) + (1 if include_luminance and len(names) >= 3 else 0)
    step_index = 0
    for index, name in enumerate(names):
        _check_cancel(cancel)
        _report(progress, step_index / max(1, total_steps), f"Histogram {name}")
        histograms.append(_histogram_channel(volume[:, :, index], name))
        step_index += 1

    luminance: Histogram | None = None
    if include_luminance and len(names) >= 3 and (color_model or "").upper() != "CMYK":
        _check_cancel(cancel)
        rgb = volume[:, :, :3]
        if rgb.dtype in (np.uint8, np.uint16):
            luminance = _luminance_integer_histogram(rgb, int(np.iinfo(rgb.dtype).max))
        else:
            luminance = _luminance_float_histogram(rgb, cancel)
    _report(progress, 1.0, "Done")
    return HistogramResult(tuple(histograms), width, height, luminance)
