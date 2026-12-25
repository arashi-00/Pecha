"""Pure statistics engine (PCH-SRS-001 §6.7, ADR-019).

All functions operate on stored sample values in the native dtype. Integer
statistics are exact (histogram moments with Python integers); float data is
accumulated in float64. Nothing here imports Qt or performs I/O.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from pecha.domain.value_objects import ChannelStatistics, StatisticsResult

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]

_REC709 = (0.2126, 0.7152, 0.0722)
_APPROX_MEDIAN_THRESHOLD = 50_000_000
_LUMINANCE_BAND_ROWS = 2048


def _check_cancel(cancel: CancelCallback | None) -> None:
    if cancel is not None and cancel():
        from pecha.domain.errors import TaskCancelled

        raise TaskCancelled("analysis cancelled")


def _report(progress: ProgressCallback | None, fraction: float, message: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, fraction)), message)


def channel_names(color_model: str, channels: int, has_alpha: bool) -> tuple[str, ...]:
    """Return canonical channel names for a color model."""
    model = (color_model or "").upper()
    if channels == 1:
        return ("Gray",)
    if channels == 2:
        return ("Gray", "Alpha")
    if model == "CMYK" or channels == 5:
        names = ("C", "M", "Y", "K")
        return names + tuple(f"Ch{i}" for i in range(5, channels + 1))
    if channels == 3:
        return ("R", "G", "B")
    if channels == 4:
        return ("R", "G", "B", "Alpha")
    return tuple(f"Ch{i}" for i in range(channels))


def _median_from_histogram(values: np.ndarray, counts: np.ndarray, n: int) -> Any:
    """Exact median for integer data via a cumulative histogram."""
    cumulative = np.cumsum(counts)
    if n % 2 == 1:
        target = n // 2
        index = int(np.searchsorted(cumulative, target + 1, side="left"))
        return int(values[index])
    lower_target = n // 2 - 1
    upper_target = n // 2
    lower_index = int(np.searchsorted(cumulative, lower_target + 1, side="left"))
    upper_index = int(np.searchsorted(cumulative, upper_target + 1, side="left"))
    if np.issubdtype(values.dtype, np.floating):
        low_v = float(values[lower_index])
        return low_v + (float(values[upper_index]) - low_v) / 2.0
    return (int(values[lower_index]) + int(values[upper_index])) / 2


def _int_stats_from_counts(
    values: np.ndarray,
    counts: np.ndarray,
    name: str,
    ddof: int,
) -> ChannelStatistics:
    n = int(counts.sum())
    if n == 0:
        return ChannelStatistics(name, None, None, None, None, None, 0)
    occupied = np.flatnonzero(counts)
    total = sum(int(values[i]) * int(counts[i]) for i in occupied)
    total_sq = sum(int(values[i]) ** 2 * int(counts[i]) for i in occupied)
    mean = total / n
    # Exact integer numerator: avoids float cancellation in total_sq/n - mean**2
    # (which lost ~2% for near-constant uint16 data at 1e6 samples).
    numerator = n * total_sq - total * total
    variance = numerator / (n * n) if numerator > 0 else 0.0
    std = float(np.sqrt(variance))
    if ddof:
        std = float(std * np.sqrt(n / (n - ddof))) if n > ddof else 0.0
    minimum = int(values[occupied[0]])
    maximum = int(values[occupied[-1]])
    median = _median_from_histogram(values, counts, n)
    return ChannelStatistics(name, minimum, maximum, mean, median, std, n)


def _integer_stats(values: np.ndarray, name: str, ddof: int) -> ChannelStatistics:
    flat = values.reshape(-1)
    dtype = flat.dtype
    if dtype == np.uint8:
        counts = np.bincount(flat, minlength=256)
        return _int_stats_from_counts(np.arange(256, dtype=np.int64), counts, name, ddof)
    if dtype == np.uint16:
        counts = np.bincount(flat, minlength=65536)
        return _int_stats_from_counts(np.arange(65536, dtype=np.int64), counts, name, ddof)
    # Other integer widths: exact but potentially slower unique-value path.
    unique, counts = np.unique(flat, return_counts=True)
    # Keep native dtype: casting uint64 > 2**63 to int64 would wrap negative.
    return _int_stats_from_counts(unique, counts, name, ddof)


def _approximate_median_float(x: np.ndarray, minimum: float, maximum: float) -> float:
    if maximum <= minimum:
        return float(minimum)
    counts, edges = np.histogram(x, bins=4096, range=(minimum, maximum))
    centres = edges[:-1] + (edges[1:] - edges[:-1]) * 0.5
    return _median_from_histogram(
        centres,
        counts,
        int(counts.sum()),
    )  # type: ignore[return-value]


def _float_stats(values: np.ndarray, name: str, ddof: int) -> ChannelStatistics:
    flat = values.astype(np.float64, copy=False).reshape(-1)
    finite_mask = np.isfinite(flat)
    nan_count = int(np.isnan(flat).sum())
    inf_count = int(np.isinf(flat).sum())
    x = flat[finite_mask]
    n = int(x.size)
    if n == 0:
        return ChannelStatistics(name, None, None, None, None, None, 0, nan_count, inf_count)
    minimum = float(x.min())
    maximum = float(x.max())
    span = maximum - minimum
    if span == 0.0:
        return ChannelStatistics(
            name, minimum, maximum, minimum, minimum, 0.0, n, nan_count, inf_count
        )
    # Shift/scale to [0, 1] before accumulating: plain sums overflow to Inf
    # for finite extremes such as [1e308, 1e308].
    y = (x - minimum) / span
    mean_y = float(np.mean(y, dtype=np.float64))
    mean = minimum + mean_y * span
    # Match integer path: ddof >= n has no sample stddev; numpy returns NaN + warning.
    std_y = float(np.std(y, ddof=ddof, dtype=np.float64)) if n > ddof else 0.0
    std = std_y * span
    if n > _APPROX_MEDIAN_THRESHOLD:
        median = minimum + _approximate_median_float(y, 0.0, 1.0) * span
        approximate = True
    else:
        median = minimum + float(np.median(y)) * span
        approximate = False
    return ChannelStatistics(
        name,
        minimum,
        maximum,
        mean,
        median,
        std,
        n,
        nan_count,
        inf_count,
        approximate_median=approximate,
    )


def _channel_statistics(values: np.ndarray, name: str, ddof: int) -> ChannelStatistics:
    if np.issubdtype(values.dtype, np.integer):
        return _integer_stats(values, name, ddof)
    if np.issubdtype(values.dtype, np.floating):
        return _float_stats(values, name, ddof)
    if np.issubdtype(values.dtype, np.bool_):
        return _integer_stats(values.astype(np.uint8), name, ddof)
    raise TypeError(f"unsupported dtype: {values.dtype}")


def _luminance_integer(
    rgb: np.ndarray,
    source_max: int,
    cancel: CancelCallback | None,
    progress: ProgressCallback | None,
    progress_base: float,
    progress_span: float,
    ddof: int = 0,
) -> ChannelStatistics:
    rows = rgb.shape[0]
    counts = np.zeros(source_max + 1, dtype=np.int64)
    step = max(1, _LUMINANCE_BAND_ROWS)
    weights = np.array(_REC709, dtype=np.float64)
    for r0 in range(0, rows, step):
        _check_cancel(cancel)
        band = rgb[r0 : r0 + step].astype(np.float64)
        lum = band @ weights
        rounded = np.floor(lum + 0.5).astype(np.int64)
        np.clip(rounded, 0, source_max, out=rounded)
        counts += np.bincount(rounded.reshape(-1), minlength=source_max + 1)
        fraction = progress_base + progress_span * min(1.0, (r0 + step) / rows)
        _report(progress, fraction, "Luminance")
    values = np.arange(source_max + 1, dtype=np.int64)
    return _int_stats_from_counts(values, counts, "Luminance", ddof)


def _refine_order_statistic(
    rgb: np.ndarray,
    target: int,
    low: float,
    high: float,
    cancel: CancelCallback | None,
) -> tuple[float, float]:
    """Bisect an order statistic of banded float luminance down to ~1e-8 of range."""
    weights = np.array(_REC709, dtype=np.float64)
    rows = rgb.shape[0]
    step = max(1, _LUMINANCE_BAND_ROWS)
    for _ in range(4):
        if high <= low:
            break
        counts = np.zeros(4096, dtype=np.int64)
        for r0 in range(0, rows, step):
            _check_cancel(cancel)
            band = rgb[r0 : r0 + step].astype(np.float64)
            lum = band @ weights
            finite = lum[np.isfinite(lum)]
            if finite.size:
                hist, _ = np.histogram(finite, bins=4096, range=(low, high))
                counts += hist
        cumulative = np.cumsum(counts)
        if counts.sum() == 0:
            break
        index = int(np.searchsorted(cumulative, target + 1, side="left"))
        index = min(index, 4095)
        width = (high - low) / 4096.0
        low, high = low + index * width, low + (index + 1) * width
    return low, high


def _luminance_float(
    rgb: np.ndarray,
    cancel: CancelCallback | None,
    progress: ProgressCallback | None,
    progress_base: float,
    progress_span: float,
    ddof: int = 0,
) -> ChannelStatistics:
    rows = rgb.shape[0]
    step = max(1, _LUMINANCE_BAND_ROWS)
    weights = np.array(_REC709, dtype=np.float64)
    count = 0
    minimum = float("inf")
    maximum = float("-inf")
    nan_count = 0
    inf_count = 0
    chunks: list[np.ndarray] = []
    collect = rgb.size <= 30_000_000
    for r0 in range(0, rows, step):
        _check_cancel(cancel)
        band = rgb[r0 : r0 + step].astype(np.float64)
        lum = band @ weights
        nan_count += int(np.isnan(lum).sum())
        inf_count += int(np.isinf(lum).sum())
        finite = lum[np.isfinite(lum)]
        if finite.size:
            count += int(finite.size)
            minimum = min(minimum, float(finite.min()))
            maximum = max(maximum, float(finite.max()))
        if collect:
            chunks.append(lum[np.isfinite(lum)])
        fraction = progress_base + progress_span * min(1.0, (r0 + step) / rows)
        _report(progress, fraction, "Luminance")
    if count == 0:
        return ChannelStatistics("Luminance", None, None, None, None, None, 0, nan_count, inf_count)
    # Second pass shifted by the minimum: raw sum/sum-of-squares overflow to
    # Inf for finite extremes (e.g. constant 1e308), shifted values do not.
    span = maximum - minimum
    if span == 0.0:
        mean = minimum
        variance = 0.0
        median = minimum
        approximate = False
        return ChannelStatistics(
            "Luminance", minimum, maximum, mean, median, 0.0, count,
            nan_count, inf_count, approximate_median=approximate,
        )
    sum_d = 0.0
    sum_d2 = 0.0
    for r0 in range(0, rows, step):
        _check_cancel(cancel)
        lum = rgb[r0 : r0 + step].astype(np.float64) @ weights
        finite = lum[np.isfinite(lum)]
        if finite.size:
            d = (finite - minimum) / span
            sum_d += float(d.sum(dtype=np.float64))
            sum_d2 += float(np.square(d).sum(dtype=np.float64))
    mean_d = sum_d / count
    mean = minimum + mean_d * span
    variance_d = max(0.0, sum_d2 / count - mean_d * mean_d)
    if ddof and count > ddof:
        variance_d *= count / (count - ddof)
    variance = variance_d * span * span if variance_d == 0.0 else variance_d * (span * span)
    approximate = False
    if collect:
        joined = np.concatenate(chunks)
        median = minimum + float(np.median((joined - minimum) / span)) * span
    else:
        if count % 2 == 1:
            target = count // 2
            low, high = _refine_order_statistic(rgb, target, minimum, maximum, cancel)
            median = low + (high - low) / 2.0
        else:
            low1, high1 = _refine_order_statistic(
                rgb, count // 2 - 1, minimum, maximum, cancel
            )
            low2, high2 = _refine_order_statistic(rgb, count // 2, minimum, maximum, cancel)
            m1 = low1 + (high1 - low1) / 2.0
            m2 = low2 + (high2 - low2) / 2.0
            median = m1 + (m2 - m1) / 2.0
        approximate = True
    return ChannelStatistics(
        "Luminance",
        minimum,
        maximum,
        mean,
        median,
        float(np.sqrt(variance)),
        count,
        nan_count,
        inf_count,
        approximate_median=approximate,
    )


def compute_statistics(
    array: np.ndarray,
    *,
    color_model: str = "RGB",
    ddof: int = 0,
    cancel: CancelCallback | None = None,
    progress: ProgressCallback | None = None,
    include_luminance: bool = True,
) -> StatisticsResult:
    """Compute exact integer / float64 statistics for every channel.

    ``ddof=0`` gives the normative population standard deviation; ``ddof=1``
    is offered as an export option. NaN and Inf are excluded and counted.
    """
    if array.ndim == 2:
        volume = array[:, :, np.newaxis]
        names = ("Gray",)
    elif array.ndim == 3:
        volume = array
        names = channel_names(color_model, array.shape[2], array.shape[2] in (2, 4))
    else:
        raise ValueError("array must be 2-D or 3-D")

    height, width = int(array.shape[0]), int(array.shape[1])
    channels: list[ChannelStatistics] = []
    total_steps = len(names) + (1 if include_luminance and len(names) >= 3 else 0)
    step_index = 0
    for index, name in enumerate(names):
        _check_cancel(cancel)
        _report(progress, step_index / max(1, total_steps), f"Channel {name}")
        channels.append(_channel_statistics(volume[:, :, index], name, ddof))
        step_index += 1

    luminance: ChannelStatistics | None = None
    if include_luminance and len(names) >= 3 and (color_model or "").upper() != "CMYK":
        _check_cancel(cancel)
        rgb = volume[:, :, :3]
        if np.issubdtype(rgb.dtype, np.integer) and rgb.dtype in (np.uint8, np.uint16):
            source_max = int(np.iinfo(rgb.dtype).max)
            luminance = _luminance_integer(
                rgb,
                source_max,
                cancel,
                progress,
                step_index / max(1, total_steps),
                1.0 / max(1, total_steps),
                ddof=ddof,
            )
        else:
            luminance = _luminance_float(
                rgb,
                cancel,
                progress,
                step_index / max(1, total_steps),
                1.0 / max(1, total_steps),
                ddof=ddof,
            )
    _report(progress, 1.0, "Done")

    return StatisticsResult(
        channels=tuple(channels),
        width=width,
        height=height,
        pixel_count=width * height,
        luminance=luminance,
    )
