"""ROI geometry and measurement (FR-008)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pecha.domain.analysis.statistics import compute_statistics
from pecha.domain.value_objects import Rect, StatisticsResult


def rect_from_drag(x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> Rect:
    """Build a clipped half-open rectangle from two integer drag points."""
    x0, x1 = sorted((int(x0), int(x1)))
    y0, y1 = sorted((int(y0), int(y1)))
    rect = Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    return rect.clipped(width, height)


def validate_rect(rect: Rect, width: int, height: int) -> Rect:
    if rect.width < 1 or rect.height < 1:
        raise ValueError("ROI width and height must be at least 1")
    if rect.x < 0 or rect.y < 0 or rect.right > width or rect.bottom > height:
        raise ValueError("ROI must lie inside the image")
    return rect


def measure_roi(
    array: np.ndarray,
    rect: Rect,
    *,
    color_model: str = "RGB",
    ddof: int = 0,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> StatisticsResult:
    """Measure an ROI by slicing the source array (never the display image)."""
    height, width = int(array.shape[0]), int(array.shape[1])
    valid = validate_rect(rect, width, height)
    subset = array[valid.y : valid.bottom, valid.x : valid.right]
    return compute_statistics(
        subset, color_model=color_model, ddof=ddof, cancel=cancel, progress=progress
    )
