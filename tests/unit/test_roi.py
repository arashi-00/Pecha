"""Half-open ROI geometry and measurement (FR-008)."""

from __future__ import annotations

import numpy as np
import pytest

from pecha.domain.analysis.roi import measure_roi, rect_from_drag, validate_rect
from pecha.domain.value_objects import Rect


def test_rect_is_half_open() -> None:
    rect = Rect(1, 2, 3, 4)
    assert rect.right == 4
    assert rect.bottom == 6
    assert rect.area == 12


def test_rect_from_drag_normalises_and_clips() -> None:
    rect = rect_from_drag(9, 7, 2, 3, width=10, height=8)
    assert (rect.x, rect.y, rect.width, rect.height) == (2, 3, 7, 4)
    rect = rect_from_drag(-5, -5, 100, 100, width=10, height=8)
    assert (rect.x, rect.y, rect.width, rect.height) == (0, 0, 10, 8)


def test_measure_roi_uses_exact_slice() -> None:
    values = np.arange(8 * 9, dtype=np.uint16).reshape(8, 9)
    rect = Rect(2, 1, 3, 4)
    result = measure_roi(values, rect, color_model="L")
    subset = values[1:5, 2:5]
    (channel,) = result.channels
    assert channel.count == subset.size
    assert channel.minimum == int(subset.min())
    assert channel.maximum == int(subset.max())
    assert channel.mean == pytest.approx(float(subset.mean()))


def test_validate_rejects_out_of_bounds() -> None:
    with pytest.raises(ValueError):
        validate_rect(Rect(9, 0, 2, 1), 10, 10)
    with pytest.raises(ValueError):
        validate_rect(Rect(0, 0, 0, 1), 10, 10)


def test_validate_accepts_full_frame() -> None:
    assert validate_rect(Rect(0, 0, 10, 10), 10, 10) == Rect(0, 0, 10, 10)
