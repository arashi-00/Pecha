"""Numerical conventions of the statistics engine (FR-007, §6.7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pecha.domain.analysis.statistics import compute_statistics


def test_uint8_exact_moments() -> None:
    values = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    result = compute_statistics(values, include_luminance=False)
    (channel,) = result.channels
    assert channel.name == "Gray"
    assert channel.minimum == 0
    assert channel.maximum == 3
    assert channel.mean == pytest.approx(1.5)
    assert channel.median == pytest.approx(1.5)
    assert channel.stddev == pytest.approx(math.sqrt(1.25))
    assert channel.count == 4
    assert channel.nan_count == 0 and channel.inf_count == 0
    assert result.pixel_count == 4


def test_integer_mean_is_fractional_not_rounded() -> None:
    values = np.array([[1, 2, 2, 3]], dtype=np.uint16)
    (channel,) = compute_statistics(values, include_luminance=False).channels
    assert channel.mean == 2.0
    assert channel.median == 2.0
    assert channel.stddev == pytest.approx(math.sqrt(0.5))


def test_uint16_full_range_is_exact() -> None:
    values = np.array([[0, 65535]], dtype=np.uint16)
    (channel,) = compute_statistics(values, include_luminance=False).channels
    assert channel.minimum == 0
    assert channel.maximum == 65535
    assert channel.mean == 32767.5


def test_population_stddev_is_default() -> None:
    values = np.array([[1, 2, 3, 4]], dtype=np.uint8)
    pop = compute_statistics(values, include_luminance=False).channels[0]
    sample = compute_statistics(values, ddof=1, include_luminance=False).channels[0]
    assert pop.stddev == pytest.approx(np.std([1, 2, 3, 4], ddof=0))
    assert sample.stddev == pytest.approx(np.std([1, 2, 3, 4], ddof=1))


def test_float64_nan_and_inf_are_excluded_and_counted() -> None:
    values = np.array([[1.0, np.nan], [np.inf, 3.0]], dtype=np.float64)
    (channel,) = compute_statistics(values, include_luminance=False).channels
    assert channel.count == 2
    assert channel.nan_count == 1
    assert channel.inf_count == 1
    assert channel.minimum == 1.0
    assert channel.maximum == 3.0
    assert channel.mean == 2.0


def test_luminance_uses_rec709() -> None:
    rgb = np.zeros((1, 1, 3), dtype=np.uint8)
    rgb[0, 0] = (255, 255, 255)
    result = compute_statistics(rgb)
    assert result.luminance is not None
    assert result.luminance.name == "Luminance"
    assert result.luminance.mean == pytest.approx(255.0)


def test_cmyk_has_no_luminance() -> None:
    values = np.full((2, 2, 4), 10, dtype=np.uint8)
    result = compute_statistics(values, color_model="CMYK")
    assert [c.name for c in result.channels] == ["C", "M", "Y", "K"]
    assert result.luminance is None


def test_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError):
        compute_statistics(np.zeros((2, 2, 2, 2), dtype=np.uint8))


def test_progress_is_monotonic_and_reaches_one() -> None:
    fractions: list[float] = []
    values = np.zeros((4, 4, 3), dtype=np.uint8)
    compute_statistics(values, progress=lambda f, _: fractions.append(f))
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0


def test_cancellation_raises() -> None:
    from pecha.domain.errors import TaskCancelled

    with pytest.raises(TaskCancelled):
        compute_statistics(
            np.zeros((2, 2), dtype=np.uint8), cancel=lambda: True
        )
