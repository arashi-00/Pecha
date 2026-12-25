"""Histogram bins and conservation of counts (FR-007-05)."""

from __future__ import annotations

import numpy as np
import pytest

from pecha.domain.analysis.histogram import compute_histogram


def test_uint8_native_bins_conserve_counts() -> None:
    values = np.array([[0, 1], [1, 255]], dtype=np.uint8)
    result = compute_histogram(values, include_luminance=False)
    (hist,) = result.channels
    assert hist.bins == 256
    assert int(hist.counts.sum()) == 4
    assert hist.counts[0] == 1
    assert hist.counts[1] == 2
    assert hist.counts[255] == 1
    assert hist.counts.sum() == hist.finite_count


def test_uint16_native_bins() -> None:
    values = np.array([[0, 65535]], dtype=np.uint16)
    (hist,) = compute_histogram(values, include_luminance=False).channels
    assert hist.bins == 65536
    assert hist.counts[0] == 1
    assert hist.counts[65535] == 1


def test_float_uses_1024_bins_and_skips_non_finite() -> None:
    values = np.array([[0.0, 1.0], [np.nan, np.inf]], dtype=np.float64)
    (hist,) = compute_histogram(values, include_luminance=False).channels
    assert hist.bins == 1024
    assert int(hist.counts.sum()) == 2
    assert hist.bin_min == 0.0
    assert hist.bin_width == pytest.approx(1.0 / 1024.0)


def test_rgb_channels_have_luminance() -> None:
    values = np.zeros((2, 2, 3), dtype=np.uint8)
    result = compute_histogram(values)
    assert [hist.name for hist in result.channels] == ["R", "G", "B"]
    assert result.luminance is not None
    assert int(result.luminance.counts.sum()) == 4


def test_rebinning_preserves_total() -> None:
    values = np.arange(256, dtype=np.uint8).reshape(16, 16)
    hist = compute_histogram(values, include_luminance=False).channels[0]
    merged = hist.rebinned(64)
    assert merged.bins == 64
    assert int(merged.counts.sum()) == 256


def test_histogram_counts_are_read_only() -> None:
    hist = compute_histogram(np.zeros((1, 1), dtype=np.uint8)).channels[0]
    with pytest.raises(ValueError):
        hist.counts[0] = 5
