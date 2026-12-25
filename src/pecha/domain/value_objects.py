"""Immutable domain value objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class Rect:
    """An integer, half-open rectangle ``[x, x+width) x [y, y+height)``.

    Coordinates are in the stored pixel grid: origin top-left, x right,
    y down. EXIF orientation is metadata only.
    """

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        for name in ("x", "y", "width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an int")
            object.__setattr__(self, name, int(value))

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def is_within(self, width: int, height: int) -> bool:
        return (
            self.width > 0
            and self.height > 0
            and self.x >= 0
            and self.y >= 0
            and self.right <= width
            and self.bottom <= height
        )

    def clipped(self, width: int, height: int) -> "Rect":
        """Clip to the image bounds, returning a valid 1x1 rectangle when possible."""
        if width < 1 or height < 1:
            raise ValueError("image dimensions must be positive to clip a rect")
        x0 = max(0, min(self.x, width - 1))
        y0 = max(0, min(self.y, height - 1))
        x1 = max(x0 + 1, min(self.right, width))
        y1 = max(y0 + 1, min(self.bottom, height))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rect":
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )


@dataclass(frozen=True, slots=True)
class ImageProbe:
    """Header-only description of an image, obtained before decoding."""

    format: str
    width: int
    height: int
    dtype: str
    channels: int
    source_bit_depth: int
    color_model: str = "RGB"
    has_alpha: bool = False
    frames: int = 1
    icc_present: bool = False

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    @property
    def megapixels(self) -> float:
        return self.pixel_count / 1_000_000.0


@dataclass(frozen=True, slots=True)
class ImageData:
    """Decoded pixels at source precision.

    ``array`` is always read-only. This object crosses thread boundaries and
    is never mutated after construction.
    """

    array: np.ndarray
    channel_names: tuple[str, ...]
    color_model: str
    has_alpha: bool
    source_bit_depth: int
    icc_profile: bytes | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    format: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.array, np.ndarray):
            raise TypeError("array must be a numpy.ndarray")
        if self.array.ndim not in (2, 3):
            raise ValueError("array must be 2-D or 3-D")
        object.__setattr__(self, "channel_names", tuple(self.channel_names))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        # Freeze the buffer so a worker can never mutate published results.
        self.array.setflags(write=False)

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def channels(self) -> int:
        return 1 if self.array.ndim == 2 else int(self.array.shape[2])

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.array.dtype

    def is_rgb(self) -> bool:
        return self.color_model.upper() in {"RGB", "RGBA"} and self.channels >= 3


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Metadata extracted from a file.

    ``exif`` is grouped into ``Image``, ``Exif`` and ``GPS``. Values are
    human-readable strings; raw fallback values are kept in ``raw``.
    """

    format: str = "Unknown"
    file_size: int = 0
    mtime_ns: int = 0
    width: int = 0
    height: int = 0
    color_mode: str = "Unknown"
    bit_depth: int = 0
    channels: int = 0
    has_alpha: bool = False
    icc_present: bool = False
    icc_description: str = ""
    exif: dict[str, dict[str, str]] = field(default_factory=dict)
    raw: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True, slots=True)
class ChannelStatistics:
    """Statistics for one channel over finite samples."""

    name: str
    minimum: int | float | None
    maximum: int | float | None
    mean: float | None
    median: int | float | None
    stddev: float | None
    count: int
    nan_count: int = 0
    inf_count: int = 0
    approximate_median: bool = False


@dataclass(frozen=True, slots=True)
class StatisticsResult:
    """Statistics for every channel plus optional luminance."""

    channels: tuple[ChannelStatistics, ...]
    width: int
    height: int
    pixel_count: int
    luminance: ChannelStatistics | None = None

    def channel(self, name: str) -> ChannelStatistics | None:
        for channel in self.channels:
            if channel.name.upper() == name.upper():
                return channel
        return None


@dataclass(frozen=True, slots=True)
class Histogram:
    """A channel histogram.

    ``counts[i]`` covers ``[bin_min + i*bin_width, bin_min + (i+1)*bin_width)``
    except the last bin which includes the maximum. Integer images use native
    bins (256 or 65,536); float images use 1,024 bins over [min, max].
    """

    name: str
    counts: np.ndarray
    bin_min: float
    bin_width: float
    native_bins: int
    finite_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.counts, np.ndarray):
            raise TypeError("counts must be a numpy.ndarray")
        self.counts.setflags(write=False)

    @property
    def bins(self) -> int:
        return int(self.counts.size)

    def rebinned(self, target_bins: int) -> "Histogram":
        target = max(1, int(target_bins))
        if target >= self.bins or self.bins % target != 0:
            # Non-divisible rebins would misreport uniform bin edges; keep
            # native bins rather than lie about bin_start/bin_end.
            return self
        edges = np.linspace(0, self.bins, target + 1)
        indices = np.floor(edges).astype(np.int64)
        indices[-1] = self.bins
        merged = np.add.reduceat(self.counts, indices[:-1])
        return Histogram(
            name=self.name,
            counts=merged.astype(np.int64, copy=False),
            bin_min=self.bin_min,
            bin_width=self.bin_width * (self.bins / target),
            native_bins=target,
            finite_count=self.finite_count,
        )


@dataclass(frozen=True, slots=True)
class HistogramResult:
    channels: tuple[Histogram, ...]
    width: int
    height: int
    luminance: Histogram | None = None

    def channel(self, name: str) -> Histogram | None:
        for histogram in self.channels:
            if histogram.name.upper() == name.upper():
                return histogram
        return None
