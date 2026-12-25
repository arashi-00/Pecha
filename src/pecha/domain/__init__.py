"""Pure domain layer.

Contains entities, value objects, errors, ports and pure numerical algorithms.
This package must never import Qt, Pillow, tifffile or the filesystem.
"""

from pecha.domain.entities import (
    AnalysisRun,
    ImageAsset,
    Project,
    RegionOfInterest,
)
from pecha.domain.errors import (
    DataIntegrityError,
    ImageDecodeError,
    InternalError,
    PechaError,
    ResourceLimitError,
    TaskCancelled,
    UnsupportedFormatError,
    UserInputError,
)
from pecha.domain.value_objects import (
    ChannelStatistics,
    Histogram,
    HistogramResult,
    ImageData,
    ImageMetadata,
    ImageProbe,
    Rect,
    StatisticsResult,
)

__all__ = [
    "AnalysisRun",
    "ChannelStatistics",
    "DataIntegrityError",
    "Histogram",
    "HistogramResult",
    "ImageAsset",
    "ImageData",
    "ImageDecodeError",
    "ImageMetadata",
    "ImageProbe",
    "InternalError",
    "PechaError",
    "Project",
    "Rect",
    "RegionOfInterest",
    "ResourceLimitError",
    "StatisticsResult",
    "TaskCancelled",
    "UnsupportedFormatError",
    "UserInputError",
]
