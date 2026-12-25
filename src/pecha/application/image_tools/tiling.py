"""Tile planning and halo-aware execution (ADR-035, FR-036)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from pecha.application.image_tools.backends import (
    OperationBackend,
    OperationInput,
    OperationOutput,
)
from pecha.domain.artifacts import CoordinateTransform, ExecClass
from pecha.domain.errors import TaskCancelled, UserInputError
from pecha.domain.operations import OperationSpec
from pecha.domain.operations.conventions import pad_array


@dataclass(frozen=True, slots=True)
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def plan_tiles(width: int, height: int, tile_size: int) -> list[Tile]:
    if tile_size <= 0:
        return [Tile(0, 0, width, height)]
    tiles: list[Tile] = []
    for y0 in range(0, height, tile_size):
        for x0 in range(0, width, tile_size):
            tiles.append(Tile(x0, y0, min(x0 + tile_size, width), min(y0 + tile_size, height)))
    return tiles


def _cancel(cancel: Any) -> None:
    if cancel is None:
        return
    is_cancelled = getattr(cancel, "is_cancelled", None)
    cancelled = bool(is_cancelled()) if callable(is_cancelled) else bool(cancel())
    if cancelled:
        raise TaskCancelled("processing cancelled")


def _progress(progress: Any, fraction: float, message: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, fraction)), message)


def _border(params: dict[str, Any]) -> str:
    border = str(params.get("border", "reflect101"))
    return border if border in {"reflect101", "reflect", "replicate", "constant"} else "reflect101"


def _tile_with_halo(
    array: np.ndarray,
    tile: Tile,
    halo: int,
    border: str,
    constant: float = 0.0,
) -> tuple[np.ndarray, int, int]:
    """Extract a tile with real neighbours plus reflected image-edge padding.

    Returns ``(padded, left_pad, top_pad)``. The returned tile has exactly
    ``halo`` extra pixels on every side; pixels beyond the image boundary use
    the declared border mode, exactly as a whole-image execution would.
    """
    height, width = array.shape[:2]
    ex0, ey0 = tile.x0 - halo, tile.y0 - halo
    ex1, ey1 = tile.x1 + halo, tile.y1 + halo
    cx0, cy0 = max(0, ex0), max(0, ey0)
    cx1, cy1 = min(width, ex1), min(height, ey1)
    crop = array[cy0:cy1, cx0:cx1]
    left = cx0 - ex0
    top = cy0 - ey0
    right = ex1 - cx1
    bottom = ey1 - cy1
    if left or top or right or bottom:
        mode = {
            "reflect101": "reflect",
            "reflect": "symmetric",
            "replicate": "edge",
            "constant": "constant",
        }[border]
        widths = [(top, bottom), (left, right)] + [(0, 0)] * (crop.ndim - 2)
        crop = (
            np.pad(crop, widths, mode="constant", constant_values=constant)
            if mode == "constant"
            else np.pad(crop, widths, mode=mode)
        )
    return crop, halo, halo


def _cast_like(array: np.ndarray, dtype: np.dtype, *, saturated: list[int]) -> np.ndarray:
    if array.dtype == dtype:
        return array
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        clipped = np.clip(np.rint(array), info.min, info.max)
        saturated[0] += int(np.count_nonzero(array < info.min))
        saturated[0] += int(np.count_nonzero(array > info.max))
        return clipped.astype(dtype)
    return array.astype(dtype)


def execute_tiled(
    backend: OperationBackend,
    spec: OperationSpec,
    array: np.ndarray,
    params: dict[str, Any],
    *,
    tile_size: int = 1024,
    cancel: Any = None,
    progress: Any = None,
) -> OperationOutput:
    """Execute an operation, tiling only where the class permits it.

    POINTWISE operations are split without overlap. LOCAL operations use
    ``spec.halo(params)`` pixels of real neighbourhood plus image-edge padding.
    GEOMETRIC, TWO_PASS and WHOLE_IMAGE always run whole-image.
    """
    height, width = array.shape[:2]
    tiled = (
        tile_size > 0
        and spec.exec_class in {ExecClass.POINTWISE, ExecClass.LOCAL}
        and (width > tile_size or height > tile_size)
    )
    if not tiled:
        _progress(progress, 0.05, "Processing")
        result = backend.execute(spec, OperationInput(array), params, cancel=cancel, progress=progress)
        _progress(progress, 1.0, "Done")
        return result

    tiles = plan_tiles(width, height, tile_size)
    halo = spec.halo(params) if spec.exec_class is ExecClass.LOCAL else 0
    border = _border(params)
    constant = float(params.get("constant", params.get("fill", 0.0)) or 0.0)
    saturated = [0]
    assembled: np.ndarray | None = None
    sample: OperationOutput | None = None
    warnings: list[str] = []
    for index, tile in enumerate(tiles):
        _cancel(cancel)
        _progress(progress, index / max(1, len(tiles)), f"Tile {index + 1}/{len(tiles)}")
        if halo:
            tile_array, left, top = _tile_with_halo(array, tile, halo, border, constant)
        else:
            tile_array, left, top = array[tile.y0 : tile.y1, tile.x0 : tile.x1], 0, 0
        output = backend.execute(
            spec, OperationInput(tile_array), params, cancel=cancel, progress=None
        )
        if output.array is None:
            raise UserInputError(f"{spec.operation_id} did not return an array")
        core = output.array[top : top + tile.height, left : left + tile.width]
        saturated[0] += output.saturated_pixels
        warnings.extend(output.warnings)
        if assembled is None:
            # Allocate the output once and write each core straight into it:
            # retaining every tile output defeats the tiling memory bound.
            sample = output
            channels = output.array.shape[2] if output.array.ndim == 3 else None
            assembled = np.empty(
                (height, width) if channels is None else (height, width, channels),
                dtype=output.array.dtype,
            )
        assembled[tile.y0 : tile.y1, tile.x0 : tile.x1] = core

    if sample is None or assembled is None:
        raise UserInputError(f"{spec.operation_id} did not return an array")
    _progress(progress, 1.0, "Done")
    return OperationOutput(
        artifact_type=sample.artifact_type,
        array=assembled,
        transform=sample.transform,
        dtype=str(assembled.dtype),
        saturated_pixels=saturated[0],
        warnings=warnings,
        metadata=dict(sample.metadata),
    )


def tiling_invariance_error(
    backend: OperationBackend,
    spec: OperationSpec,
    array: np.ndarray,
    params: dict[str, Any],
    *,
    tile_size: int = 64,
) -> float:
    """Maximum absolute difference between whole and tiled execution."""
    whole = execute_tiled(backend, spec, array, params, tile_size=0)
    tiled = execute_tiled(backend, spec, array, params, tile_size=tile_size)
    if whole.array is None or tiled.array is None:
        return 0.0
    if whole.array.shape != tiled.array.shape:
        return float("inf")
    if whole.array.size == 0:
        return 0.0
    return float(np.max(np.abs(whole.array.astype(np.float64) - tiled.array.astype(np.float64))))
