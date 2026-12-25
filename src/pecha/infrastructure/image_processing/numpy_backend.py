"""NumPy reference backend for every classical operation (ADR-030).

This backend is always available and defines the normative results. The
optional OpenCV backend must reproduce these within the published tolerances;
results from different backends are never mixed inside one cached node.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pecha.application.image_tools.backends import (
    BackendInfo,
    OperationInput,
    OperationOutput,
)
from pecha.domain.artifacts import ArtifactType, CoordinateTransform, DtypePolicy
from pecha.domain.errors import TaskCancelled, UserInputError
from pecha.domain.operations import OperationSpec
from pecha.domain.operations import conventions as cv

BACKEND_ID = "numpy"
BACKEND_VERSION = "2.0.0"


def _cancel(cancel: Any) -> None:
    if cancel is None:
        return
    cancelled = cancel() if callable(cancel) else bool(cancel())
    if cancelled:
        raise TaskCancelled("processing cancelled")


def _report(progress: Any, fraction: float, message: str) -> None:
    if progress is not None:
        progress(max(0.0, min(1.0, fraction)), message)


def _range(array: np.ndarray) -> tuple[float, float]:
    return cv.dtype_range(array.dtype)


def _restore(
    result: np.ndarray,
    dtype: np.dtype[Any],
    *,
    saturated: list[int] | None = None,
    clip: bool = True,
) -> np.ndarray:
    target = np.dtype(dtype)
    if np.issubdtype(target, np.integer):
        info = np.iinfo(target)
        values = np.asarray(result, dtype=np.float64)
        if clip:
            if saturated is not None:
                saturated[0] += int(np.count_nonzero(values < info.min))
                saturated[0] += int(np.count_nonzero(values > info.max))
            values = np.clip(values, info.min, info.max)
        values = np.floor(values + 0.5)
        return values.astype(target)
    return np.asarray(result, dtype=target)


def _finish(
    result: np.ndarray,
    spec: OperationSpec,
    source_dtype: np.dtype[Any],
    params: dict[str, Any],
    *,
    saturated: list[int] | None = None,
) -> np.ndarray:
    """Apply the operation's dtype policy to a floating result."""
    preserve = bool(params.get("preserve_dtype", True))
    if spec.dtype_policy is DtypePolicy.FLOAT32:
        if preserve and np.issubdtype(source_dtype, np.integer):
            return _restore(result, source_dtype, saturated=saturated)
        return np.asarray(result, dtype=np.float32)
    if spec.dtype_policy is DtypePolicy.PRESERVE:
        if preserve:
            return _restore(result, source_dtype, saturated=saturated)
        return np.asarray(result, dtype=np.float32)
    return np.asarray(result, dtype=np.float32)


def _luminance_float(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return array.astype(np.float64, copy=False)
    if array.shape[2] == 1:
        return array[..., 0].astype(np.float64, copy=False)
    data = array.astype(np.float64, copy=False)
    return (
        data[..., 0] * cv.REC709[0]
        + data[..., 1] * cv.REC709[1]
        + data[..., 2] * cv.REC709[2]
    )


def _to_unit_rgb(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    rgb = cv.to_unit(array.astype(np.float32, copy=False))
    return rgb[..., :3]


def _per_channel(array: np.ndarray, function: Any) -> np.ndarray:
    if array.ndim == 2:
        return function(array)
    return np.stack([function(array[..., index]) for index in range(array.shape[2])], axis=-1)


def _saturation(result: np.ndarray, source_dtype: np.dtype[Any]) -> int:
    if not np.issubdtype(source_dtype, np.integer):
        return 0
    info = np.iinfo(source_dtype)
    return int(np.count_nonzero(result < info.min) + np.count_nonzero(result > info.max))


# ---------------------------------------------------------------- geometry
def _rotate90_transform(turns: int, width: int, height: int) -> CoordinateTransform:
    turns %= 4
    if turns == 0:
        return CoordinateTransform.identity()
    if turns == 1:  # clockwise: (x, y) -> (height - y, x)
        return CoordinateTransform.affine((0.0, -1.0, float(height), 1.0, 0.0, 0.0))
    if turns == 2:
        return CoordinateTransform.affine((-1.0, 0.0, float(width), 0.0, -1.0, float(height)))
    return CoordinateTransform.affine((0.0, 1.0, 0.0, -1.0, 0.0, float(width)))


def geom_crop(array: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, CoordinateTransform]:
    x, y = int(params["x"]), int(params["y"])
    width, height = int(params["width"]), int(params["height"])
    h, w = array.shape[:2]
    if x < 0 or y < 0 or width < 1 or height < 1 or x + width > w or y + height > h:
        raise UserInputError(
            f"Crop {x},{y} {width}×{height} is outside the {w}×{h} image"
        )
    return array[y : y + height, x : x + width].copy(), CoordinateTransform.translation(x, y)


def geom_rotate90(array: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, CoordinateTransform]:
    turns = int(str(params["turns"])) % 4
    height, width = array.shape[:2]
    result = np.rot90(array, k=-turns)
    return np.ascontiguousarray(result), _rotate90_transform(turns, width, height)


def geom_rotate(
    array: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, CoordinateTransform]:
    angle = float(params["angle"])
    height, width = array.shape[:2]
    matrix, out_w, out_h = cv.rotation_matrix(
        angle, width, height, expand=str(params["canvas"]) == "expand"
    )
    result = cv.warp_affine(
        array,
        matrix,
        out_w,
        out_h,
        interpolation=str(params["interpolation"]),
        border=str(params["border"]),
        fill=float(params["fill"]),
    )
    return result, CoordinateTransform.affine(matrix)


def geom_resize(
    array: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, CoordinateTransform]:
    height, width = array.shape[:2]
    scale = float(params["scale"])
    target_w = int(params["width"])
    target_h = int(params["height"])
    if target_w > 0 or target_h > 0:
        if target_w <= 0:
            target_w = int(round(target_h * width / height))
        if target_h <= 0:
            target_h = int(round(target_w * height / width))
        if bool(params.get("preserve_aspect", True)):
            ratio = min(target_w / width, target_h / height)
            target_w = max(1, int(round(width * ratio)))
            target_h = max(1, int(round(height * ratio)))
    else:
        target_w = max(1, int(round(width * scale)))
        target_h = max(1, int(round(height * scale)))
    if target_w * target_h > 100_000_000:
        raise UserInputError("Resize output exceeds the 100 MP limit")
    result = cv.resize(
        array,
        target_w,
        target_h,
        interpolation=str(params["interpolation"]),
    )
    sx, sy = target_w / width, target_h / height
    transform = CoordinateTransform.affine((sx, 0.0, 0.0, 0.0, sy, 0.0))
    return result, transform


# ----------------------------------------------------------------- colour
def color_convert(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    target = str(params["target"])
    rgb = _to_unit_rgb(array)
    if target == "rgb":
        return rgb.astype(np.float32)
    if target == "gray":
        return _luminance_float(rgb).astype(np.float32)
    if target == "hsv":
        return cv.rgb_to_hsv(rgb)
    if target == "lab":
        return cv.rgb_to_lab(rgb)
    if target == "ycbcr":
        return cv.rgb_to_ycbcr(
            rgb,
            standard=str(params.get("standard", "bt601")),
            limited=str(params.get("range", "full")) == "limited",
        )
    raise UserInputError(f"unknown target colour space {target!r}")


# ---------------------------------------------------------------- denoise
def _median_filter(array: np.ndarray, kernel: int, border: str) -> np.ndarray:
    if kernel % 2 == 0:
        raise UserInputError("median kernel must be odd")
    pad = kernel // 2
    data = array.astype(np.float64, copy=False)
    padded = cv.pad_array(data, pad, border)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel, kernel), axis=(0, 1)
    )
    axes = (-2, -1)
    return np.median(windows, axis=axes)


def denoise_bilateral(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    data = array.astype(np.float64, copy=False)
    sigma_space = float(params["sigma_space"])
    radius = max(1, int(math.ceil(3.0 * sigma_space)))
    height, width = data.shape[:2]
    low, high = _range(array)
    value_range = max(1.0, high - low)
    sigma_color = max(1e-12, float(params["sigma_color"]) * value_range)
    padded = cv.pad_array(data, radius, str(params["border"]))
    result = np.zeros_like(data, dtype=np.float64)
    total = np.zeros((height, width), dtype=np.float64)
    spatial_denom = 2.0 * sigma_space * sigma_space
    color_denom = 2.0 * sigma_color * sigma_color
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
            spatial = math.exp(-(dx * dx + dy * dy) / spatial_denom)
            difference = shifted - data
            if data.ndim == 3:
                distance = np.sum(difference * difference, axis=-1)
            else:
                distance = difference * difference
            weight = spatial * np.exp(-distance / color_denom)
            if data.ndim == 3:
                result += weight[..., None] * shifted
            else:
                result += weight * shifted
            total += weight
    total[total == 0] = 1.0
    return result / (total[..., None] if data.ndim == 3 else total)


def denoise_nlm(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    data = array.astype(np.float64, copy=False)
    strength = float(params["strength"])
    patch = max(3, int(params["patch"]) | 1)
    search = max(5, int(params["search"]) | 1)
    radius = patch // 2
    search_radius = search // 2
    height, width = data.shape[:2]
    low, high = _range(array)
    h2 = max(1e-12, strength * max(1.0, high - low)) ** 2
    patch_area = float(patch * patch)
    if height < patch or width < patch:
        raise UserInputError(
            f"Non-local means needs an image of at least {patch}×{patch} pixels"
        )

    halo = search_radius + radius
    # Computing on a halo-padded copy makes the border behaviour translation
    # invariant: core pixels never see the algorithmic edge padding.
    work = cv.pad_array(data, halo, str(params["border"]))
    work_height, work_width = work.shape[:2]
    padded = cv.pad_array(work, halo, str(params["border"]))
    weight_sum = np.zeros((work_height, work_width), dtype=np.float64)
    value_sum = np.zeros_like(work, dtype=np.float64)
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            shifted = padded[
                halo + dy : halo + dy + work_height,
                halo + dx : halo + dx + work_width,
            ]
            difference = shifted - work
            if work.ndim == 3:
                squared = np.sum(difference * difference, axis=-1)
            else:
                squared = difference * difference
            padded_squared = np.pad(squared, ((radius, radius), (radius, radius)), mode="edge")
            patch_distance = np.lib.stride_tricks.sliding_window_view(
                padded_squared, (patch, patch)
            ).sum(axis=(-2, -1)) / patch_area
            weight = np.exp(-np.maximum(patch_distance - 2.0 * strength ** 2, 0.0) / h2)
            weight_sum += weight
            if work.ndim == 3:
                value_sum += weight[..., None] * shifted
            else:
                value_sum += weight * shifted
    weight_sum[weight_sum == 0] = 1.0
    result = value_sum / (weight_sum[..., None] if work.ndim == 3 else weight_sum)
    return result[halo : halo + height, halo : halo + width]


# ------------------------------------------------------------- enhancement
def _rank_equalize(plane: np.ndarray) -> np.ndarray:
    """CDF histogram equalisation: a pointwise map (equal inputs -> equal
    outputs), min -> low, max -> high, constant image unchanged.

    The previous per-pixel rank assignment split tied values across the whole
    output range by position (a constant image became a 0..255 ramp); for
    all-distinct values this CDF form is identical to the old ranking.
    """
    values = plane.astype(np.float64, copy=False).ravel()
    if values.size <= 1:
        return plane.astype(np.float64)
    if np.issubdtype(plane.dtype, np.integer):
        low, high = _range(plane)
    else:
        low, high = float(np.min(values)), float(np.max(values))
        if high <= low:
            return plane.astype(np.float64)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if unique.size == 1:
        return plane.astype(np.float64)
    cdf = np.cumsum(counts).astype(np.float64) / values.size
    cdf_min = cdf[0]
    mapped_unique = low + (cdf - cdf_min) / max(1e-300, 1.0 - cdf_min) * (high - low)
    mapped = mapped_unique[inverse]
    return mapped.reshape(plane.shape)


def _equalize_luminance(array: np.ndarray) -> np.ndarray:
    data = array.astype(np.float64, copy=False)
    lum = _luminance_float(data)
    # Equalise the float luminance itself: truncating it to the source integer
    # dtype first threw away sub-integer luminance differences.
    equalised = _rank_equalize(lum)
    if data.ndim == 2:
        return equalised
    scale = np.divide(equalised, lum, out=np.ones_like(lum), where=np.abs(lum) > 1e-12)
    return data * scale[..., None]


def enhance_hist_eq(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    if str(params["mode"]) == "per_channel":
        return _per_channel(array, _rank_equalize)
    return _equalize_luminance(array)


def _clahe_plane(plane: np.ndarray, clip_limit: float, grid: int) -> np.ndarray:
    data = plane.astype(np.float64, copy=False)
    height, width = data.shape
    low, high = float(np.min(data)), float(np.max(data))
    if high <= low:
        return data
    grid_y = max(2, min(grid, height))
    grid_x = max(2, min(grid, width))
    y_edges = np.linspace(0, height, grid_y + 1).astype(int)
    x_edges = np.linspace(0, width, grid_x + 1).astype(int)
    bins = 256
    maps = np.zeros((grid_y, grid_x, bins), dtype=np.float64)
    for gy in range(grid_y):
        for gx in range(grid_x):
            tile = data[y_edges[gy] : y_edges[gy + 1], x_edges[gx] : x_edges[gx + 1]]
            histogram, _ = np.histogram(tile, bins=bins, range=(low, high))
            limit = max(1.0, clip_limit * histogram.size / bins)
            excess = np.maximum(histogram - limit, 0).sum()
            histogram = np.minimum(histogram, limit)
            histogram += excess / bins
            cdf = np.cumsum(histogram)
            cdf /= max(cdf[-1], 1.0)
            maps[gy, gx] = low + cdf * (high - low)
    ys = np.clip(((np.arange(height) + 0.5) / height * grid_y - 0.5), 0, grid_y - 1)
    xs = np.clip(((np.arange(width) + 0.5) / width * grid_x - 0.5), 0, grid_x - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, grid_y - 1)
    x1 = np.minimum(x0 + 1, grid_x - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    indices = np.clip(((data - low) / (high - low) * (bins - 1)).astype(int), 0, bins - 1)
    row_index = np.arange(height)[:, None]
    col_index = np.arange(width)[None, :]
    top_left = maps[y0[:, None], x0[None, :], indices]
    top_right = maps[y0[:, None], x1[None, :], indices]
    bottom_left = maps[y1[:, None], x0[None, :], indices]
    bottom_right = maps[y1[:, None], x1[None, :], indices]
    top = top_left * (1 - fx) + top_right * fx
    bottom = bottom_left * (1 - fx) + bottom_right * fx
    del row_index, col_index
    return top * (1 - fy) + bottom * fy


def enhance_clahe(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    clip = float(params["clip_limit"])
    grid = int(params["grid"])
    if str(params["mode"]) == "per_channel":
        return _per_channel(array, lambda plane: _clahe_plane(plane, clip, grid))
    data = array.astype(np.float64, copy=False)
    lum = _luminance_float(data)
    equalised = _clahe_plane(lum, clip, grid)
    if data.ndim == 2:
        return equalised
    scale = np.divide(equalised, lum, out=np.ones_like(lum), where=np.abs(lum) > 1e-12)
    return data * scale[..., None]


def enhance_gamma(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    gamma = float(params["gamma"])
    low, high = _range(array)
    data = array.astype(np.float64, copy=False)
    span = max(1e-12, high - low)

    def transfer(plane: np.ndarray) -> np.ndarray:
        unit = np.clip((plane - low) / span, 0.0, 1.0) ** gamma
        return unit * span + low

    if str(params["mode"]) == "per_channel":
        return _per_channel(data, transfer)
    lum = _luminance_float(data)
    equalised = transfer(lum)
    if data.ndim == 2:
        return equalised
    scale = np.divide(equalised, lum, out=np.ones_like(lum), where=np.abs(lum) > 1e-12)
    return data * scale[..., None]


def enhance_stretch(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    low, high = _range(array)
    data = array.astype(np.float64, copy=False)

    def stretch(plane: np.ndarray) -> np.ndarray:
        if str(params["mode"]) == "explicit":
            in_low, in_high = float(params["low"]), float(params["high"])
        else:
            in_low, in_high = np.percentile(
                plane, [float(params["low_percentile"]), float(params["high_percentile"])]
            )
        if in_high <= in_low:
            in_high = in_low + 1.0
        scaled = (plane - in_low) * ((high - low) / (in_high - in_low)) + low
        return np.clip(scaled, low, high)

    return _per_channel(data, stretch)


# ----------------------------------------------------------- normalisation
def normalize_minmax(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    out_min, out_max = float(params["out_min"]), float(params["out_max"])
    data = array.astype(np.float64, copy=False)

    def normalise(plane: np.ndarray) -> np.ndarray:
        low, high = float(np.min(plane)), float(np.max(plane))
        if high <= low:
            return np.full_like(plane, (out_min + out_max) / 2.0)
        return out_min + (plane - low) * (out_max - out_min) / (high - low)

    if bool(params.get("per_channel")):
        return _per_channel(data, normalise)
    low, high = float(np.min(data)), float(np.max(data))
    if high <= low:
        return np.full_like(data, (out_min + out_max) / 2.0)
    return out_min + (data - low) * (out_max - out_min) / (high - low)


def normalize_zscore(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    epsilon = float(params["epsilon"])
    data = array.astype(np.float64, copy=False)

    def normalise(plane: np.ndarray) -> np.ndarray:
        mean = float(np.mean(plane))
        std = float(np.std(plane))
        return (plane - mean) / max(epsilon, std)

    if bool(params.get("per_channel")):
        return _per_channel(data, normalise)
    mean = float(np.mean(data))
    std = float(np.std(data))
    return (data - mean) / max(epsilon, std)


def normalize_range(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    in_min, in_max = float(params["in_min"]), float(params["in_max"])
    data = array.astype(np.float64, copy=False)
    if in_max <= in_min:
        raise UserInputError("input maximum must be greater than input minimum")
    return np.clip((data - in_min) / (in_max - in_min), 0.0, 1.0)


# ------------------------------------------------------------------- edges
def _gradient(array: np.ndarray, kind: str, ksize: int, params: dict[str, Any]) -> np.ndarray:
    plane = _luminance_float(array)
    gx, gy, norm = cv.edge_kernels(kind, ksize)
    border = str(params.get("border", "reflect101"))
    grad_x = cv.correlate2d(plane, gx, border=border)
    grad_y = cv.correlate2d(plane, gy, border=border)
    if kind == "laplacian" and ksize > 3:
        return grad_x
    if str(params.get("normalise", "per_pixel")) == "per_pixel" and norm > 0:
        grad_x = grad_x / norm
        grad_y = grad_y / norm
    magnitude = (
        np.hypot(grad_x, grad_y)
        if str(params.get("magnitude", "l2")) == "l2"
        else np.abs(grad_x) + np.abs(grad_y)
    )
    if bool(params.get("direction", False)):
        return np.stack([magnitude, np.arctan2(grad_y, grad_x)], axis=-1).astype(np.float32)
    return magnitude.astype(np.float32)


def edge_laplacian(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    plane = _luminance_float(array)
    kernel, _empty, norm = cv.edge_kernels("laplacian", int(params["ksize"]))
    result = cv.correlate2d(plane, kernel / norm, border=str(params["border"]))
    return result.astype(np.float32)


def edge_log(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    sigma = float(params["sigma"])
    plane = cv.separable_gaussian(
        _luminance_float(array), sigma, border=str(params["border"])
    )
    kernel, _empty, norm = cv.edge_kernels("laplacian", 3)
    result = cv.correlate2d(plane, kernel, border=str(params["border"]))
    if bool(params.get("scale_normalise")):
        result = result * (sigma * sigma)
    return result.astype(np.float32)


def _non_maximum(magnitude: np.ndarray, direction: np.ndarray) -> np.ndarray:
    angle = (np.degrees(direction) + 180.0) % 180.0
    height, width = magnitude.shape
    padded = np.pad(magnitude, 1, mode="constant")
    centre = padded[1:-1, 1:-1]
    # neighbours[i] is the pair ALONG the gradient for bin i, where
    # bin = floor(((theta+22.5) % 180)/45): 0=E-W, 1=NW-SE (theta~45, y down),
    # 2=N-S, 3=NE-SW. (Previously bin 0 selected the vertical pair, so a
    # vertical edge compared magnitudes along itself and never thinned.)
    neighbours = np.empty((4, height, width), dtype=np.float64)
    neighbours[0] = np.stack(
        [padded[1:-1, :-2], padded[1:-1, 2:]], axis=0
    ).max(axis=0)  # horizontal pair (gradient ~0 deg)
    neighbours[1] = np.stack(
        [padded[:-2, :-2], padded[2:, 2:]], axis=0
    ).max(axis=0)  # NW-SE pair (gradient ~45 deg, y down)
    neighbours[2] = np.stack(
        [padded[:-2, 1:-1], padded[2:, 1:-1]], axis=0
    ).max(axis=0)  # vertical pair (gradient ~90 deg)
    neighbours[3] = np.stack(
        [padded[:-2, 2:], padded[2:, :-2]], axis=0
    ).max(axis=0)  # NE-SW pair (gradient ~135 deg)
    bins = np.floor(((angle + 22.5) % 180.0) / 45.0).astype(int) % 4
    selected = np.take_along_axis(neighbours, bins[None, ...], axis=0)[0]
    return np.where(centre >= selected, centre, 0.0)


def edge_canny(array: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    plane = cv.separable_gaussian(
        _luminance_float(array), 1.4, border="reflect101"
    )
    gx, gy, _norm = cv.edge_kernels("sobel", int(params["aperture"]))
    grad_x = cv.correlate2d(plane, gx, border="reflect101")
    grad_y = cv.correlate2d(plane, gy, border="reflect101")
    if str(params.get("norm", "l2")) == "l1":
        magnitude = np.abs(grad_x) + np.abs(grad_y)
    else:
        magnitude = np.hypot(grad_x, grad_y)
    direction = np.arctan2(grad_y, grad_x)
    thinned = _non_maximum(magnitude, direction)
    maximum = float(thinned.max()) if thinned.size else 0.0
    if maximum <= 0:
        return np.zeros(plane.shape, dtype=np.uint8)
    high = float(params["high"]) * maximum
    low = float(params["low"]) * maximum
    strong = thinned >= high
    weak = (thinned >= low) & ~strong
    mask = strong.copy()
    for _ in range(max(1, int(max(plane.shape)))):
        padded = np.pad(mask, 1, mode="constant")
        expanded = np.zeros_like(mask)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                expanded |= padded[1 + dy : 1 + dy + mask.shape[0], 1 + dx : 1 + dx + mask.shape[1]]
        grown = expanded & weak & ~mask
        if not grown.any():
            break
        mask |= grown
    return mask.astype(np.uint8)


# ----------------------------------------------------------------- quality
def quality_metrics(array: np.ndarray, params: dict[str, Any]) -> list[dict[str, Any]]:
    plane = _luminance_float(array).astype(np.float64)
    low, high = _range(array)
    value_range = max(1.0, high - low)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    laplacian = cv.correlate2d(plane, kernel, border="reflect101")
    noise_sigma = float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(laplacian)) / 6.0)
    sharpness = float(np.var(laplacian))
    contrast = float(np.std(plane))
    rows: list[dict[str, Any]] = [
        {"metric": "noise_sigma", "value": noise_sigma, "unit": "intensity", "channel": "luminance"},
        {"metric": "sharpness", "value": sharpness, "unit": "variance", "channel": "luminance"},
        {"metric": "contrast", "value": contrast, "unit": "stddev", "channel": "luminance"},
        {
            "metric": "clipping_low_fraction",
            "value": float(np.mean(plane <= low)),
            "unit": "fraction",
            "channel": "luminance",
        },
        {
            "metric": "clipping_high_fraction",
            "value": float(np.mean(plane >= high)),
            "unit": "fraction",
            "channel": "luminance",
        },
        {
            "metric": "exposure_mean",
            "value": float((np.mean(plane) - low) / value_range),
            "unit": "range_fraction",
            "channel": "luminance",
        },
        {
            "metric": "dynamic_range",
            "value": float(np.percentile(plane, 99) - np.percentile(plane, 1)),
            "unit": "intensity",
            "channel": "luminance",
        },
    ]
    if bool(params.get("include_luminance", True)) and array.ndim == 3:
        for index in range(array.shape[2]):
            channel = array[..., index].astype(np.float64)
            rows.append(
                {
                    "metric": "channel_mean",
                    "value": float(np.mean(channel)),
                    "unit": "intensity",
                    "channel": f"channel_{index}",
                }
            )
    return rows


# ----------------------------------------------------------------- facial
def face_extract(array: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, CoordinateTransform]:
    height, width = array.shape[:2]
    x, y = int(params["x"]), int(params["y"])
    box_w, box_h = int(params["width"]), int(params["height"])
    margin = float(params["margin"])
    if box_w < 1 or box_h < 1:
        raise UserInputError("face box must have positive size")
    if bool(params.get("square")):
        side = max(box_w, box_h)
        cx, cy = x + box_w / 2.0, y + box_h / 2.0
        x, y, box_w, box_h = cx - side / 2.0, cy - side / 2.0, side, side
    pad_x, pad_y = box_w * margin, box_h * margin
    x0 = max(0, int(math.floor(x - pad_x)))
    y0 = max(0, int(math.floor(y - pad_y)))
    x1 = min(width, int(math.ceil(x + box_w + pad_x)))
    y1 = min(height, int(math.ceil(y + box_h + pad_y)))
    if x1 <= x0 or y1 <= y0:
        raise UserInputError("face box lies outside the image")
    return array[y0:y1, x0:x1].copy(), CoordinateTransform.translation(x0, y0)


def face_measure(payload: dict[str, Any], params: dict[str, Any]) -> list[dict[str, Any]]:
    from pecha.domain.facial import measurements

    schema_id = str(params.get("schema_id") or payload.get("schema_id", "pecha.lm5"))
    # Backward compatibility with early builds that exposed "dense" instead
    # of the registered schema id.
    if schema_id == "dense":
        schema_id = "dense468"
    points = payload.get("points")
    if not points:
        raise UserInputError("face.measure needs landmark points")
    values, units, validity = measurements.measure(schema_id=schema_id, points=points)
    return [
        {
            "measurement": name,
            "value": value,
            "unit": units[name],
            "valid": validity[name],
            "schema_id": schema_id,
        }
        for name, value in values.items()
    ]


class NumpyBackend:
    backend_id = BACKEND_ID
    version = BACKEND_VERSION

    def __init__(self) -> None:
        self.info = BackendInfo(
            BACKEND_ID,
            BACKEND_VERSION,
            frozenset(
                {
                    "geom.crop",
                    "geom.rotate90",
                    "geom.rotate",
                    "geom.resize",
                    "color.grayscale",
                    "color.convert",
                    "denoise.gaussian",
                    "denoise.median",
                    "denoise.bilateral",
                    "denoise.nlm",
                    "enhance.hist_eq",
                    "enhance.clahe",
                    "enhance.gamma",
                    "enhance.stretch",
                    "normalize.minmax",
                    "normalize.zscore",
                    "normalize.range",
                    "edge.sobel",
                    "edge.scharr",
                    "edge.prewitt",
                    "edge.roberts",
                    "edge.laplacian",
                    "edge.log",
                    "edge.canny",
                    "quality.metrics",
                    "face.extract",
                    "face.measure",
                }
            ),
            dtype_support="all",
            accelerated=False,
        )

    def supports(self, spec: OperationSpec) -> bool:
        return spec.operation_id in self.info.operations

    def execute(
        self,
        spec: OperationSpec,
        source: OperationInput,
        params: dict[str, Any],
        *,
        cancel: Any = None,
        progress: Any = None,
    ) -> OperationOutput:
        _cancel(cancel)
        _report(progress, 0.1, spec.display_name)
        op = spec.operation_id
        array = source.array
        saturated: list[int] = [0]
        transform = CoordinateTransform.identity()
        warnings: list[str] = []
        metadata: dict[str, Any] = {}

        if op == "face.measure":
            if not source.payload:
                raise UserInputError("face.measure requires landmark geometry")
            return OperationOutput(
                ArtifactType.TABLE.value,
                table=face_measure(source.payload, params),
                metadata={"schema_id": params.get("schema_id", "pecha.lm5")},
            )
        if array is None:
            raise UserInputError(f"{op} requires an image input")

        if op == "geom.crop":
            array, transform = geom_crop(array, params)
            result = array
        elif op == "geom.rotate90":
            array, transform = geom_rotate90(array, params)
            result = array
        elif op == "geom.rotate":
            result, transform = geom_rotate(array, params)
            result = _finish(result, spec, source.array.dtype, params, saturated=saturated)
        elif op == "geom.resize":
            result, transform = geom_resize(array, params)
            result = _finish(result, spec, source.array.dtype, params, saturated=saturated)
        elif op == "color.grayscale":
            result = cv.grayscale(
                array,
                standard=str(params["standard"]),
                rounding=str(params["rounding"]),
            )
        elif op == "color.convert":
            result = color_convert(array, params)
            if bool(params.get("preserve_dtype", False)):
                result = _restore(result, array.dtype, saturated=saturated)
        elif op == "denoise.gaussian":
            result = cv.separable_gaussian(
                array.astype(np.float64, copy=False),
                float(params["sigma_x"]),
                float(params["sigma_y"]),
                border=str(params["border"]),
                constant=float(params.get("constant", 0.0)),
            )
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "denoise.median":
            result = _median_filter(array, int(params["kernel"]), str(params["border"]))
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "denoise.bilateral":
            result = denoise_bilateral(array, params)
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "denoise.nlm":
            result = denoise_nlm(array, params)
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
            warnings.append("Non-local means is computationally expensive; preview is tiled where possible.")
        elif op == "enhance.hist_eq":
            result = enhance_hist_eq(array, params)
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "enhance.clahe":
            result = enhance_clahe(array, params)
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "enhance.gamma":
            result = enhance_gamma(array, params)
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "enhance.stretch":
            result = enhance_stretch(array, params)
            result = _finish(result, spec, array.dtype, params, saturated=saturated)
        elif op == "normalize.minmax":
            result = normalize_minmax(array, params).astype(np.float32)
            metadata["normalisation"] = {
                "method": "minmax",
                "out_min": float(params["out_min"]),
                "out_max": float(params["out_max"]),
            }
        elif op == "normalize.zscore":
            result = normalize_zscore(array, params).astype(np.float32)
        elif op == "normalize.range":
            result = normalize_range(array, params).astype(np.float32)
        elif op in {"edge.sobel", "edge.scharr", "edge.prewitt", "edge.roberts"}:
            kind = op.split(".", 1)[1]
            result = _gradient(array, kind, int(params.get("ksize", 3)), params)
        elif op == "edge.laplacian":
            result = edge_laplacian(array, params)
        elif op == "edge.log":
            result = edge_log(array, params)
        elif op == "edge.canny":
            result = edge_canny(array, params)
        elif op == "quality.metrics":
            return OperationOutput(
                ArtifactType.TABLE.value,
                table=quality_metrics(array, params),
                metadata={"estimators": "pecha.quality.v1"},
            )
        elif op == "face.extract":
            result, transform = face_extract(array, params)
        else:
            raise UserInputError(f"NumPy backend does not implement {op}")

        _cancel(cancel)
        _report(progress, 1.0, spec.display_name)
        if result is not array:
            result = np.ascontiguousarray(result)
        artifact_type = spec.outputs[0].value if spec.outputs else ArtifactType.IMAGE.value
        return OperationOutput(
            artifact_type=artifact_type,
            array=result,
            transform=transform,
            dtype=str(result.dtype),
            saturated_pixels=saturated[0],
            warnings=warnings,
            metadata=metadata,
        )
