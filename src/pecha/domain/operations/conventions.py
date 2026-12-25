"""Normative numeric, colour and coordinate helpers (ADR-030, §5.6).

These functions are NumPy-only reference semantics. Infrastructure backends
may accelerate them, but every accelerated path must reproduce these results
within the published tolerances.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

REC709 = (0.2126, 0.7152, 0.0722)
REC601 = (0.299, 0.587, 0.114)

BORDER_MODES = ("reflect101", "reflect", "replicate", "constant")

# D65, 2 degree observer, sRGB primaries.
RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
WHITE_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


# --------------------------------------------------------------------- dtype
def dtype_range(dtype: np.dtype[Any] | str) -> tuple[float, float]:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return 0.0, 1.0


def to_unit(array: np.ndarray, value_range: tuple[float, float] | None = None) -> np.ndarray:
    """Convert an image to float32 in [0, 1] using its effective range."""
    data = array.astype(np.float32, copy=False)
    low, high = value_range or dtype_range(array.dtype)
    if value_range is not None and high > low:
        return (data - np.float32(low)) / np.float32(high - low)
    if array.dtype == np.uint8:
        return data / 255.0
    if array.dtype == np.uint16:
        return data / 65535.0
    if np.issubdtype(array.dtype, np.integer):
        return (data - low) / max(1.0, high - low)
    if value_range is not None and high > low:
        return (data - np.float32(low)) / np.float32(high - low)
    return data


def from_unit(
    array: np.ndarray,
    dtype: np.dtype[Any] | str,
    value_range: tuple[float, float] | None = None,
    *,
    rounding: str = "half_even",
) -> np.ndarray:
    target = np.dtype(dtype)
    low, high = value_range or dtype_range(target)
    clipped = np.clip(array, 0.0, 1.0)
    scaled = clipped * (high - low) + low
    if np.issubdtype(target, np.integer):
        if rounding == "half_up":
            scaled = np.floor(scaled + 0.5)
        else:
            scaled = np.rint(scaled)
        info = np.iinfo(target)
        scaled = np.clip(scaled, info.min, info.max)
        return scaled.astype(target)
    return scaled.astype(target)


def round_half_up(array: np.ndarray) -> np.ndarray:
    return np.floor(array + 0.5)


# ------------------------------------------------------------------ padding
def pad_array(
    array: np.ndarray,
    pad: int,
    mode: str = "reflect101",
    constant: float = 0.0,
) -> np.ndarray:
    if pad <= 0:
        return array
    if mode == "reflect101":
        np_mode = "reflect"
    elif mode == "reflect":
        np_mode = "symmetric"
    elif mode == "replicate":
        np_mode = "edge"
    elif mode == "constant":
        np_mode = "constant"
    else:
        raise ValueError(f"unknown border mode {mode!r}")
    if np_mode == "constant":
        return np.pad(array, [(pad, pad), (pad, pad)] + [(0, 0)] * (array.ndim - 2),
                      mode="constant", constant_values=constant)
    return np.pad(array, [(pad, pad), (pad, pad)] + [(0, 0)] * (array.ndim - 2), mode=np_mode)


# -------------------------------------------------------------- correlation
def correlate2d(
    array: np.ndarray,
    kernel: np.ndarray,
    *,
    border: str = "reflect101",
    constant: float = 0.0,
) -> np.ndarray:
    """Correlation (what OpenCV ``filter2D`` computes) of one 2-D plane."""
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    mode = {
        "reflect101": "reflect",
        "reflect": "symmetric",
        "replicate": "edge",
        "constant": "constant",
    }.get(border)
    if mode is None:
        raise ValueError(f"unknown border mode {border!r}")
    pad_width = ((pad_h, pad_h), (pad_w, pad_w))
    data = array.astype(np.float64, copy=False)
    padded = (
        np.pad(data, pad_width, mode="constant", constant_values=constant)
        if mode == "constant"
        else np.pad(data, pad_width, mode=mode)
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    windows = windows[: array.shape[0], : array.shape[1]]
    return np.einsum("ijkl,kl->ij", windows, kernel, optimize=True)


def correlate_channels(
    array: np.ndarray,
    kernel: np.ndarray,
    *,
    border: str = "reflect101",
    constant: float = 0.0,
) -> np.ndarray:
    if array.ndim == 2:
        return correlate2d(array, kernel, border=border, constant=constant)
    planes = [
        correlate2d(array[:, :, index], kernel, border=border, constant=constant)
        for index in range(array.shape[2])
    ]
    return np.stack(planes, axis=-1)


def gaussian_kernel(sigma: float) -> np.ndarray:
    sigma = max(1e-6, float(sigma))
    radius = int(math.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def separable_gaussian(
    array: np.ndarray,
    sigma_x: float,
    sigma_y: float | None = None,
    *,
    border: str = "reflect101",
    constant: float = 0.0,
) -> np.ndarray:
    sigma_y = sigma_x if sigma_y is None else sigma_y
    data = array.astype(np.float64, copy=False)

    def pad_axis(values: np.ndarray, pad: int, axis: int) -> np.ndarray:
        widths = [(0, 0)] * values.ndim
        widths[axis] = (pad, pad)
        if border == "constant":
            return np.pad(values, widths, mode="constant", constant_values=constant)
        mode = {
            "reflect101": "reflect",
            "reflect": "symmetric",
            "replicate": "edge",
        }.get(border)
        if mode is None:
            raise ValueError(f"unknown border mode {border!r}")
        return np.pad(values, widths, mode=mode)

    if sigma_x > 0:
        kernel_x = gaussian_kernel(sigma_x)
        radius = len(kernel_x) // 2
        padded = pad_axis(data, radius, 1)
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel_x), axis=1)
        if data.ndim == 2:
            data = np.einsum("ijw,w->ij", windows, kernel_x, optimize=True)
        else:
            data = np.einsum("ijcw,w->ijc", windows, kernel_x, optimize=True)
    if sigma_y > 0:
        kernel_y = gaussian_kernel(sigma_y)
        radius = len(kernel_y) // 2
        padded = pad_axis(data, radius, 0)
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel_y), axis=0)
        if data.ndim == 2:
            data = np.einsum("ijw,w->ij", windows, kernel_y, optimize=True)
        else:
            data = np.einsum("ijcw,w->ijc", windows, kernel_y, optimize=True)
    return data


# ---------------------------------------------------------------- grayscale
def grayscale(
    array: np.ndarray,
    *,
    standard: str = "rec709",
    rounding: str = "half_up",
) -> np.ndarray:
    if array.ndim == 2:
        return array.copy()
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("grayscale needs an RGB image")
    weights = REC709 if standard == "rec709" else REC601
    data = array.astype(np.float32, copy=False)
    lum = (
        data[..., 0] * np.float32(weights[0])
        + data[..., 1] * np.float32(weights[1])
        + data[..., 2] * np.float32(weights[2])
    )
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        minimum = float(info.min)
        maximum = float(info.max)
        if rounding == "half_up":
            values = np.floor(lum + 0.5)
        else:
            values = np.rint(lum)
        return np.clip(values, minimum, maximum).astype(array.dtype)
    return lum.astype(array.dtype, copy=False)


# -------------------------------------------------------------------- HSV
def rgb_to_hsv(array: np.ndarray) -> np.ndarray:
    rgb = np.clip(array.astype(np.float32, copy=False), 0.0, 1.0)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maximum = np.maximum(np.maximum(r, g), b)
    minimum = np.minimum(np.minimum(r, g), b)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    mask = delta > 1e-12
    rmask = mask & (maximum == r)
    gmask = mask & (maximum == g) & ~rmask
    bmask = mask & ~rmask & ~gmask
    with np.errstate(divide="ignore", invalid="ignore"):
        hue[rmask] = ((g[rmask] - b[rmask]) / delta[rmask]) % 6.0
        hue[gmask] = (b[gmask] - r[gmask]) / delta[gmask] + 2.0
        hue[bmask] = (r[bmask] - g[bmask]) / delta[bmask] + 4.0
    hue = (hue * 60.0) % 360.0
    saturation = np.zeros_like(maximum)
    np.divide(delta, maximum, out=saturation, where=maximum > 1e-12)
    return np.stack([hue, saturation, maximum], axis=-1).astype(np.float32)


def hsv_to_rgb(array: np.ndarray) -> np.ndarray:
    hsv = array.astype(np.float32, copy=False)
    h = (hsv[..., 0] % 360.0) / 60.0
    s = np.clip(hsv[..., 1], 0.0, 1.0)
    v = np.clip(hsv[..., 2], 0.0, 1.0)
    c = v * s
    x = c * (1.0 - np.abs((h % 2.0) - 1.0))
    m = v - c
    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)
    sectors = np.floor(h).astype(np.int64) % 6
    for index in range(6):
        mask = sectors == index
        if index == 0:
            r[mask], g[mask], b[mask] = c[mask], x[mask], 0
        elif index == 1:
            r[mask], g[mask], b[mask] = x[mask], c[mask], 0
        elif index == 2:
            r[mask], g[mask], b[mask] = 0, c[mask], x[mask]
        elif index == 3:
            r[mask], g[mask], b[mask] = 0, x[mask], c[mask]
        elif index == 4:
            r[mask], g[mask], b[mask] = x[mask], 0, c[mask]
        else:
            r[mask], g[mask], b[mask] = c[mask], 0, x[mask]
    return np.stack([r + m, g + m, b + m], axis=-1).astype(np.float32)


# --------------------------------------------------------------------- LAB
def srgb_to_linear(array: np.ndarray) -> np.ndarray:
    data = array.astype(np.float64, copy=False)
    return np.where(data <= 0.04045, data / 12.92, ((data + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(array: np.ndarray) -> np.ndarray:
    data = array.astype(np.float64, copy=False)
    return np.where(data <= 0.0031308, data * 12.92, 1.055 * data ** (1 / 2.4) - 0.055)


def _lab_f(t: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(t > delta**3, np.cbrt(t), t / (3 * delta**2) + 4.0 / 29.0)


def _lab_f_inv(t: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(t > delta, t**3, 3 * delta**2 * (t - 4.0 / 29.0))


def rgb_to_lab(array: np.ndarray) -> np.ndarray:
    rgb = np.clip(array.astype(np.float64, copy=False), 0.0, 1.0)
    linear = srgb_to_linear(rgb)
    xyz = linear @ RGB_TO_XYZ.T
    xyz = xyz / WHITE_D65
    fx, fy, fz = _lab_f(xyz[..., 0]), _lab_f(xyz[..., 1]), _lab_f(xyz[..., 2])
    lab = np.empty_like(xyz)
    lab[..., 0] = 116.0 * fy - 16.0
    lab[..., 1] = 500.0 * (fx - fy)
    lab[..., 2] = 200.0 * (fy - fz)
    return lab.astype(np.float32)


def lab_to_rgb(array: np.ndarray) -> np.ndarray:
    lab = array.astype(np.float64, copy=False)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    xyz = np.stack([_lab_f_inv(fx), _lab_f_inv(fy), _lab_f_inv(fz)], axis=-1)
    xyz = xyz * WHITE_D65
    linear = xyz @ XYZ_TO_RGB.T
    rgb = np.clip(linear_to_srgb(linear), 0.0, 1.0)
    return rgb.astype(np.float32)


# ------------------------------------------------------------------ YCbCr
def rgb_to_ycbcr(array: np.ndarray, *, standard: str = "bt601", limited: bool = False) -> np.ndarray:
    rgb = array.astype(np.float32, copy=False)
    kr, kb = (0.299, 0.114) if standard == "bt601" else (0.2126, 0.0722)
    kg = 1.0 - kr - kb
    y = kr * rgb[..., 0] + kg * rgb[..., 1] + kb * rgb[..., 2]
    cb = (rgb[..., 2] - y) / (2.0 * (1.0 - kb))
    cr = (rgb[..., 0] - y) / (2.0 * (1.0 - kr))
    if limited:
        y = 16.0 / 255.0 + y * (219.0 / 255.0)
        cb = 0.5 + cb * (224.0 / 255.0)
        cr = 0.5 + cr * (224.0 / 255.0)
    return np.stack([y, cb, cr], axis=-1).astype(np.float32)


def ycbcr_to_rgb(array: np.ndarray, *, standard: str = "bt601", limited: bool = False) -> np.ndarray:
    data = array.astype(np.float32, copy=False)
    y, cb, cr = data[..., 0], data[..., 1], data[..., 2]
    if limited:
        y = (y - 16.0 / 255.0) * (255.0 / 219.0)
        cb = (cb - 0.5) * (255.0 / 224.0)
        cr = (cr - 0.5) * (255.0 / 224.0)
    kr, kb = (0.299, 0.114) if standard == "bt601" else (0.2126, 0.0722)
    kg = 1.0 - kr - kb
    r = y + 2.0 * (1.0 - kr) * cr
    b = y + 2.0 * (1.0 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------- edges
def edge_kernels(kind: str, ksize: int = 3) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (Gx, Gy, normalisation) with positive x → right and y → down."""
    if kind == "sobel" and ksize == 3:
        gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
        return gx, gy, 8.0
    if kind == "scharr":
        gx = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64)
        gy = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float64)
        return gx, gy, 32.0
    if kind == "prewitt":
        gx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
        gy = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
        return gx, gy, 6.0
    if kind == "roberts":
        gx = np.array([[1, 0], [0, -1]], dtype=np.float64)
        gy = np.array([[0, 1], [-1, 0]], dtype=np.float64)
        return gx, gy, 1.0
    if kind == "sobel":  # larger Sobel: square binomial separable kernel
        # Smoothing taps are the binomial row; derivative taps are
        # b_i * (i - centre). For ksize=5 this gives the OpenCV Sobel kernel
        # ([1,4,6,4,1] x [-1,-2,0,2,1] up to scale). ksize=1 keeps the legacy
        # 1x3 derivative.
        if ksize == 1:
            gx = np.array([[-1.0, 0.0, 1.0]])
            return gx, gx.T.copy(), 2.0
        coeffs = np.array([math.comb(ksize - 1, i) for i in range(ksize)], dtype=np.float64)
        centre = (ksize - 1) / 2.0
        deriv = coeffs * (np.arange(ksize, dtype=np.float64) - centre)
        gx = np.outer(coeffs, deriv)
        gy = np.outer(deriv, coeffs)
        return gx, gy, float(np.abs(gx).sum())
    if kind == "laplacian":
        # ksize=1 and ksize=3 use the 3x3 cross kernel (OpenCV ksize=1 rule).
        # Larger odd sizes use a separable binomial Laplacian whose support
        # actually grows with ksize (previously every ksize>3 returned the
        # same 3x3 diagonal kernel while claiming a ksize//2 halo).
        if ksize <= 3:
            kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
            return kernel, np.zeros_like(kernel), 1.0
        coeffs = np.array([math.comb(ksize - 1, i) for i in range(ksize)], dtype=np.float64)
        smooth = coeffs / coeffs.sum()
        # Second-derivative taps: coefficients of (1-z)^2 (1+z)^(k-3).
        poly = np.array([1.0])
        for _ in range(ksize - 3):
            poly = np.convolve(poly, [1.0, 1.0])
        d2 = np.convolve(poly, [1.0, -2.0, 1.0])
        kernel = 4.0 * (np.outer(smooth, d2) + np.outer(d2, smooth))
        return kernel, np.zeros_like(kernel), 1.0
    raise ValueError(f"unknown edge kernel {kind!r}")


# --------------------------------------------------------------- resampling
def _resample_axis(
    array: np.ndarray,
    dst_length: int,
    kernel: str,
    axis: int,
) -> np.ndarray:
    src_length = array.shape[axis]
    if dst_length == src_length and kernel in {"nearest", "bilinear", "area"}:
        return array
    positions = (np.arange(dst_length, dtype=np.float64) + 0.5) * (
        src_length / dst_length
    ) - 0.5
    if kernel == "nearest":
        indices = np.clip(np.floor(positions + 0.5).astype(np.int64), 0, src_length - 1)
        return np.take(array, indices, axis=axis)
    if kernel == "area" and src_length % dst_length == 0:
        factor = src_length // dst_length
        shape = list(array.shape)
        shape[axis] = dst_length
        shape.insert(axis + 1, factor)
        reshaped = array.reshape(shape)
        return reshaped.mean(axis=axis + 1)
    radius = {"bilinear": 1, "bicubic": 2, "lanczos": 3, "auto": 2, "area": 1}.get(kernel, 1)
    if kernel in {"bicubic", "auto"}:
        def weight(x: np.ndarray) -> np.ndarray:
            a = -0.5
            ax = np.abs(x)
            return np.where(
                ax <= 1,
                (a + 2) * ax**3 - (a + 3) * ax**2 + 1,
                np.where(ax < 2, a * ax**3 - 5 * a * ax**2 + 8 * a * ax - 4 * a, 0.0),
            )
    elif kernel == "lanczos":
        def weight(x: np.ndarray) -> np.ndarray:
            ax = np.abs(x)
            return np.where(ax < 3, np.sinc(x) * np.sinc(x / 3), 0.0)
    else:  # bilinear / area fallback
        def weight(x: np.ndarray) -> np.ndarray:
            return np.maximum(0.0, 1.0 - np.abs(x))
    start = np.floor(positions).astype(np.int64) - (radius - 1)
    offsets = np.arange(radius * 2, dtype=np.int64)
    indices = start[:, None] + offsets[None, :]
    weights = weight(positions[:, None] - indices)
    totals = weights.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    weights = weights / totals
    clipped = np.clip(indices, 0, src_length - 1)
    moved = np.moveaxis(array.astype(np.float64, copy=False), axis, 0)
    gathered = moved[clipped]  # (dst, taps, ...)
    out = np.einsum("dk,dk...->d...", weights, gathered, optimize=True)
    return np.moveaxis(out, 0, axis)


def resize(
    array: np.ndarray,
    dst_width: int,
    dst_height: int,
    *,
    interpolation: str = "auto",
) -> np.ndarray:
    if dst_width < 1 or dst_height < 1:
        raise ValueError("destination dimensions must be positive")
    method = interpolation
    if method == "auto":
        shrinking = dst_width < array.shape[1] or dst_height < array.shape[0]
        method = "area" if shrinking else "bicubic"
    if method == "area":
        if array.shape[1] % dst_width != 0 or array.shape[0] % dst_height != 0:
            method = "bilinear"
    result = _resample_axis(array, dst_width, method, axis=1)
    result = _resample_axis(result, dst_height, method, axis=0)
    return result


def _sample_bilinear(array: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1, y1 = x0 + 1, y0 + 1
    fx, fy = xs - x0, ys - y0
    x0c, x1c = np.clip(x0, 0, width - 1), np.clip(x1, 0, width - 1)
    y0c, y1c = np.clip(y0, 0, height - 1), np.clip(y1, 0, height - 1)
    data = array.astype(np.float64, copy=False)
    if data.ndim == 2:
        top = data[y0c, x0c] * (1 - fx) + data[y0c, x1c] * fx
        bottom = data[y1c, x0c] * (1 - fx) + data[y1c, x1c] * fx
        return top * (1 - fy) + bottom * fy
    top = data[y0c, x0c] * (1 - fx)[..., None] + data[y0c, x1c] * fx[..., None]
    bottom = data[y1c, x0c] * (1 - fx)[..., None] + data[y1c, x1c] * fx[..., None]
    return top * (1 - fy)[..., None] + bottom * fy[..., None]


def _fold_indices(indices: np.ndarray, n: int, border: str) -> np.ndarray:
    """Map tap indices into [0, n) for replicate/reflect101/reflect borders."""
    if n <= 1:
        return np.zeros_like(indices)
    if border == "replicate":
        return np.clip(indices, 0, n - 1)
    if border == "reflect101":  # mirror without repeating the edge (OpenCV 101)
        period = 2 * n - 2
        m = np.mod(indices, period)
        return np.where(m >= n, period - m, m)
    if border == "reflect":  # mirror repeating the edge (OpenCV REFLECT / symmetric)
        period = 2 * n
        m = np.mod(indices, period)
        return np.where(m >= n, period - 1 - m, m)
    return np.clip(indices, 0, n - 1)


def _sample_bilinear_border(
    array: np.ndarray, xs: np.ndarray, ys: np.ndarray, border: str, fill: float
) -> np.ndarray:
    height, width = array.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    data = array.astype(np.float64, copy=False)

    def tap(xi: np.ndarray, yi: np.ndarray) -> np.ndarray:
        if border == "constant":
            inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            sampled = data[np.clip(yi, 0, height - 1), np.clip(xi, 0, width - 1)]
            if sampled.ndim == 3:
                return np.where(inside[..., None], sampled, fill)
            return np.where(inside, sampled, fill)
        return data[_fold_indices(yi, height, border), _fold_indices(xi, width, border)]

    x1, y1 = x0 + 1, y0 + 1
    if data.ndim == 2:
        top = tap(x0, y0) * (1 - fx) + tap(x1, y0) * fx
        bottom = tap(x0, y1) * (1 - fx) + tap(x1, y1) * fx
        return top * (1 - fy) + bottom * fy
    fx3, fy3 = fx[..., None], fy[..., None]
    top = tap(x0, y0) * (1 - fx3) + tap(x1, y0) * fx3
    bottom = tap(x0, y1) * (1 - fx3) + tap(x1, y1) * fx3
    return top * (1 - fy3) + bottom * fy3


def _sample_nearest(array: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    xi = np.clip(np.floor(xs + 0.5).astype(np.int64), 0, width - 1)
    yi = np.clip(np.floor(ys + 0.5).astype(np.int64), 0, height - 1)
    return array[yi, xi]


def warp_affine(
    array: np.ndarray,
    matrix: Sequence[float],
    out_width: int,
    out_height: int,
    *,
    interpolation: str = "bilinear",
    border: str = "constant",
    fill: float = 0.0,
) -> np.ndarray:
    """Inverse-map an output grid through the 2×3 forward transform."""
    a, b, tx, c, d, ty = (float(v) for v in matrix)
    determinant = a * d - b * c
    if abs(determinant) < 1e-15:
        raise ValueError("singular affine transform")
    inv_a, inv_b = d / determinant, -b / determinant
    inv_c, inv_d = -c / determinant, a / determinant
    inv_tx = -(inv_a * tx + inv_b * ty)
    inv_ty = -(inv_c * tx + inv_d * ty)
    ys, xs = np.mgrid[0:out_height, 0:out_width]
    src_x = inv_a * (xs + 0.5) + inv_b * (ys + 0.5) + inv_tx - 0.5
    src_y = inv_c * (xs + 0.5) + inv_d * (ys + 0.5) + inv_ty - 0.5
    height, width = array.shape[:2]
    if interpolation == "nearest":
        sampled = _sample_nearest(array, src_x, src_y)
        if border == "constant":
            inside = (src_x >= -0.5) & (src_x <= width - 0.5) & (src_y >= -0.5) & (src_y <= height - 0.5)
            sampled = (
                np.where(inside, sampled, fill)
                if sampled.ndim == 2
                else np.where(inside[..., None], sampled, fill)
            )
        elif border in ("reflect101", "reflect", "replicate"):
            xi = _fold_indices(np.floor(src_x + 0.5).astype(np.int64), width, border)
            yi = _fold_indices(np.floor(src_y + 0.5).astype(np.int64), height, border)
            sampled = array[yi, xi]
    else:
        # Every declared border mode is honoured by the sampler itself;
        # previously reflect101/reflect fell through to edge replication.
        sampled = _sample_bilinear_border(array, src_x, src_y, border, fill)
    return sampled


def rotation_matrix(angle_degrees: float, width: int, height: int, *, expand: bool) -> tuple[tuple[float, ...], int, int]:
    """Return a forward source→output matrix and the output dimensions."""
    theta = math.radians(float(angle_degrees))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cx, cy = width / 2.0, height / 2.0
    if not expand:
        a, b = cos_t, -sin_t
        c, d = sin_t, cos_t
        tx = cx - a * cx - b * cy
        ty = cy - c * cx - d * cy
        return (a, b, tx, c, d, ty), width, height
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], dtype=np.float64)
    rotated = (corners - [cx, cy]) @ np.array([[cos_t, sin_t], [-sin_t, cos_t]])
    min_xy = rotated.min(axis=0)
    max_xy = rotated.max(axis=0)
    # Subtract a small epsilon: sin/cos of exact multiples of 90 degrees leave
    # ~1e-16 residue that would otherwise inflate the canvas by a whole pixel.
    out_w = int(math.ceil(max_xy[0] - min_xy[0] - 1e-9))
    out_h = int(math.ceil(max_xy[1] - min_xy[1] - 1e-9))
    shift = np.array([out_w / 2.0, out_h / 2.0])
    a, b = cos_t, -sin_t
    c, d = sin_t, cos_t
    tx = shift[0] - a * cx - b * cy
    ty = shift[1] - c * cx - d * cy
    return (a, b, tx, c, d, ty), out_w, out_h
