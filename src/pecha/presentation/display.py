"""Display pipeline: source array -> 8-bit RGB(A) QImage (ADR-024, §6.8)."""

from __future__ import annotations

import numpy as np

from pecha.presentation.qt import QImage

_REC709 = (0.2126, 0.7152, 0.0722)


def _scale_window(array: np.ndarray, low: float | None, high: float | None) -> np.ndarray:
    if array.dtype == np.uint8:
        return array
    values = array.astype(np.float64)
    finite = np.isfinite(values)
    if low is None or high is None:
        if finite.any():
            # Finite-only bounds: nanmin/nanmax include +-Inf, so a single Inf
            # pixel made the window infinite and the whole image black.
            finite_values = values[finite]
            low = float(finite_values.min())
            high = float(finite_values.max())
        else:
            low, high = 0.0, 1.0
    if high <= low:
        high = low + 1.0
    scaled = (values - low) * (255.0 / (high - low))
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _scale_alpha(alpha: np.ndarray) -> np.ndarray:
    """Scale alpha by its dtype range, never by the data window: alpha 0
    must stay fully transparent however the image is windowed for display."""
    if alpha.dtype == np.uint8:
        return alpha
    if alpha.dtype == np.uint16:
        return np.clip(np.rint(alpha.astype(np.float64) / 257.0), 0, 255).astype(np.uint8)
    values = np.nan_to_num(alpha.astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(np.clip(values, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def to_display_rgb(
    array: np.ndarray,
    *,
    color_model: str = "RGB",
    low: float | None = None,
    high: float | None = None,
) -> tuple[np.ndarray, bool]:
    """Return (uint8 array, windowed) suitable for QImage construction."""
    windowed = array.dtype != np.uint8
    if array.ndim == 2:
        gray = _scale_window(array, low, high)
        return np.stack([gray] * 3, axis=-1), windowed
    channels = array.shape[2]
    model = (color_model or "").upper()
    if model == "CMYK" and channels >= 4:
        cmyk = array.astype(np.float64)
        if array.dtype == np.uint16:
            cmyk = cmyk / 257.0
        elif array.dtype not in (np.uint8, np.uint16):
            cmyk = _scale_window(array, low, high).astype(np.float64)
        c = cmyk[..., 0] / 255.0
        m = cmyk[..., 1] / 255.0
        y = cmyk[..., 2] / 255.0
        k = cmyk[..., 3] / 255.0
        rgb = np.stack(
            [
                255.0 * (1 - c) * (1 - k),
                255.0 * (1 - m) * (1 - k),
                255.0 * (1 - y) * (1 - k),
            ],
            axis=-1,
        )
        return np.clip(rgb, 0, 255).astype(np.uint8), True
    if channels == 1:
        gray = _scale_window(array[:, :, 0], low, high)
        return np.stack([gray] * 3, axis=-1), windowed
    if channels == 2:
        gray = _scale_window(array[:, :, 0], low, high)
        alpha = _scale_alpha(array[:, :, 1])
        rgb = np.stack([gray] * 3, axis=-1)
        return np.dstack([rgb, alpha]), windowed
    rgb = _scale_window(array[:, :, :3], low, high)
    if channels >= 4:
        alpha = _scale_alpha(array[:, :, 3])
        return np.dstack([rgb, alpha]), windowed
    return rgb, windowed


def to_qimage(
    array: np.ndarray,
    *,
    color_model: str = "RGB",
    low: float | None = None,
    high: float | None = None,
) -> tuple[QImage, bool]:
    display, windowed = to_display_rgb(array, color_model=color_model, low=low, high=high)
    display = np.ascontiguousarray(display)
    height, width = display.shape[:2]
    channels = display.shape[2] if display.ndim == 3 else 1
    if channels == 4:
        image = QImage(
            display.data,
            width,
            height,
            display.strides[0],
            QImage.Format.Format_RGBA8888,
        )
    else:
        image = QImage(
            display.data,
            width,
            height,
            display.strides[0],
            QImage.Format.Format_RGB888,
        )
    return image.copy(), windowed


def luminance_preview(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return array
    if array.shape[2] >= 3:
        return (
            array[..., 0] * _REC709[0]
            + array[..., 1] * _REC709[1]
            + array[..., 2] * _REC709[2]
        )
    return array[..., 0]
