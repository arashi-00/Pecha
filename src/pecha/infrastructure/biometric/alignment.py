"""ArcFace-style 112x112 alignment from five landmarks (pure NumPy).

Estimates the similarity transform (Umeyama, no reflection) mapping the
image's five canonical points to the standard ArcFace template, then warps
with bilinear sampling. This mirrors the alignment InsightFace applies
before its recognition models, so admitted ArcFace ONNX weights receive the
input distribution they were trained on.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pecha.domain.errors import UserInputError

# Standard ArcFace template for 112x112 inputs (InsightFace convention):
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.6963],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.3655],
    ],
    dtype=np.float64,
)

ALIGNED_SIZE = 112


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return the 2x3 similarity matrix mapping ``src`` points onto ``dst``."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise UserInputError(f"landmark shapes must match and be (N, 2), got {src.shape} / {dst.shape}")
    src_centroid = src.mean(axis=0)
    dst_centroid = dst.mean(axis=0)
    src_centered = src - src_centroid
    dst_centered = dst - dst_centroid
    var_src = float(np.sum(src_centered**2))
    if var_src <= 0.0 or not np.isfinite(var_src):
        raise UserInputError("landmarks are degenerate (zero spread); cannot align face")
    # Rotation via SVD of the cross-covariance (Umeyama).
    cov = dst_centered.T @ src_centered
    u, _singular, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    rotation_correction = np.diag([1.0, float(d) if d != 0 else 1.0])
    rotation = u @ rotation_correction @ vt
    scale = float(np.trace(np.diag(_singular) @ rotation_correction) / var_src)
    if not np.isfinite(scale) or scale <= 0.0:
        raise UserInputError("landmark alignment produced a degenerate scale")
    translation = dst_centroid - scale * (rotation @ src_centroid)
    matrix = np.empty((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = translation
    return matrix


def _to_rgb_float(image: np.ndarray) -> np.ndarray:
    """Convert a stored image array to float64 RGB in the 0..255 range."""
    data = np.asarray(image)
    if data.ndim == 2:
        data = np.stack([data, data, data], axis=-1)
    elif data.ndim == 3 and data.shape[2] >= 3:
        data = data[..., :3]
    elif data.ndim == 3 and data.shape[2] == 1:
        data = np.repeat(data, 3, axis=2)
    else:
        raise UserInputError(f"cannot align an array with shape {data.shape}")
    data = data.astype(np.float64)
    if data.size and float(np.nanmax(data)) <= 1.5 and float(np.nanmin(data)) >= -0.5:
        # Float images in a unit-ish range are scaled to 0..255.
        data = data * 255.0
    return data


def warp_affine(
    image: np.ndarray, matrix_2x3: np.ndarray, *, size: int = ALIGNED_SIZE
) -> np.ndarray:
    """Warp ``image`` by ``matrix_2x3`` (src -> dst) onto a ``size``x``size`` canvas.

    Bilinear sampling implemented with NumPy; out-of-frame samples replicate
    the nearest edge pixel.
    """
    height, width = image.shape[:2]
    # Invert the similarity for dst->src sampling.
    linear = matrix_2x3[:, :2]
    offset = matrix_2x3[:, 2]
    try:
        inv_linear = np.linalg.inv(linear)
    except np.linalg.LinAlgError as exc:
        raise UserInputError("landmark alignment matrix is singular") from exc
    inv_offset = -inv_linear @ offset
    xs, ys = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    src_x = inv_linear[0, 0] * xs + inv_linear[0, 1] * ys + inv_offset[0]
    src_y = inv_linear[1, 0] * xs + inv_linear[1, 1] * ys + inv_offset[1]
    src_x = np.clip(src_x, 0.0, width - 1.0)
    src_y = np.clip(src_y, 0.0, height - 1.0)
    x0 = np.floor(src_x).astype(np.intp)
    y0 = np.floor(src_y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (src_x - x0)[..., None]
    wy = (src_y - y0)[..., None]
    top = image[y0, x0] * (1.0 - wx) + image[y0, x1] * wx
    bottom = image[y1, x0] * (1.0 - wx) + image[y1, x1] * wx
    return top * (1.0 - wy) + bottom * wy


def align_face(
    image: np.ndarray,
    lm5_points: Sequence[Sequence[float]],
    *,
    size: int = ALIGNED_SIZE,
) -> np.ndarray:
    """Align a face to ``size``x``size`` RGB float (0..255) using 5 landmarks."""
    points = np.asarray([[float(p[0]), float(p[1])] for p in lm5_points], dtype=np.float64)
    if points.shape != (5, 2):
        raise UserInputError(f"ArcFace alignment needs 5 landmarks, got shape {points.shape}")
    if not np.all(np.isfinite(points)):
        raise UserInputError("landmarks contain non-finite coordinates")
    rgb = _to_rgb_float(image)
    dst = ARCFACE_DST_112 if size == ALIGNED_SIZE else ARCFACE_DST_112 * (size / ALIGNED_SIZE)
    matrix = similarity_transform(points, dst)
    return warp_affine(rgb, matrix, size=size)
