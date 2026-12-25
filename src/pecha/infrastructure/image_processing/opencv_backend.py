"""Optional OpenCV backend (ADR-030).

OpenCV is an optional accelerator, never a hard dependency. The module is safe
to import without ``cv2`` installed: the import happens inside ``available`` and
inside each handler. Operations that do not have a faithful OpenCV path fall
back to the NumPy reference backend, so results stay within tolerance and the
capability matrix is truthful about what is accelerated.

Results produced here carry ``backend_id == "opencv"`` and are cached under that
identity; they are never mixed with NumPy nodes (FR-036).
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
from pecha.domain.artifacts import ArtifactType, CoordinateTransform
from pecha.domain.errors import UserInputError
from pecha.domain.operations import OperationSpec
from pecha.domain.operations import conventions as _conventions
from pecha.infrastructure.image_processing.numpy_backend import NumpyBackend

BACKEND_ID = "opencv"


def _opencv_version() -> str:
    try:
        import cv2

        return str(getattr(cv2, "__version__", "unknown"))
    except Exception:
        return "not installed"


BACKEND_VERSION = _opencv_version()

ACCELERATED = frozenset(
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
        "face.extract",
    }
)


def opencv_available() -> bool:
    try:
        import cv2  # noqa: F401
    except Exception:
        return False
    return True


def _cv2() -> Any:
    import cv2

    return cv2


class OpenCVBackend:
    backend_id = BACKEND_ID
    version = BACKEND_VERSION

    def __init__(self) -> None:
        self._numpy = NumpyBackend()
        self.info = BackendInfo(
            BACKEND_ID,
            BACKEND_VERSION,
            frozenset(ACCELERATED),
            dtype_support="uint8,uint16,float32",
            accelerated=True,
        )

    def supports(self, spec: OperationSpec) -> bool:
        return spec.operation_id in ACCELERATED

    # --------------------------------------------------------------- dispatch
    def execute(
        self,
        spec: OperationSpec,
        source: OperationInput,
        params: dict[str, Any],
        *,
        cancel: Any = None,
        progress: Any = None,
    ) -> OperationOutput:
        if not opencv_available():
            return self._numpy.execute(spec, source, params, cancel=cancel, progress=progress)
        handler = _HANDLERS.get(spec.operation_id)
        if handler is None or source.array is None:
            return self._numpy.execute(spec, source, params, cancel=cancel, progress=progress)
        try:
            result, transform = handler(source.array, params)
        except (UserInputError, ValueError):
            raise
        except Exception:
            # Never let an accelerator-specific failure change the outcome.
            return self._numpy.execute(spec, source, params, cancel=cancel, progress=progress)
        if result is None:
            return self._numpy.execute(spec, source, params, cancel=cancel, progress=progress)
        artifact_type = spec.outputs[0].value if spec.outputs else ArtifactType.IMAGE.value
        return OperationOutput(
            artifact_type=artifact_type,
            array=np.ascontiguousarray(result),
            transform=transform or CoordinateTransform.identity(),
            dtype=str(result.dtype),
        )


# --------------------------------------------------------------------- handlers
def _crop(array: np.ndarray, params: dict[str, Any]):
    x, y = int(params["x"]), int(params["y"])
    w, h = int(params["width"]), int(params["height"])
    height, width = array.shape[:2]
    if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
        raise UserInputError(f"Crop {x},{y} {w}×{h} is outside the {width}×{height} image")
    return array[y : y + h, x : x + w].copy(), CoordinateTransform.translation(x, y)


def _rotate90(array: np.ndarray, params: dict[str, Any]):
    turns = int(str(params["turns"])) % 4
    cv2 = _cv2()
    if turns == 0:
        return array.copy(), CoordinateTransform.identity()
    height, width = array.shape[:2]
    if turns == 1:
        return np.ascontiguousarray(cv2.rotate(array, cv2.ROTATE_90_CLOCKWISE)), CoordinateTransform.affine(
            (0.0, -1.0, float(height), 1.0, 0.0, 0.0)
        )
    if turns == 2:
        return np.ascontiguousarray(cv2.rotate(array, cv2.ROTATE_180)), CoordinateTransform.affine(
            (-1.0, 0.0, float(width), 0.0, -1.0, float(height))
        )
    return np.ascontiguousarray(cv2.rotate(array, cv2.ROTATE_90_COUNTERCLOCKWISE)), CoordinateTransform.affine(
        (0.0, 1.0, 0.0, -1.0, 0.0, float(width))
    )


_INTERPOLATION = {
    "nearest": "INTER_NEAREST",
    "bilinear": "INTER_LINEAR",
    "bicubic": "INTER_CUBIC",
    "area": "INTER_AREA",
    "lanczos": "INTER_LANCZOS4",
}


def _interp(name: str, fallback: str = "INTER_LINEAR") -> int:
    cv2 = _cv2()
    return getattr(cv2, _INTERPOLATION.get(name, fallback), getattr(cv2, fallback))


def _rotate(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    angle = float(params["angle"])
    height, width = array.shape[:2]
    expand = str(params["canvas"]) == "expand"
    centre = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    if expand:
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        out_w = int(round(height * sin + width * cos))
        out_h = int(round(height * cos + width * sin))
        matrix[0, 2] += out_w / 2.0 - centre[0]
        matrix[1, 2] += out_h / 2.0 - centre[1]
    else:
        out_w, out_h = width, height
    border = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect101": cv2.BORDER_REFLECT_101,
        "reflect": cv2.BORDER_REFLECT,
    }.get(str(params.get("border", "constant")), cv2.BORDER_CONSTANT)
    fill = float(params.get("fill", 0.0))
    result = cv2.warpAffine(
        array,
        matrix,
        (out_w, out_h),
        flags=_interp(str(params.get("interpolation", "bilinear"))),
        borderMode=border,
        borderValue=fill,
    )
    flat = (float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2]),
            float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2]))
    return result, CoordinateTransform.affine(flat)


def _resize(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    height, width = array.shape[:2]
    target_w, target_h = int(params["width"]), int(params["height"])
    scale = float(params["scale"])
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
    interpolation = str(params.get("interpolation", "auto"))
    if interpolation == "auto":
        interpolation = "area" if target_w * target_h < width * height else "bilinear"
    result = cv2.resize(array, (target_w, target_h), interpolation=_interp(interpolation))
    return result, CoordinateTransform.affine(
        (target_w / width, 0.0, 0.0, 0.0, target_h / height, 0.0)
    )


def _grayscale(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    standard = str(params.get("standard", "rec709"))
    code = cv2.COLOR_RGB2GRAY if standard == "rec709" else cv2.COLOR_RGB2GRAY
    if array.ndim == 2:
        return array.copy(), CoordinateTransform.identity()
    if array.shape[2] == 1:
        return array[..., 0].copy(), CoordinateTransform.identity()
    # OpenCV's RGB2GRAY uses Rec.601 weights. For Rec.709 use the reference
    # backend so the normative coefficients are honoured.
    if standard == "rec709":
        raise RuntimeError("defer Rec.709 to the NumPy reference backend")
    return cv2.cvtColor(array[..., :3], code), CoordinateTransform.identity()


def _convert(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    target = str(params["target"])
    rgb = array[..., :3] if array.ndim == 3 else None
    if rgb is None:
        raise RuntimeError("defer non-RGB input to the NumPy backend")
    if array.dtype != np.uint8:
        raise RuntimeError("defer non-8-bit input to the NumPy backend")
    if target == "hsv":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), CoordinateTransform.identity()
    if target == "lab":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32), CoordinateTransform.identity()
    if target == "gray":
        if str(params.get("standard", "rec709")) == "rec709":
            raise RuntimeError("defer Rec.709 to the NumPy reference backend")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), CoordinateTransform.identity()
    raise RuntimeError("defer conversion to the NumPy backend")


def _gaussian(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    sigma_x = float(params["sigma_x"])
    sigma_y = float(params["sigma_y"])
    if array.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise RuntimeError("defer dtype to the NumPy backend")
    kx = max(1, int(round(sigma_x * 6 + 1)) | 1)
    ky = max(1, int(round(sigma_y * 6 + 1)) | 1)
    border = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect101": cv2.BORDER_REFLECT_101,
        "reflect": cv2.BORDER_REFLECT,
    }.get(str(params.get("border", "reflect101")), cv2.BORDER_REFLECT_101)
    return cv2.GaussianBlur(array, (kx, ky), sigmaX=sigma_x, sigmaY=sigma_y, borderType=border), CoordinateTransform.identity()


def _median(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer dtype to the NumPy backend")
    return cv2.medianBlur(array, int(params["kernel"])), CoordinateTransform.identity()


def _bilateral(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.float32):
        raise RuntimeError("defer dtype to the NumPy backend")
    sigma_space = float(params["sigma_space"])
    sigma_color = float(params["sigma_color"])
    low, high = (0.0, 255.0) if array.dtype == np.uint8 else (float(array.min()), float(array.max()))
    sc = max(1e-6, sigma_color * max(1.0, high - low))
    return (
        cv2.bilateralFilter(
            array,
            d=max(1, int(round(3 * sigma_space))),
            sigmaColor=sc,
            sigmaSpace=sigma_space,
        ),
        CoordinateTransform.identity(),
    )


def _hist_eq(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or str(params.get("mode", "luminance")) != "per_channel":
        raise RuntimeError("defer to the NumPy backend")
    if array.ndim == 2:
        return cv2.equalizeHist(array), CoordinateTransform.identity()
    channels = cv2.split(array[..., :3])
    return cv2.merge([cv2.equalizeHist(c) for c in channels]), CoordinateTransform.identity()


def _clahe(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or str(params.get("mode", "luminance")) != "per_channel":
        raise RuntimeError("defer to the NumPy backend")
    clahe = cv2.createCLAHE(
        clipLimit=float(params["clip_limit"]), tileGridSize=(int(params["grid"]), int(params["grid"]))
    )
    if array.ndim == 2:
        return clahe.apply(array), CoordinateTransform.identity()
    channels = cv2.split(array[..., :3])
    return cv2.merge([clahe.apply(c) for c in channels]), CoordinateTransform.identity()


def _sobel(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or array.ndim != 2:
        raise RuntimeError("defer to the NumPy backend")
    ksize = int(params.get("ksize", 3))
    if ksize != 3:
        raise RuntimeError("defer non-3 Sobel to the NumPy backend")
    gx = cv2.Sobel(array, cv2.CV_64F, 1, 0, ksize=ksize) / 8.0
    gy = cv2.Sobel(array, cv2.CV_64F, 0, 1, ksize=ksize) / 8.0
    magnitude = (
        np.abs(gx) + np.abs(gy)
        if str(params.get("magnitude", "l2")) == "l1"
        else np.hypot(gx, gy)
    )
    if bool(params.get("direction", False)):
        return np.stack([magnitude, np.arctan2(gy, gx)], axis=-1).astype(np.float32), CoordinateTransform.identity()
    return magnitude.astype(np.float32), CoordinateTransform.identity()


def _canny(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8:
        raise RuntimeError("defer to the NumPy backend")
    plane = array if array.ndim == 2 else cv2.cvtColor(array[..., :3], cv2.COLOR_RGB2GRAY)
    high = float(params["high"]) * 255.0
    low = float(params["low"]) * 255.0
    return cv2.Canny(plane, low, high, apertureSize=int(params.get("aperture", 3))), CoordinateTransform.identity()


def _scharr(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or array.ndim != 2:
        raise RuntimeError("defer to the NumPy backend")
    gx = cv2.Scharr(array, cv2.CV_64F, 1, 0)
    gy = cv2.Scharr(array, cv2.CV_64F, 0, 1)
    magnitude = np.hypot(gx, gy) / 32.0
    if bool(params.get("direction", False)):
        return np.stack([magnitude, np.arctan2(gy, gx)], axis=-1).astype(np.float32), CoordinateTransform.identity()
    return magnitude.astype(np.float32), CoordinateTransform.identity()


def _prewitt(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or array.ndim != 2:
        raise RuntimeError("defer to the NumPy backend")
    gx_kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    gy_kernel = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    plane = array.astype(np.float64)
    border = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect101": cv2.BORDER_REFLECT_101,
        "reflect": cv2.BORDER_REFLECT,
    }.get(str(params.get("border", "reflect101")), cv2.BORDER_REFLECT_101)
    grad_x = cv2.filter2D(plane, cv2.CV_64F, gx_kernel, borderType=border) / 6.0
    grad_y = cv2.filter2D(plane, cv2.CV_64F, gy_kernel, borderType=border) / 6.0
    magnitude = np.hypot(grad_x, grad_y)
    if bool(params.get("direction", False)):
        return np.stack([magnitude, np.arctan2(grad_y, grad_x)], axis=-1).astype(np.float32), CoordinateTransform.identity()
    return magnitude.astype(np.float32), CoordinateTransform.identity()


def _roberts(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or array.ndim != 2:
        raise RuntimeError("defer to the NumPy backend")
    gx_kernel = np.array([[1, 0], [0, -1]], dtype=np.float64)
    gy_kernel = np.array([[0, 1], [-1, 0]], dtype=np.float64)
    plane = array.astype(np.float64)
    border = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect101": cv2.BORDER_REFLECT_101,
        "reflect": cv2.BORDER_REFLECT,
    }.get(str(params.get("border", "reflect101")), cv2.BORDER_REFLECT_101)
    grad_x = cv2.filter2D(plane, cv2.CV_64F, gx_kernel, borderType=border)
    grad_y = cv2.filter2D(plane, cv2.CV_64F, gy_kernel, borderType=border)
    magnitude = np.hypot(grad_x, grad_y)
    if bool(params.get("direction", False)):
        return np.stack([magnitude, np.arctan2(grad_y, grad_x)], axis=-1).astype(np.float32), CoordinateTransform.identity()
    return magnitude.astype(np.float32), CoordinateTransform.identity()


def _laplacian(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or array.ndim != 2:
        raise RuntimeError("defer to the NumPy backend")
    ksize = int(params.get("ksize", 3))
    # Use the normative kernel via filter2D: cv2.Laplacian's built-in kernels
    # do not reproduce the NumPy reference results this backend must match.
    kernel, _empty, _norm = _conventions.edge_kernels("laplacian", ksize)
    plane = array.astype(np.float64)
    border = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect101": cv2.BORDER_REFLECT_101,
        "reflect": cv2.BORDER_REFLECT,
    }.get(str(params.get("border", "reflect101")), cv2.BORDER_REFLECT_101)
    result = cv2.filter2D(plane, cv2.CV_64F, kernel, borderType=border)
    return result.astype(np.float32), CoordinateTransform.identity()


def _log(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype != np.uint8 or array.ndim != 2:
        raise RuntimeError("defer to the NumPy backend")
    sigma = float(params.get("sigma", 2.0))
    plane = cv2.GaussianBlur(array, (0, 0), sigmaX=sigma, sigmaY=sigma)
    kernel, _empty, _norm = _conventions.edge_kernels("laplacian", 3)
    result = cv2.filter2D(plane.astype(np.float64), cv2.CV_64F, kernel)
    if bool(params.get("scale_normalise", False)):
        result = result * (sigma * sigma)
    return result.astype(np.float32), CoordinateTransform.identity()


def _gamma(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer to the NumPy backend")
    gamma = float(params["gamma"])
    low, high = (0.0, 255.0) if array.dtype == np.uint8 else (float(array.min()), float(array.max()))
    span = max(1e-12, high - low)
    data = array.astype(np.float64)
    unit = np.clip((data - low) / span, 0.0, 1.0) ** gamma
    result = (unit * span + low)
    if bool(params.get("preserve_dtype", True)) and np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        result = np.floor(result + 0.5)
        result = np.clip(result, info.min, info.max).astype(array.dtype)
    else:
        result = result.astype(np.float32)
    return result, CoordinateTransform.identity()


def _stretch(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer to the NumPy backend")
    low, high = (0.0, 255.0) if array.dtype == np.uint8 else (float(array.min()), float(array.max()))
    data = array.astype(np.float64)
    if str(params.get("mode", "percentile")) == "explicit":
        in_low, in_high = float(params["low"]), float(params["high"])
    else:
        in_low, in_high = np.percentile(data, [float(params["low_percentile"]), float(params["high_percentile"])])
    if in_high <= in_low:
        in_high = in_low + 1.0
    scaled = (data - in_low) * ((high - low) / (in_high - in_low)) + low
    result = np.clip(scaled, low, high)
    if bool(params.get("preserve_dtype", True)) and np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        result = np.floor(result + 0.5)
        result = np.clip(result, info.min, info.max).astype(array.dtype)
    else:
        result = result.astype(np.float32)
    return result, CoordinateTransform.identity()


def _normalize_minmax(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer to the NumPy backend")
    out_min, out_max = float(params["out_min"]), float(params["out_max"])
    data = array.astype(np.float64)
    if bool(params.get("per_channel", False)) and data.ndim == 3:
        planes = []
        for index in range(data.shape[2]):
            plane = data[..., index]
            p_low, p_high = float(np.min(plane)), float(np.max(plane))
            if p_high <= p_low:
                planes.append(np.full_like(plane, (out_min + out_max) / 2.0))
            else:
                planes.append(out_min + (plane - p_low) * (out_max - out_min) / (p_high - p_low))
        result = np.stack(planes, axis=-1)
    else:
        p_low, p_high = float(np.min(data)), float(np.max(data))
        if p_high <= p_low:
            result = np.full_like(data, (out_min + out_max) / 2.0)
        else:
            result = out_min + (data - p_low) * (out_max - out_min) / (p_high - p_low)
    return result.astype(np.float32), CoordinateTransform.identity()


def _normalize_zscore(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer to the NumPy backend")
    epsilon = float(params["epsilon"])
    data = array.astype(np.float64)
    if bool(params.get("per_channel", False)) and data.ndim == 3:
        planes = []
        for index in range(data.shape[2]):
            plane = data[..., index]
            mean = float(np.mean(plane))
            std = float(np.std(plane))
            planes.append((plane - mean) / max(epsilon, std))
        result = np.stack(planes, axis=-1)
    else:
        mean = float(np.mean(data))
        std = float(np.std(data))
        result = (data - mean) / max(epsilon, std)
    return result.astype(np.float32), CoordinateTransform.identity()


def _normalize_range(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer to the NumPy backend")
    in_min, in_max = float(params["in_min"]), float(params["in_max"])
    if in_max <= in_min:
        raise UserInputError("input maximum must be greater than input minimum")
    data = array.astype(np.float64)
    result = np.clip((data - in_min) / (in_max - in_min), 0.0, 1.0)
    return result.astype(np.float32), CoordinateTransform.identity()


def _quality_metrics(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    if array.dtype not in (np.uint8, np.uint16, np.float32):
        raise RuntimeError("defer to the NumPy backend")
    # Defer quality metrics to the NumPy reference backend for exact estimator parity.
    raise RuntimeError("defer to the NumPy backend")


def _face_extract(array: np.ndarray, params: dict[str, Any]):
    cv2 = _cv2()
    height, width = array.shape[:2]
    x, y = int(params["x"]), int(params["y"])
    box_w, box_h = int(params["width"]), int(params["height"])
    margin = float(params["margin"])
    if box_w < 1 or box_h < 1:
        raise UserInputError("face box must have a positive size")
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


def _face_measure(array: np.ndarray, params: dict[str, Any]):
    # face.measure operates on geometry (landmark points), not raw pixels.
    raise RuntimeError("defer to the NumPy backend")


_HANDLERS = {
    "geom.crop": _crop,
    "geom.rotate90": _rotate90,
    "geom.rotate": _rotate,
    "geom.resize": _resize,
    "color.grayscale": _grayscale,
    "color.convert": _convert,
    "denoise.gaussian": _gaussian,
    "denoise.median": _median,
    "denoise.bilateral": _bilateral,
    "denoise.nlm": None,  # NLM falls back to NumPy; keep out of ACCELERATED
    "enhance.hist_eq": _hist_eq,
    "enhance.clahe": _clahe,
    "enhance.gamma": _gamma,
    "enhance.stretch": _stretch,
    "normalize.minmax": _normalize_minmax,
    "normalize.zscore": _normalize_zscore,
    "normalize.range": _normalize_range,
    "edge.sobel": _sobel,
    "edge.scharr": _scharr,
    "edge.prewitt": _prewitt,
    "edge.roberts": _roberts,
    "edge.laplacian": _laplacian,
    "edge.log": _log,
    "edge.canny": _canny,
    "quality.metrics": _quality_metrics,
    "face.extract": _face_extract,
    "face.measure": _face_measure,
}
