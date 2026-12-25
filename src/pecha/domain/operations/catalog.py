"""The Phase 2 operation catalogue (PCH-SRS-002 §6).

Specifications are declarative and backend-free. The default numeric
conventions are documented in :mod:`pecha.domain.operations.conventions`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from pecha.domain.artifacts import ArtifactInfo, ArtifactType, DtypePolicy, ExecClass
from pecha.domain.operations.spec import (
    OperationRegistry,
    OperationSpec,
    ParamKind,
    ParamSchema,
    ParamSpec,
    ResourceEstimate,
    ValidationResult,
)

Image = ArtifactType.IMAGE
Field = ArtifactType.FIELD
Mask = ArtifactType.MASK
Geometry = ArtifactType.GEOMETRY
Table = ArtifactType.TABLE


def p_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    label: str = "",
    description: str = "",
    unit: str = "",
    advanced: bool = False,
    visible_if: tuple[str, tuple[Any, ...]] | None = None,
) -> ParamSpec:
    return ParamSpec(
        name,
        ParamKind.FLOAT,
        float(default),
        label,
        description,
        minimum,
        maximum,
        unit=unit,
        advanced=advanced,
        visible_if=visible_if,
    )


def p_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    label: str = "",
    description: str = "",
    unit: str = "",
    advanced: bool = False,
    visible_if: tuple[str, tuple[Any, ...]] | None = None,
) -> ParamSpec:
    return ParamSpec(
        name,
        ParamKind.INT,
        int(default),
        label,
        description,
        minimum,
        maximum,
        unit=unit,
        advanced=advanced,
        visible_if=visible_if,
    )


def p_bool(
    name: str,
    default: bool,
    *,
    label: str = "",
    description: str = "",
    advanced: bool = False,
    visible_if: tuple[str, tuple[Any, ...]] | None = None,
) -> ParamSpec:
    return ParamSpec(
        name,
        ParamKind.BOOL,
        bool(default),
        label,
        description,
        advanced=advanced,
        visible_if=visible_if,
    )


def p_choice(
    name: str,
    default: str,
    choices: tuple[str, ...],
    *,
    label: str = "",
    description: str = "",
    advanced: bool = False,
    visible_if: tuple[str, tuple[Any, ...]] | None = None,
) -> ParamSpec:
    return ParamSpec(
        name,
        ParamKind.CHOICE,
        default,
        label,
        description,
        choices=choices,
        advanced=advanced,
        visible_if=visible_if,
    )


def schema(*params: ParamSpec) -> ParamSchema:
    return ParamSchema(tuple(params))


BORDER_CHOICES = ("reflect101", "reflect", "replicate", "constant")
INTERPOLATION_CHOICES = ("nearest", "bilinear", "bicubic", "lanczos", "area")
COLOUR_SPACES = ("rgb", "gray", "hsv", "lab", "ycbcr")


def _bytes_for(info: ArtifactInfo, channels: int = 0, factor: float = 4.0) -> int:
    return int(max(1, info.pixel_count) * max(1, channels or info.channels) * factor)


def _halo_gaussian(params: Mapping[str, Any]) -> int:
    sigma = max(float(params.get("sigma_x", 1.0)), float(params.get("sigma_y", params.get("sigma_x", 1.0))))
    return int(math.ceil(3.0 * sigma))


def _odd_kernel(param: str):
    def _check(info: ArtifactInfo, params: Mapping[str, Any]) -> ValidationResult:
        value = params.get(param)
        if value is None:
            return ValidationResult.valid()
        try:
            ivalue = int(value)
        except (TypeError, ValueError):
            return ValidationResult.valid()  # schema validation reports it
        if ivalue % 2 == 0:
            return ValidationResult.invalid(f"{param} must be odd")
        return ValidationResult.valid()
    return _check


def _halo_median(params: Mapping[str, Any]) -> int:
    return int(params.get("kernel", 3)) // 2


def _halo_bilateral(params: Mapping[str, Any]) -> int:
    return int(math.ceil(3.0 * float(params.get("sigma_space", 3.0))))


def _estimate_local(info: ArtifactInfo, params: Mapping[str, Any]) -> ResourceEstimate:
    return ResourceEstimate(_bytes_for(info, factor=8.0), "normal")


def _estimate_whole(info: ArtifactInfo, params: Mapping[str, Any]) -> ResourceEstimate:
    return ResourceEstimate(_bytes_for(info, factor=12.0), "whole")


def _estimate_nlm(info: ArtifactInfo, params: Mapping[str, Any]) -> ResourceEstimate:
    search = int(params.get("search", 21))
    return ResourceEstimate(_bytes_for(info, factor=4.0) + search * 4096, "slow")


def build_catalogue() -> OperationRegistry:
    registry = OperationRegistry()

    # ------------------------------------------------------------- geometry
    registry.register(
        OperationSpec(
            "geom.crop",
            "1.0.0",
            "geometry",
            "Crop",
            "Extract a rectangular region. The output maps to the source by translation.",
            ("cut", "region", "rectangle", "roi"),
            schema(
                p_int("x", 0, minimum=0, label="X"),
                p_int("y", 0, minimum=0, label="Y"),
                p_int("width", 100, minimum=1, label="Width", unit="px"),
                p_int("height", 100, minimum=1, label="Height", unit="px"),
            ),
            outputs=(Image,),
            exec_class=ExecClass.GEOMETRIC,
            max_megapixels=200.0,
        )
    )
    registry.register(
        OperationSpec(
            "geom.rotate90",
            "1.0.0",
            "geometry",
            "Rotate 90° steps",
            "Exact 90°, 180° or 270° permutation without interpolation.",
            ("turn", "quarter", "permutation"),
            schema(
                p_choice(
                    "turns",
                    "1",
                    ("1", "2", "3"),
                    label="Quarter turns clockwise",
                )
            ),
            outputs=(Image,),
            exec_class=ExecClass.GEOMETRIC,
            max_megapixels=200.0,
        )
    )
    registry.register(
        OperationSpec(
            "geom.rotate",
            "1.0.0",
            "geometry",
            "Rotate (arbitrary angle)",
            "Affine rotation with explicit interpolation, canvas and border modes.",
            ("angle", "affine", "straighten"),
            schema(
                p_float("angle", 0.0, minimum=-360.0, maximum=360.0, label="Angle", unit="°"),
                p_choice("interpolation", "bilinear", INTERPOLATION_CHOICES),
                p_choice("canvas", "expand", ("expand", "keep")),
                p_choice("border", "constant", BORDER_CHOICES),
                p_float("fill", 0.0, label="Border fill"),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.GEOMETRIC,
            max_megapixels=100.0,
            estimate_fn=_estimate_whole,
        )
    )
    registry.register(
        OperationSpec(
            "geom.resize",
            "1.0.0",
            "geometry",
            "Resize",
            "Resize by scale or exact dimensions. Auto uses area for reduction and bicubic for enlargement.",
            ("scale", "resample", "dimensions", "downscale"),
            schema(
                p_float("scale", 1.0, minimum=0.01, maximum=20.0, label="Scale", unit="×"),
                p_int("width", 0, minimum=0, label="Width (0 = from scale)", unit="px"),
                p_int("height", 0, minimum=0, label="Height (0 = from scale)", unit="px"),
                p_choice("interpolation", "auto", ("auto",) + INTERPOLATION_CHOICES),
                p_bool("preserve_aspect", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.GEOMETRIC,
            max_megapixels=100.0,
            estimate_fn=_estimate_whole,
        )
    )

    # --------------------------------------------------------------- colour
    registry.register(
        OperationSpec(
            "color.grayscale",
            "1.0.0",
            "color",
            "Grayscale",
            "Rec. 709 luminance by default (Pecha 1.0 convention); Rec. 601 selectable.",
            ("grey", "luminance", "desaturate", "mono"),
            schema(
                p_choice("standard", "rec709", ("rec709", "rec601")),
                p_choice("rounding", "half_up", ("half_up", "half_even")),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.POINTWISE,
            dtype_policy=DtypePolicy.PRESERVE,
        )
    )
    registry.register(
        OperationSpec(
            "color.convert",
            "1.0.0",
            "color",
            "Convert colour space",
            "RGB, grayscale, HSV, CIELAB (D65) and YCbCr conversions with explicit conventions.",
            ("hsv", "lab", "ycbcr", "rgb", "channel"),
            schema(
                p_choice("target", "hsv", COLOUR_SPACES),
                p_choice("standard", "bt601", ("bt601", "bt709")),
                p_choice("range", "full", ("full", "limited")),
                p_bool("preserve_dtype", False),
            ),
            outputs=(Image,),
            exec_class=ExecClass.POINTWISE,
            dtype_policy=DtypePolicy.FLOAT32,
        )
    )

    # ------------------------------------------------------------- denoise
    registry.register(
        OperationSpec(
            "denoise.gaussian",
            "1.0.0",
            "denoise",
            "Gaussian blur",
            "Separable Gaussian with sigma in pixels and an explicit border mode.",
            ("blur", "smooth", "gaussian"),
            schema(
                p_float("sigma_x", 1.0, minimum=0.0, maximum=100.0, label="Sigma X", unit="px"),
                p_float("sigma_y", 1.0, minimum=0.0, maximum=100.0, label="Sigma Y", unit="px"),
                p_choice("border", "reflect101", BORDER_CHOICES),
                p_float("constant", 0.0, label="Constant border value", visible_if=("border", ("constant",))),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.LOCAL,
            halo_fn=_halo_gaussian,
            estimate_fn=_estimate_local,
        )
    )
    registry.register(
        OperationSpec(
            "denoise.median",
            "1.0.0",
            "denoise",
            "Median filter",
            "Rank filter for impulse noise; kernel size must be odd.",
            ("impulse", "salt", "pepper", "rank"),
            schema(
                p_int("kernel", 3, minimum=3, maximum=15, label="Kernel", unit="px"),
                p_choice("border", "reflect101", BORDER_CHOICES),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.LOCAL,
            halo_fn=_halo_median,
            estimate_fn=_estimate_local,
            extra_validate=_odd_kernel("kernel"),
        )
    )
    registry.register(
        OperationSpec(
            "denoise.bilateral",
            "1.0.0",
            "denoise",
            "Bilateral filter",
            "Edge-preserving smoothing; sigma_color is a fraction of the value range.",
            ("edge preserving", "smooth", "bilateral"),
            schema(
                p_float("sigma_space", 3.0, minimum=0.1, maximum=50.0, label="Spatial sigma", unit="px"),
                p_float("sigma_color", 0.1, minimum=0.001, maximum=1.0, label="Colour sigma (range fraction)"),
                p_choice("border", "reflect101", BORDER_CHOICES),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.LOCAL,
            halo_fn=_halo_bilateral,
            estimate_fn=_estimate_local,
        )
    )
    registry.register(
        OperationSpec(
            "denoise.nlm",
            "1.0.0",
            "denoise",
            "Non-local means",
            "Patch-based denoising. Slow; limited to 24 MP by default.",
            ("nlm", "patch", "denoise"),
            schema(
                p_float("strength", 0.05, minimum=0.001, maximum=0.5, label="Strength (range fraction)"),
                p_int("patch", 7, minimum=3, maximum=11, label="Patch size"),
                p_int("search", 21, minimum=5, maximum=31, label="Search window"),
                p_choice("border", "reflect101", BORDER_CHOICES),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.LOCAL,
            max_megapixels=24.0,
            halo_fn=lambda params: int(params.get("search", 21)) // 2 + int(params.get("patch", 7)) // 2,
            estimate_fn=_estimate_nlm,
        )
    )

    # ----------------------------------------------------------- enhancement
    registry.register(
        OperationSpec(
            "enhance.hist_eq",
            "1.0.0",
            "enhance",
            "Histogram equalisation",
            "Two-pass CDF mapping; luminance mode by default for colour images.",
            ("equalise", "histogram", "contrast"),
            schema(
                p_choice("mode", "luminance", ("luminance", "per_channel")),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.TWO_PASS,
            estimate_fn=_estimate_whole,
        )
    )
    registry.register(
        OperationSpec(
            "enhance.clahe",
            "1.0.0",
            "enhance",
            "CLAHE",
            "Contrast-limited adaptive histogram equalisation with a tile grid.",
            ("adaptive", "local contrast", "clahe"),
            schema(
                p_float("clip_limit", 2.0, minimum=0.1, maximum=10.0, label="Clip limit"),
                p_int("grid", 8, minimum=2, maximum=16, label="Grid tiles"),
                p_choice("mode", "luminance", ("luminance", "per_channel")),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.WHOLE_IMAGE,
            max_megapixels=50.0,
            estimate_fn=_estimate_whole,
        )
    )
    registry.register(
        OperationSpec(
            "enhance.gamma",
            "1.0.0",
            "enhance",
            "Gamma",
            "Pointwise gamma through the normalised value range.",
            ("gamma", "transfer", "brightness"),
            schema(
                p_float("gamma", 1.0, minimum=0.01, maximum=10.0, label="Gamma"),
                p_choice("mode", "luminance", ("luminance", "per_channel")),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.POINTWISE,
        )
    )
    registry.register(
        OperationSpec(
            "enhance.stretch",
            "1.0.0",
            "enhance",
            "Contrast stretch",
            "Map an input interval — explicit or percentile-derived — onto the output range.",
            ("levels", "percentile", "contrast", "stretch"),
            schema(
                p_choice("mode", "percentile", ("explicit", "percentile")),
                p_float("low", 0.0, label="Low", visible_if=("mode", ("explicit",))),
                p_float("high", 255.0, label="High", visible_if=("mode", ("explicit",))),
                p_float("low_percentile", 1.0, minimum=0.0, maximum=49.0, label="Low percentile"),
                p_float("high_percentile", 99.0, minimum=51.0, maximum=100.0, label="High percentile"),
                p_bool("preserve_dtype", True),
            ),
            outputs=(Image,),
            exec_class=ExecClass.TWO_PASS,
            estimate_fn=_estimate_whole,
        )
    )

    # --------------------------------------------------------- normalisation
    registry.register(
        OperationSpec(
            "normalize.minmax",
            "1.0.0",
            "normalize",
            "Min–max normalisation",
            "Analytical normalisation to a declared output range; statistics are recorded.",
            ("normalise", "scale", "01", "range"),
            schema(
                p_float("out_min", 0.0, label="Output minimum"),
                p_float("out_max", 1.0, label="Output maximum"),
                p_bool("per_channel", False),
            ),
            outputs=(Image,),
            exec_class=ExecClass.TWO_PASS,
            dtype_policy=DtypePolicy.FLOAT32,
            estimate_fn=_estimate_whole,
        )
    )
    registry.register(
        OperationSpec(
            "normalize.zscore",
            "1.0.0",
            "normalize",
            "Z-score normalisation",
            "Subtract the mean and divide by the population standard deviation.",
            ("standardise", "zscore", "mean", "std"),
            schema(
                p_bool("per_channel", False),
                p_float("epsilon", 1e-12, minimum=0.0, label="Epsilon"),
            ),
            outputs=(Image,),
            exec_class=ExecClass.TWO_PASS,
            dtype_policy=DtypePolicy.FLOAT32,
            estimate_fn=_estimate_whole,
        )
    )
    registry.register(
        OperationSpec(
            "normalize.range",
            "1.0.0",
            "normalize",
            "Intensity range normalisation",
            "Clip to an intensity interval and rescale to [0, 1].",
            ("intensity", "clip", "range"),
            schema(
                p_float("in_min", 0.0, label="Input minimum"),
                p_float("in_max", 1.0, label="Input maximum"),
                p_bool("per_channel", False),
            ),
            outputs=(Image,),
            exec_class=ExecClass.TWO_PASS,
            dtype_policy=DtypePolicy.FLOAT32,
        )
    )

    # ---------------------------------------------------------------- edges
    edge_params = schema(
        p_int("ksize", 3, minimum=1, maximum=31, label="Kernel size"),
        p_choice("normalise", "per_pixel", ("per_pixel", "raw")),
        p_choice("border", "reflect101", BORDER_CHOICES),
        p_choice("magnitude", "l2", ("l2", "l1")),
        p_bool("direction", False, label="Also output direction"),
    )
    for op_id, name, keywords in (
        ("edge.sobel", "Sobel", ("gradient", "derivative", "sobel")),
        ("edge.scharr", "Scharr", ("gradient", "scharr")),
        ("edge.prewitt", "Prewitt", ("gradient", "prewitt")),
    ):
        registry.register(
            OperationSpec(
                op_id,
                "1.0.0",
                "edge",
                name,
                f"{name} gradient magnitude (float32 Field) with documented normalisation.",
                keywords,
                edge_params,
                outputs=(Field,),
                exec_class=ExecClass.LOCAL,
                dtype_policy=DtypePolicy.FLOAT32,
                max_megapixels=100.0,
                halo_fn=lambda params: int(params.get("ksize", 3)) // 2,
                estimate_fn=_estimate_local,
                extra_validate=_odd_kernel("ksize"),
            )
        )
    registry.register(
        OperationSpec(
            "edge.roberts",
            "1.0.0",
            "edge",
            "Roberts cross",
            "2×2 diagonal gradient operator.",
            ("gradient", "roberts", "diagonal"),
            schema(
                p_choice("normalise", "per_pixel", ("per_pixel", "raw")),
                p_choice("border", "reflect101", BORDER_CHOICES),
                p_choice("magnitude", "l2", ("l2", "l1")),
                p_bool("direction", False, label="Also output direction"),
            ),
            outputs=(Field,),
            exec_class=ExecClass.LOCAL,
            dtype_policy=DtypePolicy.FLOAT32,
            halo_fn=lambda _params: 1,
        )
    )
    registry.register(
        OperationSpec(
            "edge.laplacian",
            "1.0.0",
            "edge",
            "Laplacian",
            "Second derivative; float32 without saturation.",
            ("second derivative", "laplace"),
            schema(
                p_int("ksize", 3, minimum=1, maximum=31, label="Kernel size"),
                p_choice("border", "reflect101", BORDER_CHOICES),
            ),
            outputs=(Field,),
            exec_class=ExecClass.LOCAL,
            dtype_policy=DtypePolicy.FLOAT32,
            halo_fn=lambda params: int(params.get("ksize", 3)) // 2,
            extra_validate=_odd_kernel("ksize"),
        )
    )
    registry.register(
        OperationSpec(
            "edge.log",
            "1.0.0",
            "edge",
            "Laplacian of Gaussian",
            "Gaussian-smoothed Laplacian with optional scale normalisation.",
            ("log", "marr", "blob"),
            schema(
                p_float("sigma", 2.0, minimum=0.1, maximum=20.0, label="Sigma", unit="px"),
                p_bool("scale_normalise", False),
                p_choice("border", "reflect101", BORDER_CHOICES),
            ),
            outputs=(Field,),
            exec_class=ExecClass.LOCAL,
            dtype_policy=DtypePolicy.FLOAT32,
            halo_fn=lambda params: int(math.ceil(3.0 * float(params.get("sigma", 2.0)))) + 1,
        )
    )
    registry.register(
        OperationSpec(
            "edge.canny",
            "1.0.0",
            "edge",
            "Canny edges",
            "Whole-image Canny with range-normalised thresholds; outputs a Mask.",
            ("canny", "hysteresis", "edges", "mask"),
            schema(
                p_float("low", 0.1, minimum=0.0, maximum=1.0, label="Low threshold (range fraction)"),
                p_float("high", 0.3, minimum=0.0, maximum=1.0, label="High threshold (range fraction)"),
                p_int("aperture", 3, minimum=3, maximum=7, label="Aperture"),
                p_choice("norm", "l2", ("l2", "l1")),
            ),
            outputs=(Mask,),
            exec_class=ExecClass.WHOLE_IMAGE,
            dtype_policy=DtypePolicy.EXPLICIT,
            max_megapixels=50.0,
            estimate_fn=_estimate_whole,
        )
    )

    # -------------------------------------------------------------- quality
    registry.register(
        OperationSpec(
            "quality.metrics",
            "1.0.0",
            "quality",
            "Image quality metrics",
            "Noise sigma, sharpness, contrast, clipping and exposure with documented estimators.",
            ("noise", "sharpness", "contrast", "clipping", "exposure", "quality"),
            schema(p_bool("include_luminance", True)),
            outputs=(Table,),
            exec_class=ExecClass.TWO_PASS,
            max_megapixels=100.0,
            estimate_fn=_estimate_whole,
        )
    )

    # ------------------------------------------------------------- facial
    registry.register(
        OperationSpec(
            "face.extract",
            "1.0.0",
            "facial",
            "Extract face region",
            "Crop a face with margin and optional square geometry; the transform maps to the source.",
            ("face", "crop", "extraction"),
            schema(
                p_int("x", 0, minimum=0, label="X"),
                p_int("y", 0, minimum=0, label="Y"),
                p_int("width", 100, minimum=1, label="Width"),
                p_int("height", 100, minimum=1, label="Height"),
                p_float("margin", 0.0, minimum=0.0, maximum=1.0, label="Margin (fraction)"),
                p_bool("square", False),
            ),
            outputs=(Image,),
            exec_class=ExecClass.GEOMETRIC,
            max_megapixels=50.0,
        )
    )
    registry.register(
        OperationSpec(
            "face.measure",
            "1.0.0",
            "facial",
            "Facial geometry measurements",
            "Named 2D image-plane measurements from landmark records.",
            ("measure", "landmarks", "geometry", "ratios"),
            schema(
                p_choice(
                    "schema_id",
                    "pecha.lm5",
                    ("pecha.lm5", "ibug68", "dense468"),
                    description="Landmark schema id; must match the input geometry point count.",
                )
            ),
            inputs=(Geometry,),
            outputs=(Table,),
            exec_class=ExecClass.POINTWISE,
            max_megapixels=100.0,
        )
    )
    return registry
