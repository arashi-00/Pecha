"""ArcFace-family face embedder over admitted ONNX recognition models.

A typical ArcFace export (e.g. ``Models/arcface.onnx`` when you place one there) is an NHWC model: input
``(*, 112, 112, 3)`` float, output ``(*, 512)``. Preprocessing follows the
InsightFace convention ``(pixel - 127.5) / 127.5``; a model card may override
``pixel_mean``/``pixel_scale`` when its output schema declares a different
convention. Embeddings are L2-normalised so cosine similarity is a dot
product. This module never persists vectors — the gallery store owns that.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pecha.domain.errors import UserInputError
from pecha.infrastructure.biometric.alignment import align_face
from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime


class ArcFaceEmbedder:
    """Produces unit-norm face embeddings from an admitted recognition model."""

    def __init__(
        self,
        weight_path: Path,
        *,
        model_id: str = "arcface",
        model_checksum: str = "",
        runtime: OnnxRuntime | None = None,
        pixel_mean: float | Sequence[float] = 127.5,
        pixel_scale: float = 1.0 / 127.5,
        colour_order: str = "RGB",
    ) -> None:
        self.weight_path = Path(weight_path)
        self.model_id = model_id
        self.model_checksum = model_checksum
        self.runtime = runtime or OnnxRuntime()
        if isinstance(pixel_mean, (list, tuple)):
            values = [float(v) for v in pixel_mean]
            self.pixel_mean: tuple[float, ...] = tuple((values + [values[-1]] * 3)[:3]) if values else (127.5,) * 3
        else:
            self.pixel_mean = (float(pixel_mean),) * 3
        self.pixel_scale = float(pixel_scale)
        self.colour_order = colour_order

    def _is_nchw(self) -> bool:
        """True when the model's probed input is channels-first.

        The bundled ArcFace export is NHWC ``(*,112,112,3)``; some exports
        declare ``(1,3,112,112)`` instead. Probing distinguishes them:
        NCHW has a static channel dim (1/3/4) at index 1, NHWC has the
        spatial size there. Unknown shapes default to NHWC (bundled model).
        """
        try:
            shape = self.runtime.input_shape(self.weight_path)
        except Exception:  # noqa: BLE001 - fall back to NHWC convention
            return False
        if not shape or len(shape) != 4:
            return False
        dim1 = shape[1]
        return isinstance(dim1, int) and dim1 in (1, 3, 4)

    def embed(
        self, image: np.ndarray, lm5_points: Sequence[Sequence[float]]
    ) -> np.ndarray:
        """Embed one face: align by landmarks, run the model, L2-normalise."""
        aligned = align_face(image, lm5_points)
        if self.colour_order == "BGR":
            aligned = aligned[..., ::-1]
        tensor = ((aligned - np.asarray(self.pixel_mean, dtype=np.float32)) * self.pixel_scale).astype(np.float32)
        tensor = np.ascontiguousarray(tensor[None, ...])  # batch of 1, NHWC
        if self._is_nchw():
            tensor = np.ascontiguousarray(np.transpose(tensor, (0, 3, 1, 2)))
        input_name = self.runtime.input_names(self.weight_path)[0]
        result = self.runtime.run(self.weight_path, {input_name: tensor})
        if not result.outputs:
            raise UserInputError("recognition model returned no outputs")
        vector = np.asarray(next(iter(result.outputs.values())), dtype=np.float64).reshape(-1)
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise UserInputError("recognition model returned a non-finite embedding")
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            raise UserInputError("recognition model returned a zero embedding")
        return (vector / norm).astype(np.float64)

    def embed_image(self, image: np.ndarray, lm5_points: Sequence[Sequence[float]]) -> list[float]:
        return [float(v) for v in self.embed(image, lm5_points)]


def embedder_from_card(card: Any, weight_path: Path, runtime: OnnxRuntime | None = None) -> ArcFaceEmbedder:
    """Build an embedder honouring a model card's declared preprocessing.

    Cards that leave ``mean`` at zero / ``scale`` at 1.0 keep the InsightFace
    ArcFace convention (127.5), matching the bundled ``arcface.onnx``.
    """
    mean = tuple(float(v) for v in getattr(card, "mean", (0.0, 0.0, 0.0)))
    scale = float(getattr(card, "scale", 1.0) or 1.0)
    if mean and (any(mean) or scale != 1.0):
        # Honour the card exactly (including zero-mean conventions such as
        # (pixel - 0) * (1/255) and per-channel means) instead of silently
        # falling back to the InsightFace convention.
        pixel_mean: float | Sequence[float] = mean
        pixel_scale = scale
    else:
        pixel_mean = 127.5
        pixel_scale = 1.0 / 127.5
    return ArcFaceEmbedder(
        weight_path,
        model_id=str(getattr(card, "model_id", "arcface")),
        model_checksum=str(getattr(card, "checksum", "")),
        runtime=runtime,
        pixel_mean=pixel_mean,
        pixel_scale=pixel_scale,
        colour_order=str(getattr(card, "colour_order", "RGB") or "RGB"),
    )
