"""ONNX landmark provider for biometric alignment.

Recognition quality depends on alignment landmarks being *measured*, not
guessed from a detector box. This provider runs an admitted
``face_landmarks`` ONNX model on a square crop around a detected box and
returns canonical 5-point landmarks in full-image coordinates. Both NHWC
and NCHW model inputs are supported (layout probed from the model file).
When no landmarks model is admitted, callers fall back to baseline
box-proportional points and record that provenance explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pecha.domain.errors import UserInputError
from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS, canonical_points
from pecha.infrastructure.model_adapters.typed import LANDMARKS_SCHEMA_SUFFIX, landmarks_from_array
from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime


class OnnxLandmarkProvider:
    """Canonical lm5 landmarks for one detected box via an ONNX model."""

    def __init__(self, weight_path: Path, card: Any, runtime: OnnxRuntime | None = None) -> None:
        self.weight_path = Path(weight_path)
        self.card = card
        self.runtime = runtime or OnnxRuntime()
        self.model_id = str(getattr(card, "model_id", "landmarks"))
        schema_id = str(getattr(card, "output_schema", "") or "")
        if schema_id.endswith(LANDMARKS_SCHEMA_SUFFIX):
            schema_id = schema_id[: -len(LANDMARKS_SCHEMA_SUFFIX)]
        self.schema_id = schema_id
        if DEFAULT_LANDMARK_SCHEMAS.get(self.schema_id) is None:
            raise UserInputError(
                f"Landmarks model card declares unknown schema {self.schema_id!r}"
            )
        self.source = f"onnx.landmarks:{self.model_id}"

    def _layout_and_size(self) -> tuple[bool, int, int, int]:
        """(is_nchw, width, height, channels) from probed shape/card."""
        shape = None
        try:
            shape = self.runtime.input_shape(self.weight_path)
        except Exception:  # noqa: BLE001
            shape = None
        channels = int(getattr(self.card, "input_channels", 0) or 3)
        width = int(getattr(self.card, "input_width", 0) or 0)
        height = int(getattr(self.card, "input_height", 0) or 0)
        is_nchw = False
        if shape and len(shape) == 4:
            dims = [d if isinstance(d, int) else 0 for d in shape]
            if dims[3] in (1, 3, 4) and dims[1] > 4:
                is_nchw = False
                width = width or dims[2]
                height = height or dims[1]
                channels = channels or dims[3]
            elif dims[1] in (1, 3, 4):
                is_nchw = True
                width = width or dims[3]
                height = height or dims[2]
                channels = channels or dims[1]
        return is_nchw, width or 256, height or 256, channels or 3

    def landmarks_for_box(
        self, image: np.ndarray, box: Sequence[float]
    ) -> list[list[float]]:
        """Canonical 5 points (image coordinates) for the face in ``box``."""
        arr = np.asarray(image)
        img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
        x, y, w, h = (float(v) for v in box[:4])
        side = max(w, h) * 1.3
        cx, cy = x + w / 2.0, y + h / 2.0
        x0 = int(max(0, np.floor(cx - side / 2.0)))
        y0 = int(max(0, np.floor(cy - side / 2.0)))
        x1 = int(min(img_w, np.ceil(cx + side / 2.0)))
        y1 = int(min(img_h, np.ceil(cy + side / 2.0)))
        if x1 <= x0 or y1 <= y0:
            raise UserInputError("face box lies outside the image")
        crop = arr[y0:y1, x0:x1]
        crop_h, crop_w = crop.shape[:2]

        is_nchw, eff_w, eff_h, channels = self._layout_and_size()
        data = crop
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        if data.dtype.kind in "iu":
            data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
        else:
            data = data.astype(np.float32)
        if data.shape[2] > channels:
            data = data[..., :channels]
        elif data.shape[2] < channels:
            data = np.repeat(data[..., :1], channels, axis=2)
        if (crop_h, crop_w) != (eff_h, eff_w):
            ys = np.clip((np.arange(eff_h) + 0.5) * crop_h / eff_h, 0, crop_h - 1)
            xs = np.clip((np.arange(eff_w) + 0.5) * crop_w / eff_w, 0, crop_w - 1)
            data = data[ys.astype(int)[:, None], xs.astype(int)[None, :]]
        mean = np.asarray(tuple(getattr(self.card, "mean", (0.0, 0.0, 0.0)))[:channels], dtype=np.float32)
        data = (data - mean) * float(getattr(self.card, "scale", 1.0) or 1.0)
        if str(getattr(self.card, "colour_order", "RGB")) == "BGR":
            data = data[..., ::-1]
        tensor = np.ascontiguousarray(data[None, ...])  # NHWC
        if is_nchw:
            tensor = np.ascontiguousarray(np.transpose(tensor, (0, 3, 1, 2)))
        input_name = self.runtime.input_names(self.weight_path)[0]
        result = self.runtime.run(self.weight_path, {input_name: tensor})
        if not result.outputs:
            raise UserInputError("landmarks model returned no outputs")
        first = next(iter(result.outputs.values()))
        raw = landmarks_from_array(np.asarray(first), schema_id=self.schema_id)
        points = np.asarray(raw, dtype=np.float64)
        finite = points[np.isfinite(points)]
        if finite.size and float(np.max(np.abs(finite))) <= 1.5:
            mapped = points.copy()
            mapped[:, 0] = mapped[:, 0] * crop_w + x0
            mapped[:, 1] = mapped[:, 1] * crop_h + y0
        else:
            mapped = points.copy()
            mapped[:, 0] = mapped[:, 0] * crop_w / eff_w + x0
            mapped[:, 1] = mapped[:, 1] * crop_h / eff_h + y0
        schema = DEFAULT_LANDMARK_SCHEMAS.require(self.schema_id)
        lm5 = canonical_points(schema, mapped.tolist())
        return [[float(px), float(py)] for px, py in lm5]


def landmarks_provider_factory(models: Any, runtime: Any) -> Any:
    """Resolve the most recently created admitted face_landmarks card.

    Returns None when no landmarks model is admitted (callers then fall
    back to baseline box points and record that provenance).
    """

    def _factory() -> OnnxLandmarkProvider | None:
        admitted = [
            card
            for card in models.load_cards()
            if card.task == "face_landmarks" and card.status == "admitted"
            and card.model_id != "pecha.baseline.geometry"
        ]
        if not admitted:
            return None
        card = sorted(admitted, key=lambda c: str(getattr(c, "created_at", "") or ""))[-1]
        try:
            _card, weight_path = models.require_usable(card.model_id)
        except Exception:  # noqa: BLE001 - unusable card: fall back to baseline
            return None
        return OnnxLandmarkProvider(weight_path, card, runtime=runtime)

    return _factory
