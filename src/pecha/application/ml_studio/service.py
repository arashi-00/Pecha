"""ML/DL Studio: model governance, import and typed inference (§5.10)."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from pecha import __version__
from pecha.application.project_service import ProjectService
from pecha.domain.artifacts import Artifact, ArtifactType
from pecha.domain.entities import ImageAsset, utc_now_iso
from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.domain.facial.records import InferenceRun, new_run_id
from pecha.domain.facial.taxonomy import TASK_TAXONOMY
from pecha.domain.vision.taxonomy import VISION_TASKS, assert_any_task_allowed
from pecha.domain.models import ModelCard, ModelStatus, TypedOutput
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.ml_runtime.onnx_runtime import (
    OnnxRuntime,
    make_input_tensor,
    onnxruntime_available,
    runtime_version,
)
from pecha.infrastructure.model_adapters import typed
from pecha.infrastructure.model_storage.store import ModelStore
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.studio")


def _static_dim(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _is_nhwc(shape: list[Any] | None) -> bool:
    return bool(
        shape and len(shape) == 4
        and _static_dim(shape[3]) in (1, 3, 4)
        and (_static_dim(shape[1]) or 0) > 4
    )


def _effective_input_size(
    card: Any, probed_shape: list[Any] | None, image_shape: tuple[int, ...]
) -> tuple[int, int, int]:
    """Resolve (width, height, channels) for make_input_tensor.

    A static dimension declared by the model itself wins (it is the ground
    truth — the reported failure was a fixed 480×640 model fed 400×300),
    then the model card, then the source image size.
    """
    channels = height = width = None
    if probed_shape and len(probed_shape) == 4 and not _is_nhwc(probed_shape):
        channels = _static_dim(probed_shape[1])
        height = _static_dim(probed_shape[2])
        width = _static_dim(probed_shape[3])
    channels = channels or int(getattr(card, "input_channels", 0) or 0) or 3
    height = height or int(getattr(card, "input_height", 0) or 0) or int(image_shape[0])
    width = width or int(getattr(card, "input_width", 0) or 0) or int(image_shape[1])
    return width, height, channels


def _scale_outputs(
    task: str,
    outputs: dict[str, np.ndarray],
    eff_width: int,
    eff_height: int,
    orig_width: int,
    orig_height: int,
) -> dict[str, np.ndarray]:
    """Map pixel outputs from the model's input frame back to the image frame.

    A model fed a resized 640x480 tensor sees (and answers in) that frame; the
    stored artifact must use the original image's pixels. Normalised
    coordinates (all within 0..1) are scaled by the original size instead.
    """
    if (
        not outputs
        or eff_width <= 0
        or eff_height <= 0
        or orig_width <= 0
        or orig_height <= 0
        or (eff_width, eff_height) == (orig_width, orig_height)
    ):
        return outputs
    key = next(iter(outputs))
    array = np.array(outputs[key], dtype=np.float64, copy=True)
    if task == "face_detection":
        if array.ndim != 2 or array.shape[1] < 4:
            return outputs
        body = array[:, :4]
        finite = body[np.isfinite(body)]
        if finite.size and float(np.max(np.abs(finite))) <= 1.5:
            array[:, 0] *= orig_width
            array[:, 2] *= orig_width
            array[:, 1] *= orig_height
            array[:, 3] *= orig_height
        else:
            array[:, 0] *= orig_width / eff_width
            array[:, 2] *= orig_width / eff_width
            array[:, 1] *= orig_height / eff_height
            array[:, 3] *= orig_height / eff_height
    elif task == "face_landmarks":
        flat = array.reshape(-1, 2)
        finite = flat[np.isfinite(flat)]
        if finite.size and float(np.max(np.abs(finite))) <= 1.5:
            flat[:, 0] *= orig_width
            flat[:, 1] *= orig_height
        else:
            flat[:, 0] *= orig_width / eff_width
            flat[:, 1] *= orig_height / eff_height
        array = flat.reshape(np.shape(outputs[key]))
    else:
        return outputs
    scaled = dict(outputs)
    scaled[key] = array
    return scaled


def _nearest_resize_labels(labels: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = (np.arange(height) * labels.shape[0] / max(height, 1)).astype(np.intp)
    cols = (np.arange(width) * labels.shape[1] / max(width, 1)).astype(np.intp)
    return labels[rows[:, None], cols[None, :]]


DETECTION_SCORE_THRESHOLD = 0.7
DETECTION_IOU_THRESHOLD = 0.3
DETECTION_MAX_FACES = 1000


def _scores_from_output(array: np.ndarray) -> np.ndarray:
    """Turn a 1- or 2-column score head into one probability per detection."""
    data = np.asarray(array, dtype=np.float64)
    if data.ndim == 3:
        data = data[0]
    if data.size == 0:
        return np.zeros(0, dtype=np.float64)
    data = data.reshape(data.shape[0], -1)
    if data.shape[1] == 1:
        values = data[:, 0]
    else:
        # Some exporters ship softmax probabilities, others raw logits.
        finite = data[np.isfinite(data)]
        already_probabilities = bool(
            finite.size
            and float(finite.min()) >= 0.0
            and np.allclose(data.sum(axis=1), 1.0, atol=1e-3)
        )
        if not already_probabilities:
            shifted = data - data.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            data = exp / exp.sum(axis=1, keepdims=True)
        values = data[:, 1]
    finite = values[np.isfinite(values)]
    if finite.size and (float(finite.min()) < 0.0 or float(finite.max()) > 1.0):
        values = 1.0 / (1.0 + np.exp(-values))  # sigmoid logits
    return np.asarray(values, dtype=np.float64)


def _choose_detection_outputs(
    outputs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Pick the detection head(s) regardless of their order in the graph.

    Supports the two conventions Pecha can decode safely:
    * one combined array of ``(N, >=5)`` rows: x, y, w, h, score, …
    * separate ``(N, 4)`` box corners and ``(N, 1|2)`` score arrays
      (UltraFace/version-RFB style).
    """
    arrays: list[np.ndarray] = []
    for value in outputs.values():
        array = np.asarray(value)
        if array.ndim == 3:
            if array.shape[0] != 1:
                raise UserInputError(
                    f"Unexpected detection batch shape {array.shape}; Pecha runs one image at a time."
                )
            array = array[0]
        arrays.append(array)
    combined = [a for a in arrays if a.ndim == 2 and a.shape[1] >= 5]
    if combined:
        data = np.asarray(combined[0], dtype=np.float64)
        # Row layout: x, y, w, h, score, … (extra columns are ignored until a
        # model-family adapter claims them).
        return data[:, :4], _scores_from_output(data[:, 4:5]), "combined"
    boxes = [a for a in arrays if a.ndim == 2 and a.shape[1] == 4]
    scores = [a for a in arrays if a.ndim == 2 and a.shape[1] in (1, 2)]
    if boxes and scores:
        stacked_boxes = np.concatenate(boxes, axis=0)
        stacked_scores = np.concatenate([_scores_from_output(a) for a in scores], axis=0)
        if len(stacked_boxes) != len(stacked_scores):
            raise UserInputError(
                "The model's score and box outputs have different detection counts "
                f"({len(stacked_scores)} vs {len(stacked_boxes)}); it needs a model adapter."
            )
        return stacked_boxes.astype(np.float64), stacked_scores, "corners"
    if len(arrays) == 1 and arrays[0].ndim == 2 and arrays[0].shape[1] == 4:
        return np.asarray(arrays[0], dtype=np.float64), None, "boxes"
    shapes = ", ".join(str(a.shape) for a in arrays)
    raise UserInputError(
        "Unexpected detection output shape(s) "
        f"{shapes or 'none'}; expected (N, >=5) boxes or separate (N,4) boxes "
        "and (N,2) scores."
    )


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression over xywh boxes; returns kept indices."""
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    areas = np.clip(boxes[:, 2], 0, None) * np.clip(boxes[:, 3], 0, None)
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        if not rest.size:
            break
        inter_w = np.clip(np.minimum(x2[current], x2[rest]) - np.maximum(x1[current], x1[rest]), 0, None)
        inter_h = np.clip(np.minimum(y2[current], y2[rest]) - np.maximum(y1[current], y1[rest]), 0, None)
        inter = inter_w * inter_h
        union = areas[current] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.intp)


def _detection_boxes_px(
    boxes: np.ndarray,
    kind: str,
    eff_width: int,
    eff_height: int,
    orig_width: int,
    orig_height: int,
) -> np.ndarray:
    """Return pixel x, y, w, h boxes in the original image frame."""
    boxes = np.asarray(boxes, dtype=np.float64)
    finite = boxes[np.isfinite(boxes)]
    normalised = bool(finite.size and float(np.max(np.abs(finite))) <= 1.5)
    if kind == "corners":
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        if normalised:
            x1 = np.clip(x1, 0.0, 1.0) * orig_width
            x2 = np.clip(x2, 0.0, 1.0) * orig_width
            y1 = np.clip(y1, 0.0, 1.0) * orig_height
            y2 = np.clip(y2, 0.0, 1.0) * orig_height
        else:
            x1 = x1 * orig_width / eff_width
            x2 = x2 * orig_width / eff_width
            y1 = y1 * orig_height / eff_height
            y2 = y2 * orig_height / eff_height
        return np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    if normalised:
        boxes = boxes.copy()
        boxes[:, [0, 2]] *= orig_width
        boxes[:, [1, 3]] *= orig_height
        return boxes
    if eff_width <= 0 or eff_height <= 0:
        return boxes
    boxes = boxes.copy()
    boxes[:, [0, 2]] *= orig_width / eff_width
    boxes[:, [1, 3]] *= orig_height / eff_height
    return boxes


class StudioService(QObject):
    models_changed = Signal()
    inference_finished = Signal(str, object)  # run_id, Artifact
    inference_failed = Signal(str, str)
    status = Signal(str)

    def __init__(
        self,
        readers: ReaderRegistry,
        store: ProjectStore,
        project_service: ProjectService,
        models: ModelStore | None = None,
        runtime: OnnxRuntime | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.readers = readers
        self.store = store
        self.project_service = project_service
        self.models = models or ModelStore()
        self.runtime = runtime or OnnxRuntime()

    # ------------------------------------------------------------------ cards
    def runtime_status(self) -> dict[str, Any]:
        return {
            "onnxruntime": runtime_version(),
            "available": onnxruntime_available(),
            "tasks": [*TASK_TAXONOMY, *VISION_TASKS],
        }

    def cards(self) -> list[ModelCard]:
        return self.models.load_cards()

    def card(self, model_id: str) -> ModelCard:
        return self.models.load_card(model_id)

    def candidate_files(self, directory: Path) -> list[dict[str, Any]]:
        return self.models.scan_candidates(directory)

    def create_card(self, data: dict[str, Any]) -> ModelCard:
        card = ModelCard.from_dict(data)
        problems = card.validate()
        if problems:
            raise UserInputError("; ".join(problems))
        self.models.save_card(card)
        self.models_changed.emit()
        return card

    def import_model(self, source: Path, data: dict[str, Any]) -> ModelCard:
        data = dict(data)
        # Auto-fill fixed input dimensions from the .onnx file itself so
        # users never have to discover them from a runtime error.
        probed = None
        try:
            probed = self.runtime.input_shape(source)
        except Exception:
            probed = None
        if probed and len(probed) == 4 and not _is_nhwc(probed):
            if not data.get("input_width") and _static_dim(probed[3]):
                data["input_width"] = _static_dim(probed[3])
            if not data.get("input_height") and _static_dim(probed[2]):
                data["input_height"] = _static_dim(probed[2])
            if not data.get("input_channels") and _static_dim(probed[1]):
                data["input_channels"] = _static_dim(probed[1])
        card = self.create_card(data)
        try:
            self.models.import_weight(card, source)
        except Exception:
            self.models.delete_card(card.model_id)
            raise
        self.models_changed.emit()
        return card

    def approve_licence(
        self, record_id: str, *, licence: str, approved: bool = True, note: str = ""
    ) -> dict[str, Any]:
        if not licence:
            raise UserInputError("A licence identifier is required")
        record = {
            "record_id": record_id,
            "licence": licence,
            "approved": bool(approved),
            "approved_by": "local-user",
            "approved_at": utc_now_iso(),
            "note": note,
        }
        self.models.save_licence_record(record)
        self.models_changed.emit()
        return record

    def admit(self, model_id: str) -> ModelCard:
        card = self.models.admit(self.models.load_card(model_id))
        self.models_changed.emit()
        return card

    def problems(self, model_id: str) -> list[str]:
        return self.models.problems(self.models.load_card(model_id))

    def remove(self, model_id: str) -> bool:
        removed = self.models.delete_model(model_id)
        self.models_changed.emit()
        return removed

    def disk_usage(self) -> int:
        return self.models.disk_usage()

    # --------------------------------------------------------------- inference
    def infer(self, asset: ImageAsset, model_id: str) -> tuple[str, Artifact]:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        card, weight_path = self.models.require_usable(model_id)
        task = assert_any_task_allowed(card.task)
        if task in {"face_landmarks", "face_parsing", "face_embedding"} and not project.facial_settings.get("enabled"):
            raise UserInputError(
                "This facial model needs explicit project consent; enable facial analysis first"
            )
        typed.validate_output_schema(task, card.output_schema)
        data = self.readers.read(self.project_service.asset_path(asset))
        array = data.array
        run_id = new_run_id()
        started_at = utc_now_iso()
        started = time.perf_counter()
        probed_shape = None
        try:
            probed_shape = self.runtime.input_shape(weight_path)
        except Exception:
            probed_shape = None
        eff_width = eff_height = 0
        _lm5: Any = None
        _emb_pixel_mean: Any = None
        _emb_pixel_scale: float | None = None
        _embedding_vector: np.ndarray | None = None
        try:
            if task == "face_embedding":
                # Recognition models (ArcFace) consume an aligned 112x112 face
                # crop, not the whole image. Delegate to the gallery embedder
                # so preprocessing (card mean/scale, colour order, NHWC/NCHW
                # layout, L2 normalisation) is identical to enrolment/matching.
                # The embedding is returned in-memory only; it is persisted
                # solely via the encrypted biometric gallery (Facial panel).
                # The artifact stores metadata, never the vector.
                from pecha.infrastructure.biometric.embedder import embedder_from_card
                from pecha.infrastructure.facial.baseline import derive_lm5

                _lm5 = None
                for _face in project.faces:
                    if _face.asset_id != asset.asset_id:
                        continue
                    _record = project.landmarks_for(_face.face_id)
                    if _record is not None and len(_record.points) >= 5:
                        from pecha.domain.facial.schemas import (
                            DEFAULT_LANDMARK_SCHEMAS as _SCHEMAS,
                            canonical_points as _canonical,
                        )

                        _schema = _SCHEMAS.get(_record.schema_id)
                        if _schema is not None:
                            _lm5 = [[float(x), float(y)] for x, y in _canonical(_schema, _record.points)]
                    elif _face.effective_box is not None:
                        _lm5 = derive_lm5(_face.effective_box)
                    break
                if _lm5 is None:
                    # No detected face: assume the image itself is a face crop.
                    _lm5 = derive_lm5((0.0, 0.0, float(array.shape[1]), float(array.shape[0])))
                _embedder = embedder_from_card(card, weight_path, runtime=self.runtime)
                _embedding_vector = _embedder.embed(array, _lm5)
                _emb_pixel_mean = list(_embedder.pixel_mean)
                _emb_pixel_scale = float(_embedder.pixel_scale)
                tensor = None  # embedder already ran the model
                eff_width = eff_height = 112
            elif _is_nhwc(probed_shape):
                raise UserInputError(
                    "This model expects NHWC input, but Pecha feeds NCHW tensors; "
                    "it needs a layout adapter before it can run here."
                )
            else:
                eff_width, eff_height, eff_channels = _effective_input_size(card, probed_shape, array.shape)
                tensor = make_input_tensor(
                    array,
                    width=eff_width,
                    height=eff_height,
                    channels=eff_channels,
                    mean=card.mean,
                    scale=card.scale,
                    colour_order=card.colour_order,
                )
            if _embedding_vector is not None:
                from pecha.infrastructure.ml_runtime.onnx_runtime import SessionResult

                result = SessionResult(
                    outputs={"embedding": np.asarray(_embedding_vector, dtype=np.float64)[None, :]},
                    providers=("CPUExecutionProvider",),
                    duration_ms=0.0,
                )
            else:
                input_name = self.runtime.input_names(weight_path)[0]
                result = self.runtime.run(weight_path, {input_name: tensor})
            orig_height, orig_width = int(asset.height or array.shape[0]), int(asset.width or array.shape[1])
            outputs = (
                result.outputs
                if task == "face_detection"
                else _scale_outputs(
                    task, result.outputs, eff_width, eff_height, orig_width, orig_height
                )
            )
            if task == "face_embedding" and _lm5 is not None:
                # Carry the alignment landmarks (not the vector) into the
                # typed result so the artifact payload can draw *which* face
                # was embedded in the Results composite preview.
                outputs = {**outputs, "__alignment_points__": np.asarray(_lm5, dtype=np.float64)}
            artifact, payload = self._typed_result(
                card, task, asset, outputs,
                eff_width=eff_width, eff_height=eff_height,
            )
        except Exception as exc:
            message = str(exc)
            if "invalid dimensions" in message.casefold() or "INVALID_ARGUMENT" in message:
                hint = (
                    f" Hint: this model expects a fixed input of "
                    f"{eff_width}×{eff_height} (auto-detected from the .onnx file); "
                    f"if the error persists, re-import the model so its card "
                    f"records the correct input size."
                )
                message += hint
            project.add_inference_run(
                InferenceRun(
                    run_id=run_id,
                    asset_id=asset.asset_id,
                    image_checksum=asset.checksum,
                    model_id=card.model_id,
                    model_checksum=card.checksum,
                    task=task,
                    runtime=card.runtime,
                    started_at=started_at,
                    completed_at=utc_now_iso(),
                    status="failed",
                    error=message,
                )
            )
            self.project_service.mark_dirty()
            self.inference_failed.emit(run_id, message)
            if message != str(exc):
                raise UserInputError(message) from exc
            raise
        duration_ms = (time.perf_counter() - started) * 1000.0
        run = InferenceRun(
            run_id=run_id,
            asset_id=asset.asset_id,
            image_checksum=asset.checksum,
            model_id=card.model_id,
            model_checksum=card.checksum,
            task=task,
            runtime=card.runtime,
            provider=result.providers[0] if result.providers else "cpu",
            threads=self.runtime.threads,
            parameters={
                "input_size": [eff_width, eff_height],
                "colour_order": card.colour_order,
                # Embedding runs record the embedder's actual preprocessing,
                # not the (unused) whole-image card mean/scale.
                "mean": _emb_pixel_mean if _emb_pixel_mean is not None else list(card.mean),
                "scale": _emb_pixel_scale if _emb_pixel_scale is not None else card.scale,
            },
            input_conversions=(
                [{"name": "arcface_align_112", "pixel_mean": _emb_pixel_mean,
                  "pixel_scale": _emb_pixel_scale}]
                if _emb_pixel_mean is not None else [
                    {"name": "float32", "scale": 1.0 / 255.0},
                    {"name": "mean_scale", "mean": list(card.mean), "scale": card.scale},
                ]
            ),
            timings={"preprocess_ms": 0.0, "inference_ms": result.duration_ms, "total_ms": duration_ms},
            outputs={"output_schema": card.output_schema, "artifact_id": artifact.artifact_id},
            started_at=started_at,
            completed_at=utc_now_iso(),
        )
        project.add_inference_run(run)
        project.add_model_ref(card.model_id, card.checksum)
        project.add_artifact(artifact)
        self.project_service.mark_dirty()
        try:
            self.project_service.save()
        except Exception as exc:  # pragma: no cover
            log.warning("Could not commit inference result: %s", exc)
        self.inference_finished.emit(run_id, artifact)
        self.status.emit(f"{card.name} finished in {duration_ms:.0f} ms")
        return run_id, artifact

    def _typed_result(
        self,
        card: ModelCard,
        task: str,
        asset: ImageAsset,
        outputs: dict[str, np.ndarray],
        *,
        eff_width: int = 0,
        eff_height: int = 0,
    ) -> tuple[Artifact, TypedOutput]:
        if not outputs:
            raise UserInputError("The model returned no outputs")
        first = next(iter(outputs.values()))
        store = self.store.artifact_store()
        metadata = {
            "label": card.name,
            "task": task,
            "model_id": card.model_id,
            "model_checksum": card.checksum,
            "output_schema": card.output_schema,
            "coordinate_convention": "pecha.corner.v1",
            "software_version": __version__,
        }
        if task == "face_detection":
            boxes, scores, kind = _choose_detection_outputs(outputs)
            boxes = _detection_boxes_px(
                boxes, kind, eff_width, eff_height,
                int(asset.width or eff_width), int(asset.height or eff_height),
            )
            usable = (
                np.isfinite(boxes).all(axis=1)
                & (boxes[:, 2] > 0)
                & (boxes[:, 3] > 0)
            )
            boxes = boxes[usable]
            if scores is not None:
                scores = np.asarray(scores)[usable]
                valid = np.isfinite(scores) & (scores >= DETECTION_SCORE_THRESHOLD)
                boxes, scores = boxes[valid], scores[valid]
                if len(scores) > DETECTION_MAX_FACES:
                    top = np.argsort(-scores)[:DETECTION_MAX_FACES]
                    boxes, scores = boxes[top], scores[top]
                keep = _nms(boxes, scores, DETECTION_IOU_THRESHOLD)
                boxes, scores = boxes[keep], scores[keep]
            payload = typed.faces_from_boxes(boxes, scores)
            artifact = Artifact(
                artifact_id="",
                artifact_type=ArtifactType.GEOMETRY.value,
                content_hash="",
                source_asset_id=asset.asset_id,
                produced_by=f"{card.model_id}@{card.version}",
                metadata=metadata,
            )
            store.write(artifact, geometry={"faces": payload})
            return artifact, TypedOutput(task, card.output_schema, {"faces": payload})
        if task == "face_embedding":
            vector = typed.embedding_from_array(first)
            # Metadata-only artifact: the vector itself is a biometric
            # template and must not land in plaintext artifacts/exports.
            artifact = Artifact(
                artifact_id="",
                artifact_type=ArtifactType.MODEL_OUTPUT.value,
                content_hash="",
                source_asset_id=asset.asset_id,
                produced_by=f"{card.model_id}@{card.version}",
                metadata={
                    **metadata,
                    "embedding_dim": len(vector),
                    "sensitive": True,
                    "vector_storage": "encrypted_gallery_only",
                },
            )
            alignment = outputs.get("__alignment_points__")
            _vec = np.asarray(vector, dtype=np.float64)
            payload_dict: dict[str, Any] = {
                "embedding_dim": len(vector),
                "model_id": card.model_id,
                # Numbers shown in Results are a short preview + stats only;
                # the full vector is never persisted outside the gallery.
                "embedding_preview": [round(float(v), 6) for v in _vec[:16]],
                "embedding_stats": {
                    "min": round(float(_vec.min()), 6) if _vec.size else 0.0,
                    "max": round(float(_vec.max()), 6) if _vec.size else 0.0,
                    "mean": round(float(_vec.mean()), 6) if _vec.size else 0.0,
                    "norm": round(float(np.linalg.norm(_vec)), 6) if _vec.size else 0.0,
                },
            }
            if alignment is not None:
                payload_dict["points"] = [
                    [float(point[0]), float(point[1])] for point in np.asarray(alignment)
                ]
                payload_dict["points_role"] = "alignment_landmarks"
                payload_dict["schema_id"] = "pecha.lm5"
            store.write(artifact, payload=payload_dict)
            typed_payload: dict[str, Any] = {
                "embedding": vector,
                "embedding_dim": len(vector),
            }
            if "points" in payload_dict:
                typed_payload["points"] = payload_dict["points"]
            return artifact, TypedOutput(
                task,
                card.output_schema,
                typed_payload,
            )
        if task == "face_landmarks":
            schema_id = card.output_schema[: -len(typed.LANDMARKS_SCHEMA_SUFFIX)]
            points = typed.landmarks_from_array(first, schema_id=schema_id)
            artifact = Artifact(
                artifact_id="",
                artifact_type=ArtifactType.GEOMETRY.value,
                content_hash="",
                source_asset_id=asset.asset_id,
                produced_by=f"{card.model_id}@{card.version}",
                metadata={**metadata, "schema_id": schema_id},
            )
            store.write(artifact, geometry={"schema_id": schema_id, "points": points})
            return artifact, TypedOutput(task, card.output_schema, {"points": points})
        # face_parsing
        from pecha.domain.facial.taxonomy import DEFAULT_TAXONOMY

        label_map = typed.label_map_from_logits(first, label_count=len(DEFAULT_TAXONOMY.labels))
        if asset.width and asset.height and label_map.shape != (asset.height, asset.width):
            label_map = _nearest_resize_labels(label_map, asset.height, asset.width)
        artifact = Artifact(
            artifact_id="",
            artifact_type=ArtifactType.MASK.value,
            content_hash="",
            source_asset_id=asset.asset_id,
            produced_by=f"{card.model_id}@{card.version}",
            label_legend=DEFAULT_TAXONOMY.legend(),
            metadata={**metadata, "taxonomy_id": DEFAULT_TAXONOMY.taxonomy_id},
        )
        store.write(artifact, array=label_map)
        return artifact, TypedOutput(
            task, card.output_schema, {"label_count": len(DEFAULT_TAXONOMY.labels)},
            taxonomy_id=DEFAULT_TAXONOMY.taxonomy_id,
        )

    def runs_for(self, asset_id: str | None = None) -> list[dict[str, Any]]:
        project = self.project_service.project
        if project is None:
            return []
        runs = project.inference_runs
        if asset_id:
            runs = [run for run in runs if run.asset_id == asset_id]
        return [run.to_dict() for run in runs]
