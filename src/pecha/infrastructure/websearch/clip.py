"""CLIP-family ONNX embedders for the general-image web-search lane.

Two single-file ONNX graphs admitted as separate ML Studio cards
(``image_embedding`` / ``text_embedding``), following Pecha's
one-weight-file-per-card registry:

- image graph: pixels in (card ``input_width``/``input_height``, default
  224), pooled embedding out. Preprocessing is CLIP-standard: resize
  shortest side, centre crop, ``(px/255 - mean) / std`` with CLIP
  mean/std (overridable per embedder instance).
- text graph: ``input_ids`` (1, 77) in; pooled embedding out. Graphs
  that return per-token hidden states (1, 77, D) are pooled at the
  end-of-text position, matching the CLIP reference implementation.

Tokenisation uses a dependency-free BPE implementation over an HF
``tokenizer.json`` placed next to the text weights
(``weights/<model_id>/tokenizer.json``). No weights are bundled with
Pecha; the user admits exported CLIP ONNX files through ML/DL Studio.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pecha.domain.errors import UserInputError
from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime
from pecha.infrastructure.model_adapters.typed import embedding_from_array

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_SOT_ID = 49406
CLIP_EOT_ID = 49407
CLIP_CONTEXT_LEN = 77


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2-style byte->unicode table used by BPE vocabularies."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    return {byte: chr(code) for byte, code in zip(bs, cs, strict=True)}


_CLIP_PRETOKENIZE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d|[\w]+|[^\s\w]+", re.IGNORECASE
)


class ClipTokenizer:
    """Minimal CLIP BPE tokenizer over an HF ``tokenizer.json`` vocab."""

    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        *,
        sot_id: int = CLIP_SOT_ID,
        eot_id: int = CLIP_EOT_ID,
        context_len: int = CLIP_CONTEXT_LEN,
    ) -> None:
        self._vocab = dict(vocab)
        self._ranks = {pair: rank for rank, pair in enumerate(merges)}
        self._byte_encoder = _bytes_to_unicode()
        self.sot_id = int(sot_id)
        self.eot_id = int(eot_id)
        self.context_len = int(context_len)

    @classmethod
    def from_tokenizer_json(cls, path: Path) -> ClipTokenizer:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise UserInputError(f"Cannot read CLIP tokenizer.json at {path}: {exc}") from exc
        model = payload.get("model") if isinstance(payload, dict) else None
        if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
            raise UserInputError(f"{path} is not an HF BPE tokenizer.json (no model.vocab)")
        vocab = {str(token): int(idx) for token, idx in model["vocab"].items()}
        merges: list[tuple[str, str]] = []
        for entry in model.get("merges") or []:
            if isinstance(entry, str):
                parts = entry.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(entry, dict):
                pair = entry.get("pair")
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    merges.append((str(pair[0]), str(pair[1])))
        added = payload.get("added_tokens") or []
        sot_id, eot_id = CLIP_SOT_ID, CLIP_EOT_ID
        if isinstance(added, list):
            for token in added:
                if not isinstance(token, dict):
                    continue
                content = str(token.get("content") or "")
                if content in {"<|startoftext|>", "<|endoftext|>"} and token.get("id") is not None:
                    if "start" in content:
                        sot_id = int(token["id"])
                    else:
                        eot_id = int(token["id"])
        return cls(vocab, merges, sot_id=sot_id, eot_id=eot_id)

    def _bpe(self, word: str) -> list[str]:
        symbols = [self._byte_encoder[byte] for byte in word.encode("utf-8")]
        while len(symbols) > 1:
            best_rank: int | None = None
            best_index = -1
            for index in range(len(symbols) - 1):
                rank = self._ranks.get((symbols[index], symbols[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_index < 0:
                break
            merged = symbols[best_index] + symbols[best_index + 1]
            symbols = (
                symbols[:best_index] + [merged] + symbols[best_index + 2 :]
            )
        return symbols

    def encode(self, text: str) -> list[int]:
        """Encode to CLIP ids: [SOT] tokens [EOT] padded to context length."""
        pieces: list[str] = []
        for word in _CLIP_PRETOKENIZE.findall(text.lower()):
            pieces.extend(self._bpe(word))
        ids = [self._vocab.get(piece, 0) for piece in pieces]
        body = ids[: self.context_len - 2]
        encoded = [self.sot_id, *body, self.eot_id]
        encoded.extend([0] * (self.context_len - len(encoded)))
        return encoded[: self.context_len]

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [self.encode(text) for text in texts], dtype=np.int64
        )


def _normalise(vector: np.ndarray) -> np.ndarray:
    values = embedding_from_array(np.asarray(vector, dtype=np.float64).reshape(-1))
    array = np.asarray(values, dtype=np.float64)
    return array / float(np.linalg.norm(array))


def _is_nchw(runtime: OnnxRuntime, weight_path: Path) -> bool:
    try:
        shape = runtime.input_shape(weight_path)
    except Exception:  # noqa: BLE001 - unknown shapes default to CLIP NCHW
        return True
    if not shape or len(shape) != 4:
        return True
    is_nhwc = (
        isinstance(shape[3], int)
        and shape[3] in (1, 3, 4)
        and isinstance(shape[1], int)
        and shape[1] > 4
    )
    return not is_nhwc


def _resize_shortest_side(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    if min(height, width) == size:
        return image
    scale = size / float(min(height, width))
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    ys = np.clip((np.arange(new_h) + 0.5) * height / new_h, 0, height - 1).astype(int)
    xs = np.clip((np.arange(new_w) + 0.5) * width / new_w, 0, width - 1).astype(int)
    return image[ys[:, None], xs[None, :]]


def _centre_crop(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    y0 = max(0, (height - size) // 2)
    x0 = max(0, (width - size) // 2)
    return image[y0 : y0 + size, x0 : x0 + size]


class OnnxImageEmbedder:
    """CLIP-style image embedder over one admitted ONNX graph."""

    def __init__(
        self,
        weight_path: Path,
        card: Any,
        *,
        runtime: OnnxRuntime | None = None,
        mean: Sequence[float] = CLIP_MEAN,
        std: Sequence[float] = CLIP_STD,
    ) -> None:
        self.weight_path = Path(weight_path)
        self.card = card
        self.model_id = str(getattr(card, "model_id", "clip-image"))
        self.runtime = runtime or OnnxRuntime()
        card_mean = tuple(float(v) for v in (getattr(card, "mean", ()) or ()))
        if mean == CLIP_MEAN and len(card_mean) == 3 and any(card_mean):
            mean = card_mean
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        declared = int(getattr(card, "input_width", 0) or 0)
        self.input_size = declared or 224

    def embed(self, image: np.ndarray) -> np.ndarray:
        """Unit-normalised embedding for one decoded RGB image array."""
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        if array.ndim != 3 or array.shape[2] < 3:
            raise UserInputError("image embedder needs an HxWx3 (or greyscale) image")
        data = array[..., :3]
        if data.dtype.kind in "iu":
            data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
        else:
            data = data.astype(np.float32)
            if data.size and float(np.max(data)) > 1.5:
                data = data / 255.0
        if str(getattr(self.card, "colour_order", "RGB")) == "BGR":
            data = data[..., ::-1]
        size = self.input_size
        data = _centre_crop(_resize_shortest_side(data, size), size)
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        data = (data - mean) / std
        tensor = np.ascontiguousarray(data[None, ...])  # NHWC
        if _is_nchw(self.runtime, self.weight_path):
            tensor = np.ascontiguousarray(np.transpose(tensor, (0, 3, 1, 2)))
        input_name = self.runtime.input_names(self.weight_path)[0]
        result = self.runtime.run(self.weight_path, {input_name: tensor})
        if not result.outputs:
            raise UserInputError("image embedding model returned no outputs")
        output = np.asarray(next(iter(result.outputs.values())), dtype=np.float64)
        if output.ndim == 3:
            output = output[:, 0, :]
        return _normalise(output)


class OnnxTextEmbedder:
    """CLIP-style text embedder over one admitted ONNX graph + tokenizer."""

    def __init__(
        self,
        weight_path: Path,
        card: Any,
        tokenizer: ClipTokenizer,
        *,
        runtime: OnnxRuntime | None = None,
    ) -> None:
        self.weight_path = Path(weight_path)
        self.card = card
        self.model_id = str(getattr(card, "model_id", "clip-text"))
        self.tokenizer = tokenizer
        self.runtime = runtime or OnnxRuntime()

    def embed(self, text: str) -> np.ndarray:
        """Unit-normalised embedding for one text string."""
        ids = self.tokenizer.encode_batch([text])
        input_name = self.runtime.input_names(self.weight_path)[0]
        result = self.runtime.run(self.weight_path, {input_name: ids})
        if not result.outputs:
            raise UserInputError("text embedding model returned no outputs")
        output = np.asarray(next(iter(result.outputs.values())), dtype=np.float64)
        if output.ndim == 3:
            # Per-token hidden states: pool at the end-of-text position.
            eot_positions = np.argmax(ids == self.tokenizer.eot_id, axis=1)
            output = output[np.arange(output.shape[0]), eot_positions, :]
        return _normalise(output)


def _latest_admitted(models: Any, task: str) -> Any | None:
    admitted = [
        card
        for card in models.load_cards()
        if card.task == task and card.status == "admitted"
    ]
    if not admitted:
        return None
    return sorted(admitted, key=lambda c: str(getattr(c, "created_at", "") or ""))[-1]


def image_embedder_factory(models: Any, runtime: Any) -> Any:
    """Resolve the most recently admitted ``image_embedding`` card's embedder."""

    def _factory() -> OnnxImageEmbedder | None:
        card = _latest_admitted(models, "image_embedding")
        if card is None:
            return None
        try:
            _card, weight_path = models.require_usable(card.model_id)
        except Exception:  # noqa: BLE001 - unusable card: lane unavailable
            return None
        return OnnxImageEmbedder(weight_path, card, runtime=runtime)

    return _factory


def text_embedder_factory(models: Any, runtime: Any) -> Any:
    """Resolve the most recently admitted ``text_embedding`` card's embedder.

    ``tokenizer.json`` must sit beside the weights file
    (``weights/<model_id>/tokenizer.json`` in the model store).
    """

    def _factory() -> OnnxTextEmbedder | None:
        card = _latest_admitted(models, "text_embedding")
        if card is None:
            return None
        try:
            _card, weight_path = models.require_usable(card.model_id)
        except Exception:  # noqa: BLE001 - unusable card: lane unavailable
            return None
        tokenizer_path = weight_path.parent / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise UserInputError(
                f"CLIP text model {card.model_id} needs tokenizer.json beside its "
                f"weights ({tokenizer_path}); copy it there and retry."
            )
        tokenizer = ClipTokenizer.from_tokenizer_json(tokenizer_path)
        return OnnxTextEmbedder(weight_path, card, tokenizer, runtime=runtime)

    return _factory
