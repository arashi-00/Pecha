"""General-image (CLIP) lane: taxonomy, tokenizer, embedders, ranking."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pecha.application.websearch.images import ImageSearchPipeline
from pecha.domain.errors import UserInputError
from pecha.domain.facial.taxonomy import assert_task_allowed
from pecha.domain.models import ModelCard
from pecha.domain.vision.taxonomy import assert_any_task_allowed, assert_vision_task_allowed
from pecha.infrastructure.model_adapters.typed import validate_output_schema
from pecha.infrastructure.websearch.client import WebImageResult
from pecha.infrastructure.websearch.clip import (
    ClipTokenizer,
    OnnxImageEmbedder,
    OnnxTextEmbedder,
)

# ---------------------------------------------------------------- taxonomy


def test_vision_taxonomy_allows_embeddings_only() -> None:
    assert assert_vision_task_allowed("image_embedding") == "image_embedding"
    assert assert_vision_task_allowed("Text-Embedding") == "text_embedding"
    assert assert_any_task_allowed("face_embedding") == "face_embedding"
    assert assert_any_task_allowed("image_embedding") == "image_embedding"
    assert assert_task_allowed("face_detection") == "face_detection"
    with pytest.raises(UserInputError):
        assert_vision_task_allowed("age_embedding")
    with pytest.raises(UserInputError):
        assert_any_task_allowed("object_tracking")


def test_vision_output_schemas() -> None:
    validate_output_schema("image_embedding", "pecha.image.embedding.v1")
    validate_output_schema("text_embedding", "pecha.text.embedding.v1")
    with pytest.raises(UserInputError, match="must use"):
        validate_output_schema("image_embedding", "pecha.face.embedding.v1")


def test_model_card_accepts_vision_task() -> None:
    card = ModelCard(
        model_id="clip-vitb32-image",
        name="CLIP ViT-B/32 image",
        version="1.0.0",
        task="image_embedding",
        output_schema="pecha.image.embedding.v1",
        checksum="sha256:" + "a" * 64,
        licence="MIT",
        licence_record="record-1",
    )
    assert card.validate() == []


# ---------------------------------------------------------------- tokenizer


def _synthetic_tokenizer() -> ClipTokenizer:
    vocab = {
        "<|startoftext|>": 49406,
        "<|endoftext|>": 49407,
        "a": 10,
        "c": 11,
        "ca": 12,
        "t": 13,
        "cat": 14,
        "s": 15,
    }
    merges = [("c", "a"), ("ca", "t")]
    return ClipTokenizer(vocab, merges)


def test_clip_tokenizer_bpe_and_padding() -> None:
    tokenizer = _synthetic_tokenizer()
    ids = tokenizer.encode("A cat")
    assert ids[0] == 49406
    assert ids[1:3] == [10, 14]  # "a" + BPE("cat") -> merges (c,a),(ca,t) -> "cat"
    assert ids[3] == 49407
    assert len(ids) == 77
    assert ids[4:] == [0] * 73


def test_clip_tokenizer_from_json(tmp_path: Path) -> None:
    payload = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 10, "ca": 12, "t": 13, "cat": 14},
            "merges": ["c a", "ca t"],
        },
        "added_tokens": [
            {"content": "<|startoftext|>", "id": 49406},
            {"content": "<|endoftext|>", "id": 49407},
        ],
    }
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    tokenizer = ClipTokenizer.from_tokenizer_json(path)
    ids = tokenizer.encode("cat")
    assert ids[:3] == [49406, 14, 49407]


# ---------------------------------------------------------------- embedders


class _FakeRuntime:
    def __init__(self, output: np.ndarray, shape: list) -> None:  # noqa: ANN204
        self._output = output
        self._shape = shape
        self.seen: dict[str, np.ndarray] = {}

    def input_shape(self, _path: Path) -> list:
        return self._shape

    def input_names(self, _path: Path) -> list[str]:
        return ["input"]

    def run(self, _path: Path, feeds: dict[str, np.ndarray]) -> SimpleNamespace:
        self.seen = dict(feeds)
        return SimpleNamespace(outputs={"out": self._output})


def test_image_embedder_tensor_and_pooling() -> None:
    runtime = _FakeRuntime(np.array([[3.0, 4.0, 0.0]]), [1, 3, 8, 8])
    card = SimpleNamespace(model_id="clip-image", input_width=8, colour_order="RGB")
    embedder = OnnxImageEmbedder(Path("model.onnx"), card, runtime=runtime)  # type: ignore[arg-type]
    vector = embedder.embed(np.full((16, 16, 3), 128, dtype=np.uint8))
    tensor = runtime.seen["input"]
    assert tensor.shape == (1, 3, 8, 8)  # NCHW, resized+centre-cropped
    assert np.all(np.isfinite(tensor))
    assert vector == pytest.approx(np.array([0.6, 0.8, 0.0]))


def test_text_embedder_eos_pooling() -> None:
    # ids for "cat" with context 77 from the synthetic tokenizer:
    # [SOT, cat, EOT, 0...] — EOT sits at index 2.
    hidden = np.zeros((1, 77, 3), dtype=np.float64)
    hidden[0, 2] = [0.0, 5.0, 0.0]
    runtime = _FakeRuntime(hidden, [1, 77])
    card = SimpleNamespace(model_id="clip-text")
    embedder = OnnxTextEmbedder(
        Path("model.onnx"), card, _synthetic_tokenizer(), runtime=runtime  # type: ignore[arg-type]
    )
    vector = embedder.embed("cat")
    assert vector == pytest.approx(np.array([0.0, 1.0, 0.0]))


# ---------------------------------------------------------------- pipeline


def _png_bytes(rgb: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (16, 16), rgb).save(buffer, format="PNG")
    return buffer.getvalue()


class _Handler(BaseHTTPRequestHandler):
    payloads = {
        "/red.png": _png_bytes((220, 30, 30)),
        "/blue.png": _png_bytes((30, 30, 220)),
    }

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        data = self.payloads.get(self.path)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture()
def image_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class _ColourEmbedder:
    def embed(self, array: np.ndarray) -> np.ndarray:
        mean = np.asarray(array, dtype=np.float64).reshape(-1, 3).mean(axis=0)
        vector = np.array([mean[0], mean[1], mean[2], 10.0])
        return vector / np.linalg.norm(vector)


def test_image_pipeline_ranks_by_embedding(image_server: str) -> None:
    pipeline = ImageSearchPipeline(
        image_embedder_factory=lambda: _ColourEmbedder(),
        allow_private_downloads=True,
    )
    probe = _ColourEmbedder().embed(np.full((8, 8, 3), (220, 30, 30), dtype=np.uint8))
    results = [
        WebImageResult(1, "blue", "test", "", thumbnail_url=f"{image_server}/blue.png"),
        WebImageResult(2, "red", "test", "", thumbnail_url=f"{image_server}/red.png"),
    ]
    scored = pipeline.rank(results, probe)
    assert [s.result.rank for s in scored] == [2, 1]
    assert scored[0].score == pytest.approx(1.0, abs=1e-6)


def test_image_pipeline_unconfigured_raises() -> None:
    pipeline = ImageSearchPipeline()
    with pytest.raises(UserInputError, match="image_embedding"):
        pipeline.embed_image(np.zeros((4, 4, 3), dtype=np.uint8))


def test_image_pipeline_text_first_then_image() -> None:
    """Resolving the text embedder must not poison later image embeds."""
    class _Img:
        def embed(self, array: object) -> np.ndarray:
            return np.array([1.0, 0.0])

    class _Txt:
        def embed(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0])

    pipeline = ImageSearchPipeline(
        image_embedder_factory=lambda: _Img(),
        text_embedder_factory=lambda: _Txt(),
    )
    assert pipeline.embed_text("owl").tolist() == [1.0, 0.0]
    # Regression: this used to return None -> AttributeError on .embed().
    assert pipeline.embed_image(np.zeros((4, 4, 3), dtype=np.uint8)).tolist() == [1.0, 0.0]
    # And the reverse order still works on a fresh pipeline.
    other = ImageSearchPipeline(
        image_embedder_factory=lambda: _Img(),
        text_embedder_factory=lambda: _Txt(),
    )
    assert other.embed_image(np.zeros((4, 4, 3), dtype=np.uint8)).tolist() == [1.0, 0.0]
    assert other.embed_text("owl").tolist() == [1.0, 0.0]
