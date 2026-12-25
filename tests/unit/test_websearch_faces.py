"""Face-lane tests: bounded downloader + embed/rank pipeline (fakes)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pecha.application.settings_service import SettingsService
from pecha.application.websearch.faces import FaceSearchPipeline
from pecha.application.websearch.service import WebSearchService
from pecha.domain.errors import ResourceLimitError, UserInputError
from pecha.infrastructure.facial.detector import FaceCandidate
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.infrastructure.websearch.client import WebImageResult, WebSearchError
from pecha.infrastructure.websearch.downloader import decode_image, download_image


def _png_bytes(rgb: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), rgb).save(buffer, format="PNG")
    return buffer.getvalue()


class _Handler(BaseHTTPRequestHandler):
    payloads = {
        "/red.png": _png_bytes((220, 30, 30)),
        "/pink.png": _png_bytes((220, 120, 120)),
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


class _RedOrBlueDetector:
    """Fake detector: a 'face' exists iff the image is red-dominant."""

    detector_id = "test.fake"
    version = "1"

    def detect(self, array: np.ndarray) -> list[FaceCandidate]:
        mean = np.asarray(array, dtype=np.float64).reshape(-1, 3).mean(axis=0)
        if mean[0] > mean[2]:
            return [FaceCandidate((4.0, 4.0, 24.0, 24.0), 0.9, self.detector_id, self.version)]
        return []


class _MeanColourEmbedder:
    """Deterministic 8-d embedder from channel means (unit-normalised)."""

    model_id = "test.embedder"
    model_checksum = ""

    def embed(self, array: np.ndarray, points: object) -> np.ndarray:
        mean = np.asarray(array, dtype=np.float64).reshape(-1, 3).mean(axis=0)
        vector = np.array([mean[0], mean[1], mean[2], 10.0, 0, 0, 0, 0])
        return vector / np.linalg.norm(vector)


def _pipeline() -> FaceSearchPipeline:
    return FaceSearchPipeline(
        embedder_factory=lambda: _MeanColourEmbedder(),
        detector=_RedOrBlueDetector(),
        allow_private_downloads=True,
    )


def _result(rank: int, path: str) -> WebImageResult:
    return WebImageResult(
        rank=rank, title=path, engine="test", image_url="", thumbnail_url=path
    )


def test_downloader_rejects_private_host_by_default(image_server: str) -> None:
    with pytest.raises(WebSearchError, match="non-public"):
        download_image(f"{image_server}/red.png")
    data = download_image(f"{image_server}/red.png", allow_private=True)
    array = decode_image(data)
    assert array.shape == (32, 32, 3)


def test_downloader_size_cap(image_server: str) -> None:
    with pytest.raises(ResourceLimitError, match="cap"):
        download_image(f"{image_server}/red.png", max_bytes=10, allow_private=True)


def test_face_rank_orders_by_similarity(image_server: str) -> None:
    pipeline = _pipeline()
    probe_array = decode_image(_png_bytes((220, 30, 30)))
    probe_vector = pipeline.embed_probe(probe_array)
    results = [
        _result(1, f"{image_server}/blue.png"),
        _result(2, f"{image_server}/pink.png"),
        _result(3, f"{image_server}/red.png"),
    ]
    scored = pipeline.rank(results, probe_vector)
    by_rank = {s.result.rank: s for s in scored}
    assert by_rank[3].score == pytest.approx(1.0, abs=1e-6)
    assert by_rank[2].score is not None and by_rank[2].score < by_rank[3].score  # type: ignore[operator]
    assert by_rank[1].score is None  # blue: no face detected
    assert scored[-1].result.rank == 1  # faceless sorts last


def test_embed_probe_without_face_raises() -> None:
    pipeline = _pipeline()
    with pytest.raises(UserInputError, match="No face found"):
        pipeline.embed_probe(decode_image(_png_bytes((30, 30, 220))))


def test_service_search_by_face_filters_by_threshold(
    tmp_path: Path, image_server: str
) -> None:
    settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
    settings.set("websearch/enabled", True)
    service = WebSearchService(settings, face_pipeline=_pipeline())
    service.image_search = lambda text, engines=None, limit=20, session=None: [  # type: ignore[method-assign]
        _result(1, f"{image_server}/pink.png"),
        _result(2, f"{image_server}/red.png"),
        _result(3, f"{image_server}/blue.png"),
    ]
    probe_array = decode_image(_png_bytes((220, 30, 30)))
    hits = service.search_by_face("test", probe_array, threshold=0.99)
    assert [h.result.rank for h in hits] == [2]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
