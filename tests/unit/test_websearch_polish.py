"""Phase-5 polish: session header wiring + export records."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pecha.application.websearch.faces import ScoredWebResult
from pecha.application.websearch.service import WebSearchService
from pecha.infrastructure.websearch.client import SidecarClient, WebImageResult


class _CapturingHandler(BaseHTTPRequestHandler):
    seen_headers: dict[str, str] = {}

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        _CapturingHandler.seen_headers = dict(self.headers.items())
        payload = {
            "results": [
                {
                    "rank": 1,
                    "title": "Owl",
                    "engine": "google",
                    "image": {"url": "https://example.com/owl.jpg"},
                    "source": {"page_url": "https://example.com/", "domain": "example.com"},
                }
            ]
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture()
def capturing_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CapturingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_image_search_sends_session_header(capturing_server: str) -> None:
    client = SidecarClient(capturing_server, timeout=5.0)
    results = client.image_search("owls", session="facebook")
    assert len(results) == 1
    assert _CapturingHandler.seen_headers.get("X-Use-Session") == "facebook"

    client.image_search("owls")
    assert "X-Use-Session" not in _CapturingHandler.seen_headers


def test_export_records_shape() -> None:
    result = WebImageResult(
        rank=1,
        title="Owl",
        engine="google",
        image_url="https://example.com/owl.jpg",
        thumbnail_url="https://example.com/thumb.jpg",
        width=800,
        height=600,
        source_domain="example.com",
    )
    records = WebSearchService.export_records(
        [ScoredWebResult(result, 0.87, 1), result],
        query="owls",
        mode="face",
    )
    assert records[0]["score"] == 0.87
    assert records[0]["rank"] == 1
    assert records[0]["query"] == "owls"
    assert records[0]["method"] == "websearch.image"
    assert records[1]["score"] is None
    assert records[1]["image_url"].endswith("owl.jpg")
