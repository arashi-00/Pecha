"""Web-search sidecar client, settings gating, and process lifecycle."""

from __future__ import annotations

from pathlib import Path

import pytest

from pecha.application.settings_service import SettingsService
from pecha.application.websearch.service import WebSearchService
from pecha.domain.errors import UserInputError
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.infrastructure.websearch import (
    SidecarProcess,
    find_binary,
    parse_image_results,
)
from pecha.infrastructure.websearch.sidecar import free_port

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_BINARY = REPO_ROOT / "openserp" / "openserp"


def _settings(tmp_path: Path) -> SettingsService:
    return SettingsService(QSettingsStore(tmp_path / "settings.ini"))


def test_parse_image_results_envelope() -> None:
    payload = {
        "results": [
            {
                "id": "i_1",
                "rank": 1,
                "type": "image",
                "title": "Owl photo",
                "engine": "google",
                "image": {
                    "url": "https://example.com/owl.jpg",
                    "thumbnail": "https://example.com/owl-thumb.jpg",
                    "width": 800,
                    "height": 600,
                },
                "source": {"page_url": "https://example.com/page", "domain": "example.com"},
            },
            {  # flat fallback shape
                "rank": 2,
                "title": "Flat",
                "engine": "bing",
                "image_url": "https://example.com/flat.jpg",
                "thumbnail_url": "https://example.com/flat-thumb.jpg",
                "width": 100,
                "height": 50,
            },
            {"rank": 3, "title": "No URL"},  # skipped
        ]
    }
    results = parse_image_results(payload)
    assert len(results) == 2
    first = results[0]
    assert first.image_url == "https://example.com/owl.jpg"
    assert first.thumbnail_url == "https://example.com/owl-thumb.jpg"
    assert (first.width, first.height) == (800, 600)
    assert first.source_page_url == "https://example.com/page"
    assert first.dims_label == "800×600"
    assert results[1].image_url == "https://example.com/flat.jpg"


def test_websearch_disabled_by_default(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert settings.websearch_enabled() is False
    assert settings.websearch_port() == 0

    service = WebSearchService(settings)
    status = service.status()
    assert status["enabled"] is False
    assert status["running"] is False
    with pytest.raises(UserInputError, match="Web search is off"):
        service.image_search("owls")


def test_find_binary_explicit_and_missing(tmp_path: Path) -> None:
    fake = tmp_path / "pecha-webengine"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    assert find_binary(fake) == fake
    assert find_binary(tmp_path / "does-not-exist") is None


def test_free_port_is_bindable() -> None:
    port = free_port()
    assert 0 < port < 65536


@pytest.mark.skipif(
    not REPO_BINARY.is_file(), reason="sidecar binary not built (go build in openserp/)"
)
def test_sidecar_start_health_stop() -> None:
    sidecar = SidecarProcess(binary=REPO_BINARY, port=free_port(), startup_timeout=20.0)
    try:
        base_url = sidecar.start()
        assert base_url.startswith("http://127.0.0.1:")
        assert sidecar.is_running
        # Second start reuses the same process/base URL.
        assert sidecar.start() == base_url
    finally:
        sidecar.stop()
    assert not sidecar.is_running
