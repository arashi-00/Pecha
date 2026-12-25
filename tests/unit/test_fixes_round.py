"""Regression tests for the fix-all round: redirect SSRF, YuNet wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
YUNET_MODEL = REPO_ROOT / "Models" / "face_detection_yunet_2023mar.onnx"


def test_redirect_to_private_host_rejected() -> None:
    from pecha.infrastructure.websearch.client import WebSearchError
    from pecha.infrastructure.websearch.downloader import _GuardedRedirectHandler

    handler = _GuardedRedirectHandler()
    with pytest.raises(WebSearchError, match="non-public"):
        handler.redirect_request(
            None, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/"
        )
    with pytest.raises(WebSearchError, match="Refusing redirect"):
        handler.redirect_request(None, None, 302, "Found", {}, "file:///etc/passwd")


def test_yunet_detector_blank_image_and_availability() -> None:
    pytest.importorskip("cv2")
    if not YUNET_MODEL.is_file():
        pytest.skip("YuNet model not bundled")
    from pecha.infrastructure.facial.detector import YuNetDetector, default_detector

    assert YuNetDetector.available()
    detector = YuNetDetector()
    blank = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert detector.detect(blank) == []
    chosen = default_detector()
    assert chosen is not None and chosen.detector_id == "pecha.yunet"
