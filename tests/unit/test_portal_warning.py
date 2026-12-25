"""Regression tests for the startup portal-registration warning fix."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_portal_warning_silenced_unless_user_set_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    from pecha.app import _silence_portal_registration_warning

    monkeypatch.delenv("QT_LOGGING_RULES", raising=False)
    _silence_portal_registration_warning()
    assert os.environ["QT_LOGGING_RULES"] == "qt.qpa.services.warning=false"


def test_portal_warning_respects_user_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    from pecha.app import _silence_portal_registration_warning

    monkeypatch.setenv("QT_LOGGING_RULES", "qt.qpa.services.debug=true")
    _silence_portal_registration_warning()
    assert os.environ["QT_LOGGING_RULES"] == "qt.qpa.services.debug=true"


def test_reverse_dns_app_identity() -> None:
    text = (ROOT / "src" / "pecha" / "app.py").read_text(encoding="utf-8")
    assert 'setDesktopFileName("org.pecha.Pecha")' in text
    assert 'setApplicationName("org.pecha.Pecha")' in text
    installer = (ROOT / "install-launcher.sh").read_text(encoding="utf-8")
    assert "org.pecha.Pecha.desktop" in installer
    # Legacy single-component entry is cleaned up on install.
    assert 'rm -f "$APPS_DIR/pecha.desktop"' in installer


def test_pyproject_has_no_deprecated_license_table() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { text' not in text
    assert (ROOT / "LICENSE").is_file()
