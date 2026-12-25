"""Splash minimum-duration and launcher-script tests."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from pecha.presentation.splash import SplashScreen, splash_ms_from_env

ROOT = Path(__file__).resolve().parents[2]


def test_splash_default_min_duration_is_3s(qapp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PECHA_SPLASH_MS", raising=False)
    assert splash_ms_from_env() == 3000
    assert SplashScreen(min_duration_ms=None).min_duration_ms == 3000


def test_splash_env_override(qapp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PECHA_SPLASH_MS", "750")
    assert SplashScreen().min_duration_ms == 750
    monkeypatch.setenv("PECHA_SPLASH_MS", "0")
    assert SplashScreen().min_duration_ms == 0
    monkeypatch.setenv("PECHA_SPLASH_MS", "not-a-number")
    assert SplashScreen().min_duration_ms == 3000


def test_splash_finish_waits_minimum_duration(qapp: Any) -> None:
    splash = SplashScreen(reduced_motion=True, min_duration_ms=350)
    start = time.monotonic()
    splash.show()
    qapp.processEvents()
    splash.finish()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.33  # honoured the minimum from show() (small tolerance)
    assert elapsed < 5.0  # and did not hang
    assert not splash.isVisible()


def test_splash_zero_duration_finishes_immediately(qapp: Any) -> None:
    splash = SplashScreen(reduced_motion=True, min_duration_ms=0)
    splash.show()
    qapp.processEvents()
    start = time.monotonic()
    splash.finish()
    assert time.monotonic() - start < 0.3
    assert not splash.isVisible()


def test_splash_arg_parsing() -> None:
    from pecha.app import _splash_ms_argument

    value, kept = _splash_ms_argument(["pecha", "--splash-ms=1250", "/tmp/x.pechaproj"])
    assert value == 1250
    assert kept == ["pecha", "/tmp/x.pechaproj"]
    value, kept = _splash_ms_argument(["pecha", "--no-splash-delay"])
    assert value == 0
    assert kept == ["pecha"]
    value, _ = _splash_ms_argument(["pecha"])
    assert value is None


@pytest.mark.parametrize("script", ["launch-pecha.sh", "install-launcher.sh"])
def test_launcher_scripts_present_executable_and_valid(script: str) -> None:
    path = ROOT / script
    assert path.is_file()
    assert path.stat().st_mode & 0o111, f"{script} is not executable"
    result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_pecha_shim_present_and_valid() -> None:
    path = ROOT / "pecha"
    assert path.is_file() and path.stat().st_mode & 0o111
    result = subprocess.run(["sh", "-n", str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "launch-pecha.sh" in path.read_text(encoding="utf-8")
