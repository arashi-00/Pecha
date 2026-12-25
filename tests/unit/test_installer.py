"""Installer robustness tests: script syntax, interpreter/Qt detection, docs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ["setup-env.sh", "launch-pecha.sh", "install-launcher.sh", "pecha"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_installer_scripts_exist_and_are_valid(script: str) -> None:
    path = ROOT / script
    assert path.is_file(), script
    assert path.stat().st_mode & 0o111, f"{script} is not executable"
    shell = "bash" if script.endswith(".sh") else "sh"
    result = subprocess.run([shell, "-n", str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def _source_and_run(snippet: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'source "{ROOT}/setup-env.sh"; {snippet}'],
        capture_output=True, text=True, timeout=60, cwd="/tmp",
    )


def test_find_python_returns_supported_interpreter() -> None:
    result = _source_and_run('p=$(pecha_find_python); echo "$p"; "$p" --version')
    assert result.returncode == 0, result.stderr
    assert "Python 3.11" in result.stdout or "Python 3.12" in result.stdout \
        or "Python 3.13" in result.stdout or "Python 3.14" in result.stdout


def test_system_qt_detection_runs() -> None:
    result = _source_and_run('p=$(pecha_find_python); if pecha_has_system_qt "$p"; then echo qt-yes; else echo qt-no; fi')
    assert result.returncode == 0, result.stderr
    assert "qt-" in result.stdout


def test_musl_detection_runs() -> None:
    result = _source_and_run('if pecha_is_musl; then echo musl; else echo glibc; fi')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() in ("musl", "glibc")


def test_setup_env_handles_distro_managers() -> None:
    text = (ROOT / "setup-env.sh").read_text(encoding="utf-8")
    for manager in ("apt-get", "dnf", "pacman", "zypper", "apk"):
        assert manager in text, manager
    assert "virtualenv" in text and "get-pip" in text
    assert "--system-site-packages" in text


def test_install_docs_cover_distros() -> None:
    text = (ROOT / "docs" / "install.md").read_text(encoding="utf-8")
    for needle in ("apt", "dnf", "pacman", "zypper", "musl", "offscreen", "PECHA_PYTHON"):
        assert needle in text, needle


def test_setup_env_includes_onnx_by_default_with_repair_mode() -> None:
    text = (ROOT / "setup-env.sh").read_text(encoding="utf-8")
    # ONNX Runtime ([ml]) ships in both install modes unless opted out.
    assert "PECHA_SKIP_ONNX" in text
    # Re-running setup on an existing venv repairs extras instead of wiping it.
    assert "existing environment found" in text


def test_setup_env_includes_opencv_by_default() -> None:
    text = (ROOT / "setup-env.sh").read_text(encoding="utf-8")
    # Haar face detection ([opencv]) ships by default — without it the Facial
    # panel's automatic detector is unavailable (regression: silent 0 faces).
    assert 'extras+=("opencv")' in text
    assert "PECHA_SKIP_OPENCV" in text


def test_gitignore_covers_venv() -> None:
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in text
