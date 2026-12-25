"""Shared pytest fixtures.

The Qt platform is forced to ``offscreen`` *before* any Qt module is imported so
that the whole suite (unit, integration and GUI) runs on headless CI agents.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PECHA_REDUCED_MOTION", "1")
# Keep test logs and settings out of the developer's real XDG directories.
_XDG_ROOT = Path(tempfile.mkdtemp(prefix="pecha-tests-"))
os.environ.setdefault("XDG_STATE_HOME", str(_XDG_ROOT / "state"))
os.environ.setdefault("XDG_CONFIG_HOME", str(_XDG_ROOT / "config"))
os.environ.setdefault("XDG_DATA_HOME", str(_XDG_ROOT / "data"))


@pytest.fixture(scope="session")
def qapp() -> Any:
    from pecha.presentation.qt import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep headless tests from blocking on modal message boxes."""
    from pecha.presentation.qt import QMessageBox

    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)
    )
    monkeypatch.setattr(
        QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    )
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    )
    monkeypatch.setattr(
        QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    )


@pytest.fixture()
def pump(qapp: Any) -> Callable[..., None]:
    """Process Qt events for a while or until a condition becomes true."""

    def _pump(seconds: float = 0.5, condition: Callable[[], bool] | None = None) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            qapp.processEvents()
            if condition is not None and condition():
                return
            time.sleep(0.01)

    return _pump


@pytest.fixture()
def sample_png(tmp_path: Path) -> Path:
    """A deterministic 8-bit RGB PNG with known content."""
    import numpy as np
    from PIL import Image

    array = np.arange(12 * 10 * 3, dtype=np.uint8).reshape(12, 10, 3) % 251
    path = tmp_path / "sample.png"
    Image.fromarray(array).save(path)
    return path


@pytest.fixture()
def sample_png16(tmp_path: Path) -> Path:
    """A deterministic 16-bit grayscale PNG encoded via pypng."""
    import png

    rows = [[(x * 1000 + y) % 65536 for x in range(16)] for y in range(12)]
    path = tmp_path / "sample16.png"
    with path.open("wb") as handle:
        writer = png.Writer(width=16, height=12, greyscale=True, bitdepth=16)
        writer.write(handle, rows)
    return path
