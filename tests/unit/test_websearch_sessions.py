"""Platform-session plumbing: parsing + login process handshake."""

from __future__ import annotations

import subprocess
from io import BytesIO
from pathlib import Path

import pytest

from pecha.infrastructure.websearch import SidecarProcess, parse_sessions


def test_parse_sessions() -> None:
    payload = {
        "sessions": [
            {
                "name": "facebook",
                "login_url": "https://www.facebook.com/login",
                "has_profile": True,
            },
            {
                "name": "instagram",
                "login_url": "https://www.instagram.com/accounts/login/",
                "has_profile": False,
            },
            {"login_url": "https://example.com"},  # no name -> skipped
        ]
    }
    sessions = parse_sessions(payload)
    assert [s.name for s in sessions] == ["facebook", "instagram"]
    assert sessions[0].has_profile is True
    assert sessions[1].has_profile is False
    assert parse_sessions({}) == []


class _FakeStdin(BytesIO):
    pass


class _FakePopen:
    def __init__(self, args: list[str], **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs
        self.stdin = _FakeStdin()
        self.returncode: int | None = None

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


def test_session_login_spawn_and_finish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = tmp_path / "pecha-webengine"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    spawned: list[_FakePopen] = []

    def fake_popen(args: list[str], **kwargs: object) -> _FakePopen:
        proc = _FakePopen(args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    helper = SidecarProcess(binary=binary)
    handle = helper.session_login("facebook")

    assert len(spawned) == 1
    assert spawned[0].args == [str(binary), "session", "login", "facebook"]
    assert spawned[0].kwargs["cwd"] == str(binary.parent)
    assert spawned[0].kwargs["stdin"] == subprocess.PIPE

    code = SidecarProcess.finish_session_login(handle)  # type: ignore[arg-type]
    assert code == 0
    assert handle.stdin.getvalue() == b"\n"  # type: ignore[union-attr]


def test_session_login_missing_binary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PECHA_WEBSEARCH_BINARY", str(tmp_path / "absent"))
    helper = SidecarProcess(binary=tmp_path / "also-absent")
    with pytest.raises(Exception, match="not found"):
        helper.session_login("facebook")
