"""Lifecycle management for the local web-search sidecar binary.

Pecha spawns ``<binary> serve`` on a loopback port, health-gates it, and
stops it (SIGTERM, then kill) when Pecha quits. If something healthy is
already answering on the requested port it is *adopted* and never killed.
Binary discovery order: explicit setting → ``$PECHA_WEBSEARCH_BINARY`` →
``pecha-webengine``/``openserp`` on PATH → repo ``openserp/openserp``.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

from pecha.domain.errors import UserInputError
from pecha.infrastructure.websearch.client import SidecarClient, WebSearchError

_ENV_BINARY = "PECHA_WEBSEARCH_BINARY"
_STARTUP_TIMEOUT_S = 30.0


def find_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate the sidecar binary, or ``None`` when unavailable."""
    if explicit:
        # An explicitly configured path is authoritative: a wrong path must
        # surface as "not found", not silently fall back to auto-detection.
        candidate = Path(explicit).expanduser()
        try:
            return candidate if candidate.is_file() and os.access(candidate, os.X_OK) else None
        except OSError:
            return None
    candidates: list[Path] = []
    env_value = os.environ.get(_ENV_BINARY, "").strip()
    if env_value:
        candidates.append(Path(env_value).expanduser())
    for name in ("pecha-webengine", "openserp"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root / "openserp" / "openserp")
    for candidate in candidates:
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        except OSError:
            continue
    return None


def free_port(host: str = "127.0.0.1") -> int:
    """Return a currently-free loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class SidecarProcess:
    """Owns one spawned sidecar process (or an adopted external one)."""

    def __init__(
        self,
        *,
        binary: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        startup_timeout: float = _STARTUP_TIMEOUT_S,
    ) -> None:
        self._requested_binary = binary
        self._host = host
        self._requested_port = int(port)
        self._startup_timeout = float(startup_timeout)
        self._process: subprocess.Popen[bytes] | None = None
        self._adopted = False
        self._base_url = ""
        self._binary: Path | None = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def binary_path(self) -> Path | None:
        return self._binary

    @property
    def is_running(self) -> bool:
        if self._adopted:
            return bool(self._base_url) and SidecarClient(self._base_url, timeout=2.0).health()
        return self._process is not None and self._process.poll() is None

    def start(self) -> str:
        """Start (or adopt) the sidecar; returns its base URL."""
        if self.is_running:
            return self._base_url
        port = self._requested_port or free_port(self._host)
        base_url = f"http://{self._host}:{port}"
        client = SidecarClient(base_url, timeout=2.0)
        if client.health():
            self._base_url = base_url
            self._adopted = True
            self._process = None
            return base_url

        binary = find_binary(self._requested_binary)
        if binary is None:
            raise UserInputError(
                "Web-search engine binary not found. Build it with "
                "`go build -o openserp/openserp .` in the openserp/ folder, "
                "install `pecha-webengine`/`openserp` on PATH, or set its "
                "path in Preferences."
            )
        self._binary = binary
        args = [str(binary), "serve", "-a", self._host, "-p", str(port)]
        try:
            self._process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                args,
                cwd=str(binary.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise UserInputError(f"Could not start the web-search engine: {exc}") from exc
        self._adopted = False
        self._base_url = base_url

        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            exit_code = self._process.poll()
            if exit_code is not None:
                self._reset()
                raise WebSearchError(
                    "Web-search engine exited during startup "
                    f"(code {exit_code}); check the binary path in Preferences."
                )
            if SidecarClient(base_url, timeout=2.0).health():
                return base_url
            time.sleep(0.25)
        self.stop()
        raise WebSearchError(
            f"Web-search engine did not become ready within {self._startup_timeout:.0f}s"
        )

    def session_login(self, name: str) -> subprocess.Popen[bytes]:
        """Spawn ``<binary> session login <name>`` (headed browser).

        The child waits on stdin: write a newline (see
        :meth:`finish_session_login`) once the human has signed in.
        Runs with cwd at the binary's directory so its ``config.yaml``
        (with the ``sessions:`` section) is found.
        """
        binary = self._binary or find_binary(self._requested_binary)
        if binary is None:
            raise UserInputError(
                "Web-search engine binary not found; cannot start platform sign-in."
            )
        self._binary = binary
        import tempfile

        fd, log_name = tempfile.mkstemp(prefix="pecha-session-login-", suffix=".log")
        os.close(fd)  # we reopen by name below; don't leak the mkstemp fd
        log_path = Path(log_name)
        try:
            log_handle = open(log_path, "ab")  # noqa: SIM115 - owned by the child until finish
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                [str(binary), "session", "login", name],
                cwd=str(binary.parent),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=log_handle,
            )
        except OSError as exc:
            raise UserInputError(f"Could not start platform sign-in: {exc}") from exc
        process._pecha_log_path = str(log_path)  # type: ignore[attr-defined]
        process._pecha_log_handle = log_handle  # type: ignore[attr-defined]
        return process

    @staticmethod
    def finish_session_login(
        process: subprocess.Popen[bytes], *, timeout: float = 60.0
    ) -> int:
        """Signal the login child to finish and wait for it; returns exit code."""
        try:
            if process.stdin is not None:
                process.stdin.write(b"\n")
                process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            code = int(process.wait(timeout=timeout))
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise WebSearchError(
                "Platform sign-in did not finish after confirmation"
            ) from exc
        log_path = getattr(process, "_pecha_log_path", "")
        handle = getattr(process, "_pecha_log_handle", None)
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.close()
        if code != 0:
            tail = ""
            try:
                tail = Path(log_path).read_text(errors="replace")[-500:] if log_path else ""
            except OSError:
                tail = ""
            raise WebSearchError(
                f"Platform sign-in failed (exit {code})"
                + (f": {tail.strip()}" if tail.strip() else "")
            )
        return code

    def stop(self) -> None:
        """Terminate the spawned process (adopted instances are left alone)."""
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
        if not self._adopted:
            self._base_url = ""
        self._adopted = False

    def _reset(self) -> None:
        self._process = None
        self._base_url = ""
        self._adopted = False

    def __enter__(self) -> SidecarProcess:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
