"""Loopback HTTP client for the local web-search sidecar.

Stdlib-only (``urllib``) so the feature adds no hard dependency.
Responses follow the sidecar's v2 envelope: image results carry
``image{url,thumbnail,width,height}`` and ``source{page_url,domain}``;
the parser also tolerates flat ``image_url``-style fields.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from pecha.domain.errors import PechaError


class WebSearchError(PechaError):
    """The local web-search sidecar is unreachable or returned an error."""


@dataclass(frozen=True, slots=True)
class WebImageResult:
    """One normalized image-search hit from any engine."""

    rank: int
    title: str
    engine: str
    image_url: str
    thumbnail_url: str = ""
    width: int = 0
    height: int = 0
    source_page_url: str = ""
    source_domain: str = ""
    result_id: str = ""

    @property
    def dims_label(self) -> str:
        return f"{self.width}×{self.height}" if self.width and self.height else ""


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """One configured logged-in platform session (no profile paths exposed)."""

    name: str
    login_url: str = ""
    has_profile: bool = False


def parse_sessions(payload: dict[str, Any]) -> list[SessionInfo]:
    """Parse a ``/sessions`` envelope into ``SessionInfo`` rows."""
    raw = payload.get("sessions")
    if not isinstance(raw, list):
        return []
    parsed: list[SessionInfo] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        parsed.append(
            SessionInfo(
                name=name,
                login_url=str(item.get("login_url") or "").strip(),
                has_profile=bool(item.get("has_profile")),
            )
        )
    return parsed


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def parse_image_results(payload: dict[str, Any]) -> list[WebImageResult]:
    """Parse a sidecar image-search envelope into ``WebImageResult`` rows."""
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return []
    parsed: list[WebImageResult] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        image = item.get("image") if isinstance(item.get("image"), dict) else {}
        source = item.get("source") if isinstance(item.get("source"), dict) else {}
        image_url = str(
            image.get("url") or item.get("image_url") or item.get("url") or ""
        ).strip()
        if not image_url:
            continue
        parsed.append(
            WebImageResult(
                rank=_as_int(item.get("rank")),
                title=str(item.get("title") or "").strip(),
                engine=str(item.get("engine") or "").strip(),
                image_url=image_url,
                thumbnail_url=str(
                    image.get("thumbnail") or item.get("thumbnail_url") or ""
                ).strip(),
                width=_as_int(image.get("width") or item.get("width")),
                height=_as_int(image.get("height") or item.get("height")),
                source_page_url=str(
                    source.get("page_url") or item.get("source_page_url") or ""
                ).strip(),
                source_domain=str(source.get("domain") or "").strip(),
                result_id=str(item.get("id") or "").strip(),
            )
        )
    return parsed


class SidecarClient:
    """Minimal client for the sidecar's ``/health`` and search endpoints."""

    def __init__(self, base_url: str, *, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _get_json(
        self,
        path: str,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = self.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        merged = {"Accept": "application/json", **(headers or {})}
        # Loopback sidecar only: base_url is built by SidecarProcess (127.0.0.1).
        request = urllib.request.Request(url, headers=merged)  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                body = response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise WebSearchError(
                f"Web-search engine unreachable at {self.base_url}: {exc}"
            ) from exc
        try:
            payload = json.loads(body.decode("utf-8", errors="replace"))
        except ValueError as exc:
            raise WebSearchError("Web-search engine returned a non-JSON response") from exc
        if not isinstance(payload, dict):
            raise WebSearchError("Web-search engine returned an unexpected response shape")
        return payload

    def health(self) -> bool:
        """True when the sidecar answers ``/health`` with overall ok."""
        try:
            payload = self._get_json("/health")
        except WebSearchError:
            return False
        status = str(payload.get("status") or payload.get("overall") or "").lower()
        return status in {"ok", "healthy", "ready", ""}

    def image_search(
        self,
        text: str,
        *,
        engines: list[str] | None = None,
        limit: int = 20,
        session: str | None = None,
    ) -> list[WebImageResult]:
        """Search images across engines (``/mega/image``) for ``text``.

        ``session`` selects a logged-in platform profile on the sidecar
        (``X-Use-Session`` header); the engine validates the name.
        """
        params: dict[str, str] = {"text": text, "limit": str(max(1, int(limit)))}
        if engines:
            params["engines"] = ",".join(engines)
        headers = {"X-Use-Session": session} if session else None
        return parse_image_results(self._get_json("/mega/image", params, headers))

    def list_sessions(self) -> list[SessionInfo]:
        """Configured login sessions (``/sessions``); empty when none set."""
        return parse_sessions(self._get_json("/sessions"))

    def list_engines(self) -> list[str]:
        """Engine names the sidecar currently serves (``/mega/engines``)."""
        payload = self._get_json("/mega/engines")
        engines = payload.get("engines") or payload.get("data") or []
        names: list[str] = []
        if isinstance(engines, list):
            for entry in engines:
                if isinstance(entry, dict) and entry.get("name"):
                    names.append(str(entry["name"]))
                elif isinstance(entry, str):
                    names.append(entry)
        return names
