"""Bounded candidate-image downloader for web-search results.

Search-result thumbnails are untrusted remote content: scheme and size
are capped, non-image responses are rejected, and hosts resolving to
private/loopback/link-local addresses are refused (SSRF guard) unless
``allow_private`` is set explicitly (tests / trusted LAN mirrors).
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO

import numpy as np

from pecha.domain.errors import ResourceLimitError, UserInputError
from pecha.infrastructure.websearch.client import WebSearchError

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


def _assert_public_host(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise WebSearchError(f"Cannot resolve host {host!r}: {exc}") from exc
    for info in infos:
        ip_text = str(info[4][0])
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise WebSearchError(
                f"Refusing to download from non-public address {ip_text} ({host})"
            )


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates scheme/host on every redirect hop (SSRF via redirect)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN202
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise WebSearchError(f"Refusing redirect to unsupported URL: {newurl!r}")
        _assert_public_host(parsed.hostname)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_image(
    url: str,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
    timeout: float = 15.0,
    allow_private: bool = False,
) -> bytes:
    """Download one image URL with size/scheme/host guards; returns bytes."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UserInputError(f"Unsupported image URL: {url!r}")
    if not allow_private:
        _assert_public_host(parsed.hostname)
    request = urllib.request.Request(  # noqa: S310 - scheme/host validated above
        url,
        headers={
            "Accept": "image/*",
            "User-Agent": "Pecha-WebSearch/1 (+local image inspection)",
        },
    )
    opener = (
        None
        if allow_private
        else urllib.request.build_opener(_GuardedRedirectHandler())
    )
    try:
        response_ctx = (
            urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
            if opener is None
            else opener.open(request, timeout=timeout)  # noqa: S310
        )
        with response_ctx as response:
            content_type = (response.headers.get("Content-Type") or "").lower()
            if content_type and not content_type.startswith("image/"):
                raise WebSearchError(
                    f"Expected an image from {parsed.hostname}, got {content_type!r}"
                )
            data = response.read(max_bytes + 1)
    except WebSearchError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise WebSearchError(f"Download failed for {parsed.hostname}: {exc}") from exc
    if len(data) > max_bytes:
        raise ResourceLimitError(
            f"Image at {parsed.hostname} exceeds the {max_bytes // (1024 * 1024)} MB download cap"
        )
    if not data:
        raise WebSearchError(f"Empty response from {parsed.hostname}")
    return data


def fetch_all(
    indexed_urls: list[tuple[int, str]],
    *,
    max_workers: int = 4,
    allow_private: bool = False,
) -> dict[int, bytes]:
    """Download many URLs concurrently (bounded); failures are omitted.

    Network I/O parallelises safely; callers keep CPU work (decode/embed)
    sequential on their own thread. Index keys pass through unchanged.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _one(item: tuple[int, str]) -> tuple[int, bytes | None]:
        index, url = item
        try:
            return index, download_image(url, allow_private=allow_private)
        except Exception:  # noqa: BLE001 - per-candidate failures are omitted
            return index, None

    fetched: dict[int, bytes] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for index, data in pool.map(_one, indexed_urls):
            if data is not None:
                fetched[index] = data
    return fetched


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes to an ``HxWx3`` uint8 RGB array (pixel-capped)."""
    from PIL import Image

    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ResourceLimitError(
                    f"Image is {width * height / 1e6:.0f} MP; web candidates are capped at "
                    f"{MAX_IMAGE_PIXELS // 1_000_000} MP"
                )
            rgb = image.convert("RGB")
            return np.asarray(rgb).copy()
    except ResourceLimitError:
        raise
    except Exception as exc:  # PIL failures: truncated/corrupt/non-image payloads
        raise WebSearchError(f"Could not decode downloaded image: {exc}") from exc
