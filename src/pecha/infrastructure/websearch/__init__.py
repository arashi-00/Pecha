"""Web-search infrastructure: HTTP client + sidecar process lifecycle.

The search engine runs as a separate local binary managed by
:class:`SidecarProcess`; Pecha talks to it over loopback HTTP only.
Nothing here is imported by the domain layer.
"""

from pecha.infrastructure.websearch.client import (
    SessionInfo,
    SidecarClient,
    WebImageResult,
    WebSearchError,
    parse_image_results,
    parse_sessions,
)
from pecha.infrastructure.websearch.sidecar import SidecarProcess, find_binary

__all__ = [
    "SessionInfo",
    "SidecarClient",
    "SidecarProcess",
    "WebImageResult",
    "WebSearchError",
    "find_binary",
    "parse_image_results",
    "parse_sessions",
]
