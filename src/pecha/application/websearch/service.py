"""Web-search service: sidecar lifecycle + image search orchestration.

Qt-free (the presentation layer runs blocking calls on the task
coordinator). The feature is opt-in via ``websearch/enabled`` (default
off): queries leave the machine only after the user enables it, and only
to the search engines the sidecar talks to.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from pecha.application.settings_service import SettingsService
from pecha.application.websearch.faces import FaceSearchPipeline, ScoredWebResult
from pecha.application.websearch.images import ImageSearchPipeline
from pecha.domain.errors import UserInputError
from pecha.infrastructure.websearch import (
    SessionInfo,
    SidecarProcess,
    WebImageResult,
    find_binary,
)
from pecha.infrastructure.websearch.client import SidecarClient


class WebSearchService:
    """Owns the sidecar process and serves image-search requests."""

    def __init__(
        self,
        settings: SettingsService,
        *,
        face_pipeline: FaceSearchPipeline | None = None,
        image_pipeline: ImageSearchPipeline | None = None,
    ) -> None:
        self.settings = settings
        self.face_pipeline = face_pipeline
        self.image_pipeline = image_pipeline
        self._sidecar = SidecarProcess()
        self._sidecar_config: tuple[str, int] | None = None
        self._lock = threading.Lock()

    # -- state --------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self.settings.websearch_enabled()

    @property
    def running(self) -> bool:
        return self._sidecar.is_running

    def status(self) -> dict[str, Any]:
        binary = self._sidecar.binary_path or find_binary(self.settings.websearch_binary_path())
        return {
            "enabled": self.enabled,
            "running": self._sidecar.is_running,
            "binary_path": str(binary) if binary else "",
            "base_url": self._sidecar.base_url,
        }

    # -- lifecycle ------------------------------------------------------------

    def ensure_started(self) -> str:
        """Start the sidecar if enabled; returns its base URL."""
        if not self.enabled:
            raise UserInputError(
                "Web search is off. Enable it in Preferences "
                "(queries are sent to public search engines)."
            )
        with self._lock:
            binary = self.settings.websearch_binary_path()
            port = self.settings.websearch_port()
            config = (binary, port)
            if self._sidecar_config == config and self._sidecar.is_running:
                return self._sidecar.base_url
            if self._sidecar_config != config:
                self._sidecar.stop()
                self._sidecar = SidecarProcess(binary=binary or None, port=port)
                self._sidecar_config = config
            return self._sidecar.start()

    def stop(self) -> None:
        with self._lock:
            self._sidecar.stop()
            self._sidecar_config = None

    # -- search ---------------------------------------------------------------

    def _client(self) -> SidecarClient:
        return SidecarClient(self.ensure_started())

    def image_search(
        self,
        text: str,
        *,
        engines: list[str] | None = None,
        limit: int = 20,
        session: str | None = None,
    ) -> list[WebImageResult]:
        """Image search across engines; starts the sidecar when needed."""
        query = (text or "").strip()
        if not query:
            raise UserInputError("Enter a search query first.")
        return self._client().image_search(
            query, engines=engines, limit=limit, session=session
        )

    def list_engines(self) -> list[str]:
        return self._client().list_engines()

    @staticmethod
    def export_records(
        items: list[ScoredWebResult] | list[WebImageResult],
        *,
        query: str,
        mode: str,
    ) -> list[dict[str, Any]]:
        """Provenance-rich export records for a result set (JSON keeps all
        fields; the shared CSV exporter keeps its fixed analysis columns)."""
        records: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, ScoredWebResult):
                result, score = item.result, item.score
            else:
                result, score = item, None
            records.append(
                {
                    "query": query,
                    "mode": mode,
                    "rank": result.rank,
                    "engine": result.engine,
                    "title": result.title,
                    "image_url": result.image_url,
                    "thumbnail_url": result.thumbnail_url,
                    "width": result.width,
                    "height": result.height,
                    "source_page_url": result.source_page_url,
                    "source_domain": result.source_domain,
                    "score": score,
                    "method": "websearch.image",
                    "method_version": "1",
                }
            )
        return records

    # -- platform sessions ----------------------------------------------------------

    def sessions(self) -> list[SessionInfo]:
        """Configured login sessions reported by the running sidecar."""
        return self._client().list_sessions()

    def start_session_login(self, name: str) -> Any:
        """Spawn the headed sign-in flow; returns an opaque process handle.

        The human signs in inside that window (Pecha never sees the
        credentials), then :meth:`finish_session_login` confirms.
        """
        helper = SidecarProcess(binary=self.settings.websearch_binary_path() or None)
        return helper.session_login(name)

    def finish_session_login(self, handle: Any) -> int:
        """Confirm a started sign-in and wait for the browser to close."""
        return SidecarProcess.finish_session_login(handle)

    # -- face lane ---------------------------------------------------------------

    @property
    def face_lane_available(self) -> bool:
        return self.face_pipeline is not None

    def search_by_face(
        self,
        text: str,
        probe: Path | np.ndarray,
        *,
        threshold: float = 0.40,
        engines: list[str] | None = None,
        limit: int = 20,
        session: str | None = None,
        token: Any = None,
        progress: Any = None,
    ) -> list[ScoredWebResult]:
        """Text image search, re-ranked by face similarity to ``probe``.

        Only candidates scoring at or above ``threshold`` (cosine; the
        0.40 default is uncalibrated — see docs/biometric-recognition.md)
        are returned, best first.
        """
        if self.face_pipeline is None:
            raise UserInputError(
                "Face search is not configured (no recognition model wired up)."
            )
        if isinstance(probe, (str, Path)):
            from pecha.infrastructure.imaging.readers import ReaderRegistry

            probe_array = ReaderRegistry().read(Path(probe)).array
        else:
            probe_array = np.asarray(probe)
        probe_vector = self.face_pipeline.embed_probe(probe_array)
        results = self.image_search(text, engines=engines, limit=limit, session=session)
        scored = self.face_pipeline.rank(
            results, probe_vector, token=token, progress=progress
        )
        return [s for s in scored if s.score is not None and s.score >= threshold]

    # -- general-image lane ---------------------------------------------------------

    @property
    def image_lane_available(self) -> bool:
        return self.image_pipeline is not None and self.image_pipeline.configured

    def _image_pipeline_now(self) -> ImageSearchPipeline:
        if self.image_pipeline is None:
            raise UserInputError(
                "Image search is not configured. Import a CLIP-style ONNX "
                "model in ML/DL Studio (tasks 'image_embedding' / "
                "'text_embedding'), license it and admit it."
            )
        return self.image_pipeline

    def search_by_image(
        self,
        text: str,
        probe: Path | np.ndarray,
        *,
        threshold: float = 0.20,
        engines: list[str] | None = None,
        limit: int = 20,
        session: str | None = None,
        token: Any = None,
        progress: Any = None,
    ) -> list[ScoredWebResult]:
        """Text image search re-ranked by general-image embedding of ``probe``."""
        pipeline = self._image_pipeline_now()
        if isinstance(probe, (str, Path)):
            probe_vector = pipeline.embed_image_file(Path(probe))
        else:
            probe_vector = pipeline.embed_image(np.asarray(probe))
        results = self.image_search(text, engines=engines, limit=limit, session=session)
        scored = pipeline.rank(results, probe_vector, token=token, progress=progress)
        return [s for s in scored if s.score is not None and s.score >= threshold]

    def search_by_text(
        self,
        text: str,
        *,
        threshold: float = 0.20,
        engines: list[str] | None = None,
        limit: int = 20,
        session: str | None = None,
        token: Any = None,
        progress: Any = None,
    ) -> list[ScoredWebResult]:
        """Text image search re-ranked by CLIP text embedding of the query."""
        pipeline = self._image_pipeline_now()
        probe_vector = pipeline.embed_text(text)
        results = self.image_search(text, engines=engines, limit=limit, session=session)
        scored = pipeline.rank(results, probe_vector, token=token, progress=progress)
        return [s for s in scored if s.score is not None and s.score >= threshold]
