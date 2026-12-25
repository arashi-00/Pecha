"""Web Search panel: query public image engines through the local sidecar.

Part of Pecha (no upstream branding in the UI). Text query -> image
results; optional re-ranking lanes: faces (ArcFace against a reference
photo) or whole images (CLIP-style embeddings) via the local FAISS index
(see docs/web-vector-search.md).

User-experience contract implemented here:
- All blocking work runs on the task coordinator — never the GUI thread —
  and is cancellable: the task's CancelToken is passed into the service
  call chain so Cancel (Tasks dock) actually stops the search.
- Live progress ("Downloading/embedding 12/30…") via a QProgressBar fed by
  coordinator task progress.
- Result rows carry thumbnails downloaded in the background.
- Lane radios are disabled with an explanatory tooltip when their model
  is unavailable; the facial lane additionally requires the project's
  facial-analysis consent.
- Settings are grouped (Search / Reference / Platform sign-in / Results)
  so the results list keeps its space.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from pecha.domain.errors import PechaError
from pecha.infrastructure.websearch.client import WebImageResult
from pecha.infrastructure.websearch.downloader import decode_image, download_image
from pecha.presentation.qt import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSize,
    Qt,
    QUrl,
    QVBoxLayout,
    QWidget,
)

_DEFAULT_ENGINES = "google,bing,duckduckgo,ecosia"
_THUMB_SIZE = 48

_MODE_LABELS = {"plain": "", "face": "face", "image": "image"}


def _image_suffix(data: bytes) -> str:
    """File suffix from image magic bytes (import sniffs content anyway)."""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"\x89PNG":
        return ".png"
    if data[:3] == b"GIF":
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


class WebSearchPanel(QWidget):
    """Image-search panel backed by :class:`WebSearchService`."""

    def __init__(
        self,
        service: Any,
        coordinator: Any,
        status_message: Callable[[str], None],
        *,
        settings: Any = None,
        project_service: Any = None,
        on_import_paths: Callable[[list[Any]], Any] | None = None,
        exporter: Any = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("panel.websearch")
        self.service = service
        self.coordinator = coordinator
        self.status = status_message
        self.settings = settings
        self.project_service = project_service
        self.on_import_paths = on_import_paths
        self.exporter = exporter
        self._results: list[WebImageResult] = []
        self._scored_items: list[Any] = []
        self._pending: dict[str, dict[str, Any]] = {}
        # Monotonic generation counter: only the newest search may render
        # results, so an older queued search finishing late cannot
        # overwrite a newer one's list.
        self._search_generation = 0
        self._rendered_generation = -1
        self._session_handle: Any = None
        # Thumbnail cache: result url -> QIcon (shared across searches).
        self._thumb_icons: dict[str, Any] = {}
        self._thumb_lock = threading.Lock()

        # ------------------------------------------------------------- header
        self.status_label = QLabel("Web search is off.")
        self.status_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("websearch.progress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFormat("%p% · %m")
        self.progress_bar.setTextVisible(True)

        # -------------------------------------------------------- search group
        self.query_edit = QLineEdit()
        self.query_edit.setPlaceholderText("Search images by text…")
        self.query_edit.returnPressed.connect(self._search)

        self.engines_edit = QLineEdit(_DEFAULT_ENGINES)
        self.engines_edit.setPlaceholderText("Engines (comma-separated, e.g. google,bing)")

        self.search_button = QPushButton("Search")
        self.search_button.clicked.connect(self._search)
        self.search_button.setToolTip(
            "Search the selected public image engines (Enter also works)"
        )
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip(
            "Cancel the running web search (same as Cancel in the Tasks dock)"
        )
        self.stop_button.clicked.connect(self._stop_search)
        self.stop_button.setVisible(False)

        search_group = QGroupBox("Search")
        search_row = QHBoxLayout()
        search_row.addWidget(self.query_edit, 1)
        search_row.addWidget(self.search_button)
        search_row.addWidget(self.stop_button)
        engine_row = QHBoxLayout()
        engine_row.addWidget(self.engines_edit, 1)
        search_grid = QVBoxLayout()
        search_grid.addLayout(search_row)
        search_grid.addLayout(engine_row)
        search_group.setLayout(search_grid)

        # ----------------------------------------------------- reference group
        self.none_radio = QRadioButton("No filter — plain engine ranking")
        self.none_radio.setChecked(True)
        self.face_radio = QRadioButton("Face filter — rank by a reference face")
        self.image_radio = QRadioButton(
            "Image filter — rank by a reference photo or the query text"
        )
        self._lane_group = QButtonGroup(self)
        self._lane_group.addButton(self.none_radio)
        self._lane_group.addButton(self.face_radio)
        self._lane_group.addButton(self.image_radio)
        self._lane_group.idClicked.connect(lambda _id: self._on_lane_changed())

        self.reference_edit = QLineEdit()
        self.reference_edit.setPlaceholderText("Reference photo (optional for Image filter)")
        self.reference_edit.setObjectName("websearch.probe")
        self.reference_button = QPushButton("Browse…")
        self.reference_button.clicked.connect(self._browse_reference)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(0.40)
        self.threshold_spin.setToolTip(
            "Minimum similarity (cosine) for a result to be kept.\n"
            "0.40 (faces) / 0.20 (images) are starting points, not "
            "calibrated thresholds — scores are leads, not proof."
        )
        self.threshold_label = QLabel("Keep results scoring at least")
        self.threshold_hint = QLabel("")
        self.threshold_hint.setStyleSheet("color: #8a939d;")
        self.threshold_hint.setWordWrap(True)

        reference_group = QGroupBox("Re-ranking (optional)")
        lane_col = QVBoxLayout()
        for radio in (self.none_radio, self.face_radio, self.image_radio):
            lane_col.addWidget(radio)
        reference_row = QHBoxLayout()
        reference_row.addWidget(self.reference_edit, 1)
        reference_row.addWidget(self.reference_button)
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(self.threshold_label)
        threshold_row.addWidget(self.threshold_spin)
        lane_col.addLayout(reference_row)
        lane_col.addLayout(threshold_row)
        lane_col.addWidget(self.threshold_hint)
        reference_group.setLayout(lane_col)

        # ------------------------------------------------------ sessions group
        self.sessions_label = QLabel("Platform sign-in (optional)")
        self.session_combo = QComboBox()
        self.session_combo.setObjectName("websearch.sessions")
        self.session_combo.setToolTip(
            "Platforms configured in the engine's settings.\n"
            "“signed in” = a browser profile exists; “no profile” = never signed in."
        )
        self.sessions_refresh_button = QPushButton("Refresh")
        self.sessions_refresh_button.clicked.connect(self._refresh_sessions)
        self.session_login_button = QPushButton("Sign in…")
        self.session_login_button.clicked.connect(self._start_session_login)
        self.session_login_button.setToolTip(
            "Opens a browser window on the platform's login page.\n"
            "You type your password there — Pecha never sees it."
        )
        self.session_finish_button = QPushButton("Finish sign-in")
        self.session_finish_button.setEnabled(False)
        self.session_finish_button.setVisible(False)
        self.session_finish_button.clicked.connect(self._finish_session_login)
        self.session_finish_button.setToolTip(
            "Press after you have signed in inside the browser window; "
            "this saves the session for future searches."
        )
        self.use_session_check = QCheckBox("Search inside the signed-in browser")
        self.use_session_check.setToolTip(
            "Runs this panel's searches inside the platform's signed-in "
            "browser profile. Untick to use anonymous browsing instead."
        )
        self.use_session_check.setEnabled(False)

        sessions_group = QGroupBox("Platform sign-in (optional)")
        session_row = QHBoxLayout()
        session_row.addWidget(self.session_combo, 1)
        session_row.addWidget(self.sessions_refresh_button)
        session_row.addWidget(self.session_login_button)
        session_row.addWidget(self.session_finish_button)
        sessions_col = QVBoxLayout()
        sessions_col.addLayout(session_row)
        sessions_col.addWidget(self.use_session_check)
        sessions_group.setLayout(sessions_col)

        # ------------------------------------------------------- results group
        self.results_list = QListWidget()
        self.results_list.setObjectName("websearch.results")
        self.results_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.results_list.setUniformItemSizes(False)
        self.results_list.itemDoubleClicked.connect(self._open_result)
        self.results_list.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

        self.count_label = QLabel("")
        self.results_hint = QLabel(
            "Double-click a result to open its page. Select rows, then Save or Export."
        )
        self.results_hint.setStyleSheet("color: #8a939d;")
        self.results_hint.setWordWrap(True)
        self.save_button = QPushButton("Save selected to project")
        self.save_button.clicked.connect(self._save_selected)
        self.save_button.setToolTip(
            "Downloads the selected images (full-size when available) and "
            "imports them as assets of the open project."
        )
        self.export_button = QPushButton("Export results…")
        self.export_button.clicked.connect(self._export_results)
        self.export_button.setToolTip("Export the current result list as JSON (all fields) or CSV")

        results_group = QGroupBox("Results")
        actions_row = QHBoxLayout()
        actions_row.addWidget(self.save_button)
        actions_row.addWidget(self.export_button)
        actions_row.addStretch(1)
        results_col = QVBoxLayout()
        results_col.addWidget(self.results_list, 1)
        results_col.addLayout(actions_row)
        results_col.addWidget(self.count_label)
        results_col.addWidget(self.results_hint)
        results_group.setLayout(results_col)

        # -------------------------------------------------------------- layout
        layout = QVBoxLayout(self)
        layout.addWidget(self.status_label)
        layout.addWidget(self.progress_bar)
        layout.addWidget(search_group)
        layout.addWidget(reference_group)
        layout.addWidget(sessions_group)
        layout.addWidget(results_group, 1)

        if self.coordinator is not None:
            self.coordinator.task_finished.connect(self._task_finished)
            self.coordinator.task_failed.connect(self._task_failed)
            self.coordinator.task_cancelled.connect(self._task_cancelled)
            self.coordinator.task_progress.connect(self._task_progress)
        self.refresh_status()

    # -- status ---------------------------------------------------------------

    def refresh_status(self) -> None:
        """Recompute enablement, lane availability and the status line."""
        try:
            info = self.service.status() if self.service is not None else {}
        except Exception:  # noqa: BLE001 - panel must never crash on status
            info = {}
        enabled = bool(info.get("enabled"))
        running = bool(info.get("running"))

        if not enabled:
            self.status_label.setText(
                "Web search is off — enable it in Preferences → Web search."
            )
        elif running:
            self.status_label.setText("Search service running — ready.")
        elif info.get("binary_path"):
            self.status_label.setText(
                "Search service installed but not running — searching will start it."
            )
        else:
            self.status_label.setText(
                "Search-service program not found — build it (see Preferences → Web search) "
                "or set its path there."
            )

        self.search_button.setEnabled(enabled)
        self.query_edit.setEnabled(enabled)
        self.engines_edit.setEnabled(enabled)
        self.sessions_refresh_button.setEnabled(enabled or running)
        self._update_lane_availability(enabled)
        self._sync_reference_controls()
        self._sync_session_buttons()

    def _facial_consent(self) -> bool:
        if self.project_service is None:
            return True
        try:
            project = self.project_service.project
            return bool(project is None or project.facial_settings.get("enabled"))
        except Exception:  # noqa: BLE001 - consent probe must not raise
            return True

    def _update_lane_availability(self, enabled: bool) -> None:
        face_ok = enabled and bool(getattr(self.service, "face_lane_available", False))
        face_ok = face_ok and self._facial_consent()
        image_ok = enabled and bool(getattr(self.service, "image_lane_available", False))

        if enabled and not self._facial_consent():
            self.face_radio.setToolTip(
                "Facial analysis is disabled for this project "
                "(Project settings). Enable it there to use the face filter."
            )
        elif enabled and not getattr(self.service, "face_lane_available", False):
            self.face_radio.setToolTip(
                "No face-recognition model is available. Import an ArcFace-style "
                "ONNX model in ML/DL Studio, license it and admit it."
            )
        else:
            self.face_radio.setToolTip(
                "Ranks results by facial similarity to the reference photo.\n"
                "Scores are uncalibrated leads — not proof of identity."
            )
        if enabled and not getattr(self.service, "image_lane_available", False):
            self.image_radio.setToolTip(
                "Needs a CLIP-style image+text model pair, admitted in "
                "ML/DL Studio (tasks 'image_embedding' and 'text_embedding')."
            )
        else:
            self.image_radio.setToolTip(
                "Ranks results by visual similarity to the reference photo, "
                "or to the meaning of your query text when no photo is given."
            )
        self.face_radio.setEnabled(face_ok)
        self.image_radio.setEnabled(image_ok)
        if not face_ok and self.face_radio.isChecked():
            self.none_radio.setChecked(True)
            self._on_lane_changed()
        if not image_ok and self.image_radio.isChecked():
            self.none_radio.setChecked(True)
            self._on_lane_changed()

    # -- lane / reference controls ---------------------------------------------

    def _current_lane(self) -> str:
        if self.face_radio.isChecked():
            return "face"
        if self.image_radio.isChecked():
            return "image"
        return "plain"

    def _on_lane_changed(self) -> None:
        lane = self._current_lane()
        # Only auto-adjust the threshold when it still holds the other
        # lane's default — never override a value the user chose.
        if lane == "face" and abs(self.threshold_spin.value() - 0.20) < 1e-9:
            self.threshold_spin.setValue(0.40)
        elif lane == "image" and abs(self.threshold_spin.value() - 0.40) < 1e-9:
            self.threshold_spin.setValue(0.20)
        if lane == "face":
            self.reference_edit.setPlaceholderText("Reference photo with a clear face…")
            self.threshold_label.setText("Keep results scoring at least")
            self.threshold_hint.setText(
                "Face scores are uncalibrated similarities — leads, not proof of identity."
            )
        elif lane == "image":
            self.reference_edit.setPlaceholderText(
                "Reference photo (leave empty to rank by the query text)"
            )
            self.threshold_hint.setText(
                "Image-model scores for related pictures typically sit near 0.2–0.35."
            )
        else:
            self.threshold_hint.setText("")
        self._sync_reference_controls()

    def _sync_reference_controls(self) -> None:
        lane = self._current_lane()
        enabled = self.search_button.isEnabled() and lane in {"face", "image"}
        # Face lane requires a photo; image lane accepts text-only ranking.
        self.reference_edit.setEnabled(enabled)
        self.reference_button.setEnabled(enabled)
        self.threshold_spin.setEnabled(enabled)
        self.threshold_label.setEnabled(enabled)

    def _browse_reference(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Reference photo",
            self.reference_edit.text() or "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if path:
            self.reference_edit.setText(path)

    # -- task plumbing (cancel + progress + generation) ---------------------------

    def _submit(
        self,
        kind: str,
        fn: Callable[[Any, Any], Any],
        on_done: Callable[[Any], None],
        *,
        supports_progress: bool = False,
        on_cancel: Callable[[], None] | None = None,
        generation: int | None = None,
    ) -> None:
        if self.coordinator is None:
            try:
                on_done(fn(None, None))
            except Exception as exc:  # noqa: BLE001
                self.status(f"Web search failed: {exc}")
            return

        def _job(token: Any, progress: Any) -> Any:
            return fn(token, progress if supports_progress else None)

        task_id = self.coordinator.submit(kind, _job, priority=0)
        self._pending[task_id] = {
            "done": on_done,
            "cancel": on_cancel,
            "progress": supports_progress,
            "generation": generation,
        }
        if supports_progress:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # indeterminate until first update
            self.progress_bar.setFormat("Searching…")
        self.stop_button.setVisible(True)
        self.status("Web search queued — see Tasks")

    def _active_search_tasks(self) -> list[str]:
        if self.coordinator is None:
            return []
        active = []
        for task_id, entry in self._pending.items():
            if entry.get("progress"):
                active.append(task_id)
        return active

    def _stop_search(self) -> None:
        cancelled = 0
        for task_id in list(self._pending):
            if self._pending[task_id].get("progress"):
                self.coordinator.cancel(task_id)
                cancelled += 1
        if cancelled:
            self.status("Cancelling web search…")
        else:
            self.status("No web search is running.")

    def _settle_task_ui(self) -> None:
        if not self._active_search_tasks():
            self.progress_bar.setVisible(False)
            self.stop_button.setVisible(False)

    # -- actions ---------------------------------------------------------------

    def _engines(self) -> list[str] | None:
        names = [part.strip().lower() for part in self.engines_edit.text().split(",")]
        names = [name for name in names if name]
        return names or None

    def _selected_session(self) -> str | None:
        if not self.use_session_check.isChecked():
            return None
        name = self.session_combo.currentData()
        return str(name) if name else None

    def _search(self) -> None:
        text = self.query_edit.text().strip()
        if not text:
            self.status("Enter a search query first.")
            return
        lane = self._current_lane()
        engines = self._engines()
        session = self._selected_session()
        threshold = float(self.threshold_spin.value())
        reference = self.reference_edit.text().strip()
        self._search_generation += 1
        generation = self._search_generation

        def _render(results: Any) -> None:
            self._show_results(results, lane)

        if lane == "face":
            if not reference:
                self.status("The face filter needs a reference photo — Browse… to pick one.")
                return
            self.status_label.setText(f"Searching images of “{text}” by face similarity…")

            def _job(token: Any, progress: Any) -> Any:
                return self.service.search_by_face(
                    text, reference, threshold=threshold, engines=engines,
                    limit=30, session=session, token=token, progress=progress,
                )

            self._submit(
                "websearch.face", _job, _render,
                supports_progress=True, generation=generation,
            )
        elif lane == "image":
            self.status_label.setText(f"Searching images of “{text}” by visual similarity…")

            if reference:

                def _job(token: Any, progress: Any) -> Any:
                    return self.service.search_by_image(
                        text, reference, threshold=threshold, engines=engines,
                        limit=30, session=session, token=token, progress=progress,
                    )
            else:

                def _job(token: Any, progress: Any) -> Any:  # type: ignore[misc]
                    return self.service.search_by_text(
                        text, threshold=threshold, engines=engines,
                        limit=30, session=session, token=token, progress=progress,
                    )

            self._submit(
                "websearch.image", _job, _render,
                supports_progress=True, generation=generation,
            )
        else:
            self._submit(
                "websearch.image",
                lambda token, _progress: self.service.image_search(
                    text, engines=engines, limit=30, session=session
                ),
                _render,
                generation=generation,
            )

    # -- results rendering ---------------------------------------------------------

    def _show_results(self, results: Any, lane: str) -> None:
        items = list(results) if isinstance(results, list) else []
        self._scored_items = items
        self._results = [
            item.result if hasattr(item, "result") and hasattr(item, "score") else item
            for item in items
        ]
        self._rendered_generation = self._search_generation
        self.results_list.clear()
        for item, result in zip(items, self._results, strict=True):
            dims = result.dims_label
            domain = result.source_domain
            score_text = ""
            if hasattr(item, "score") and item.score is not None:
                label = _MODE_LABELS.get(lane, lane)
                score_text = f"{label} {item.score:.3f}".strip()
            meta = " · ".join(
                part for part in (score_text, result.engine, dims, domain) if part
            )
            title = result.title or result.image_url
            list_item = QListWidgetItem(f"#{result.rank}  {title}\n{meta}".strip())
            list_item.setToolTip(result.source_page_url or result.image_url)
            list_item.setData(256, result)  # Qt.UserRole
            list_item.setSizeHint(QSize(list_item.sizeHint().width(), _THUMB_SIZE + 12))
            self.results_list.addItem(list_item)
            self._attach_thumbnail(list_item, result)
        self.count_label.setText(f"{len(self._results)} result(s)")
        if not self._results:
            if lane in {"face", "image"}:
                self.status(
                    "No results passed the similarity filter — try lowering "
                    "the threshold, or untick the filter for plain ranking."
                )
            else:
                self.status("Web search returned no images — try other engines or wording.")
        else:
            self.status(f"Web search returned {len(self._results)} image(s).")
        self.refresh_status()

    def _attach_thumbnail(self, list_item: QListWidgetItem, result: WebImageResult) -> None:
        """Give the row its cached thumbnail icon, or fetch one in the background."""
        key = result.thumbnail_url or result.image_url
        if not key:
            return
        with self._thumb_lock:
            icon = self._thumb_icons.get(key)
        if icon is not None:
            list_item.setIcon(icon)
            return
        self._submit_thumb(key, list_item)

    def _submit_thumb(self, key: str, list_item: QListWidgetItem) -> None:
        if self.coordinator is None:
            icon = self._thumbnail_icon(key)
            if icon is not None:
                list_item.setIcon(icon)
            return

        def _job(_token: Any, _progress: Any) -> Any:
            return self._thumbnail_icon(key)

        task_id = self.coordinator.submit("websearch.thumbnail", _job, priority=2)
        self._pending.setdefault(task_id, {})["thumb_item"] = list_item

    def _thumbnail_icon(self, key: str) -> Any:
        """Small QIcon for a result URL, or None on any failure."""
        import io

        from PIL import Image as PILImage

        from pecha.presentation.qt import QIcon, QPixmap

        try:
            data = download_image(key)
            image = decode_image(data)
        except PechaError:
            return None
        height, width = image.shape[:2]
        scale = _THUMB_SIZE / max(1, min(height, width))
        new_h = max(1, min(height, int(height * scale)))
        new_w = max(1, min(width, int(width * scale)))
        ys = (np.arange(new_h) * height // new_h)
        xs = (np.arange(new_w) * width // new_w)
        small = np.ascontiguousarray(image[ys][:, xs])
        if small.shape[0] < 1 or small.shape[1] < 1:
            return None
        buffer = io.BytesIO()
        PILImage.fromarray(small).save(buffer, format="PNG")
        pixmap = QPixmap()
        if not pixmap.loadFromData(buffer.getvalue(), "PNG"):
            return None
        return QIcon(pixmap)

    def _open_result(self, item: QListWidgetItem) -> None:
        result = item.data(256)
        target = ""
        if isinstance(result, WebImageResult):
            target = result.source_page_url or result.image_url
        if target:
            from pecha.presentation.qt import QDesktopServices

            QDesktopServices.openUrl(QUrl(target))

    # -- save / export ------------------------------------------------------------

    def _selected_results(self) -> list[WebImageResult]:
        selected = []
        for item in self.results_list.selectedItems():
            result = item.data(256)
            if isinstance(result, WebImageResult):
                selected.append(result)
        return selected

    def _save_selected(self) -> None:
        if self.on_import_paths is None:
            self.status("Save-to-project is unavailable in this window.")
            return
        chosen = self._selected_results()
        if not chosen:
            self.status("Select at least one result to save (click rows; Ctrl-click for several).")
            return

        def _download(_token: Any, _progress: Any) -> list[Any]:
            from pecha.infrastructure.paths import cache_home

            # Reused cache folder (no per-save temp leak; also safe for
            # link-mode imports that keep referencing the downloaded file).
            folder = cache_home() / "pecha" / "websearch-downloads"
            folder.mkdir(parents=True, exist_ok=True)
            paths: list[Any] = []
            for index, result in enumerate(chosen):
                data = None
                # Prefer the full image; fall back to the thumbnail.
                for url in (result.image_url, result.thumbnail_url):
                    if not url:
                        continue
                    try:
                        data = download_image(url)
                        break
                    except PechaError:
                        continue  # one bad candidate must not sink the batch
                if data is None:
                    continue
                suffix = _image_suffix(data)
                path = folder / f"websearch-{result.rank}-{index}{suffix}"
                path.write_bytes(data)
                paths.append(path)
            return paths

        def _done(paths: Any) -> None:
            files = list(paths) if isinstance(paths, list) else []
            if files:
                self.on_import_paths(files)
                self.status(f"Saving {len(files)} image(s) to the open project…")
            else:
                self.status("No selected images could be downloaded.")

        self._submit("websearch.save", _download, _done)

    def _export_results(self) -> None:
        if self.exporter is None:
            self.status("Export is unavailable in this window.")
            return
        if not self._scored_items:
            self.status("Run a search first, then export its results.")
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, "Export web-search results", "websearch-results.json",
            "JSON (*.json);;CSV (*.csv)",
        )
        if not path:
            return
        from pathlib import Path

        records = self.service.export_records(
            self._scored_items,
            query=self.query_edit.text().strip(),
            mode=self._current_lane(),
        )

        def _write(_token: Any, _progress: Any) -> str:
            target = Path(path)
            if target.suffix.lower() == ".csv":
                from pecha.infrastructure.export.exporters import write_csv

                columns = [
                    "query", "mode", "rank", "engine", "title", "image_url",
                    "thumbnail_url", "width", "height", "source_page_url",
                    "source_domain", "score",
                ]
                rows = [[record.get(column, "") for column in columns] for record in records]
                write_csv(target, columns, rows)
            else:
                self.exporter.export(target, records, scope="websearch")
            return path

        self._submit(
            "websearch.export", _write,
            lambda written: self.status(f"Exported results to {written}"),
        )

    # -- platform sessions -----------------------------------------------------------

    def _refresh_sessions(self) -> None:
        self._submit(
            "websearch.sessions",
            lambda token, _progress: self.service.sessions(),
            self._show_sessions,
        )

    def _show_sessions(self, sessions: Any) -> None:
        rows = list(sessions) if isinstance(sessions, list) else []
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        for session in rows:
            state = "signed in" if session.has_profile else "no profile"
            self.session_combo.addItem(f"{session.name} ({state})", session.name)
        self.session_combo.blockSignals(False)
        if not rows:
            self.session_combo.addItem("No platforms configured…", None)
        self._sync_session_buttons()
        self.status(
            f"{len(rows)} platform session(s) configured."
            if rows
            else "No platform sessions configured in the engine's settings."
        )

    def _sync_session_buttons(self) -> None:
        has_rows = self.session_combo.count() > 0 and self.session_combo.currentData() is not None
        enabled = self.search_button.isEnabled() or bool(
            self.service and getattr(self.service, "running", False)
        )
        has_pending = self._session_handle is not None
        self.session_login_button.setEnabled(enabled and has_rows and not has_pending)
        self.use_session_check.setEnabled(
            has_rows and enabled and not has_pending
        )
        self.session_finish_button.setVisible(has_pending)
        self.session_finish_button.setEnabled(has_pending)

    def _start_session_login(self) -> None:
        name = self.session_combo.currentData()
        if not name:
            self.status("No platform selected — press Refresh first.")
            return

        def _done(handle: Any) -> None:
            self._session_handle = handle
            self._sync_session_buttons()
            self.status(
                "Browser opened — sign in there (your password stays yours), "
                "then press Finish sign-in. Closing that browser also finishes."
            )

        self._submit(
            "websearch.session-login",
            lambda token, _progress: self.service.start_session_login(str(name)),
            _done,
        )

    def _finish_session_login(self) -> None:
        handle, self._session_handle = self._session_handle, None
        self._sync_session_buttons()
        if handle is None:
            return

        def _done(_code: Any) -> None:
            self.status("Sign-in finished — refreshing platform sessions.")
            self._refresh_sessions()

        self._submit(
            "websearch.session-finish",
            lambda token, _progress: self.service.finish_session_login(handle),
            _done,
        )

    # -- coordinator callbacks ---------------------------------------------------

    def _task_finished(self, task_id: str, result: Any) -> None:
        entry = self._pending.pop(task_id, None)
        if entry is None:
            return
        if "thumb_item" in entry:
            item = entry["thumb_item"]
            if result is not None and item is not None:
                try:
                    item.setIcon(result)
                except RuntimeError:
                    pass  # list was cleared while the thumbnail downloaded
            return
        self._settle_task_ui()
        generation = entry.get("generation")
        if generation is not None and generation != self._search_generation:
            # A newer search was issued while this one ran; its results
            # supersede whatever this older completion would render.
            self.status("A newer search is in progress — discarding older results.")
            return
        entry["done"](result)

    def _task_failed(self, task_id: str, message: str) -> None:
        entry = self._pending.pop(task_id, None)
        if entry is None:
            return
        if "thumb_item" in entry:
            return  # missing thumbnails are cosmetic
        self._settle_task_ui()
        self.status(f"Web search failed: {message}")
        self.refresh_status()

    def _task_cancelled(self, task_id: str) -> None:
        entry = self._pending.pop(task_id, None)
        if entry is None or "thumb_item" in entry:
            return
        self._settle_task_ui()
        cancel_cb = entry.get("cancel")
        if cancel_cb is not None:
            cancel_cb()
        else:
            self.status("Web search cancelled.")
            self.refresh_status()

    def _task_progress(self, task_id: str, fraction: float, message: str) -> None:
        entry = self._pending.get(task_id)
        if entry is None or not entry.get("progress"):
            return
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(int(max(0.0, min(1.0, fraction)) * 100))
        if message:
            self.progress_bar.setFormat(f"{message}")
