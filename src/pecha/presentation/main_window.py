"""Main window: shells, menus, docks and use-case wiring (FR-013)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from pecha import APP_NAME_BANGLA, APP_NAME_EN
from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService, collect_records
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.project_service import ProjectService
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.domain.entities import ImageAsset, Project, RegionOfInterest
from pecha.domain.value_objects import Rect
from pecha.presentation.browser import AssetBrowser
from pecha.presentation.commands import (
    AddRoiCommand,
    RemoveRoiCommand,
    UpdateRoiCommand,
)
from pecha.presentation.console import ConsolePanel, TaskPanel
from pecha.presentation.dialogs import (
    AboutDialog,
    ExportDialog,
    HelpDialog,
    ImportOptionsDialog,
    NewProjectDialog,
    PreferencesDialog,
    RecoveryDialog,
    RunAnalysisDialog,
    ShortcutsDialog,
)
from pecha.presentation.panels import InfoTabs
from pecha.presentation.qt import (
    QAction,
    QActionGroup,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QIcon,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QSize,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QToolButton,
    Qt,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from pecha.presentation.shortcuts import (
    PAGE_SHORTCUTS,
    SC_CANCEL_TASK,
    SC_CLEAR_COLLECTION,
    SC_CYCLE_PAGE,
    SC_CYCLE_PAGE_PREV,
    SC_DOCK_ACTIVITY,
    SC_DOCK_LIBRARY,
    SC_DOCK_TASKS,
    SC_DOCK_TOOLS,
    SC_FOCUS_FILTER,
    SC_FOCUS_MATRIX_X,
    SC_FOCUS_TOOL_SEARCH,
    SC_FOCUS_VIEWER,
    SC_INSPECTOR_FACIAL,
    SC_INSPECTOR_INFORMATION,
    SC_INSPECTOR_ML,
    SC_NEXT_ASSET,
    SC_PREV_ASSET,
    SC_RESET_LAYOUT,
    SC_SHORTCUTS_DIALOG,
    SC_TOOL_APPLY,
    SC_TOOL_PREVIEW,
    SC_TOOL_RESET,
    SC_ZOOM_IN,
    SC_ZOOM_OUT,
)
from pecha.presentation.theme import ThemeManager
from pecha.presentation.viewer import ViewerPanel
from pecha.presentation.workspace_context import WorkspaceContext

log = logging.getLogger("pecha.presentation.main")

#: Version of the persisted dock/window layout (PCH-UI-001 §16.4). Older
#: saved states lack ``ui/layout_version`` and fall back to the default
#: preset instead of leaving docks missing.
LAYOUT_STATE_VERSION = 2

#: Central workspace pages in fixed order (PCH-UI-001 §6.1).
WORKSPACE_PAGES: tuple[str, ...] = ("viewer", "matrix", "results", "workflows")
WORKSPACE_PAGE_TITLES: dict[str, str] = {
    "viewer": "Viewer",
    "matrix": "Matrix",
    "results": "Results",
    "workflows": "Workflows",
}


def _dock_features() -> Any:
    return (
        QDockWidget.DockWidgetFeature.DockWidgetMovable
        | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        | QDockWidget.DockWidgetFeature.DockWidgetClosable
    )


class MainWindow(QMainWindow):
    def __init__(
        self,
        settings: SettingsService,
        coordinator: TaskCoordinator,
        project_service: ProjectService,
        import_service: ImportService,
        analysis_service: AnalysisService,
        export_service: ExportService,
        logging_service: LoggingService,
        theme: ThemeManager,
        registry: Any,
        result_manager: Any | None = None,
        processing_service: Any | None = None,
        facial_service: Any | None = None,
        studio_service: Any | None = None,
        workflow_service: Any | None = None,
        biometric_service: Any | None = None,
        websearch_service: Any | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.coordinator = coordinator
        self.projects = project_service
        self.imports = import_service
        self.analysis = analysis_service
        self.exporter = export_service
        self.logging_service = logging_service
        self.theme = theme
        self.registry = registry
        # Phase 2 services (PCH-SRS-002): build defaults when the composition
        # root did not inject them (keeps the 1.0 constructor working).
        if processing_service is None or facial_service is None or result_manager is None \
                or studio_service is None or workflow_service is None:
            from pecha.application.facial.service import FacialService
            from pecha.application.image_tools.service import ProcessingService
            from pecha.application.ml_studio.service import StudioService
            from pecha.application.results.manager import ResultManager
            from pecha.application.workflows.service import WorkflowService
            from pecha.domain.operations import build_catalogue
            from pecha.infrastructure.image_processing.resolver import BackendResolver

            store = project_service.store
            operations = build_catalogue()
            resolver = BackendResolver()
            result_manager = result_manager or ResultManager(store, project_service)
            processing_service = processing_service or ProcessingService(
                registry, store, project_service, coordinator,
                operations=operations, resolver=resolver,
            )
            facial_service = facial_service or FacialService(registry, store, project_service)
            if studio_service is None:
                from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime
                from pecha.infrastructure.model_storage.store import ModelStore

                studio_service = StudioService(
                    registry, store, project_service,
                    models=ModelStore(), runtime=OnnxRuntime(),
                )
            workflow_service = workflow_service or WorkflowService(
                registry, store, project_service, operations=operations, resolver=resolver,
            )
        if biometric_service is None:
            from pecha.application.biometrics.service import (
                BiometricService,
                arcface_embedder_factory,
            )
            from pecha.infrastructure.biometric.landmarks import landmarks_provider_factory

            biometric_service = BiometricService(
                registry, project_service.store, project_service,
                embedder_factory=arcface_embedder_factory(
                    studio_service.models, studio_service.runtime
                ),
                landmarks_factory=landmarks_provider_factory(
                    studio_service.models, studio_service.runtime
                ),
            )
        if websearch_service is None:
            from pecha.application.websearch.faces import FaceSearchPipeline
            from pecha.application.websearch.images import ImageSearchPipeline
            from pecha.application.websearch.service import WebSearchService
            from pecha.infrastructure.biometric.landmarks import (
                landmarks_provider_factory as _landmarks_factory,
            )
            from pecha.infrastructure.websearch.clip import (
                image_embedder_factory as _clip_image_factory,
            )
            from pecha.infrastructure.websearch.clip import (
                text_embedder_factory as _clip_text_factory,
            )

            websearch_service = WebSearchService(
                settings,
                face_pipeline=FaceSearchPipeline(
                    embedder_factory=arcface_embedder_factory(
                        studio_service.models, studio_service.runtime
                    ),
                    landmarks_factory=_landmarks_factory(
                        studio_service.models, studio_service.runtime
                    ),
                ),
                image_pipeline=ImageSearchPipeline(
                    image_embedder_factory=_clip_image_factory(
                        studio_service.models, studio_service.runtime
                    ),
                    text_embedder_factory=_clip_text_factory(
                        studio_service.models, studio_service.runtime
                    ),
                ),
            )
        self.websearch = websearch_service
        self.results = result_manager
        self.processing = processing_service
        self.facial = facial_service
        self.studio = studio_service
        self.workflows = workflow_service
        self.biometrics = biometric_service
        self.project: Project | None = None
        self._metadata_cache: dict[str, Any] = {}
        self._metadata_tasks: dict[str, str] = {}
        self._analysis_tasks: dict[str, str] = {}
        self._selected_roi: str | None = None
        self._pending_roi_measure: str | None = None
        self._closing = False
        self._applying_layout = False
        self._layout_actions: dict[str, Any] = {}
        self.workspace_context = WorkspaceContext(self)
        self.context = self.workspace_context  # short alias
        self._roi_timer = self._make_roi_timer()

        self.setWindowTitle(f"{APP_NAME_BANGLA} — {APP_NAME_EN}")
        self.setWindowIcon(QIcon(str(Path(__file__).parent / "resources" / "pecha.svg")))
        self.setMinimumSize(760, 480)
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self.setDockOptions(
            QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AllowNestedDocks
            | QMainWindow.DockOption.AnimatedDocks
        )

        self.viewer = ViewerPanel(registry, coordinator)
        # Central widget is replaced by the four-page workspace stack once
        # the Phase-2 panels exist (``_build_central_workspace``, §6).
        self.setCentralWidget(self.viewer)
        self.info = InfoTabs()
        self.browser = AssetBrowser(import_service, thumbnail_size=settings.thumbnail_size())
        self.console = ConsolePanel(logging_service)
        self.tasks = TaskPanel(coordinator)

        self._build_navigation()
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_status_bar()
        self._wire_signals()
        self._restore_window_state()
        self._apply_saved_layout_preset()
        self._restore_workspace_state()
        self._update_project_ui()

    # ------------------------------------------------------------------ timers
    def _make_roi_timer(self) -> Any:
        from pecha.qtcore import QTimer

        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(250)
        timer.timeout.connect(self._measure_pending_roi)
        return timer

    # ------------------------------------------------------------------- shell
    def _build_navigation(self) -> None:
        self.project_panel = QWidget()
        layout = QVBoxLayout(self.project_panel)
        self.project_title = QLabel("No project open")
        self.project_title.setStyleSheet("font-size: 16px; font-weight: 600; padding: 8px;")
        self.project_title.setWordWrap(True)
        self.project_summary = QLabel("Create or open a project to begin.")
        self.project_summary.setWordWrap(True)
        self.project_summary.setStyleSheet("padding: 0 8px 8px 8px; color: #8a939d;")
        self.recent_list = QListWidget()
        self.recent_list.setMinimumHeight(40)
        self.recent_list.setMaximumHeight(150)
        self.recent_list.itemActivated.connect(self._open_recent_item)
        self.recent_label = QLabel("Recent projects")
        self.recent_label.setStyleSheet("padding: 8px; color: #8a939d;")
        layout.addWidget(self.project_title)
        layout.addWidget(self.project_summary)
        layout.addWidget(self.recent_label)
        layout.addWidget(self.recent_list)
        layout.addStretch(1)

        # Scroll-wrap the Project page so its minimum height cannot force
        # the Library dock taller than the space above the bottom docks.
        from pecha.presentation.qt import QScrollArea

        project_scroll = QScrollArea()
        project_scroll.setWidgetResizable(True)
        project_scroll.setWidget(self.project_panel)
        project_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.project_panel = project_scroll

        self.library_tabs = QTabWidget()
        self.library_tabs.addTab(self.browser, "Image Library")
        self.library_tabs.addTab(self.project_panel, "Project")
        # Navigation shortcuts (Projects / Image Library / Analysis / Tasks /
        # Settings / About) live on the top toolbar — see ``nav_actions`` in
        # ``_build_actions`` and ``_build_toolbar``. There is no Navigate dock.

    def _build_docks(self) -> None:
        # Left group (§5): Library / Tools tabified. Tools is
        # created in ``_build_phase2_docks`` and tabified onto this group.
        self.library_dock = QDockWidget("Library", self)
        self.library_dock.setObjectName("dock.library")
        self.library_dock.setWidget(self.library_tabs)
        self.library_dock.setMinimumWidth(220)
        self.library_dock.setMinimumHeight(120)
        self.library_dock.setFeatures(_dock_features())
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.library_dock)
        self.library_dock.raise_()

        # Right group (§7): ONE unified Inspector dock whose QTabWidget
        # holds Information / Facial / ML/DL Studio. Facial and Studio
        # panels are added as tabs in ``_build_phase2_docks``.
        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setObjectName("inspector.tabs")
        self.inspector_tabs.addTab(self.info, "Information")
        self.inspector_tabs.setTabToolTip(0, "Information — overview, metadata, statistics, histogram, ROIs")
        self.inspector_widget = self.inspector_tabs
        self.inspector_dock = QDockWidget("Inspector", self)
        self.inspector_dock.setObjectName("dock.inspector")
        self.inspector_dock.setWidget(self.inspector_tabs)
        self.inspector_dock.setMinimumWidth(300)
        self.inspector_dock.setFeatures(_dock_features())
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.inspector_dock)
        # Back-compat alias: the Information tab used to be its own dock.
        self.info_dock = self.inspector_dock
        self.inspector_tabs.currentChanged.connect(self._on_inspector_tab_changed)

        # Bottom group (§8): exactly Activity Console + Tasks, tabified.
        self.console_dock = QDockWidget("Activity Console", self)
        self.console_dock.setObjectName("dock.activity_console")
        self.console_dock.setWidget(self.console)
        self.console_dock.setMinimumHeight(100)
        self.console_dock.setFeatures(_dock_features())
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)
        self.activity_console_dock = self.console_dock

        self.tasks_dock = QDockWidget("Tasks", self)
        self.tasks_dock.setObjectName("dock.tasks")
        self.tasks_dock.setWidget(self.tasks)
        self.tasks_dock.setMinimumHeight(100)
        self.tasks_dock.setFeatures(_dock_features())
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.tasks_dock)
        self.tabifyDockWidget(self.console_dock, self.tasks_dock)
        self.console_dock.raise_()
        self.resizeDocks(
            [self.library_dock, self.inspector_dock], [280, 370], Qt.Orientation.Horizontal
        )
        self.resizeDocks([self.console_dock], [190], Qt.Orientation.Vertical)
        self._build_phase2_docks()

    def _phase2_asset(self) -> Any:
        return self.browser.current_asset() if hasattr(self, "browser") else None

    def _load_asset_array(self, asset: Any) -> Any:
        if asset is None:
            return None
        return self.registry.read(self.projects.asset_path(asset)).array

    def _build_phase2_docks(self) -> None:
        """Phase-2 panels placed per PCH-UI-001: Tools tabified on the left,
        Facial/Studio as Inspector tabs, Matrix/Results/Workflows as central
        workspace pages (not docks)."""
        from pecha.presentation.phase2 import (
            FacialPanel,
            HistoryPanel,
            MatrixInspector,
            StudioPanel,
            ToolsPanel,
            WorkflowPanel,
        )

        def dock(
            name: str, title: str, widget: Any, area: Any,
            min_w: int = 260, min_h: int = 140,
        ) -> Any:
            d = QDockWidget(title, self)
            d.setObjectName(name)
            d.setWidget(widget)
            d.setToolTip(title)
            d.setMinimumWidth(min_w)
            d.setMinimumHeight(min_h)
            d.setFeatures(_dock_features())
            self.addDockWidget(area, d)
            return d

        left = Qt.DockWidgetArea.LeftDockWidgetArea

        self.tools_panel = ToolsPanel(
            self.processing, self._phase2_asset, self.status_message,
            on_preview=lambda arr, title: (self.show_workspace_page("viewer"), self.viewer.show_array(arr, title)),
            settings=self.settings,
        )
        self.tools_dock = dock("dock.tools", "Tools", self.tools_panel, left, min_w=360, min_h=190)
        # Tools shares the Library tab group (full left-column height when raised).
        self.tabifyDockWidget(self.library_dock, self.tools_dock)
        # The Tools panel is a two-column layout (catalogue + inspector), so
        # the left dock must widen when its tab is raised and shrink back for
        # the narrow Library/Navigate tabs. Presets set their own widths and
        # are excluded via _applying_layout.
        self.tools_dock.visibilityChanged.connect(self._on_left_dock_visibility)
        self.library_dock.visibilityChanged.connect(self._on_left_dock_visibility)

        # Central-page panels (created here; mounted by _build_central_workspace).
        self.history_panel = HistoryPanel(
            self.results, self._phase2_asset, self.status_message,
            processing=self.processing,
            load_asset_array=self._load_asset_array,
        )
        self.results_panel = self.history_panel

        self.matrix_panel = MatrixInspector(
            self._load_asset_array, self._phase2_asset, self.status_message
        )

        self.workflow_panel = WorkflowPanel(
            self.workflows, self._phase2_asset, self.status_message
        )
        self.workflows_panel = self.workflow_panel

        # Inspector tabs 2 and 3 (§7): Facial, then ML/DL Studio.
        self.facial_panel = FacialPanel(
            self.facial, self._phase2_asset, self.results, self.status_message,
            project_service=self.projects,
            on_overlays=lambda payload: self.viewer.set_face_overlays(payload),
            processing=self.processing,
            biometrics=self.biometrics,
            coordinator=self.coordinator,
            on_open_image=lambda path: self._open_test_image(path),
        )
        self.inspector_tabs.addTab(self.facial_panel, "Facial")
        self.inspector_tabs.setTabToolTip(1, "Facial Analysis")

        self.studio_panel = StudioPanel(
            self.studio, self._phase2_asset, self.status_message,
            results=self.results,
            on_overlays=lambda payload: self.viewer.set_face_overlays(payload),
            settings=self.settings,
            coordinator=self.coordinator,
        )
        self.inspector_tabs.addTab(self.studio_panel, "ML/DL Studio")
        self.inspector_tabs.setTabToolTip(2, "ML/DL Studio")
        self.ml_studio_panel = self.studio_panel

        # Inspector tab 4: Web Search (opt-in; local engine sidecar).
        from pecha.presentation.websearch import WebSearchPanel

        self.websearch_panel = WebSearchPanel(
            self.websearch, self.coordinator, self.status_message,
            settings=self.settings,
            project_service=self.projects,
            on_import_paths=lambda paths: self.imports.import_paths(list(paths)),
            exporter=self.exporter,
        )
        self.inspector_tabs.addTab(self.websearch_panel, "Web Search")
        self.inspector_tabs.setTabToolTip(3, "Web Search — public image engines via the local engine")

        self._build_central_workspace()

        # Initial dock sizes (after all splits/tabify).
        self.resizeDocks(
            [self.library_dock, self.inspector_dock], [280, 370], Qt.Orientation.Horizontal
        )
        self.resizeDocks([self.console_dock], [190], Qt.Orientation.Vertical)
        self.library_dock.raise_()
        self.console_dock.raise_()

        # The only true Phase-2 dock; Matrix/Results/Workflows/Facial/Studio
        # are central pages / inspector tabs under PCH-UI-001.
        self.phase2_docks = [self.tools_dock]
        # Wire completion signals. Panels must refresh whenever a service
        # produces new data — not only on asset/project selection.
        try:
            self.processing.processing_finished.connect(self._on_processing_finished)
            self.processing.processing_failed.connect(
                lambda asset_id, msg: self.status_message(f"Processing failed: {msg}"))
            self.processing.status.connect(self.status_message)
            self.facial.faces_ready.connect(lambda _aid, _faces: self._refresh_phase2())
            self.facial.status.connect(lambda _msg: self._refresh_phase2())
            self.facial.facial_enabled.connect(lambda: self._refresh_phase2())
            self.facial.facial_disabled.connect(lambda: self._refresh_phase2())
            self.workflows.workflow_finished.connect(lambda _run: self._refresh_phase2())
            self.workflows.workflow_needs_review.connect(lambda _run: self._refresh_phase2())
            self.workflows.workflow_failed.connect(lambda _err: self._refresh_phase2())
            self.studio.models_changed.connect(lambda: self.studio_panel.refresh())
            self.studio.inference_finished.connect(
                lambda _rid, _art: (self.studio_panel._refresh_runs(), self.history_panel.refresh()))
            self.studio.inference_failed.connect(
                lambda _rid, _err: self.studio_panel._refresh_runs())
        except Exception:
            pass

    # ------------------------------------------------------------- left docks
    TOOLS_DOCK_WIDTH = 480
    LIBRARY_DOCK_WIDTH = 280

    def _on_left_dock_visibility(self, visible: bool) -> None:
        """Track the raised left-dock tab and give it an appropriate width."""
        if not visible:
            return
        dock = self.sender()
        if dock not in (self.tools_dock, self.library_dock):
            return
        self._apply_left_dock_width()

    def _apply_left_dock_width(self) -> None:
        if getattr(self, "_applying_layout", False) or self._closing:
            return
        if self.tools_dock.isVisible():
            width = max(self.TOOLS_DOCK_WIDTH, self.tools_dock.minimumWidth())
        else:
            width = max(self.LIBRARY_DOCK_WIDTH, self.library_dock.minimumWidth())
        if abs(self.library_dock.width() - width) < 8:
            return
        self.resizeDocks([self.library_dock], [width], Qt.Orientation.Horizontal)

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        # Dock widths cannot be applied before the window has a geometry.
        from pecha.qtcore import QTimer

        QTimer.singleShot(0, self._apply_left_dock_width)

    # ------------------------------------------------------- central workspace
    def _build_central_workspace(self) -> None:
        """Four switchable central pages (§6): Viewer / Matrix / Results / Workflows."""
        container = QWidget(self)
        container.setObjectName("workspace.central")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        switcher = QWidget(container)
        switcher.setObjectName("workspace.switcher")
        row = QHBoxLayout(switcher)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(2)
        self.workspace_buttons: dict[str, Any] = {}
        self.workspace_switcher_group = QButtonGroup(switcher)
        self.workspace_switcher_group.setExclusive(True)
        for page in WORKSPACE_PAGES:
            button = QToolButton(switcher)
            button.setText(WORKSPACE_PAGE_TITLES[page])
            button.setCheckable(True)
            button.setToolTip(f"{WORKSPACE_PAGE_TITLES[page]} workspace page")
            button.setAccessibleName(f"{WORKSPACE_PAGE_TITLES[page]} page")
            button.setObjectName(f"workspace.button.{page}")
            button.clicked.connect(lambda _checked=False, pg=page: self.show_workspace_page(pg))
            self.workspace_switcher_group.addButton(button)
            self.workspace_buttons[page] = button
            row.addWidget(button)
        row.addStretch(1)
        layout.addWidget(switcher)
        self.workspace_switcher = switcher

        self.workspace_stack = QStackedWidget(container)
        self.workspace_stack.setObjectName("workspace.stack")
        self.viewer_page = self.viewer
        self.matrix_page = self.matrix_panel
        self.results_page = self.history_panel
        self.workflows_page = self.workflow_panel
        self.workspace_pages: dict[str, Any] = {
            "viewer": self.viewer_page,
            "matrix": self.matrix_page,
            "results": self.results_page,
            "workflows": self.workflows_page,
        }
        for page in WORKSPACE_PAGES:
            self.workspace_stack.addWidget(self.workspace_pages[page])
        self.workspace_stack.currentChanged.connect(self._on_workspace_stack_changed)
        layout.addWidget(self.workspace_stack, 1)

        self.central_workspace = container
        self.setCentralWidget(container)
        self.show_workspace_page("viewer")

    def show_workspace_page(self, page: str) -> None:
        """Activate a central page by name or index without changing asset/project."""
        if isinstance(page, int):
            page = WORKSPACE_PAGES[max(0, min(len(WORKSPACE_PAGES) - 1, page))]
        page = str(page).lower()
        aliases = {"image": "viewer", "history": "results", "workflow": "workflows"}
        page = aliases.get(page, page)
        if page not in WORKSPACE_PAGES:
            page = "viewer"
        stack = getattr(self, "workspace_stack", None)
        if stack is None:
            return
        stack.blockSignals(True)
        stack.setCurrentWidget(self.workspace_pages[page])
        stack.blockSignals(False)
        self._sync_workspace_switcher(page)
        self.workspace_context.set_workspace_page(page)
        self._update_status_bar_for_page(page)
        # Persisted on close by _save_window_state (§16), not live: a live
        # write would defeat _restore_workspace_state at startup ordering.

    # Alias spellings used by navigation/tests.
    def set_workspace_page(self, page: str) -> None:
        self.show_workspace_page(page)

    def current_workspace_page(self) -> str:
        return self.workspace_context.current_workspace_page

    def _sync_workspace_switcher(self, page: str) -> None:
        for name, button in getattr(self, "workspace_buttons", {}).items():
            button.setChecked(name == page)
        for name, action in getattr(self, "workspace_actions", {}).items():
            action.setChecked(name == page)

    def _on_workspace_stack_changed(self, _index: int) -> None:
        widget = self.workspace_stack.currentWidget()
        for name, page_widget in self.workspace_pages.items():
            if page_widget is widget:
                self._sync_workspace_switcher(name)
                self.workspace_context.set_workspace_page(name)
                self._update_status_bar_for_page(name)
                break

    def _update_status_bar_for_page(self, page: str) -> None:
        # §9: pixel/zoom fields are page-relevant only in Viewer/Matrix.
        pixel = getattr(self, "pixel_label", None)
        zoom = getattr(self, "zoom_label", None)
        if pixel is not None:
            pixel.setVisible(page in {"viewer", "matrix"})
        if zoom is not None:
            zoom.setVisible(page == "viewer")

    # ------------------------------------------------------------- inspector
    def show_inspector_tab(self, tab: int | str) -> None:
        """Activate an Inspector tab: 0 Information, 1 Facial, 2 ML/DL Studio (or by name)."""
        if isinstance(tab, str):
            key = tab.lower()
            tab = {"information": 0, "info": 0, "facial": 1, "facial analysis": 1,
                   "ml/dl studio": 2, "ml studio": 2, "studio": 2}.get(key, 0)
        index = max(0, min(2, int(tab)))
        tabs = getattr(self, "inspector_tabs", None)
        if tabs is None:
            return
        self.inspector_dock.show()
        tabs.blockSignals(True)
        tabs.setCurrentIndex(index)
        tabs.blockSignals(False)
        self.workspace_context.set_inspector_tab(index)
        for act in getattr(self, "inspector_actions", {}).values():
            act.setChecked(int(act.data()) == index)

    def current_inspector_tab(self) -> int:
        return self.workspace_context.current_inspector_tab

    def _on_inspector_tab_changed(self, index: int) -> None:
        self.workspace_context.set_inspector_tab(index)

    def _view_artifact(self, artifact: Any) -> None:
        try:
            payload = self.results.load(artifact.artifact_id)
        except Exception as exc:  # noqa: BLE001
            self.status_message(f"Could not view artifact: {exc}")
            return
        import numpy as np

        if isinstance(payload, np.ndarray):
            label = artifact.metadata.get("label", artifact.produced_by or artifact.artifact_type)
            self.show_workspace_page("viewer")
            self.viewer.show_array(payload, f"{label} · {artifact.artifact_type}")
            self.workspace_context.set_selected_derived_asset(artifact.artifact_id)
            self.status_message(f"Viewing {artifact.artifact_id}")
        else:
            # Geometry/model results (detections, landmarks): draw them on
            # the image as overlays; readable text lives in Results detail.
            from pecha.presentation.phase2 import _overlay_payload_from_result

            overlay = _overlay_payload_from_result(payload)
            if overlay is not None:
                self.show_workspace_page("viewer")
                self.viewer.set_face_overlays(overlay)
                count = len(overlay.get("boxes", [])) + len(overlay.get("landmarks", []))
                self.status_message(
                    f"Showing {count} result element(s) on the image — details in Results"
                )
            else:
                self.status_message(f"{artifact.artifact_type} artifact — see Results detail")

    def _open_test_image(self, path: Any) -> None:
        """Open a biometric test-set image in the Viewer (double-click row)."""
        try:
            data = self.registry.read(path)
        except Exception as exc:  # noqa: BLE001
            self.status_message(f"Could not open test image: {exc}")
            return
        self.show_workspace_page("viewer")
        self.viewer.show_array(data.array, f"{pathlib.Path(path).name} · test image")

    def _on_processing_finished(self, _task_id: str, artifact: Any) -> None:
        self.history_panel.refresh()
        self.matrix_panel.set_asset(self._phase2_asset())
        # Tools/Facial apply completion shows the new artifact in the Viewer
        # (established flow). Results-tab visualization itself never touches
        # the Viewer — HistoryPanel no longer routes through here.
        self._view_artifact(artifact)

    def _refresh_phase2(self) -> None:
        asset = self._phase2_asset()
        for panel, method in (
            (getattr(self, "history_panel", None), "refresh"),
            (getattr(self, "facial_panel", None), "refresh"),
            (getattr(self, "studio_panel", None), "refresh"),
            (getattr(self, "workflow_panel", None), "refresh"),
        ):
            if panel is not None:
                try:
                    getattr(panel, method)()
                except Exception:
                    pass
        if getattr(self, "matrix_panel", None) is not None:
            try:
                self.matrix_panel.set_asset(asset)
            except Exception:
                pass

    # ------------------------------------------------------------------ actions
    def _action(
        self,
        text: str,
        slot: Any,
        shortcut: str | None = None,
        *,
        icon: Any = None,
        checkable: bool = False,
    ) -> QAction:
        action = QAction(text, self)
        # Every clickable control carries a tooltip with the full wording;
        # toolbar/menu labels stay short so they never overflow narrow windows.
        action.setToolTip(text.removesuffix("…"))
        if shortcut:
            action.setShortcut(shortcut)
        if icon is not None:
            action.setIcon(icon)
        action.setCheckable(checkable)
        action.triggered.connect(slot)
        return action

    def _build_actions(self) -> None:
        style = self.style()
        self.act_new = self._action("New…", self.new_project, "Ctrl+N")
        self.act_open = self._action("Open…", self.open_project, "Ctrl+O")
        self.act_save = self._action("Save", self.save_project, "Ctrl+S")
        self.act_save_as = self._action("Save As…", self.save_project_as, "Ctrl+Shift+S")
        self.act_close = self._action("Close", self.close_project, "Ctrl+W")
        self.act_import = self._action("Import…", self.import_images, "Ctrl+I")
        self.act_export = self._action("Export…", self.export_analysis, "Ctrl+E")
        self.act_quit = self._action("Quit", self.close, "Ctrl+Q")
        self.act_undo = self._action("Undo", self._undo, "Ctrl+Z")
        self.act_redo = self._action("Redo", self._redo, "Ctrl+Shift+Z")
        self.act_preferences = self._action("Preferences…", self.show_preferences, "Ctrl+,")
        self.act_run_analysis = self._action("Run Analysis…", self.run_analysis, "F5")
        self.act_cancel_tasks = self._action("Cancel Task", self.cancel_selected_task, SC_CANCEL_TASK)
        self.act_fit = self._action("Fit", self.viewer.fit, "Ctrl+0")
        self.act_actual = self._action("Actual", self.viewer.actual_size, "Ctrl+1")
        self.act_roi_mode = self._action(
            "ROI Mode", self._toggle_roi_mode, "R", checkable=True
        )
        self.act_remove = self._action("Remove", self.remove_selected, "Delete")
        self.act_clear = self._action("Clear…", self.clear_collection, SC_CLEAR_COLLECTION)
        self.act_about = self._action("About", self.show_about)
        self.act_help = self._action(
            "Conventions & Shortcuts…", self.show_help, "F1"
        )
        self.act_recovery = self._action("Recover Session…", self.show_recovery)
        for _act, _tip in (
            (self.act_new, "New Project… (create a project folder)"),
            (self.act_open, "Open Project…"),
            (self.act_save, "Save Project"),
            (self.act_save_as, "Save Project As… (copy to a new folder)"),
            (self.act_close, "Close Project"),
            (self.act_import, "Import Images…"),
            (self.act_export, "Export Analysis… (statistics, histograms, ROIs)"),
            (self.act_roi_mode, "ROI Selection Mode (draw / edit regions of interest)"),
            (self.act_remove, "Remove Selected Images from the project"),
            (self.act_clear, "Clear Collection… (remove all images)"),
            (self.act_fit, "Fit to Window"),
            (self.act_actual, "Actual Size (100%)"),
            (self.act_about, "About পেঁচা"),
            (self.act_help, "Numerical Conventions & Shortcuts…"),
            (self.act_recovery, "Recover Previous Session… (autosave journal)"),
            (self.act_cancel_tasks, "Cancel Selected Task"),
        ):
            _act.setToolTip(_tip)
        self.act_reset_layout = self._action("Reset Layout", self.reset_layout)
        self.act_reset_layout.setToolTip("Reset Layout (restore default dock arrangement)")
        # Top-bar navigation (replaces the former Navigate dock): the same
        # destinations, as toolbar actions. Settings/About reuse the existing
        # menu actions so shortcuts (Ctrl+,) stay single-sourced.
        self.nav_actions: dict[str, QAction] = {}
        for _label, _tip in (
            ("Projects", "Show the Project panel"),
            ("Image Library", "Show the Image Library"),
            ("Analysis", "Show Inspector › Statistics"),
            ("Tasks", "Show the Tasks panel"),
        ):
            _act = self._action(
                _label,
                lambda _checked=False, target=_label: self._on_navigation(target),
            )
            _act.setToolTip(_tip)
            self.nav_actions[_label] = _act
        self.nav_actions["Settings"] = self.act_preferences
        self.nav_actions["About"] = self.act_about
        self.act_open_logs = self._action("Open Log Folder", self.open_log_folder)
        self.act_open_logs.setToolTip("Open Log Folder")

        # --- shortcut registry actions (shortcuts.py is the source of truth)
        self.act_zoom_in = self._action("Zoom In", lambda: self.viewer.canvas.zoom_by(1.25), SC_ZOOM_IN)
        self.act_zoom_out = self._action("Zoom Out", lambda: self.viewer.canvas.zoom_by(0.8), SC_ZOOM_OUT)
        self.act_next_asset = self._action("Next Image", lambda: self._select_relative_asset(1), SC_NEXT_ASSET)
        self.act_prev_asset = self._action("Previous Image", lambda: self._select_relative_asset(-1), SC_PREV_ASSET)
        self.act_cycle_page = self._action(
            "Next Workspace Page", lambda: self._cycle_workspace_page(1), SC_CYCLE_PAGE)
        self.act_cycle_page_prev = self._action(
            "Previous Workspace Page", lambda: self._cycle_workspace_page(-1), SC_CYCLE_PAGE_PREV)
        self.act_focus_filter = self._action("Focus Filename Filter", self._focus_filter, SC_FOCUS_FILTER)
        self.act_focus_tool_search = self._action("Focus Tool Search", self._focus_tool_search, SC_FOCUS_TOOL_SEARCH)
        self.act_focus_viewer = self._action("Focus Viewer", self._focus_viewer, SC_FOCUS_VIEWER)
        self.act_focus_matrix_x = self._action("Focus Matrix X Origin", self._focus_matrix_x, SC_FOCUS_MATRIX_X)
        self.act_tool_preview = self._action(
            "Preview Operation", lambda: self.tools_panel._do_preview(), SC_TOOL_PREVIEW)
        self.act_tool_apply = self._action(
            "Apply Operation", lambda: self.tools_panel._apply(), SC_TOOL_APPLY)
        self.act_tool_reset = self._action(
            "Reset Operation Parameters", lambda: self.tools_panel._reset(), SC_TOOL_RESET)
        self.act_shortcuts = self._action(
            "Keyboard Shortcuts…", self.show_shortcuts, SC_SHORTCUTS_DIALOG)
        self.act_reset_layout.setShortcut(SC_RESET_LAYOUT)
        self.inspector_group = QActionGroup(self)
        self.inspector_group.setExclusive(True)
        self.inspector_actions: dict[str, QAction] = {}
        for label, tab, shortcut_key in (
            ("Information", 0, SC_INSPECTOR_INFORMATION),
            ("Facial", 1, SC_INSPECTOR_FACIAL),
            ("ML/DL Studio", 2, SC_INSPECTOR_ML),
        ):
            act = QAction(label, self, checkable=True)
            act.setShortcut(shortcut_key)
            act.setToolTip(f"Inspector: {label} ({shortcut_key})")
            act.setData(tab)
            act.triggered.connect(lambda _c=False, idx=tab: self.show_inspector_tab(idx))
            self.inspector_group.addAction(act)
            self.inspector_actions[label] = act

        self.undo_stack = _UndoStack(self)
        self.act_undo.triggered.disconnect()
        self.act_redo.triggered.disconnect()
        self.act_undo.triggered.connect(self.undo_stack.undo)
        self.act_redo.triggered.connect(self.undo_stack.redo)
        self.undo_stack.canUndoChanged.connect(self.act_undo.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.act_redo.setEnabled)
        self.undo_stack.undoTextChanged.connect(self._update_undo_text)
        self.undo_stack.redoTextChanged.connect(self._update_redo_text)
        self.act_undo.setEnabled(False)
        self.act_redo.setEnabled(False)

        self.theme_group = QActionGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_actions: dict[str, QAction] = {}
        for label, value in (("Follow System", "system"), ("Light", "light"), ("Dark", "dark")):
            action = QAction(label, self, checkable=True)
            action.setData(value)
            action.triggered.connect(lambda _=False, mode=value: self._set_theme(mode))
            self.theme_group.addAction(action)
            self.theme_actions[value] = action

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        file_menu.addActions([self.act_new, self.act_open])
        self.recent_menu = file_menu.addMenu("Open Recent")
        file_menu.addSeparator()
        file_menu.addActions([self.act_save, self.act_save_as, self.act_close])
        file_menu.addSeparator()
        file_menu.addActions([self.act_import, self.act_export])
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = bar.addMenu("&Edit")
        edit_menu.addActions([self.act_undo, self.act_redo])
        edit_menu.addSeparator()
        edit_menu.addActions([self.act_roi_mode, self.act_remove, self.act_clear])
        edit_menu.addSeparator()
        edit_menu.addActions([self.act_tool_preview, self.act_tool_apply, self.act_tool_reset])
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_preferences)

        view_menu = bar.addMenu("&View")
        self.dock_menu = view_menu.addMenu("Docks")
        for dock, shortcut_key in (
            (self.library_dock, SC_DOCK_LIBRARY),
            (self.tools_dock, SC_DOCK_TOOLS),
            (self.inspector_dock, None),
            (self.console_dock, SC_DOCK_ACTIVITY),
            (self.tasks_dock, SC_DOCK_TASKS),
        ):
            toggle = dock.toggleViewAction()
            if shortcut_key:
                toggle.setShortcut(shortcut_key)
            self.dock_menu.addAction(toggle)
        self.dock_menu.addSeparator()
        restore_docks = QAction("Restore Primary Dock Arrangement", self)
        restore_docks.setToolTip("Restore Primary Dock Arrangement")
        restore_docks.triggered.connect(self.reset_layout)
        self.dock_menu.addAction(restore_docks)
        workspace_menu = view_menu.addMenu("Workspace")
        self.workspace_actions: dict[str, QAction] = {}
        for page in WORKSPACE_PAGES:
            act = QAction(WORKSPACE_PAGE_TITLES[page], self, checkable=True)
            act.setShortcut(PAGE_SHORTCUTS[page])
            act.setToolTip(f"{WORKSPACE_PAGE_TITLES[page]} workspace page ({PAGE_SHORTCUTS[page]})")
            act.triggered.connect(lambda _checked=False, pg=page: self.show_workspace_page(pg))
            workspace_menu.addAction(act)
            self.workspace_actions[page] = act
        inspector_menu = view_menu.addMenu("Inspector")
        for label, act in self.inspector_actions.items():
            inspector_menu.addAction(act)
        view_menu.addSeparator()
        view_menu.addActions([self.act_fit, self.act_actual])
        view_menu.addActions([self.act_zoom_in, self.act_zoom_out])
        view_menu.addSeparator()
        view_menu.addActions([self.act_next_asset, self.act_prev_asset])
        view_menu.addSeparator()
        layout_menu = view_menu.addMenu("Layouts")
        layout_menu.setToolTip("Blender-style workspace presets — one click rearranges the whole UI")
        from pecha.presentation.layouts import PRESET_NAMES

        self._layout_group = QActionGroup(self)
        self._layout_group.setExclusive(True)
        for index, preset_name in enumerate(PRESET_NAMES):
            action = QAction(preset_name, self, checkable=True)
            action.setShortcut(f"Alt+{index + 1}")
            action.setToolTip(f"Layout preset: {preset_name} (Alt+{index + 1})")
            action.setData(preset_name)
            action.triggered.connect(lambda _checked=False, n=preset_name: self.apply_layout_preset(n))
            self._layout_group.addAction(action)
            layout_menu.addAction(action)
            self._layout_actions[preset_name] = action
        view_menu.addAction(self.act_reset_layout)
        theme_menu = view_menu.addMenu("Theme")
        theme_menu.addActions(list(self.theme_actions.values()))

        analysis_menu = bar.addMenu("&Analysis")
        analysis_menu.addAction(self.act_run_analysis)
        analysis_menu.addSeparator()
        analysis_menu.addAction(self.act_cancel_tasks)
        analysis_menu.addSeparator()
        analysis_menu.addAction(self.act_export)

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self.act_help)
        help_menu.addAction(self.act_shortcuts)
        help_menu.addSeparator()
        help_menu.addAction(self.act_open_logs)
        help_menu.addAction(self.act_recovery)
        help_menu.addSeparator()
        help_menu.addAction(self.act_about)
        self._rebuild_recent_menu()
        self._sync_theme_actions()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Primary", self)
        toolbar.setObjectName("toolbar.primary")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.addActions([self.act_new, self.act_open, self.act_save, self.act_import])
        toolbar.addSeparator()
        toolbar.addAction(self.act_run_analysis)
        toolbar.addAction(self.act_roi_mode)
        toolbar.addSeparator()
        toolbar.addActions([self.act_fit, self.act_actual])
        toolbar.addSeparator()
        from pecha.presentation.layouts import PRESET_NAMES

        self.layout_combo = QComboBox()
        self.layout_combo.addItems(list(PRESET_NAMES))
        self.layout_combo.setToolTip("Layout preset (Blender-style workspace) — one click rearranges the UI")
        self.layout_combo.setMinimumWidth(150)
        self.layout_combo.currentTextChanged.connect(self.apply_layout_preset)
        toolbar.addWidget(QLabel("Layout"))
        toolbar.addWidget(self.layout_combo)
        # Navigation group (formerly the Navigate dock): same destinations,
        # now always reachable from the top bar.
        toolbar.addSeparator()
        for _label in ("Projects", "Image Library", "Analysis", "Tasks", "Settings", "About"):
            toolbar.addAction(self.nav_actions[_label])
        self.primary_toolbar = toolbar
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

    # ------------------------------------------------------------- layouts
    def _apply_saved_layout_preset(self) -> None:
        """Restore the last-used layout preset (default: Layout)."""
        try:
            name = str(self.settings.get("ui/layout_preset") or "")
        except Exception:
            name = ""
        from pecha.presentation.layouts import get_preset

        self.apply_layout_preset(get_preset(name).name, announce=False)

    def apply_layout_preset(self, name: str, *, announce: bool = True) -> None:
        """Apply a workspace preset (§11): left dock tab, central page,
        Inspector tab and bottom tab — without touching project data."""
        from pecha.presentation.layouts import get_preset

        preset = get_preset(name)
        if self._applying_layout:
            return
        self._applying_layout = True
        try:
            left_docks = {
                "library": self.library_dock,
                "tools": self.tools_dock,
            }
            if preset.left_tab is None:
                for dock in left_docks.values():
                    dock.hide()
            else:
                for dock in left_docks.values():
                    dock.show()
                left_docks[preset.left_tab].raise_()

            # Unified Inspector (§7): always present in the §11 presets.
            if preset.info:
                self.inspector_dock.show()
                self.show_inspector_tab(preset.inspector_tab)
                if preset.inspector_tab == 0 and 0 <= preset.info_tab < self.info.count():
                    self.info.setCurrentIndex(preset.info_tab)
            else:
                self.inspector_dock.hide()

            bottom_docks = {
                "console": self.console_dock,
                "tasks": self.tasks_dock,
            }
            if preset.bottom_tab is None:
                for dock in bottom_docks.values():
                    dock.hide()
            else:
                for dock in bottom_docks.values():
                    dock.show()
                bottom_docks[preset.bottom_tab].raise_()

            side_docks: list[Any] = []
            side_sizes: list[int] = []
            if preset.left_tab is not None:
                side_docks.append(self.library_dock)
                side_sizes.append(preset.left_width)
            if preset.info:
                side_docks.append(self.inspector_dock)
                side_sizes.append(preset.right_width)
            if side_docks:
                self.resizeDocks(side_docks, side_sizes, Qt.Orientation.Horizontal)
            if preset.bottom_tab is not None:
                self.resizeDocks([self.console_dock], [preset.bottom_height], Qt.Orientation.Vertical)

            self.show_workspace_page(preset.center_page)
            self.workspace_context.set_layout(preset.name)
        finally:
            self._applying_layout = False

        combo = getattr(self, "layout_combo", None)
        if combo is not None:
            combo.blockSignals(True)
            combo.setCurrentText(preset.name)
            combo.blockSignals(False)
        action = self._layout_actions.get(preset.name)
        if action is not None:
            action.setChecked(True)
        try:
            self.settings.set("ui/layout_preset", preset.name)
        except Exception:
            pass
        if announce:
            self.status_message(f"Layout: {preset.name}")

    def _build_status_bar(self) -> None:
        status = QStatusBar(self)
        self.setStatusBar(status)
        self.pixel_label = QLabel("X: —  Y: —")
        self.zoom_label = QLabel("—")
        self.task_label = QLabel("0 tasks")
        self.dirty_label = QLabel("")
        self.dirty_label.setStyleSheet("color: #e0a94a;")
        for widget in (self.pixel_label, self.zoom_label, self.task_label, self.dirty_label):
            status.addPermanentWidget(widget)
        status.showMessage("Ready")

    # ------------------------------------------------------------------ wiring
    def _wire_signals(self) -> None:
        self.projects.project_opened.connect(self._on_project_opened)
        self.projects.project_created.connect(self._on_project_opened)
        self.projects.project_closed.connect(self._on_project_closed)
        self.projects.dirty_changed.connect(self._on_dirty_changed)
        self.projects.asset_added.connect(self._on_asset_added)
        self.projects.asset_removed.connect(self._on_asset_removed)
        self.projects.roi_added.connect(self._on_roi_added)
        self.projects.roi_removed.connect(self._on_roi_removed)
        self.projects.recovery_available.connect(self._on_recovery_available)
        self.projects.recent_changed.connect(self._on_recent_changed)
        self.projects.error.connect(self._show_error)
        self.projects.status.connect(self.status_message)

        self.imports.asset_imported.connect(self._on_asset_added)
        self.imports.asset_skipped.connect(
            lambda name, reason: self.status_message(f"Skipped {name}: {reason}")
        )
        self.imports.import_failed.connect(
            lambda name, message: self.status_message(f"Import failed: {name}: {message}")
        )
        self.imports.batch_finished.connect(self._on_import_finished)
        self.imports.status.connect(self.status_message)

        self.analysis.analysis_ready.connect(self._on_analysis_ready)
        self.analysis.analysis_failed.connect(self._on_analysis_failed)
        self.analysis.status.connect(self.status_message)

        self.browser.asset_selected.connect(self._on_asset_selected)
        self.browser.asset_activated.connect(
            lambda _asset: self.show_workspace_page("viewer")
        )
        self.browser.selection_changed.connect(self._on_selection_changed)
        self.browser.remove_requested.connect(self._remove_assets)
        self.browser.import_requested.connect(self.import_images)
        self.browser.clear_requested.connect(self.clear_collection)
        self.browser.status_message.connect(self.status_message)

        self.viewer.pixel_info.connect(self._on_pointer)
        self.viewer.zoom_changed.connect(self._on_zoom)
        self.viewer.roi_created.connect(self._on_roi_created)
        self.viewer.roi_changed.connect(self._on_roi_changed)
        self.viewer.roi_selected.connect(self._on_roi_selected)
        self.viewer.roi_delete_requested.connect(self.delete_roi)
        self.viewer.roi_mode_exit_requested.connect(self._exit_roi_mode)
        self.viewer.face_selected.connect(
            lambda fid: self.facial_panel.select_face_by_id(fid)
        )

        self.info.rois.roi_selected.connect(self._on_roi_selected)
        self.info.rois.roi_delete_requested.connect(self.delete_roi)
        self.info.rois.roi_rename_requested.connect(self.rename_roi)
        self.info.rois.roi_measure_requested.connect(self.measure_roi)
        self.info.rois.roi_new_requested.connect(lambda: self.act_roi_mode.trigger())
        self.info.rois.roi_geometry_changed.connect(self.update_roi_geometry)

        self.coordinator.tasks_changed.connect(self._update_task_count)
        self.coordinator.task_finished.connect(self._on_task_finished)
        self.coordinator.task_failed.connect(self._on_task_failed)
        self.coordinator.task_cancelled.connect(self._on_task_cancelled)
        self.coordinator.stall_detected.connect(self._on_stall)

    # ------------------------------------------------------------- project life
    def new_project(self) -> None:
        if not self._confirm_close_project():
            return
        dialog = NewProjectDialog(self.settings, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        values = dialog.values()
        try:
            project = self.projects.create_project(values["parent"], values["name"])
            project.settings["default_storage_mode"] = values["storage_mode"]
            project.settings["thumbnail_size"] = values["thumbnail_size"]
            self.settings.set("project/default_storage_mode", values["storage_mode"])
            self.settings.set("ui/thumbnail_size", values["thumbnail_size"])
            self.settings.set("ui/last_directory", str(values["parent"]))
            self.projects.mark_dirty()
            self.browser.set_thumbnail_size(values["thumbnail_size"])
            self._update_project_ui()
            log.info("Project created: %s", project.name)
        except Exception as exc:
            self._show_error("New Project", str(exc))

    def open_project(self) -> None:
        if not self._confirm_close_project():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Project",
            self.settings.last_directory() or str(Path.home()),
            "Pecha projects (*.pechaproj);;All files (*)",
        )
        if not path:
            return
        self._open_path(Path(path))

    def _open_recent_item(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self._open_path(Path(path))

    def _open_path(self, path: Path) -> None:
        try:
            self.projects.open_project(path)
            self.settings.set("ui/last_directory", str(path.parent))
            self._update_project_ui()
        except Exception as exc:
            self._show_error("Open Project", str(exc))

    def open_project_path(self, path: Path) -> None:
        self._open_path(Path(path))

    def save_project(self) -> bool:
        if self.project is None:
            return False
        try:
            self.projects.save()
            self._update_project_ui()
            return True
        except Exception as exc:
            self._show_error("Save Project", str(exc))
            return False

    def save_project_as(self) -> None:
        if self.project is None:
            return
        parent = QFileDialog.getExistingDirectory(
            self, "Choose parent folder for the copy", str(self.projects.root)
        )
        if not parent:
            return
        name, ok = QInputDialog.getText(self, "Save Project As", "New project name:")
        if not ok or not name.strip():
            return
        try:
            project = self.projects.save_as_copy(Path(parent), name.strip())
            self.status_message(f"Saved copy as {project.name}")
            self._update_project_ui()
        except Exception as exc:
            self._show_error("Save Project As", str(exc))

    def close_project(self) -> None:
        if not self._confirm_close_project():
            return
        self.projects.close_project()
        self.project = None
        self.browser.clear()
        self.info.reset()
        self._refresh_phase2()
        self.viewer.clear()
        self.undo_stack.clear()
        self._update_project_ui()

    def _confirm_close_project(self) -> bool:
        if self.project is None or not self.projects.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            f"Save changes to “{self.project.name}” before continuing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return True

    def _on_project_opened(self, project: Project) -> None:
        self.project = project
        self.workspace_context.set_project(getattr(project, "project_id", None) or getattr(project, "name", None))
        self.workspace_context.set_selected_asset(None, derived_asset_id=None)
        self.undo_stack.clear()
        self.browser.set_thumbnail_size(
            int(project.settings.get("thumbnail_size", self.settings.thumbnail_size()))
        )
        self.browser.set_assets(project.assets)
        self.info.reset()
        self.viewer.clear()
        self._update_project_ui()
        if self.projects.meta is not None:
            missing = self.projects.meta.missing_assets
            modified = self.projects.meta.modified_assets
            if missing or modified:
                message = []
                if missing:
                    message.append(f"{len(missing)} image(s) missing")
                if modified:
                    message.append(f"{len(modified)} linked image(s) modified")
                QMessageBox.warning(
                    self,
                    "Project integrity",
                    "The project opened with problems:\n" + "\n".join(message)
                    + "\n\nSee the Image Library status indicators.",
                )
        self.setWindowTitle(f"{project.name} — {APP_NAME_BANGLA}")
        self._refresh_phase2()

    def _on_task_failed(self, task_id: str, detail: str) -> None:
        # Pop bookkeeping on failure too, otherwise entries leak and the
        # metadata dedupe above would block retries forever.
        self._metadata_tasks.pop(task_id, None)
        if hasattr(self, "_export_tasks") and self._export_tasks.pop(task_id, None) is not None:
            message = detail.strip().splitlines()[-1] if detail.strip() else "Export failed"
            self.status_message(f"Export failed: {message}")
        self._update_task_count()

    def _on_task_cancelled(self, task_id: str) -> None:
        self._metadata_tasks.pop(task_id, None)
        if hasattr(self, "_export_tasks"):
            self._export_tasks.pop(task_id, None)
        self._update_task_count()

    def _on_project_closed(self) -> None:
        # Cancel in-flight work so a job submitted for the old project cannot
        # commit into the next one (processing reads the live project).
        self.coordinator.cancel_all()
        self.project = None
        self.workspace_context.set_project(None)
        self.workspace_context.set_selected_asset(None, derived_asset_id=None)
        self.setWindowTitle(f"{APP_NAME_BANGLA} — {APP_NAME_EN}")
        self._refresh_phase2()
        self._update_project_ui()

    def _on_dirty_changed(self, dirty: bool) -> None:
        self.dirty_label.setText("● Unsaved changes" if dirty else "")
        self.act_save.setEnabled(self.project is not None)

    def _on_recent_changed(self, paths: list[str]) -> None:
        self._rebuild_recent_menu(paths)
        self._refresh_recent_list(paths)

    def _on_recovery_available(self, meta: Any) -> None:
        if meta.recovery_journal is None:
            return
        project_name = self.project.name if self.project else "project"
        dialog = RecoveryDialog(project_name, Path(str(meta.recovery_journal)).name, self)
        dialog.exec()
        if dialog.choice == "recover":
            try:
                self.projects.recover_from_journal(Path(str(meta.recovery_journal)))
                self.browser.set_assets(self.project.assets if self.project else [])
                self._update_project_ui()
            except Exception as exc:
                self._show_error("Recovery", str(exc))
        elif dialog.choice == "discard":
            self.projects.discard_recovery()
        elif dialog.choice == "copy":
            parent = QFileDialog.getExistingDirectory(self, "Choose parent folder for recovered copy")
            if not parent:
                return
            name, ok = QInputDialog.getText(self, "Save Recovered As Copy", "Project name:")
            if ok and name.strip():
                try:
                    self.projects.save_recovered_as_copy(Path(parent), name.strip())
                    self.browser.set_assets(self.project.assets if self.project else [])
                    self._update_project_ui()
                except Exception as exc:
                    self._show_error("Recovered copy", str(exc))

    # ------------------------------------------------------------------- assets
    def import_images(self) -> None:
        if self.project is None:
            QMessageBox.information(
                self, "Import Images", "Create or open a project before importing."
            )
            return
        dialog = ImportOptionsDialog(self.settings, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        values = dialog.values()
        self.settings.set("project/default_storage_mode", values["storage_mode"])
        self.settings.set("import/recursive", values["recursive"])
        self.settings.set("ui/last_directory", str(values["paths"][0]))
        self.imports.import_paths(
            values["paths"],
            storage_mode=values["storage_mode"],
            recursive=values["recursive"],
            duplicate_policy=values["duplicate_policy"],
        )

    def import_paths(self, paths: list[Path]) -> None:
        if self.project is None:
            return
        self.imports.import_paths(
            paths,
            storage_mode=self.settings.default_storage_mode(),
            recursive=False,
        )

    def _on_asset_added(self, asset: ImageAsset) -> None:
        self.browser.add_asset(asset)
        self.browser.update_asset(asset)
        if self.browser.current_asset() is None:
            self.browser.select_asset(asset.asset_id)
        self._update_project_ui()

    def _on_asset_removed(self, asset_id: str) -> None:
        self.browser.remove_asset(asset_id)
        if self.workspace_context.selected_asset_id == asset_id:
            self.workspace_context.set_selected_asset(None, derived_asset_id=None)
        if self.viewer.current_asset_id() == asset_id:
            self.viewer.clear()
            self.info.reset()
        self._refresh_phase2()  # drop stale History/Matrix/Facial data for the removed asset
        self._update_project_ui()

    def _on_import_finished(self, summary: dict[str, Any]) -> None:
        self._update_project_ui()
        self.browser._apply_filter()
        message = (
            f"Imported {summary.get('imported', 0)} · skipped {summary.get('skipped', 0)} · "
            f"failed {summary.get('failed', 0)} · cancelled {summary.get('cancelled', 0)}"
        )
        self.status_message(message)
        if summary.get("failed") or summary.get("skipped"):
            details = "\n".join(summary.get("messages", [])[:12])
            QMessageBox.information(self, "Import summary", message + ("\n\n" + details if details else ""))

    def _on_asset_selected(self, asset: ImageAsset) -> None:
        project = self.projects.project
        if project is not None:
            stored = project.find_asset(asset.asset_id)
            if stored is not None:
                asset = stored
        # §12: single shared selection; Matrix/Results/Facial all follow it.
        self.workspace_context.set_selected_asset(asset.asset_id, derived_asset_id=None)
        self.info.overview.set_asset(asset)
        self._selected_roi = None
        try:
            path = self.projects.asset_path(asset)
        except Exception as exc:
            self.viewer.header.setText(f"{asset.filename} · unavailable: {exc}")
            return
        self.viewer.show_asset(asset, path)
        rois = project.rois_for(asset.asset_id) if project else []
        self.info.rois.set_rois(rois)
        self.viewer.set_rois(rois)
        self.info.rois.set_measurement(None)
        stats, histograms, run = self.analysis.latest_result(asset.asset_id)
        self.info.statistics.set_statistics(
            stats, stale=bool(run and run.is_stale_for(asset))
        )
        self.info.histograms.set_histograms(histograms)
        self._load_metadata(asset)
        self.imports.request_thumbnail(asset)
        self.act_roi_mode.setChecked(False)
        self.viewer.set_roi_mode(False)
        self._refresh_phase2()

    def _on_selection_changed(self, assets: list[ImageAsset]) -> None:
        self._update_action_states()

    def _load_metadata(self, asset: ImageAsset) -> None:
        if asset.asset_id in self._metadata_tasks.values():
            return  # dedupe: a metadata read for this asset is already in flight
        if asset.asset_id in self._metadata_cache:
            self.info.metadata.set_metadata(self._metadata_cache[asset.asset_id])
            return
        try:
            path = self.projects.asset_path(asset)
        except Exception:
            return
        registry = self.registry
        asset_id = asset.asset_id

        def job(token: Any, progress: Any) -> Any:
            token.raise_if_cancelled()
            progress(0.2, "Reading metadata")
            metadata = registry.read_metadata(path)
            return asset_id, metadata

        task_id = self.coordinator.submit(
            f"metadata.{asset_id}", job, priority=2, estimate_bytes=4 * 1024 * 1024
        )
        self._metadata_tasks[task_id] = asset_id

    def remove_selected(self) -> None:
        self._remove_assets(self.browser.selected_assets())

    def _remove_assets(self, assets: list[ImageAsset]) -> None:
        if not assets or self.project is None:
            return
        answer = QMessageBox.question(
            self,
            "Remove images",
            f"Remove {len(assets)} image(s) from the project?\n\n"
            "Project-owned copies are moved to the project trash and permanently "
            "deleted at the next save. Linked originals are never touched.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for asset in assets:
            self.projects.remove_asset(asset.asset_id)
        self._update_project_ui()

    def clear_collection(self) -> None:
        if self.project is None or not self.project.assets:
            return
        answer = QMessageBox.question(
            self,
            "Clear collection",
            f"Remove all {len(self.project.assets)} image(s) from the project?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for asset in list(self.project.assets):
            self.projects.remove_asset(asset.asset_id)

    # ----------------------------------------------------------------- analysis
    def run_analysis(self) -> None:
        if self.project is None:
            return
        current = self.browser.current_asset()
        selection = self.browser.selected_assets()
        dialog = RunAnalysisDialog(bool(selection), self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        scope = dialog.scope()
        include_histogram = dialog.include_histogram()
        if scope == "current" and current is not None:
            assets = [current]
        elif scope == "selection":
            assets = selection or ([current] if current else [])
        else:
            assets = list(self.project.assets)
        for asset in assets:
            if asset.status in {"ready", "analysis_stale"}:
                self.analysis.run(asset, include_histogram=include_histogram)
        self._update_action_states()

    def cancel_selected_task(self) -> None:
        rows = {index.row() for index in self.tasks.table.selectedIndexes()}
        if not rows:
            active = self.coordinator.active_tasks()
            if active:
                self.coordinator.cancel(active[-1].task_id)
            return
        for row in rows:
            item = self.tasks.table.item(row, 0)
            if item is not None:
                self.coordinator.cancel(str(item.data(Qt.ItemDataRole.UserRole)))

    def _on_analysis_ready(self, asset_id: str, payload: Any) -> None:
        current = self.browser.current_asset()
        if current is not None and current.asset_id == asset_id:
            stats = payload.get("stats")
            histograms = payload.get("histograms")
            roi_id = payload.get("roi_id")
            run = payload.get("run")
            if roi_id:
                self.info.rois.set_measurement(stats)
            else:
                self.info.statistics.set_statistics(
                    stats, stale=bool(run and current and run.is_stale_for(current))
                )
                self.info.histograms.set_histograms(histograms)
        if self.project is not None:
            asset = self.project.find_asset(asset_id)
            if asset is not None:
                self.browser.update_asset(asset)
        self._update_project_ui()

    def _on_analysis_failed(self, asset_id: str, message: str) -> None:
        self.status_message(f"Analysis failed: {message}")
        if self.browser.current_asset() and self.browser.current_asset().asset_id == asset_id:
            self.info.statistics.header.setText(f"Analysis failed: {message}")

    # --------------------------------------------------------------------- rois
    def _toggle_roi_mode(self, checked: bool) -> None:
        if self.browser.current_asset() is None:
            self.act_roi_mode.setChecked(False)
            return
        self.viewer.set_roi_mode(checked)
        if checked:
            self.status_message("ROI mode: drag to draw a rectangle; Esc to exit")

    def _exit_roi_mode(self) -> None:
        self.act_roi_mode.setChecked(False)
        self.viewer.set_roi_mode(False)
        self.status_message("ROI mode off")

    def _on_roi_created(self, rect: Any) -> None:
        if self.project is None:
            return
        asset = self.browser.current_asset()
        if asset is None:
            return
        existing = len(self.project.rois_for(asset.asset_id))
        if existing >= 500:
            QMessageBox.warning(self, "ROI limit", "An image can hold at most 500 ROIs.")
            return
        roi = RegionOfInterest(
            roi_id=f"roi_{uuid4().hex}",
            asset_id=asset.asset_id,
            name=f"ROI {existing + 1}",
            x=rect.x,
            y=rect.y,
            width=rect.width,
            height=rect.height,
        )
        self.undo_stack.push(AddRoiCommand(self.projects, roi, self._roi_undo_callback))
        self._selected_roi = roi.roi_id
        self.info.rois.select_roi(roi.roi_id)
        self.viewer.select_roi(roi.roi_id)
        self.measure_roi(roi.roi_id)

    def _on_roi_changed(self, roi_id: str, rect: Any) -> None:
        if self.project is None:
            return
        current = self.project.find_roi(roi_id)
        if current is None:
            return
        if (
            current.x == rect.x
            and current.y == rect.y
            and current.width == rect.width
            and current.height == rect.height
        ):
            return
        before = RegionOfInterest.from_dict(current.to_dict())
        after = RegionOfInterest.from_dict(current.to_dict())
        after.x, after.y, after.width, after.height = rect.x, rect.y, rect.width, rect.height
        command = UpdateRoiCommand(self.projects, before, after, self._roi_undo_callback)
        self.undo_stack.push(command)
        if self.projects.project is not None:
            self.projects.project.updated_at = after.updated_at
        self.projects.mark_dirty()
        self.measure_roi(roi_id)

    def _roi_undo_callback(self, action: str, roi: Any) -> None:
        if self.project is None:
            return
        asset = self.browser.current_asset()
        rois = self.project.rois_for(asset.asset_id) if asset else []
        self.info.rois.set_rois(rois)
        self.viewer.set_rois(rois)
        if action in {"add", "update"} and roi is not None:
            self._selected_roi = roi.roi_id
            self.info.rois.select_roi(roi.roi_id)
        else:
            self._selected_roi = None
            self.info.rois.set_measurement(None)
        self._update_project_ui()
        self._update_action_states()

    def _on_roi_added(self, roi: RegionOfInterest) -> None:
        if self.project is None:
            return
        asset = self.browser.current_asset()
        if asset is not None and roi.asset_id == asset.asset_id:
            self.viewer.update_roi(roi)
        self.info.rois.set_rois(self.project.rois_for(asset.asset_id) if asset else [])

    def _on_roi_removed(self, roi_id: str) -> None:
        self.viewer.remove_roi(roi_id)
        self.info.rois.set_measurement(None)
        asset = self.browser.current_asset()
        if self.project is not None and asset is not None:
            self.info.rois.set_rois(self.project.rois_for(asset.asset_id))
        self._update_project_ui()

    def _on_roi_selected(self, roi_id: str) -> None:
        self._selected_roi = roi_id
        self.viewer.select_roi(roi_id)
        self.info.rois.select_roi(roi_id)
        self.measure_roi(roi_id)

    def measure_roi(self, roi_id: str) -> None:
        self._pending_roi_measure = roi_id
        self._roi_timer.start()

    def _measure_pending_roi(self) -> None:
        roi_id = self._pending_roi_measure
        if roi_id is None or self.project is None:
            return
        roi = self.project.find_roi(roi_id)
        asset = self.browser.current_asset()
        if roi is None or asset is None:
            return
        if roi.asset_id != asset.asset_id:
            return
        self.analysis.run(asset, roi=roi, include_histogram=False)

    def rename_roi(self, roi_id: str, name: str) -> None:
        if self.project is None:
            return
        current = self.project.find_roi(roi_id)
        if current is None:
            return
        before = RegionOfInterest.from_dict(current.to_dict())
        after = RegionOfInterest.from_dict(current.to_dict())
        after.name = name[:128]
        self.undo_stack.push(
            UpdateRoiCommand(self.projects, before, after, self._roi_undo_callback)
        )
        self._roi_undo_callback("update", after)

    def update_roi_geometry(
        self, roi_id: str, x: int, y: int, width: int, height: int
    ) -> None:
        if self.project is None:
            return
        current = self.project.find_roi(roi_id)
        asset = self.browser.current_asset()
        if current is None or asset is None:
            return
        rect = Rect(x, y, max(1, width), max(1, height)).clipped(
            asset.width, asset.height
        )
        if (
            current.x == rect.x
            and current.y == rect.y
            and current.width == rect.width
            and current.height == rect.height
        ):
            return
        before = RegionOfInterest.from_dict(current.to_dict())
        after = RegionOfInterest.from_dict(current.to_dict())
        after.x, after.y, after.width, after.height = (
            rect.x,
            rect.y,
            rect.width,
            rect.height,
        )
        after.updated_at = current.updated_at
        self.undo_stack.push(
            UpdateRoiCommand(self.projects, before, after, self._roi_undo_callback)
        )
        self._roi_undo_callback("update", after)
        self.measure_roi(roi_id)

    def delete_roi(self, roi_id: str) -> None:
        if self.project is None:
            return
        roi = self.project.find_roi(roi_id)
        if roi is None:
            return
        self.undo_stack.push(
            RemoveRoiCommand(self.projects, roi, self._roi_undo_callback)
        )

    # -------------------------------------------------------------------- export
    def export_analysis(self) -> None:
        if self.project is None:
            return
        current = self.browser.current_asset()
        selection = self.browser.selected_assets()
        default_dir = self.projects.store.exports_directory()
        dialog = ExportDialog(default_dir, bool(selection), self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.values()
        scope = options["scope"]
        if scope == "current" and current is not None:
            assets = [current]
        elif scope == "selection":
            assets = selection
        else:
            assets = list(self.project.assets)
        project = self.project
        store = self.projects.store
        analysis = self.analysis
        exporter = self.exporter
        path = options["path"]

        def job(token: Any, progress: Any) -> str:
            stats: dict[str, Any] = {}
            histograms: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            rois: list[RegionOfInterest] = []
            registry = self.registry
            total = max(1, len(assets))
            for index, asset in enumerate(assets):
                token.raise_if_cancelled()
                progress(index / total, f"Collecting {asset.filename}")
                result_stats, result_hist, run = analysis.latest_result(asset.asset_id)
                if result_stats is not None:
                    stats[asset.asset_id] = result_stats
                if result_hist is not None:
                    histograms[asset.asset_id] = result_hist
                if options["metadata"]:
                    try:
                        metadata[asset.asset_id] = registry.read_metadata(
                            store.asset_file(asset)
                        )
                    except Exception:
                        pass
                if options["rois"]:
                    for roi in project.rois_for(asset.asset_id):
                        rois.append(roi)
                        roi_stats, _, _ = analysis.latest_result(asset.asset_id, roi.roi_id)
                        if roi_stats is not None:
                            stats[f"{asset.asset_id}:{roi.roi_id}"] = roi_stats
            records = collect_records(
                exporter,
                project,
                stats=stats,
                histograms=histograms,
                metadata=metadata,
                rois=rois,
                include_statistics=bool(options["statistics"]),
                include_histograms=bool(options["histograms"]),
                include_metadata=bool(options["metadata"]),
                include_rois=bool(options["rois"]),
                include_histogram_counts=bool(options["histogram_counts"]),
            )
            if not records:
                raise ValueError("No analysis results are available for this scope")
            progress(0.9, "Writing export")
            exporter.export(path, records, scope=str(scope))
            return str(path)

        task_id = self.coordinator.submit(
            "export", job, priority=1, estimate_bytes=64 * 1024 * 1024
        )
        self._export_tasks = getattr(self, "_export_tasks", {})
        self._export_tasks[task_id] = True
        self.status_message(f"Exporting to {path}…")

    # ------------------------------------------------------------------- tasks
    def _on_task_finished(self, task_id: str, result: Any) -> None:
        if task_id in self._metadata_tasks:
            asset_id = self._metadata_tasks.pop(task_id)
            if isinstance(result, (tuple, list)) and len(result) == 2:
                _, metadata = result
                self._metadata_cache[asset_id] = metadata
                current = self.browser.current_asset()
                if current is not None and current.asset_id == asset_id:
                    self.info.metadata.set_metadata(metadata)
        if hasattr(self, "_export_tasks") and task_id in self._export_tasks:
            self._export_tasks.pop(task_id, None)
            self.status_message(f"Export complete: {result}")
            QMessageBox.information(self, "Export complete", f"Analysis exported to:\n{result}")
        self._update_task_count()

    def _update_task_count(self) -> None:
        active = len(self.coordinator.active_tasks())
        self.task_label.setText(f"{active} task(s)" if active else "0 tasks")
        self.act_cancel_tasks.setEnabled(active > 0)

    def _on_stall(self, gap_ms: int) -> None:
        if gap_ms > 250:
            log.warning("GUI event loop stalled for %d ms", gap_ms)

    # ------------------------------------------------------------------ pointer
    def _on_pointer(self, x: int, y: int, values: Any, intensity: Any) -> None:
        if x < 0:
            self.pixel_label.setText("X: —  Y: —")
        else:
            self.pixel_label.setText(f"X: {x}  Y: {y}")
        self.viewer.panel_inspector.update_position(x, y, values, intensity)

    def _on_zoom(self, percent: float) -> None:
        self.zoom_label.setText(f"{percent:.0f}%")

    # ------------------------------------------------------------------- status
    def status_message(self, message: str) -> None:
        self.statusBar().showMessage(message, 6000)

    def _show_error(self, title: str, message: str) -> None:
        log.error("%s: %s", title, message)
        QMessageBox.critical(self, title, message)

    def _update_project_ui(self) -> None:
        open_project = self.project is not None
        for action in (
            self.act_save,
            self.act_save_as,
            self.act_close,
            self.act_import,
            self.act_export,
            self.act_run_analysis,
            self.act_roi_mode,
            self.act_remove,
            self.act_clear,
            self.act_recovery,
        ):
            action.setEnabled(open_project)
        self.act_undo.setEnabled(self.undo_stack.canUndo())
        self.act_redo.setEnabled(self.undo_stack.canRedo())
        if self.project is None:
            self.project_title.setText("No project open")
            self.project_summary.setText("Create or open a project to begin.")
        else:
            root = self.projects.root
            self.project_title.setText(self.project.name)
            self.project_summary.setText(
                f"{len(self.project.assets)} image(s) · {len(self.project.rois)} ROI(s)\n"
                f"{self.project.analysis_index and len(self.project.analysis_index) or 0} analysis run(s)\n"
                f"{root if root else ''}"
            )
            self.act_save.setEnabled(True)
        self._refresh_recent_list(self.settings.recent_projects())
        self._update_action_states()

    def _update_action_states(self) -> None:
        has_project = self.project is not None
        has_asset = self.browser.current_asset() is not None
        selection = self.browser.selected_assets()
        self.act_remove.setEnabled(has_project and bool(selection))
        self.act_clear.setEnabled(has_project and bool(self.project.assets))
        self.act_roi_mode.setEnabled(has_project and has_asset)
        self.act_run_analysis.setEnabled(
            has_project and (has_asset or bool(self.project.assets))
        )
        self.act_export.setEnabled(has_project and bool(self.project.assets))
        self.act_fit.setEnabled(has_asset)
        self.act_actual.setEnabled(has_asset)
        if not (has_project and has_asset):
            self.act_roi_mode.setChecked(False)

    def _refresh_recent_list(self, paths: list[str] | None = None) -> None:
        paths = paths if paths is not None else self.settings.recent_projects()
        self.recent_list.clear()
        for path in paths[:10]:
            exists = Path(path).exists()
            item = QListWidgetItem(("📁 " if exists else "⚠ ") + Path(path).name)
            item.setToolTip(path + (" (missing)" if not exists else ""))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setForeground(
                self.palette().color(self.palette().ColorRole.Text)
                if exists
                else self.palette().color(self.palette().ColorRole.PlaceholderText)
            )
            self.recent_list.addItem(item)

    def _rebuild_recent_menu(self, paths: list[str] | None = None) -> None:
        paths = paths if paths is not None else self.settings.recent_projects()
        self.recent_menu.clear()
        if not paths:
            empty = self.recent_menu.addAction("No recent projects")
            empty.setEnabled(False)
            return
        for path in paths[:10]:
            exists = Path(path).exists()
            action = QAction(Path(path).name + ("" if exists else " (missing)"), self)
            action.setToolTip(path)
            action.setEnabled(exists)
            action.triggered.connect(lambda _=False, value=path: self._open_path(Path(value)))
            self.recent_menu.addAction(action)
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear Recent", self.projects.clear_recent)

    # --------------------------------------------------------------------- nav
    def _on_navigation(self, target: str | QListWidgetItem | None, _previous: Any = None) -> None:
        """Top-bar navigation actions (formerly the Navigate dock list).

        Accepts a destination label; a list item is still tolerated for
        backward compatibility with older callers/tests.
        """
        if target is None:
            return
        label = target if isinstance(target, str) else target.data(Qt.ItemDataRole.UserRole)
        if label == "Projects":
            self.library_tabs.setCurrentWidget(self.project_panel)
            self.library_dock.show()
            self.library_dock.raise_()
        elif label == "Image Library":
            self.library_tabs.setCurrentWidget(self.browser)
            self.library_dock.show()
            self.library_dock.raise_()
        elif label == "Analysis":
            self.show_inspector_tab(0)
            self.inspector_dock.raise_()
            self.info.setCurrentWidget(self.info.statistics)
        elif label == "Tasks":
            self.tasks_dock.show()
            self.tasks_dock.raise_()
        elif label == "Settings":
            self.show_preferences()
        elif label == "About":
            self.show_about()

    # ------------------------------------------------------------------ dialogs
    def show_preferences(self) -> None:
        dialog = PreferencesDialog(self.settings, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        self.theme.apply(self.settings.theme())
        self._sync_theme_actions()
        self.browser.set_thumbnail_size(self.settings.thumbnail_size())
        self.projects.set_autosave_interval(self.settings.autosave_interval())
        self.console._minimum = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}.get(
            self.settings.console_min_level(), 20
        )
        self.console.level_combo.setCurrentText(self.settings.console_min_level())
        self.logging_service.set_level(self.settings.console_min_level())
        if not self.settings.websearch_enabled():
            try:
                self.websearch.stop()
            except Exception:  # noqa: BLE001 - stopping is best-effort here
                pass
        if hasattr(self, "websearch_panel"):
            self.websearch_panel.refresh_status()
        self.status_message("Preferences applied")

    def show_about(self) -> None:
        AboutDialog(self).exec()

    def show_help(self) -> None:
        HelpDialog(self).exec()

    def show_shortcuts(self) -> None:
        ShortcutsDialog(self).exec()

    # ---------------------------------------------------------- shortcut slots
    def _cycle_workspace_page(self, delta: int) -> None:
        index = WORKSPACE_PAGES.index(self.current_workspace_page())
        self.show_workspace_page(WORKSPACE_PAGES[(index + delta) % len(WORKSPACE_PAGES)])

    def _select_relative_asset(self, delta: int) -> None:
        lst = self.browser.list
        if lst.count() == 0:
            return
        row = lst.currentRow()
        new_row = 0 if row < 0 else max(0, min(lst.count() - 1, row + delta))
        lst.setCurrentRow(new_row)  # fires asset_selected via the browser

    def _focus_filter(self) -> None:
        self.library_dock.show()
        self.library_dock.raise_()
        self.library_tabs.setCurrentWidget(self.browser)
        self.browser.filter_edit.setFocus()

    def _focus_tool_search(self) -> None:
        self.tools_dock.show()
        self.tools_dock.raise_()
        self.tools_panel.search.setFocus()

    def _focus_viewer(self) -> None:
        self.show_workspace_page("viewer")
        self.viewer.canvas.setFocus()

    def _focus_matrix_x(self) -> None:
        self.show_workspace_page("matrix")
        self.matrix_panel.x_spin.setFocus()
        self.matrix_panel.x_spin.selectAll()

    def show_recovery(self) -> None:
        root = self.projects.root
        if root is None:
            QMessageBox.information(self, "Recovery", "Open a project first.")
            return
        journal = self.projects.store.latest_journal()
        if journal is None:
            QMessageBox.information(
                self, "Recovery", "No autosave journal is available for this project."
            )
            return
        dialog = RecoveryDialog(self.project.name if self.project else "project", journal.name, self)
        dialog.exec()
        if dialog.choice == "recover":
            self.projects.recover_from_journal(journal)
            self.browser.set_assets(self.project.assets if self.project else [])
        elif dialog.choice == "discard":
            self.projects.discard_recovery()

    def open_log_folder(self) -> None:
        from pecha.presentation.qt import QDesktopServices, QUrl

        path = Path(self.logging_service.log_file_path()).parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _set_theme(self, mode: str) -> None:
        self.settings.set_theme(mode)
        self.theme.apply(mode)
        self._sync_theme_actions()

    def _sync_theme_actions(self) -> None:
        mode = self.settings.theme()
        if mode in self.theme_actions:
            self.theme_actions[mode].setChecked(True)

    # ------------------------------------------------------------------ layout
    def reset_layout(self) -> None:
        """Restore the primary dock arrangement (default preset, §11.8)."""
        for dock in (self.library_dock, self.tools_dock,
                     self.inspector_dock, self.console_dock, self.tasks_dock):
            dock.show()
            self.addDockWidget(
                Qt.DockWidgetArea.LeftDockWidgetArea
                if dock in (self.library_dock, self.tools_dock)
                else Qt.DockWidgetArea.RightDockWidgetArea
                if dock is self.inspector_dock
                else Qt.DockWidgetArea.BottomDockWidgetArea,
                dock,
            )
        self.tabifyDockWidget(self.library_dock, self.tools_dock)
        self.tabifyDockWidget(self.console_dock, self.tasks_dock)
        self.library_tabs.setCurrentWidget(self.browser)
        self.library_dock.raise_()
        self.console_dock.raise_()
        from pecha.presentation.layouts import DEFAULT_PRESET

        self.apply_layout_preset(DEFAULT_PRESET, announce=False)
        self.resize(1440, 900)
        self.status_message("Layout reset")

    def _restore_window_state(self) -> None:
        geometry = self.settings.get("ui/window_geometry")
        state = self.settings.get("ui/window_state")
        if geometry:
            try:
                self.restoreGeometry(bytes.fromhex(str(geometry)))
            except Exception:
                pass
        # §16.4: saved layouts are versioned. An incompatible (pre-UI-001)
        # state is ignored so the default preset applies instead of leaving
        # docks missing; project data is unaffected either way.
        try:
            saved_version = int(self.settings.get("ui/layout_version") or 0)
        except Exception:
            saved_version = 0
        if state and saved_version == LAYOUT_STATE_VERSION:
            try:
                self.restoreState(bytes.fromhex(str(state)))
            except Exception:
                pass
        self._clamp_to_screen()

    def _restore_workspace_state(self) -> None:
        """Restore central page, inspector/library tabs and splitters (§16.1),
        after window state and the saved layout preset have been applied."""
        try:
            page = str(self.settings.get("ui/workspace_page") or "")
            if page:
                self.show_workspace_page(page)
            tab = self.settings.get("ui/inspector_tab")
            if tab is not None and str(tab) != "":
                self.show_inspector_tab(int(tab))
            info_tab = self.settings.get("ui/info_tab")
            if info_tab is not None and str(info_tab) != "" and 0 <= int(info_tab) < self.info.count():
                self.info.setCurrentIndex(int(info_tab))
            library_tab = self.settings.get("ui/library_tab")
            if library_tab is not None and str(library_tab) != "" and 0 <= int(library_tab) < self.library_tabs.count():
                self.library_tabs.setCurrentIndex(int(library_tab))
            for key, panel in (
                ("ui/tools_splitter", getattr(self, "tools_panel", None)),
                ("ui/results_splitter", getattr(self, "history_panel", None)),
            ):
                raw = self.settings.get(key)
                splitter = getattr(panel, "splitter", None) if panel is not None else None
                if raw and splitter is not None:
                    sizes = [int(v) for v in str(raw).split(",") if v.strip()]
                    if len(sizes) == splitter.count() and all(s > 0 for s in sizes):
                        splitter.setSizes(sizes)
        except Exception:
            pass

    def _clamp_to_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        geometry = self.frameGeometry()
        if not available.intersects(geometry):
            self.move(available.topLeft() + (available.size() - self.size()) / 2)
        elif not available.contains(geometry):
            x = max(available.left(), min(geometry.left(), available.right() - 120))
            y = max(available.top(), min(geometry.top(), available.bottom() - 80))
            self.move(x, y)

    def _save_window_state(self) -> None:
        try:
            self.settings.set(
                "ui/window_geometry", bytes(self.saveGeometry()).hex(), sync=False
            )
            self.settings.set("ui/window_state", bytes(self.saveState()).hex(), sync=False)
            self.settings.set("ui/layout_version", LAYOUT_STATE_VERSION, sync=False)
            self.settings.set(
                "ui/workspace_page", self.current_workspace_page(), sync=False
            )
            self.settings.set(
                "ui/inspector_tab", self.current_inspector_tab(), sync=False
            )
            self.settings.set("ui/info_tab", self.info.currentIndex(), sync=False)
            self.settings.set(
                "ui/library_tab", self.library_tabs.currentIndex(), sync=False
            )
            for key, panel in (
                ("ui/tools_splitter", getattr(self, "tools_panel", None)),
                ("ui/results_splitter", getattr(self, "history_panel", None)),
            ):
                splitter = getattr(panel, "splitter", None) if panel is not None else None
                if splitter is not None:
                    self.settings.set(
                        key, ",".join(str(s) for s in splitter.sizes()), sync=False
                    )
            self.settings.sync()
        except Exception:
            pass

    # ------------------------------------------------------------------- misc
    def _update_undo_text(self, text: str) -> None:
        self._set_action_text(self.act_undo, f"Undo {text}" if text else "Undo")

    def _update_redo_text(self, text: str) -> None:
        self._set_action_text(self.act_redo, f"Redo {text}" if text else "Redo")

    def _set_action_text(self, action: Any, text: str) -> None:
        # Signals may be delivered while the C++ window is being torn down.
        try:
            action.setText(text)
        except RuntimeError:
            pass

    def _undo(self) -> None:
        self.undo_stack.undo()

    def _redo(self) -> None:
        self.undo_stack.redo()

    # -------------------------------------------------------------- drag & drop
    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:
        if self.project is None:
            return
        paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile()
        ]
        if paths:
            self.import_paths(paths)
            event.acceptProposedAction()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        # On short windows, shrink the bottom dock area so the side docks'
        # minimum heights always fit above it (otherwise Qt paints the
        # bottom dock titlebar over the side-dock contents).
        try:
            height = int(event.size().height())
        except Exception:
            return
        target = 160 if height >= 700 else 105
        console = getattr(self, "console_dock", None)
        if console is not None and console.isVisible() and abs(console.height() - target) > 4:
            if getattr(self, "_dock_height_guard", False):
                return
            self._dock_height_guard = True
            try:
                self.resizeDocks([console], [target], Qt.Orientation.Vertical)
            finally:
                self._dock_height_guard = False

    def closeEvent(self, event: Any) -> None:
        if self._closing:
            event.accept()
            return
        if not self._confirm_close_project():
            event.ignore()
            return
        active = self.coordinator.active_tasks()
        if active:
            answer = QMessageBox.question(
                self,
                "Tasks running",
                f"{len(active)} background task(s) are running. Cancel them and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._save_window_state()
        self._closing = True
        self.undo_stack.clear()
        self._roi_timer.stop()
        try:
            if self.projects.is_open:
                self.projects.close_project(save=False)
        except Exception:
            pass
        self.analysis.cancel_all()
        try:
            self.websearch.stop()
        except Exception:  # noqa: BLE001 - sidecar stop is best-effort on exit
            pass
        if not self.coordinator.shutdown(5000):
            # Pool threads are still alive; exiting now would abort them.
            active = self.coordinator.active_tasks()
            QMessageBox.warning(
                self,
                "Tasks did not stop",
                f"{len(active)} background task(s) ignored cancellation and are still running.\n"
                "Pecha will stay open; try closing again once they finish.",
            )
            self._closing = False
            event.ignore()
            return
        self.logging_service.shutdown()
        event.accept()


class _UndoStack:
    """Thin wrapper so a missing Qt undo module degrades to a no-op stack."""

    def __init__(self, parent: QWidget) -> None:
        from pecha.presentation.qt import QUndoStack

        self._stack = QUndoStack(parent)
        self.canUndoChanged = self._stack.canUndoChanged
        self.canRedoChanged = self._stack.canRedoChanged
        self.undoTextChanged = self._stack.undoTextChanged
        self.redoTextChanged = self._stack.redoTextChanged

    def push(self, command: Any) -> None:
        self._stack.push(command)

    def undo(self) -> None:
        self._stack.undo()

    def redo(self) -> None:
        self._stack.redo()

    def clear(self) -> None:
        self._stack.clear()

    def canUndo(self) -> bool:
        return self._stack.canUndo()

    def canRedo(self) -> bool:
        return self._stack.canRedo()
