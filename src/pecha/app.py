"""Composition root and bootstrap (FR-001, §6.11).

Only this module knows every concrete adapter. Dependency direction stays
presentation -> application -> domain, with infrastructure implementing the
domain ports.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from pecha import APP_NAME_EN, __version__
from pecha.application.analysis_service import AnalysisService
from pecha.application.export_service import ExportService
from pecha.application.facial.service import FacialService
from pecha.application.image_tools.service import ProcessingService
from pecha.application.import_service import ImportService
from pecha.application.logging_service import LoggingService
from pecha.application.ml_studio.service import StudioService
from pecha.application.project_service import ProjectService
from pecha.application.results.manager import ResultManager
from pecha.application.settings_service import SettingsService
from pecha.application.task_coordinator import TaskCoordinator
from pecha.application.workflows.service import WorkflowService
from pecha.domain.operations import build_catalogue
from pecha.infrastructure.image_processing.resolver import BackendResolver
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.imaging.thumbnails import ThumbnailGenerator
from pecha.infrastructure.ml_runtime.onnx_runtime import OnnxRuntime
from pecha.infrastructure.model_storage.store import ModelStore
from pecha.infrastructure.paths import log_file
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.presentation.main_window import MainWindow
from pecha.presentation.qt import (
    QApplication,
    QIcon,
    QMessageBox,
    QStyleFactory,
    QTimer,
)
from pecha.presentation.splash import SplashScreen
from pecha.presentation.theme import ThemeManager

RESOURCE_DIR = Path(__file__).parent / "presentation" / "resources"


def _splash_ms_argument(argv: list[str]) -> tuple[int | None, list[str]]:
    """Extract ``--splash-ms=N`` (Pecha option) from argv for Qt."""
    value: int | None = None
    kept: list[str] = []
    for argument in argv:
        if argument.startswith("--splash-ms="):
            try:
                value = max(0, int(argument.split("=", 1)[1]))
            except ValueError:
                value = None
        elif argument == "--no-splash-delay":
            value = 0
        else:
            kept.append(argument)
    return value, kept


def _silence_portal_registration_warning() -> None:
    """Hide the spurious duplicate portal-registration warning.

    xdg-desktop-portal pre-associates our D-Bus connection with an app ID
    derived from the executable — which for a Python application is the
    ``python3`` interpreter — so Qt's own ``RegisterAppId`` call is then
    rejected ("Connection already associated with an application ID",
    printed twice per launch). The warning is harmless (the app runs and
    dialogs fall back to native ones), but noisy; silence just that
    category unless the user configured logging rules themselves.
    """
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.services.warning=false")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    project_path = _project_argument(argv)
    splash_ms, argv = _splash_ms_argument(argv)
    _silence_portal_registration_warning()
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")

    app = QApplication(argv)
    # Application name must equal the portal app ID (see desktopFileName
    # below); a mismatch makes Qt register two different IDs on the same
    # D-Bus connection and xdg-desktop-portal rejects the second.
    app.setApplicationName("org.pecha.Pecha")
    app.setApplicationDisplayName(APP_NAME_EN)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Pecha")
    # Reverse-DNS app ID matching the installed desktop file name
    # (org.pecha.Pecha.desktop). A single-component ID ("pecha") makes
    # xdg-desktop-portal report "Connection already associated with an
    # application ID" when Qt registers the app for portal services.
    app.setOrganizationDomain("org.pecha")
    app.setDesktopFileName("org.pecha.Pecha")
    icon_path = RESOURCE_DIR / "pecha.svg"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    try:
        app.setStyle(QStyleFactory.create("Fusion"))
    except Exception:
        pass

    splash = SplashScreen(
        reduced_motion=os.environ.get("PECHA_REDUCED_MOTION") == "1",
        min_duration_ms=splash_ms,
    )
    splash.show()
    splash.advance("Starting", 0.02)

    logging_service: LoggingService | None = None
    try:
        settings = SettingsService(QSettingsStore())
        splash.advance("Loading preferences", 0.12)

        logging_service = LoggingService()
        logging_service.setup(settings.console_min_level())
        logging_service.set_level(settings.console_min_level())
        splash.advance("Preparing logging", 0.25)

        theme = ThemeManager(app)
        theme.apply(settings.theme())
        splash.advance("Applying theme", 0.36)

        registry = ReaderRegistry()
        store = ProjectStore()
        coordinator = TaskCoordinator()
        splash.advance("Creating services", 0.5)

        project_service = ProjectService(store, settings, coordinator)
        thumbnails = ThumbnailGenerator(store, registry)
        import_service = ImportService(
            registry, project_service, coordinator, thumbnails, settings
        )
        analysis_service = AnalysisService(
            registry, store, project_service, coordinator
        )
        export_service = ExportService()
        result_manager = ResultManager(store, project_service)
        operations = build_catalogue()
        resolver = BackendResolver()
        processing_service = ProcessingService(
            registry, store, project_service, coordinator,
            operations=operations, resolver=resolver,
        )
        facial_service = FacialService(
            registry, store, project_service
        )
        model_store = ModelStore()
        onnx_runtime = OnnxRuntime()
        studio_service = StudioService(
            registry, store, project_service,
            models=model_store, runtime=onnx_runtime,
        )
        from pecha.application.biometrics.service import (
            BiometricService,
            arcface_embedder_factory,
        )

        biometric_service = BiometricService(
            registry, store, project_service,
            embedder_factory=arcface_embedder_factory(model_store, onnx_runtime),
        )
        workflow_service = WorkflowService(
            registry, store, project_service,
            operations=operations, resolver=resolver,
        )
        from pecha.application.websearch.faces import FaceSearchPipeline
        from pecha.application.websearch.images import ImageSearchPipeline
        from pecha.application.websearch.service import WebSearchService
        from pecha.infrastructure.biometric.landmarks import (
            landmarks_provider_factory as websearch_landmarks_factory,
        )
        from pecha.infrastructure.websearch.clip import (
            image_embedder_factory,
            text_embedder_factory,
        )

        websearch_service = WebSearchService(
            settings,
            face_pipeline=FaceSearchPipeline(
                embedder_factory=arcface_embedder_factory(model_store, onnx_runtime),
                landmarks_factory=websearch_landmarks_factory(model_store, onnx_runtime),
            ),
            image_pipeline=ImageSearchPipeline(
                image_embedder_factory=image_embedder_factory(model_store, onnx_runtime),
                text_embedder_factory=text_embedder_factory(model_store, onnx_runtime),
            ),
        )
        splash.advance("Loading interface", 0.72)

        window = MainWindow(
            settings,
            coordinator,
            project_service,
            import_service,
            analysis_service,
            export_service,
            logging_service,
            theme,
            registry,
            result_manager=result_manager,
            processing_service=processing_service,
            facial_service=facial_service,
            studio_service=studio_service,
            workflow_service=workflow_service,
            biometric_service=biometric_service,
            websearch_service=websearch_service,
        )
        splash.advance("Finalising", 0.94)
        splash.finish()
        window.show()

        import logging

        log = logging.getLogger("pecha.app")
        log.info(
            "Pecha %s started (Python %s, Qt binding %s)",
            __version__,
            sys.version.split()[0],
            _qt_binding(),
        )

        if project_path is not None:
            QTimer.singleShot(0, lambda: window.open_project_path(project_path))
        return app.exec()
    except BaseException as exc:
        splash.finish(min_duration_ms=0)
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        try:
            import logging

            logging.getLogger("pecha.app").critical("Bootstrap failed: %s", detail)
        except Exception:
            pass
        QMessageBox.critical(
            None,
            "পেঁচা could not start",
            f"{type(exc).__name__}: {exc}\n\n"
            f"Details were written to:\n{log_file()}\n\n"
            "If the problem persists, launch from a terminal and report the log file.",
        )
        if logging_service is not None:
            logging_service.shutdown()
        return 1


def _project_argument(argv: list[str]) -> Path | None:
    for argument in argv[1:]:
        if argument.startswith("-"):
            continue
        candidate = Path(argument).expanduser()
        # Only a .pechaproj manifest (or a folder containing one) is a project:
        # a Qt option value that happens to be an existing filename (e.g.
        # ``-style fusion``) must not be mistaken for a project path.
        if candidate.is_file() and candidate.suffix == ".pechaproj":
            return candidate
        if candidate.is_dir() and (candidate / f"{candidate.name}.pechaproj").is_file():
            return candidate
    return None


def _qt_binding() -> str:
    from pecha.qtcore import QT_API

    return QT_API


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
