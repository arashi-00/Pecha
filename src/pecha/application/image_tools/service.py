"""Image-tool orchestration: validation, backends, cache, artefacts (FR-030–FR-038)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pecha import __version__
from pecha.application.image_tools.backends import OperationInput, OperationOutput
from pecha.application.image_tools.tiling import execute_tiled
from pecha.application.project_service import ProjectService
from pecha.application.task_coordinator import NORMAL, TaskCoordinator
from pecha.domain.artifacts import Artifact, ArtifactInfo, ArtifactType, artifact_id_for
from pecha.domain.entities import ImageAsset, utc_now_iso
from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.domain.graph import ProcessingGraph, ProcessingNode, node_identity
from pecha.domain.operations import OperationRegistry, OperationSpec, ValidationResult, build_catalogue
from pecha.infrastructure.image_processing.resolver import BackendResolver
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.processing")


@dataclass(slots=True)
class ProcessingRequest:
    asset_id: str
    operation_id: str
    params: dict[str, Any] = field(default_factory=dict)
    backend_id: str | None = None
    source_artifact_id: str | None = None
    label: str = ""
    commit: bool = True
    tile_size: int = 1024


@dataclass(slots=True)
class ProcessingPreview:
    array: np.ndarray
    artifact_type: str
    transform: Any
    dtype: str
    saturated_pixels: int = 0
    warnings: list[str] = field(default_factory=list)


class _NullToken:
    """A cancellation token that is never cancelled, for synchronous paths."""

    def is_cancelled(self) -> bool:
        return False

    def raise_if_cancelled(self) -> None:
        return None


class ProcessingService(QObject):
    processing_started = Signal(str, str, str)  # task_id, asset_id, operation_id
    processing_finished = Signal(str, object)  # task_id, Artifact
    processing_failed = Signal(str, str)  # asset_id, message
    processing_cancelled = Signal(str)
    status = Signal(str)

    def __init__(
        self,
        registry: ReaderRegistry,
        store: ProjectStore,
        project_service: ProjectService,
        coordinator: TaskCoordinator,
        operations: OperationRegistry | None = None,
        resolver: BackendResolver | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.readers = registry
        self.store = store
        self.project_service = project_service
        self.coordinator = coordinator
        self.operations = operations or build_catalogue()
        self.resolver = resolver or BackendResolver()
        self._tasks: dict[str, ProcessingRequest] = {}
        self._graphs: dict[str, ProcessingGraph] = {}
        coordinator.task_finished.connect(self._on_finished)
        coordinator.task_failed.connect(self._on_failed)
        coordinator.task_cancelled.connect(self._on_cancelled)

    # ------------------------------------------------------------------ public
    def validate(
        self, asset: ImageAsset, operation_id: str, params: dict[str, Any] | None = None
    ) -> ValidationResult:
        spec = self.operations.get(operation_id)
        if spec is None:
            return ValidationResult.invalid(f"Unknown operation {operation_id!r}")
        info = ArtifactInfo(
            width=asset.width,
            height=asset.height,
            channels=asset.channels or 1,
            dtype=asset.dtype or "uint8",
            artifact_type=ArtifactType.IMAGE,
        )
        result = spec.validate(info, params)
        if spec.inputs and ArtifactType.IMAGE not in spec.inputs:
            needed = ", ".join(item.value for item in spec.inputs)
            return ValidationResult.invalid(
                f"{spec.display_name} needs {needed} input, not the source image"
            )
        try:
            self.resolver.resolve(spec)
        except UserInputError as exc:
            return ValidationResult.invalid(str(exc))
        return result

    def run(self, request: ProcessingRequest) -> str | None:
        project = self.project_service.project
        if project is None:
            return None
        asset = project.find_asset(request.asset_id)
        if asset is None:
            self.processing_failed.emit(request.asset_id, "Asset is not in the project")
            return None
        spec = self.operations.get(request.operation_id)
        if spec is None:
            self.processing_failed.emit(
                request.asset_id, f"Unknown operation {request.operation_id!r}"
            )
            return None
        try:
            params = spec.params.canonical(request.params)
        except UserInputError as exc:
            self.processing_failed.emit(request.asset_id, str(exc))
            return None
        try:
            backend = self.resolver.resolve(spec, backend_id=request.backend_id)
            source_input, source_artifact = self._source_for(asset, request)
        except Exception as exc:  # noqa: BLE001 - surface as a processing failure
            self.processing_failed.emit(request.asset_id, str(exc))
            self.status.emit(str(exc))
            return None
        problem = self._input_type_problem(spec, source_artifact)
        if problem is not None:
            # Refuse before submitting: e.g. face.measure applied to the raw
            # image used to fail deep in the worker with a traceback.
            log.warning("Processing refused: %s", problem)
            self.processing_failed.emit(request.asset_id, problem)
            self.status.emit(problem)
            return None
        input_hash = (
            source_artifact.content_hash if source_artifact is not None else asset.checksum
        )
        identities = [input_hash or f"asset:{asset.asset_id}"]
        identity = node_identity(
            spec.operation_id,
            spec.version,
            backend.backend_id,
            backend.version,
            params,
            identities,
        )
        graph = self._graph_for(asset.asset_id)
        cached = graph.find_cached(
            spec.operation_id,
            spec.version,
            {"id": backend.backend_id, "version": backend.version},
            params,
            identities,
        )
        if cached is not None:
            existing = project.find_artifact(cached.outputs[0]) if cached.outputs else None
            if existing is not None:
                self.status.emit(f"Reused cached {spec.display_name.lower()}")
                self.processing_finished.emit("", existing)
                return None

        expected_project_id = project.project_id

        def job(token: Any, progress: Any) -> dict[str, Any]:
            return self._execute_request(
                asset,
                request,
                spec,
                params,
                backend,
                source_input,
                source_artifact,
                identities,
                graph,
                identity,
                token,
                progress,
                expected_project_id=expected_project_id,
            )

        task_id = self.coordinator.submit(
            f"process.{spec.operation_id}.{asset.asset_id}",
            job,
            priority=NORMAL,
            estimate_bytes=spec.estimate(
                ArtifactInfo(
                    width=max(1, asset.width),
                    height=max(1, asset.height),
                    channels=max(1, asset.channels),
                ),
                params,
            ).peak_bytes,
        )
        self._tasks[task_id] = request
        self.processing_started.emit(task_id, asset.asset_id, spec.operation_id)
        self.status.emit(f"Applying {spec.display_name}…")
        return task_id

    def cancel(self, task_id: str) -> None:
        self.coordinator.cancel(task_id)

    def apply_now(
        self, asset: ImageAsset, request: ProcessingRequest
    ) -> Artifact:
        """Run on the calling thread and commit immediately.

        Used by workflows, batch tools and headless tests. Cancellation is not
        available through this path, but every validation and cache rule is the
        same as the background path.
        """
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        spec = self.operations.require(request.operation_id)
        params = spec.params.canonical(request.params)
        backend = self.resolver.resolve(spec, backend_id=request.backend_id)
        source_input, source_artifact = self._source_for(asset, request)
        problem = self._input_type_problem(spec, source_artifact)
        if problem is not None:
            raise UserInputError(problem)
        input_hash = (
            source_artifact.content_hash if source_artifact is not None else asset.checksum
        )
        identities = [input_hash or f"asset:{asset.asset_id}"]
        identity = node_identity(
            spec.operation_id,
            spec.version,
            backend.backend_id,
            backend.version,
            params,
            identities,
        )
        graph = self._graph_for(asset.asset_id)
        cached = graph.find_cached(
            spec.operation_id,
            spec.version,
            {"id": backend.backend_id, "version": backend.version},
            params,
            identities,
        )
        if cached is not None:
            existing = project.find_artifact(cached.outputs[0]) if cached.outputs else None
            if existing is not None:
                return existing
        payload = self._execute_request(
            asset,
            request,
            spec,
            params,
            backend,
            source_input,
            source_artifact,
            identities,
            graph,
            identity,
            _NullToken(),
            lambda fraction, message: None,
        )
        return self._commit_payload(request, payload)

    def _execute_request(
        self,
        asset: ImageAsset,
        request: ProcessingRequest,
        spec: OperationSpec,
        params: dict[str, Any],
        backend: Any,
        source_input: OperationInput,
        source_artifact: Artifact | None,
        identities: list[str],
        graph: ProcessingGraph,
        identity: str,
        token: Any,
        progress: Any,
        expected_project_id: str = "",
    ) -> dict[str, Any]:
        def _check_project() -> None:
            # Refuse to read/commit against whatever project happens to be
            # open at completion time; the job belongs to the submitted one.
            if expected_project_id:
                current = self.project_service.project
                if current is None or current.project_id != expected_project_id:
                    from pecha.domain.errors import TaskCancelled

                    raise TaskCancelled("project changed while processing")

        _check_project()
        started = time.perf_counter()
        progress(0.05, "Reading source")
        array, payload = self._resolve_input(asset, request, token)
        token.raise_if_cancelled()
        data_info = (
            ArtifactInfo.from_array(array, ArtifactType(source_input.artifact_type))
            if array is not None
            else ArtifactInfo(artifact_type=ArtifactType(source_input.artifact_type))
        )
        validation = spec.validate(data_info, params)
        if not validation.ok:
            raise UserInputError("; ".join(validation.reasons))
        operation_input = OperationInput(
            array=array,
            payload=payload,
            artifact_type=source_input.artifact_type,
        )
        progress(0.2, spec.display_name)
        if array is not None and spec.exec_class.value in {"pointwise", "local"}:
            output = execute_tiled(
                backend,
                spec,
                array,
                params,
                tile_size=request.tile_size,
                cancel=token.is_cancelled,
                progress=lambda fraction, message: progress(0.2 + fraction * 0.6, message),
            )
        else:
            output = backend.execute(
                spec,
                operation_input,
                params,
                cancel=token.is_cancelled,
                progress=lambda fraction, message: progress(0.2 + fraction * 0.6, message),
            )
        token.raise_if_cancelled()
        _check_project()
        progress(0.85, "Committing artefact")
        artifact = self._commit(
            asset,
            spec,
            backend,
            params,
            output,
            input_hash=identities[0],
            source_artifact=source_artifact,
            label=request.label,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return {
            "artifact": artifact,
            "node_id": identity,
            "graph_id": graph.graph_id,
            "spec": spec,
            "backend": {"id": backend.backend_id, "version": backend.version},
            "params": params,
            "input_hash": identities[0],
            "transform": output.transform,
            "saturated_pixels": output.saturated_pixels,
            "warnings": list(output.warnings),
            "duration_ms": artifact.metadata.get("duration_ms", 0),
        }

    # ---------------------------------------------------------------- preview
    def preview(
        self,
        asset: ImageAsset,
        operation_id: str,
        params: dict[str, Any] | None = None,
        *,
        max_dimension: int = 1024,
        backend_id: str | None = None,
    ) -> ProcessingPreview:
        """Produce an interactive preview on a downscaled copy.

        The preview never writes an artefact and never enters the graph cache.
        """
        spec = self.operations.require(operation_id)
        cleaned = spec.params.canonical(params)
        backend = self.resolver.resolve(spec, backend_id=backend_id)
        path = self.project_service.asset_path(asset)
        data = self.readers.read(path)
        array = data.array
        factor = 1.0
        height, width = array.shape[:2]
        longest = max(height, width)
        if longest > max_dimension > 0:
            factor = max_dimension / longest
            target_w = max(1, int(round(width * factor)))
            target_h = max(1, int(round(height * factor)))
            resized = build_catalogue().require("geom.resize")
            resize_params = {**resized.params.defaults(),
                             "width": target_w, "height": target_h,
                             "preserve_aspect": False, "interpolation": "area"}
            output = backend.execute(resized, OperationInput(array), resize_params)
            if output.array is not None:
                array = output.array
        output = backend.execute(spec, OperationInput(array), cleaned)
        if output.array is None:
            raise UserInputError(f"{spec.display_name} did not produce a preview image")
        return ProcessingPreview(
            array=output.array,
            artifact_type=output.artifact_type,
            transform=output.transform,
            dtype=output.dtype,
            saturated_pixels=output.saturated_pixels,
            warnings=list(output.warnings),
        )

    def capabilities(self) -> list[dict[str, Any]]:
        return [capability.to_dict() for capability in self.resolver.capabilities()]

    # --------------------------------------------------------------- internals
    def _source_for(
        self, asset: ImageAsset, request: ProcessingRequest
    ) -> tuple[OperationInput, Artifact | None]:
        project = self.project_service.project
        if request.source_artifact_id and project is not None:
            artifact = project.find_artifact(request.source_artifact_id)
            if artifact is None:
                raise DataIntegrityError("Source artefact is not in the project")
            return OperationInput(artifact_type=artifact.artifact_type), artifact
        return OperationInput(artifact_type="image"), None

    def _resolve_input(
        self,
        asset: ImageAsset,
        request: ProcessingRequest,
        token: Any,
    ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        project = self.project_service.project
        artifact_store = self.store.artifact_store()
        if request.source_artifact_id and project is not None:
            artifact = project.find_artifact(request.source_artifact_id)
            if artifact is None:
                raise DataIntegrityError("Source artefact is not in the project")
            payload = artifact_store.read(artifact)
            if isinstance(payload, np.ndarray):
                return payload, None
            return None, payload if isinstance(payload, dict) else {"value": payload}
        data = self.readers.read(self.project_service.asset_path(asset), cancel=token)
        return data.array, None

    def _commit(
        self,
        asset: ImageAsset,
        spec: OperationSpec,
        backend: Any,
        params: dict[str, Any],
        output: OperationOutput,
        *,
        input_hash: str,
        source_artifact: Artifact | None,
        label: str,
        duration_ms: int,
    ) -> Artifact:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        artifact_type = output.artifact_type
        artifact = Artifact(
            artifact_id="",
            artifact_type=artifact_type,
            content_hash="",
            source_asset_id=asset.asset_id,
            produced_by=f"{spec.operation_id}@{spec.version} ({backend.backend_id})",
            transform=output.transform
            if source_artifact is None
            else source_artifact.transform.compose(output.transform),
            dtype=output.dtype or (str(output.array.dtype) if output.array is not None else ""),
            metadata={
                "label": label or spec.display_name,
                "operation_id": spec.operation_id,
                "operation_version": spec.version,
                "backend": {"id": backend.backend_id, "version": backend.version},
                "params": params,
                "input_hash": input_hash,
                "source_artifact_id": source_artifact.artifact_id if source_artifact else "",
                "software_version": __version__,
                "duration_ms": duration_ms,
                "saturated_pixels": output.saturated_pixels,
                "warnings": list(output.warnings),
                "coordinate_convention": "pecha.corner.v1",
                **dict(output.metadata),
            },
        )
        if output.table is not None:
            artifact.label_legend = {}
        store = self.store.artifact_store()
        if output.array is not None:
            store.write(artifact, array=output.array)
        elif output.geometry is not None:
            store.write(artifact, geometry=output.geometry)
        elif output.table is not None:
            store.write(artifact, table=output.table)
        else:
            store.write(artifact, payload=output.primary())
        return artifact

    def _graph_for(self, asset_id: str) -> ProcessingGraph:
        graph = self._graphs.get(asset_id)
        if graph is None:
            graph = self.store.graph_store().load_for_asset(asset_id)
            self._graphs[asset_id] = graph
        return graph

    # --------------------------------------------------------------- callbacks
    def _on_finished(self, task_id: str, payload: Any) -> None:
        request = self._tasks.pop(task_id, None)
        if request is None or not isinstance(payload, dict):
            return
        project = self.project_service.project
        if project is None:
            return
        artifact = self._commit_payload(request, payload)
        self.processing_finished.emit(task_id, artifact)
        self.status.emit(
            f"{payload['spec'].display_name} finished ({payload.get('duration_ms', 0)} ms)"
        )
        log.info(
            "Processing finished: %s -> %s backend=%s",
            payload["spec"].operation_id,
            artifact.artifact_id,
            payload["backend"].get("id"),
        )

    def _commit_payload(self, request: ProcessingRequest, payload: dict[str, Any]) -> Artifact:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        artifact: Artifact = payload["artifact"]
        if project.find_artifact(artifact.artifact_id) is None:
            project.add_artifact(artifact)
        graph = self._graph_for(request.asset_id)
        node = ProcessingNode(
            node_id=payload["node_id"],
            operation_id=payload["spec"].operation_id,
            operation_version=payload["spec"].version,
            category=payload["spec"].category,
            backend=dict(payload["backend"]),
            params=dict(payload["params"]),
            inputs=[payload["input_hash"]],
            outputs=[artifact.artifact_id],
            input_hash=payload["input_hash"],
            dtype_policy=payload["spec"].dtype_policy.value,
            saturated_pixels=int(payload.get("saturated_pixels", 0)),
            transform=payload.get("transform"),
            status="succeeded",
            completed_at=utc_now_iso(),
            duration_ms=int(payload.get("duration_ms", 0)),
            warnings=list(payload.get("warnings", [])),
            env={"numpy": np.__version__, "pecha": __version__},
        )
        graph.add_node(node)
        graph_path = self.store.graph_store().save(graph)
        project.upsert_graph(
            {
                "graph_id": graph.graph_id,
                "root_asset_id": graph.root_asset_id,
                "path": graph_path,
                "updated_at": graph.updated_at,
            }
        )
        if request.commit:
            try:
                self.project_service.save()
            except Exception as exc:
                log.warning("Could not commit project after processing: %s", exc)
        return artifact

    @staticmethod
    def _input_type_problem(spec: OperationSpec, source_artifact: Artifact | None) -> str | None:
        """Return a refusal reason when the spec's input type != available source."""
        expected = spec.inputs[0] if spec.inputs else ArtifactType.IMAGE
        if source_artifact is not None:
            if source_artifact.artifact_type != expected.value:
                return (
                    f"{spec.display_name} needs a {expected.value} source artifact, "
                    f"not {source_artifact.artifact_type}."
                )
            return None
        if expected is not ArtifactType.IMAGE:
            return (
                f"{spec.display_name} needs {expected.value} input "
                f"(not the source image). Run the producing step first "
                f"(e.g. facial analysis), then apply from its artifact or a workflow."
            )
        return None

    def _on_failed(self, task_id: str, detail: str) -> None:
        request = self._tasks.pop(task_id, None)
        if request is None:
            return
        message = detail.strip().splitlines()[-1] if detail.strip() else "Processing failed"
        self.processing_failed.emit(request.asset_id, message)
        self.status.emit(f"Processing failed: {message}")
        if detail.startswith("Traceback"):
            log.error("Processing failed: %s", detail)
        else:
            log.warning("Processing failed: %s", message)

    def _on_cancelled(self, task_id: str) -> None:
        request = self._tasks.pop(task_id, None)
        if request is None:
            return
        self.processing_cancelled.emit(task_id)
        self.status.emit("Processing cancelled")
