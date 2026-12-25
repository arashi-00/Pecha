"""Declarative workflow validation, execution and review (§5.11, ADR-034)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

import numpy as np

from pecha import __version__
from pecha.application.project_service import ProjectService
from pecha.domain.artifacts import Artifact, ArtifactType, CoordinateTransform
from pecha.domain.entities import ImageAsset, utc_now_iso
from pecha.domain.errors import DataIntegrityError, TaskCancelled, UserInputError
from pecha.domain.facial.records import ReviewRecord
from pecha.domain.graph import ProcessingNode
from pecha.domain.operations import OperationRegistry, build_catalogue
from pecha.domain.workflows import (
    DecisionRecord,
    NodeRunState,
    RunStatus,
    WorkflowDefinition,
    WorkflowNode,
    WorkflowRun,
    template_definitions,
)
from pecha.infrastructure.image_processing.resolver import BackendResolver
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.qtcore import QObject, Signal

log = logging.getLogger("pecha.application.workflows")


class WorkflowService(QObject):
    workflow_started = Signal(object)  # WorkflowRun
    workflow_finished = Signal(object)
    workflow_needs_review = Signal(object)
    workflow_failed = Signal(str)
    status = Signal(str)

    def __init__(
        self,
        readers: ReaderRegistry,
        store: ProjectStore,
        project_service: ProjectService,
        operations: OperationRegistry | None = None,
        resolver: BackendResolver | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.readers = readers
        self.store = store
        self.project_service = project_service
        self.operations = operations or build_catalogue()
        self.resolver = resolver or BackendResolver()

    # ------------------------------------------------------------------ library
    def templates(self) -> list[WorkflowDefinition]:
        return template_definitions()

    def validate(self, definition: WorkflowDefinition) -> list[str]:
        return definition.validate(self.operations)

    def save(self, definition: WorkflowDefinition) -> str:
        definition.require_valid(self.operations)
        project = self.project_service.project
        if definition.facial_enabled and project is not None and not project.facial_settings.get("enabled"):
            raise UserInputError(
                "A workflow with facial operations needs project consent before it can be saved"
            )
        path = self.store.workflow_store().save_definition(definition)
        if project is not None:
            project.upsert_workflow(
                {
                    "workflow_id": definition.workflow_id,
                    "name": definition.name,
                    "version": definition.version,
                    "path": path,
                    "updated_at": utc_now_iso(),
                }
            )
            self.project_service.mark_dirty()
        return path

    def definitions(self) -> list[WorkflowDefinition]:
        return self.store.workflow_store().list_definitions()

    # ------------------------------------------------------------------- execute
    def start(
        self,
        definition: WorkflowDefinition,
        asset: ImageAsset,
        *,
        automation: str | None = None,
        resume: WorkflowRun | None = None,
    ) -> WorkflowRun:
        definition.require_valid(self.operations)
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        if definition.facial_enabled and not project.facial_settings.get("enabled"):
            raise UserInputError(
                "This workflow contains facial operations; enable facial analysis first"
            )
        # Persist the definition (once) so the run can be resumed/reviewed later
        # even when it started from a built-in template (FR-029-06).
        try:
            self.store.workflow_store().load_definition(definition.workflow_id)
        except Exception:
            try:
                self.store.workflow_store().save_definition(definition)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not persist workflow definition: %s", exc)
        run = resume or WorkflowRun(
            workflow_id=definition.workflow_id,
            workflow_version=definition.version,
        )
        if not run.asset_id:
            run.asset_id = asset.asset_id
        run.started_at = run.started_at or utc_now_iso()
        audit: list[dict[str, Any]] = [decision.to_dict() for decision in run.decisions]
        self._execute(definition, asset, run, automation=automation, audit=audit)
        try:
            path = self.store.workflow_store().save_run(
                run, audit, [record.to_dict() for record in project.reviews if record.target_id == run.run_id]
            )
            project.upsert_workflow_run(
                {
                    "run_id": run.run_id,
                    "workflow_id": run.workflow_id,
                    "status": run.status,
                    "path": path,
                    "started_at": run.started_at,
                    "completed_at": run.completed_at,
                }
            )
            self.project_service.save()
        except Exception as exc:
            log.warning("Could not persist workflow run: %s", exc)
        if run.status == RunStatus.NEEDS_REVIEW.value:
            self.workflow_needs_review.emit(run)
        elif run.status == RunStatus.FAILED.value:
            self.workflow_failed.emit(run.error)
        else:
            self.workflow_finished.emit(run)
        return run

    def resume(self, run_id: str, *, approve: bool = True, note: str = "") -> WorkflowRun:
        run, _, _ = self.store.workflow_store().load_run(run_id)
        definition = self.store.workflow_store().load_definition(run.workflow_id)
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        for node_id in list(run.review_queue):
            project.add_review(
                ReviewRecord(
                    target_id=run.run_id,
                    outcome="accepted" if approve else "rejected",
                    new={"node_id": node_id},
                    note=note,
                )
            )
        if not approve:
            run.status = RunStatus.CANCELLED.value
            run.completed_at = utc_now_iso()
            self.store.workflow_store().save_run(
                run,
                [decision.to_dict() for decision in run.decisions],
                [record.to_dict() for record in project.reviews if record.target_id == run.run_id],
            )
            return run
        # Record approvals durably: previously the queue was cleared but the
        # gate re-triggered forever, so review-resume could never advance.
        for node_id in run.review_queue:
            if node_id not in run.approved_nodes:
                run.approved_nodes.append(node_id)
        run.review_queue.clear()
        run.status = RunStatus.RUNNING.value
        return self.start(definition, self._asset_for_run(run), resume=run)

    def _asset_for_run(self, run: WorkflowRun) -> ImageAsset:
        project = self.project_service.project
        assert project is not None
        if run.asset_id:
            asset = project.find_asset(run.asset_id)
            if asset is not None:
                return asset
        for state in run.node_states.values():
            for artifact_id in state.artifact_ids:
                artifact = project.find_artifact(artifact_id)
                if artifact is not None:
                    asset = project.find_asset(artifact.source_asset_id)
                    if asset is not None:
                        return asset
        raise DataIntegrityError("Cannot determine the workflow asset for this run")

    # --------------------------------------------------------------- internals
    def _execute(
        self,
        definition: WorkflowDefinition,
        asset: ImageAsset,
        run: WorkflowRun,
        *,
        automation: str | None,
        audit: list[dict[str, Any]],
    ) -> None:
        project = self.project_service.project
        assert project is not None
        run.status = RunStatus.RUNNING.value
        self.workflow_started.emit(run)
        self.status.emit(f"Running workflow {definition.name}…")
        order = definition.topological_order()
        review_nodes = {review.node_id for review in definition.review_points if review.required}
        try:
            for workflow_node in order:
                state = run.state_for(workflow_node.node_id)
                if state.status == "succeeded":
                    continue
                if any(
                    self._state_status(run, source) == "skipped"
                    for source in workflow_node.inputs
                    if source != "source"
                ):
                    state.status = "skipped"
                    continue
                if (
                    workflow_node.node_id in review_nodes
                    and workflow_node.node_id not in run.approved_nodes
                    and state.status != "succeeded"
                ):
                    run.review_queue = [workflow_node.node_id]
                    run.status = RunStatus.NEEDS_REVIEW.value
                    self.status.emit(f"Review required before {workflow_node.title or workflow_node.node_id}")
                    return
                self._run_node(definition, workflow_node, asset, run, state, automation, audit)
                if state.status == "failed":
                    if workflow_node.failure_policy == "abort":
                        run.status = RunStatus.FAILED.value
                        run.error = f"Node {workflow_node.node_id} failed: {state.error}"
                        run.completed_at = utc_now_iso()
                        return
                    if workflow_node.failure_policy == "skip":
                        state.status = "skipped"
                        continue
                    if workflow_node.failure_policy == "request_review":
                        run.review_queue = [workflow_node.node_id]
                        run.status = RunStatus.NEEDS_REVIEW.value
                        return
            for output in definition.outputs:
                state = run.state_for(output.node_id)
                if state.artifact_ids:
                    run.outputs[output.name] = state.artifact_ids[0]
            run.status = RunStatus.SUCCEEDED.value
            run.completed_at = utc_now_iso()
            self.status.emit(
                f"Workflow {definition.name} finished: {len(run.outputs)} output(s)"
            )
        except TaskCancelled:
            run.status = RunStatus.CANCELLED.value
            run.completed_at = utc_now_iso()
            raise
        except Exception as exc:
            run.status = RunStatus.FAILED.value
            run.error = str(exc)
            run.completed_at = utc_now_iso()
            log.exception("Workflow failed: %s", definition.workflow_id)

    def _run_node(
        self,
        definition: WorkflowDefinition,
        node: WorkflowNode,
        asset: ImageAsset,
        run: WorkflowRun,
        state: NodeRunState,
        automation: str | None,
        audit: list[dict[str, Any]],
    ) -> None:
        project = self.project_service.project
        assert project is not None
        spec = self.operations.require(node.operation_id)
        state.started_at = utc_now_iso()
        state.status = "running"
        state.attempts += 1
        started = time.perf_counter()
        try:
            array, payload, source_transform = self._resolve_inputs(node, asset, run)
            params = spec.params.canonical(node.params)
            backend = self.resolver.resolve(spec)
            from pecha.application.image_tools.backends import OperationInput
            from pecha.application.image_tools.tiling import execute_tiled

            if array is not None and spec.exec_class.value in {"pointwise", "local"}:
                output = execute_tiled(backend, spec, array, params)
            else:
                output = backend.execute(
                    spec,
                    OperationInput(array=array, payload=payload),
                    params,
                )
            artifact = Artifact(
                artifact_id="",
                artifact_type=output.artifact_type,
                content_hash="",
                source_asset_id=asset.asset_id,
                produced_by=f"workflow:{definition.workflow_id}@{definition.version}/{node.node_id}",
                transform=(
                    source_transform.compose(output.transform)
                    if source_transform is not None and output.transform is not None
                    else (output.transform or source_transform or CoordinateTransform.identity())
                ),
                dtype=output.dtype,
                metadata={
                    "label": node.title or spec.display_name,
                    "workflow_id": definition.workflow_id,
                    "workflow_version": definition.version,
                    "run_id": run.run_id,
                    "node_id": node.node_id,
                    "operation_id": spec.operation_id,
                    "operation_version": spec.version,
                    "backend": {"id": backend.backend_id, "version": backend.version},
                    "params": params,
                    "software_version": __version__,
                    "coordinate_convention": "pecha.corner.v1",
                },
            )
            store = self.store.artifact_store()
            if output.array is not None:
                store.write(artifact, array=output.array)
            elif output.geometry is not None:
                store.write(artifact, geometry=output.geometry)
            elif output.table is not None:
                store.write(artifact, table=output.table)
            else:
                store.write(artifact, payload=output.primary())
            project.add_artifact(artifact)
            state.artifact_ids = [artifact.artifact_id]
            state.status = "succeeded"
            state.completed_at = utc_now_iso()
            decision = self._decide(
                definition,
                node,
                output,
                automation or node.automation,
            )
            if decision is not None:
                run.decisions.append(decision)
                audit.append(decision.to_dict())
        except TaskCancelled:
            raise
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)
            state.completed_at = utc_now_iso()
            if node.failure_policy == "retry_once" and state.attempts == 1:
                self._run_node(definition, node, asset, run, state, automation, audit)
            else:
                log.warning("Workflow node %s failed: %s", node.node_id, exc)

    def _resolve_inputs(
        self, node: WorkflowNode, asset: ImageAsset, run: WorkflowRun
    ) -> tuple[np.ndarray | None, dict[str, Any] | None, CoordinateTransform | None]:
        project = self.project_service.project
        assert project is not None
        source = node.inputs[0] if node.inputs else "source"
        artifact_id = ""
        if source == "source":
            data = self.readers.read(self.project_service.asset_path(asset))
            return data.array, None, None
        state = run.state_for(source)
        if state.artifact_ids:
            artifact_id = state.artifact_ids[0]
        if not artifact_id:
            raise DataIntegrityError(f"Node {node.node_id}: input {source} has no artefact")
        artifact = project.find_artifact(artifact_id)
        if artifact is None:
            raise DataIntegrityError(f"Node {node.node_id}: input artefact is missing")
        payload = self.store.artifact_store().read(artifact)
        if isinstance(payload, np.ndarray):
            return payload, None, artifact.transform
        if isinstance(payload, dict):
            return None, payload, artifact.transform
        if isinstance(payload, list):
            return None, {"rows": payload}, artifact.transform
        return None, {"value": payload}, artifact.transform

    def _decide(
        self,
        definition: WorkflowDefinition,
        node: WorkflowNode,
        output: Any,
        automation: str,
    ) -> DecisionRecord | None:
        metrics = dict(output.metadata or {})
        metric_name = "quality_floor"
        value = metrics.get(metric_name)
        if value is None and output.table:
            for row in output.table:
                if row.get("metric") == "sharpness":
                    value = row.get("value")
                    metric_name = "sharpness"
                    break
        if value is None:
            return None
        pack = definition.rule_pack
        rule, matched = pack.decide(metric_name, float(value))
        level = automation
        if level == "automatic" and pack.max_automation != "automatic":
            level = "assisted"
        # "apply" is reserved for an explicitly matched rule; an unmatched
        # metric must be flagged for review, not silently auto-applied.
        outcome = rule.outcome if matched and rule is not None else "recommend"
        return DecisionRecord(
            step_id=node.node_id,
            outcome=outcome,
            metric=metric_name,
            value=float(value),
            rule_id=rule.rule_id if rule else "",
            rule_version=rule.version if rule else pack.version,
            thresholds={
                "operator": rule.operator if rule else "",
                "threshold": rule.threshold if rule else None,
            },
            reason=rule.reason if rule else "",
            automation=level,
        )

    @staticmethod
    def _state_status(run: WorkflowRun, node_id: str) -> str:
        state = run.node_states.get(node_id)
        return state.status if state else "pending"

    # ------------------------------------------------------------------ history
    def runs(self) -> list[dict[str, Any]]:
        return self.store.workflow_store().list_runs()
