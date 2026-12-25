"""Versioned, DAG-only workflow definitions and run records (ADR-034).

A workflow definition is declarative: operations, ordering, parameters,
conditions, review points and outputs. It never contains executable code.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable

from pecha.domain.errors import UserInputError
from pecha.domain.operations import OperationRegistry

WORKFLOW_SCHEMA = "pecha.workflow/1"
SUPPORTED_WORKFLOW_SCHEMAS = (WORKFLOW_SCHEMA,)

FAILURE_POLICIES = ("abort", "skip", "retry_once", "request_review")
AUTOMATION_LEVELS = ("advisory", "assisted", "automatic")
DECISION_OUTCOMES = ("apply", "skip", "recommend", "request_review", "reject")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NEEDS_REVIEW = "needs_review"


@dataclass(slots=True)
class Rule:
    rule_id: str
    metric: str
    operator: str
    threshold: float
    outcome: str
    reason: str = ""
    version: str = "1.0.0"

    def evaluate(self, value: float | None) -> bool | None:
        if value is None:
            return None
        import math as _math
        if not _math.isfinite(float(value)) or not _math.isfinite(float(self.threshold)):
            return None
        threshold = float(self.threshold)
        operations = {
            "lt": value < threshold,
            "le": value <= threshold,
            "gt": value > threshold,
            "ge": value >= threshold,
            "eq": value == threshold,
            "ne": value != threshold,
        }
        if self.operator not in operations:
            raise UserInputError(f"unknown rule operator {self.operator!r}")
        return operations[self.operator]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "metric": self.metric,
            "operator": self.operator,
            "threshold": self.threshold,
            "outcome": self.outcome,
            "reason": self.reason,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rule":
        return cls(
            rule_id=str(data.get("rule_id", _new_id("rule"))),
            metric=str(data.get("metric", "")),
            operator=str(data.get("operator", "ge")),
            threshold=float(data.get("threshold", 0.0)),
            outcome=str(data.get("outcome", "recommend")),
            reason=str(data.get("reason", "")),
            version=str(data.get("version", "1.0.0")),
        )


@dataclass(slots=True)
class RulePack:
    pack_id: str = "default"
    version: str = "1.0.0"
    rules: list[Rule] = field(default_factory=list)
    calibrated: bool = False
    approved_by_mrb: bool = False
    max_automation: str = "assisted"

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not self.pack_id:
            problems.append("rule pack id is required")
        if self.max_automation not in AUTOMATION_LEVELS:
            problems.append(f"invalid max automation {self.max_automation!r}")
        by_metric: dict[str, list[Rule]] = {}
        for rule in self.rules:
            if not rule.metric:
                problems.append(f"rule {rule.rule_id} has no metric")
            if rule.operator not in {"lt", "le", "gt", "ge", "eq", "ne"}:
                problems.append(f"rule {rule.rule_id} has invalid operator")
            if rule.outcome not in DECISION_OUTCOMES:
                problems.append(f"rule {rule.rule_id} has invalid outcome")
            by_metric.setdefault(rule.metric, []).append(rule)
        for metric, rules in by_metric.items():
            ordered = sorted(
                rules,
                key=lambda rule: (rule.operator not in {"lt", "le"}, rule.threshold),
            )
            for first, second in zip(ordered, ordered[1:]):
                if {first.operator, second.operator} <= {"gt", "ge"}:
                    continue
                if {first.operator, second.operator} <= {"lt", "le"}:
                    continue
                if first.threshold > second.threshold:
                    problems.append(f"rules for {metric} overlap ambiguously")
        if self.max_automation == "automatic" and not (self.calibrated and self.approved_by_mrb):
            problems.append(
                "automatic automation requires a calibrated rule pack approved by the MRB"
            )
        return problems

    def decide(self, metric: str, value: float | None) -> tuple[Rule | None, bool | None]:
        for rule in self.rules:
            if rule.metric != metric:
                continue
            matched = rule.evaluate(value)
            if matched:
                return rule, True
        return None, False if value is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "version": self.version,
            "rules": [rule.to_dict() for rule in self.rules],
            "calibrated": self.calibrated,
            "approved_by_mrb": self.approved_by_mrb,
            "max_automation": self.max_automation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RulePack":
        if not data:
            return cls()
        return cls(
            pack_id=str(data.get("pack_id", "default")),
            version=str(data.get("version", "1.0.0")),
            rules=[Rule.from_dict(item) for item in data.get("rules", [])],
            calibrated=bool(data.get("calibrated", False)),
            approved_by_mrb=bool(data.get("approved_by_mrb", False)),
            max_automation=str(data.get("max_automation", "assisted")),
        )


@dataclass(slots=True)
class WorkflowNode:
    node_id: str
    operation_id: str
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)
    failure_policy: str = "abort"
    automation: str = "assisted"
    title: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "operation_id": self.operation_id,
            "params": dict(self.params),
            "inputs": list(self.inputs),
            "failure_policy": self.failure_policy,
            "automation": self.automation,
            "title": self.title,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowNode":
        inputs = data.get("inputs", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        return cls(
            node_id=str(data.get("node_id", "")),
            operation_id=str(data.get("operation_id", "")),
            params=dict(data.get("params") or {}),
            inputs=[str(value) for value in inputs],
            failure_policy=str(data.get("failure_policy", "abort")),
            automation=str(data.get("automation", "assisted")),
            title=str(data.get("title", "")),
        )


@dataclass(slots=True)
class WorkflowOutput:
    name: str
    node_id: str
    artifact: str = "primary"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "node_id": self.node_id, "artifact": self.artifact}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowOutput":
        return cls(
            name=str(data.get("name", "")),
            node_id=str(data.get("node_id", "")),
            artifact=str(data.get("artifact", "primary")),
        )


@dataclass(slots=True)
class ReviewPoint:
    node_id: str
    required: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "required": self.required, "note": self.note}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewPoint":
        return cls(
            node_id=str(data.get("node_id", "")),
            required=bool(data.get("required", True)),
            note=str(data.get("note", "")),
        )


@dataclass(slots=True)
class WorkflowDefinition:
    workflow_id: str
    name: str
    version: str
    nodes: list[WorkflowNode] = field(default_factory=list)
    outputs: list[WorkflowOutput] = field(default_factory=list)
    review_points: list[ReviewPoint] = field(default_factory=list)
    rule_pack: RulePack = field(default_factory=RulePack)
    description: str = ""
    schema: str = WORKFLOW_SCHEMA
    facial_enabled: bool = False
    created_at: str = field(default_factory=_utc_now)

    # ------------------------------------------------------------- validation
    def validate(self, catalogue: OperationRegistry) -> list[str]:
        problems: list[str] = []
        if self.schema not in SUPPORTED_WORKFLOW_SCHEMAS:
            problems.append(f"unsupported workflow schema {self.schema!r}")
        if not self.workflow_id or not self.name or not self.version:
            problems.append("workflow id, name and version are required")
        if not self.nodes:
            problems.append("a workflow needs at least one node")
        by_id: dict[str, WorkflowNode] = {}
        for node in self.nodes:
            if not node.node_id:
                problems.append("every node needs an id")
                continue
            if node.node_id == "source":
                problems.append("'source' is reserved for the raw input")
            if node.node_id in by_id:
                problems.append(f"duplicate node id {node.node_id}")
            by_id[node.node_id] = node
            spec = catalogue.get(node.operation_id)
            if spec is None:
                problems.append(f"node {node.node_id}: unknown operation {node.operation_id}")
            else:
                for name, message in spec.params.validate(node.params).items():
                    problems.append(f"node {node.node_id}: {name}: {message}")
                if node.operation_id.startswith("face.") and not self.facial_enabled:
                    problems.append(
                        f"node {node.node_id}: facial operations require facial_enabled=true"
                    )
            if node.failure_policy not in FAILURE_POLICIES:
                problems.append(f"node {node.node_id}: invalid failure policy")
            if node.automation not in AUTOMATION_LEVELS:
                problems.append(f"node {node.node_id}: invalid automation level")
            if not node.inputs:
                problems.append(f"node {node.node_id}: a node needs inputs")
            for source in node.inputs:
                if source != "source" and source not in {item.node_id for item in self.nodes}:
                    problems.append(f"node {node.node_id}: unknown input {source}")
        source_nodes = [node for node in self.nodes if "source" in node.inputs]
        if len(source_nodes) != 1:
            problems.append("exactly one node must read from 'source'")
        if self._cycle_nodes(by_id):
            problems.append("workflow graph contains a cycle")
        node_ids = set(by_id)
        for output in self.outputs:
            if output.node_id not in node_ids:
                problems.append(f"output {output.name}: unknown node {output.node_id}")
        for review in self.review_points:
            if review.node_id not in node_ids:
                problems.append(f"review point: unknown node {review.node_id}")
        if not self.outputs:
            problems.append("a workflow needs at least one output")
        problems.extend(self.rule_pack.validate())
        return problems

    def _cycle_nodes(self, by_id: dict[str, WorkflowNode]) -> list[str]:
        indegree = {node_id: 0 for node_id in by_id}
        children: dict[str, list[str]] = {node_id: [] for node_id in by_id}
        for node in by_id.values():
            for source in node.inputs:
                if source in by_id:
                    children[source].append(node.node_id)
                    indegree[node.node_id] += 1
        queue = [node_id for node_id, degree in indegree.items() if degree == 0]
        visited = 0
        while queue:
            current = queue.pop()
            visited += 1
            for child in children[current]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        return [node_id for node_id, degree in indegree.items() if degree > 0]

    def topological_order(self) -> list[WorkflowNode]:
        by_id = {node.node_id: node for node in self.nodes}
        order: list[WorkflowNode] = []
        visited: set[str] = set()
        temporary: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visited:
                return
            if node_id in temporary:
                raise UserInputError("workflow graph contains a cycle")
            temporary.add(node_id)
            for source in by_id[node_id].inputs:
                if source in by_id:
                    visit(source)
            temporary.discard(node_id)
            visited.add(node_id)
            order.append(by_id[node_id])

        for node_id in by_id:
            visit(node_id)
        return order

    def require_valid(self, catalogue: OperationRegistry) -> None:
        problems = self.validate(catalogue)
        if problems:
            raise UserInputError("Workflow is invalid: " + "; ".join(problems))

    # ------------------------------------------------------------------- i/o
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "workflow_id": self.workflow_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "facial_enabled": self.facial_enabled,
            "created_at": self.created_at,
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": [output.to_dict() for output in self.outputs],
            "review_points": [review.to_dict() for review in self.review_points],
            "rule_pack": self.rule_pack.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowDefinition":
        return cls(
            workflow_id=str(data.get("workflow_id", "")),
            name=str(data.get("name", "")),
            version=str(data.get("version", "")),
            nodes=[WorkflowNode.from_dict(item) for item in data.get("nodes", [])],
            outputs=[WorkflowOutput.from_dict(item) for item in data.get("outputs", [])],
            review_points=[ReviewPoint.from_dict(item) for item in data.get("review_points", [])],
            rule_pack=RulePack.from_dict(data.get("rule_pack")),
            description=str(data.get("description", "")),
            schema=str(data.get("schema", WORKFLOW_SCHEMA)),
            facial_enabled=bool(data.get("facial_enabled", False)),
            created_at=str(data.get("created_at", _utc_now())),
        )


@dataclass(slots=True)
class NodeRunState:
    node_id: str
    status: str = "pending"
    attempts: int = 0
    artifact_ids: list[str] = field(default_factory=list)
    error: str = ""
    started_at: str = ""
    completed_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "status": self.status,
            "attempts": self.attempts,
            "artifact_ids": list(self.artifact_ids),
            "error": self.error,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeRunState":
        return cls(
            node_id=str(data.get("node_id", "")),
            status=str(data.get("status", "pending")),
            attempts=int(data.get("attempts", 0)),
            artifact_ids=[str(v) for v in data.get("artifact_ids", [])],
            error=str(data.get("error", "")),
            started_at=str(data.get("started_at", "")),
            completed_at=str(data.get("completed_at", "")),
        )


@dataclass(slots=True)
class DecisionRecord:
    step_id: str
    outcome: str
    metric: str = ""
    value: float | None = None
    rule_id: str = ""
    rule_version: str = ""
    thresholds: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    override: bool = False
    automation: str = "assisted"
    timestamp: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "outcome": self.outcome,
            "metric": self.metric,
            "value": self.value,
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
            "thresholds": dict(self.thresholds),
            "reason": self.reason,
            "override": self.override,
            "automation": self.automation,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecisionRecord":
        return cls(
            step_id=str(data.get("step_id", "")),
            outcome=str(data.get("outcome", "")),
            metric=str(data.get("metric", "")),
            value=float(data["value"]) if data.get("value") is not None else None,
            rule_id=str(data.get("rule_id", "")),
            rule_version=str(data.get("rule_version", "")),
            thresholds=dict(data.get("thresholds") or {}),
            reason=str(data.get("reason", "")),
            override=bool(data.get("override", False)),
            automation=str(data.get("automation", "assisted")),
            timestamp=str(data.get("timestamp", _utc_now())),
        )


@dataclass(slots=True)
class WorkflowRun:
    workflow_id: str
    workflow_version: str
    run_id: str = field(default_factory=lambda: _new_id("wrun"))
    status: str = RunStatus.PENDING.value
    node_states: dict[str, NodeRunState] = field(default_factory=dict)
    decisions: list[DecisionRecord] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    review_queue: list[str] = field(default_factory=list)
    approved_nodes: list[str] = field(default_factory=list)
    asset_id: str = ""
    started_at: str = field(default_factory=_utc_now)
    completed_at: str = ""
    error: str = ""

    def state_for(self, node_id: str) -> NodeRunState:
        state = self.node_states.get(node_id)
        if state is None:
            state = NodeRunState(node_id)
            self.node_states[node_id] = state
        return state

    def completed_node_ids(self) -> set[str]:
        return {
            node_id
            for node_id, state in self.node_states.items()
            if state.status in {"succeeded", "skipped"}
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "status": self.status,
            "node_states": [state.to_dict() for state in self.node_states.values()],
            "decisions": [decision.to_dict() for decision in self.decisions],
            "outputs": dict(self.outputs),
            "review_queue": list(self.review_queue),
            "approved_nodes": list(self.approved_nodes),
            "asset_id": self.asset_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowRun":
        run = cls(
            workflow_id=str(data.get("workflow_id", "")),
            workflow_version=str(data.get("workflow_version", "")),
            run_id=str(data.get("run_id", _new_id("wrun"))),
            status=str(data.get("status", RunStatus.PENDING.value)),
            outputs={str(k): str(v) for k, v in (data.get("outputs") or {}).items()},
            review_queue=[str(v) for v in data.get("review_queue", [])],
            approved_nodes=[str(v) for v in data.get("approved_nodes", [])],
            asset_id=str(data.get("asset_id", "")),
            started_at=str(data.get("started_at", _utc_now())),
            completed_at=str(data.get("completed_at", "")),
            error=str(data.get("error", "")),
        )
        run.node_states = {
            item.node_id: item
            for item in (NodeRunState.from_dict(entry) for entry in data.get("node_states", []))
        }
        run.decisions = [DecisionRecord.from_dict(item) for item in data.get("decisions", [])]
        return run


def template_definitions() -> list[WorkflowDefinition]:
    """Small, validated starting points shipped with the product."""
    return [
        WorkflowDefinition(
            workflow_id="denoise.basic",
            name="Denoise and enhance",
            version="1.0.0",
            description="Gaussian denoise, contrast stretch and edge map.",
            nodes=[
                WorkflowNode(
                    "gray",
                    "color.grayscale",
                    {"standard": "rec709", "rounding": "half_up", "preserve_dtype": True},
                    ["source"],
                ),
                WorkflowNode(
                    "denoise",
                    "denoise.gaussian",
                    {"sigma_x": 1.2, "sigma_y": 1.2, "border": "reflect101", "constant": 0.0, "preserve_dtype": True},
                    ["gray"],
                ),
                WorkflowNode(
                    "stretch",
                    "enhance.stretch",
                    {
                        "mode": "percentile",
                        "low": 0.0,
                        "high": 255.0,
                        "low_percentile": 1.0,
                        "high_percentile": 99.0,
                        "preserve_dtype": True,
                    },
                    ["denoise"],
                ),
                WorkflowNode(
                    "edges",
                    "edge.sobel",
                    {
                        "ksize": 3,
                        "normalise": "per_pixel",
                        "border": "reflect101",
                        "magnitude": "l2",
                        "direction": False,
                    },
                    ["stretch"],
                ),
            ],
            outputs=[
                WorkflowOutput("enhanced", "stretch"),
                WorkflowOutput("edges", "edges"),
            ],
            review_points=[ReviewPoint("stretch", False, "Check clipping after stretching.")],
        )
    ]
