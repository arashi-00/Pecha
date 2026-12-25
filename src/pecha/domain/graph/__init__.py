"""Immutable processing graph with content-addressed nodes (ADR-028)."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from pecha.domain.artifacts import CoordinateTransform

NODE_STATUS = ("succeeded", "failed", "stale", "running", "cancelled")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def node_identity(
    operation_id: str,
    operation_version: str,
    backend_id: str,
    backend_version: str,
    params: dict[str, Any],
    input_hashes: Iterable[str],
) -> str:
    """SHA-256 of canonical operation semantics, backend, parameters and inputs."""
    payload = {
        "operation_id": operation_id,
        "operation_version": operation_version,
        "backend": {"id": backend_id, "version": backend_version},
        "params": params,
        "inputs": [str(value) for value in input_hashes],  # order matters for multi-input ops
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "node_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


@dataclass(slots=True)
class ProcessingNode:
    node_id: str
    operation_id: str
    operation_version: str
    revision: int = 1
    parent_revision: str = ""
    category: str = ""
    backend: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    input_hash: str = ""
    dtype_policy: str = "preserve"
    saturated_pixels: int = 0
    transform: CoordinateTransform = field(default_factory=CoordinateTransform.identity)
    status: str = "succeeded"
    started_at: str = field(default_factory=_utc_now)
    completed_at: str = ""
    duration_ms: int = 0
    env: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def is_usable(self) -> bool:
        return self.status == "succeeded" and bool(self.outputs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "revision": self.revision,
            "parent_revision": self.parent_revision,
            "category": self.category,
            "operation_id": self.operation_id,
            "operation_version": self.operation_version,
            "backend": dict(self.backend),
            "params": dict(self.params),
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "input_hash": self.input_hash,
            "dtype_policy": self.dtype_policy,
            "saturated_pixels": self.saturated_pixels,
            "transform": self.transform.to_dict(),
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_ms": self.duration_ms,
            "env": dict(self.env),
            "warnings": list(self.warnings),
            "error": self.error,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessingNode":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for key in known:
            if key not in data:
                continue
            value = data[key]
            if key == "transform":
                kwargs[key] = CoordinateTransform.from_dict(value)
            elif key in {"inputs", "outputs", "warnings"}:
                kwargs[key] = list(value or [])
            elif key in {"backend", "params", "env", "metrics"}:
                kwargs[key] = dict(value or {})
            else:
                kwargs[key] = value
        if "transform" not in kwargs:
            kwargs["transform"] = CoordinateTransform.identity()
        return cls(**kwargs)


@dataclass(slots=True)
class ProcessingGraph:
    graph_id: str = field(default_factory=lambda: "graph_" + uuid.uuid4().hex[:12])
    name: str = "Processing"
    root_asset_id: str = ""
    nodes: dict[str, ProcessingNode] = field(default_factory=dict)
    revision_counter: int = 0
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    # ------------------------------------------------------------------ nodes
    def add_node(self, node: ProcessingNode) -> ProcessingNode:
        existing = self.nodes.get(node.node_id)
        if existing is not None and existing.is_usable():
            return existing
        self.revision_counter = max(self.revision_counter, 0) + 1
        node.revision = self.revision_counter
        self.nodes[node.node_id] = node
        self.updated_at = _utc_now()
        return node

    def find_cached(
        self,
        operation_id: str,
        operation_version: str,
        backend: dict[str, str],
        params: dict[str, Any],
        input_hashes: Iterable[str],
    ) -> ProcessingNode | None:
        identity = node_identity(
            operation_id,
            operation_version,
            backend.get("id", ""),
            backend.get("version", ""),
            params,
            input_hashes,
        )
        node = self.nodes.get(identity)
        return node if node is not None and node.is_usable() else None

    def node(self, node_id: str) -> ProcessingNode | None:
        return self.nodes.get(node_id)

    def latest_nodes(self) -> list[ProcessingNode]:
        return sorted(self.nodes.values(), key=lambda node: node.revision)

    def children(self, node_id: str) -> list[ProcessingNode]:
        outputs = set(self.nodes[node_id].outputs) if node_id in self.nodes else set()
        return [node for node in self.nodes.values() if outputs & set(node.inputs)]

    def mark_downstream_stale(self, node_id: str) -> list[str]:
        """Mark every transitive dependant stale; return the changed node ids."""
        changed: list[str] = []
        frontier = [node_id]
        seen = {node_id}
        while frontier:
            current = frontier.pop()
            for child in self.children(current):
                if child.node_id in seen:
                    continue
                seen.add(child.node_id)
                if child.status != "stale":
                    child.status = "stale"
                    changed.append(child.node_id)
                frontier.append(child.node_id)
        if changed:
            self.updated_at = _utc_now()
        return changed

    def stale_nodes(self) -> list[ProcessingNode]:
        return [node for node in self.latest_nodes() if node.status == "stale"]

    def regeneration_order(self, node_ids: Iterable[str]) -> list[ProcessingNode]:
        """Topologically order the requested nodes and their stale descendants."""
        selected: set[str] = set()
        frontier = list(node_ids)
        while frontier:
            node_id = frontier.pop()
            node = self.nodes.get(node_id)
            if node is None:
                continue
            selected.add(node_id)
            frontier.extend(child.node_id for child in self.children(node_id))
        order: list[ProcessingNode] = []
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visited or node_id not in self.nodes:
                return
            visited.add(node_id)
            for child in self.children(node_id):
                if child.node_id in selected:
                    visit(child.node_id)
            order.append(self.nodes[node_id])

        for node_id in selected:
            visit(node_id)
        return order

    def history_for_artifact(self, artifact_id: str) -> list[ProcessingNode]:
        chain: list[ProcessingNode] = []
        current = artifact_id
        seen: set[str] = set()
        while current:
            node = next(
                (item for item in self.nodes.values() if current in item.outputs),
                None,
            )
            if node is None or node.node_id in seen:
                break
            seen.add(node.node_id)
            chain.append(node)
            current = node.inputs[0] if node.inputs else ""
        return list(reversed(chain))

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "root_asset_id": self.root_asset_id,
            "revision_counter": self.revision_counter,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "nodes": [node.to_dict() for node in self.latest_nodes()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessingGraph":
        graph = cls(
            graph_id=str(data.get("graph_id", "graph_unknown")),
            name=str(data.get("name", "Processing")),
            root_asset_id=str(data.get("root_asset_id", "")),
            revision_counter=int(data.get("revision_counter", 0)),
            created_at=str(data.get("created_at", _utc_now())),
            updated_at=str(data.get("updated_at", _utc_now())),
        )
        for item in data.get("nodes", []):
            node = ProcessingNode.from_dict(item)
            graph.nodes[node.node_id] = node
        return graph
