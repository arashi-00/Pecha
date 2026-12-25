"""Processing-graph persistence (ADR-028, §5.13.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pecha.domain.errors import DataIntegrityError
from pecha.domain.graph import ProcessingGraph
from pecha.infrastructure.persistence.atomic_io import atomic_write_json
from pecha.infrastructure.persistence.path_guard import resolve_in_project, safe_filename


class GraphStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.base = root / "processing" / "graphs"

    def _path(self, graph_id: str) -> Path:
        if (
            not graph_id.startswith("graph_")
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", graph_id or "")
            or ".." in graph_id
            or len(graph_id) > 100
        ):
            raise DataIntegrityError(f"Invalid graph id {graph_id!r}")
        self.base.mkdir(parents=True, exist_ok=True)
        return self.base / safe_filename(f"{graph_id}.json")

    def save(self, graph: ProcessingGraph) -> str:
        path = self._path(graph.graph_id)
        atomic_write_json(path, graph.to_dict())
        return path.relative_to(self.root).as_posix()

    def load(self, graph_id: str) -> ProcessingGraph:
        path = self._path(graph_id)
        if not path.is_file():
            raise DataIntegrityError(f"Unknown processing graph {graph_id}")
        try:
            return ProcessingGraph.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            raise DataIntegrityError(f"Cannot read processing graph: {exc}") from exc

    def load_for_asset(self, asset_id: str) -> ProcessingGraph:
        """Return the graph for an asset, creating a stable in-memory shell."""
        for graph in self.list_graphs():
            if graph.root_asset_id == asset_id:
                return graph
        return ProcessingGraph(root_asset_id=asset_id)

    def list_graphs(self) -> list[ProcessingGraph]:
        if not self.base.exists():
            return []
        graphs: list[ProcessingGraph] = []
        for path in sorted(self.base.glob("*.json")):
            try:
                graphs.append(ProcessingGraph.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError):
                continue
        return graphs

    def delete(self, graph_id: str) -> bool:
        path = self._path(graph_id)
        if path.is_file():
            path.unlink()
            return True
        return False

    def path_for(self, graph_id: str) -> Path:
        return resolve_in_project(self.root, str(self._path(graph_id).relative_to(self.root)))
