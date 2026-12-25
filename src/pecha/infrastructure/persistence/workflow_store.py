"""Workflow definition and run persistence (§5.13.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pecha.domain.errors import DataIntegrityError
from pecha.domain.workflows import WorkflowDefinition, WorkflowRun
from pecha.infrastructure.persistence.atomic_io import atomic_write_json
from pecha.infrastructure.persistence.path_guard import safe_filename


def _safe_id(value: str, kind: str = "id") -> str:
    # Reject traversal/truncation collisions: safe_filename() alone maps
    # distinct crafted ids (e.g. containing '/' or "..") onto one file.
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value or "")
        or ".." in value
        or len(value) > 100
    ):
        raise DataIntegrityError(f"Invalid workflow {kind} {value!r}")
    return value


class WorkflowStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.definitions = root / "workflows" / "definitions"
        self.runs = root / "workflows" / "runs"

    def save_definition(self, definition: WorkflowDefinition) -> str:
        self.definitions.mkdir(parents=True, exist_ok=True)
        path = self.definitions / safe_filename(f"{_safe_id(definition.workflow_id, 'workflow_id')}.json")
        atomic_write_json(path, definition.to_dict())
        return path.relative_to(self.root).as_posix()

    def load_definition(self, workflow_id: str) -> WorkflowDefinition:
        path = self.definitions / safe_filename(f"{_safe_id(workflow_id, 'workflow_id')}.json")
        if not path.is_file():
            raise DataIntegrityError(f"Unknown workflow {workflow_id}")
        return WorkflowDefinition.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list_definitions(self) -> list[WorkflowDefinition]:
        if not self.definitions.exists():
            return []
        definitions: list[WorkflowDefinition] = []
        for path in sorted(self.definitions.glob("*.json")):
            try:
                definitions.append(
                    WorkflowDefinition.from_dict(json.loads(path.read_text(encoding="utf-8")))
                )
            except (OSError, ValueError, TypeError):
                continue
        return definitions

    def delete_definition(self, workflow_id: str) -> bool:
        path = self.definitions / safe_filename(f"{_safe_id(workflow_id, 'workflow_id')}.json")
        if path.is_file():
            path.unlink()
            return True
        return False

    def save_run(self, run: WorkflowRun, decisions: list[dict], reviews: list[dict]) -> str:
        directory = self.runs / safe_filename(_safe_id(run.run_id, "run_id"))
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write_json(directory / "run.json", run.to_dict())
        atomic_write_json(directory / "decisions.json", {"decisions": decisions})
        atomic_write_json(directory / "reviews.json", {"reviews": reviews})
        return directory.relative_to(self.root).as_posix()

    def load_run(self, run_id: str) -> tuple[WorkflowRun, list[dict], list[dict]]:
        directory = self.runs / safe_filename(_safe_id(run_id, "run_id"))
        run_path = directory / "run.json"
        if not run_path.is_file():
            raise DataIntegrityError(f"Unknown workflow run {run_id}")
        run = WorkflowRun.from_dict(json.loads(run_path.read_text(encoding="utf-8")))
        decisions = json.loads((directory / "decisions.json").read_text(encoding="utf-8"))
        reviews = json.loads((directory / "reviews.json").read_text(encoding="utf-8"))
        return run, decisions.get("decisions", []), reviews.get("reviews", [])

    def list_runs(self) -> list[dict]:
        if not self.runs.exists():
            return []
        runs: list[dict] = []
        for path in sorted(self.runs.glob("*/run.json")):
            try:
                runs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return runs

    def delete_run(self, run_id: str) -> bool:
        import shutil

        directory = self.runs / safe_filename(_safe_id(run_id, "run_id"))
        if directory.is_dir():
            shutil.rmtree(directory, ignore_errors=True)
            return True
        return False
