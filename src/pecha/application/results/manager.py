"""Result catalogue, export and deletion (FR-039–FR-041, §5.13.4)."""

from __future__ import annotations

import csv
import datetime
import io
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from pecha.application.project_service import ProjectService
from pecha.domain.artifacts import Artifact, ArtifactType
from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.infrastructure.persistence.project_store import ProjectStore
from pecha.infrastructure.persistence.path_guard import safe_filename

log = logging.getLogger("pecha.application.results")


class ResultManager:
    def __init__(self, store: ProjectStore, project_service: ProjectService) -> None:
        self.store = store
        self.project_service = project_service

    # ------------------------------------------------------------------- query
    def artifacts_for(self, asset_id: str | None = None) -> list[Artifact]:
        project = self.project_service.project
        if project is None:
            return []
        items = list(project.artifacts)
        if asset_id is not None:
            items = [item for item in items if item.source_asset_id == asset_id]
        return sorted(items, key=lambda item: item.created_at, reverse=True)

    def get(self, artifact_id: str) -> Artifact:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        artifact = project.find_artifact(artifact_id)
        if artifact is None:
            # The manifest index may lag an autosave; fall back to disk.
            artifact = self.store.artifact_store().load(artifact_id)
        return artifact

    def load(self, artifact_id: str) -> Any:
        return self.store.artifact_store().read(self.get(artifact_id))

    def verify(self, artifact_id: str) -> bool:
        return self.store.artifact_store().verify(self.get(artifact_id))

    def lineage(self, artifact_id: str) -> list[dict[str, Any]]:
        project = self.project_service.project
        if project is None:
            return []
        try:
            graph = self.store.graph_store().load_for_asset(
                self.get(artifact_id).source_asset_id
            )
        except Exception:
            return []
        return [node.to_dict() for node in graph.history_for_artifact(artifact_id)]

    # ------------------------------------------------------------------ export
    def export(self, artifact_id: str, destination: Path, *, overwrite: bool = False, facial: bool = False) -> Path:
        artifact = self.get(artifact_id)
        kind = ArtifactType(artifact.artifact_type)
        destination = destination.expanduser()
        if destination.is_dir():
            destination = destination / self.default_filename(artifact)
        if destination.exists() and not overwrite:
            raise UserInputError(f"{destination.name} already exists; choose another name")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.store.artifact_store().read(artifact)
        if kind in {ArtifactType.IMAGE, ArtifactType.FIELD}:
            self._write_tiff(destination, payload, kind)
        elif kind is ArtifactType.MASK:
            self._write_mask(destination, payload, artifact)
        elif kind is ArtifactType.TABLE:
            self._write_csv(destination, payload)
        else:
            self._write_json(destination, payload)
        self._record_export(artifact, destination, facial=facial)
        return destination

    def record_export(self, artifact_id: str, destination: Path, *, facial: bool = False) -> None:
        """Record an export in the project export index (PR-12)."""
        artifact = self.get(artifact_id)
        self._record_export(artifact, destination, facial=facial)
        self.project_service.mark_dirty()

    def _record_export(self, artifact: Artifact, destination: Path, *, facial: bool = False) -> None:
        project = self.project_service.project
        if project is None:
            return
        record = {
            "export_id": "exp_" + uuid.uuid4().hex[:12],
            "artifact_id": artifact.artifact_id,
            "artifact_type": artifact.artifact_type,
            "destination": str(destination),
            "facial": bool(facial),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        project.exports.append(record)

    def default_filename(self, artifact: Artifact) -> str:
        token = artifact.artifact_id.removeprefix("art_")
        label = str(artifact.metadata.get("label", artifact.produced_by or "artifact"))
        stem = safe_filename(label.replace(" ", "_"))[:48] or "artifact"
        suffix = {
            "image": ".tif",
            "field": ".tif",
            "mask": ".png",
            "geometry": ".json",
            "table": ".csv",
            "model_output": ".json",
        }.get(artifact.artifact_type, ".bin")
        return f"{stem}_{token}{suffix}"

    def _write_tiff(self, destination: Path, array: np.ndarray, kind: ArtifactType) -> None:
        photometric = "rgb" if array.ndim == 3 and array.shape[2] in (3, 4) else "minisblack"
        tifffile.imwrite(
            destination,
            array,
            photometric=photometric,
            compression="deflate",
            metadata={"pecha_artifact": kind.value},
        )

    def _write_mask(self, destination: Path, array: np.ndarray, artifact: Artifact) -> None:
        data = np.asarray(array)
        suffix = destination.suffix.casefold()
        if suffix in {".png", ".tif", ".tiff"}:
            if data.dtype.kind == "f":
                data = np.clip(data, 0.0, 1.0)
                data = (data * 255).astype(np.uint8)
            if data.dtype.kind in "iu" and data.dtype.itemsize > 2:
                data = data.astype(np.uint16)
            if suffix == ".png":
                from PIL import Image

                if data.dtype == np.uint16:
                    image = Image.fromarray(data, mode="I;16")
                else:
                    image = Image.fromarray(data.astype(np.uint8), mode="L")
                image.save(destination)
            else:
                tifffile.imwrite(
                    destination,
                    data,
                    compression="deflate",
                    metadata={"pecha_artifact": "mask", "label_legend": artifact.label_legend},
                )
            return
        np.savez_compressed(destination, mask=data)

    def _write_csv(self, destination: Path, rows: list[dict[str, Any]]) -> None:
        rows = list(rows or [])
        if not rows:
            destination.write_text("", encoding="utf-8")
            return
        fields: list[str] = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        from pecha.infrastructure.export.exporters import format_number, sanitize_text

        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                # Same formula-injection/RFC4180 rules as the main exporter:
                # strings are sanitised, numbers keep round-trip formatting.
                writer.writerow(
                    {
                        key: (
                            format_number(row.get(key, ""))
                            if isinstance(row.get(key, ""), (int, float))
                            and not isinstance(row.get(key, ""), bool)
                            else sanitize_text(row.get(key, ""))
                        )
                        for key in fields
                    }
                )

    def _write_json(self, destination: Path, payload: Any) -> None:
        from pecha.infrastructure.export.exporters import _json_safe

        destination.write_text(
            json.dumps(
                _json_safe(payload), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------ delete
    def delete(self, artifact_id: str, *, delete_file: bool = True) -> bool:
        project = self.project_service.project
        if project is None:
            raise DataIntegrityError("No project is open")
        artifact = project.remove_artifact(artifact_id)
        if artifact is None:
            return False
        # Any node producing this artefact becomes stale, and its descendants too.
        for graph in self.store.graph_store().list_graphs():
            changed = False
            for node in list(graph.nodes.values()):
                if artifact_id in node.outputs:
                    node.status = "stale"
                    graph.mark_downstream_stale(node.node_id)
                    changed = True
            if changed:
                self.store.graph_store().save(graph)
        if delete_file:
            self.store.artifact_store().delete(artifact_id)
        self.project_service.mark_dirty()
        return True

    def delete_for_asset(self, asset_id: str) -> int:
        count = 0
        for artifact in self.artifacts_for(asset_id):
            if self.delete(artifact.artifact_id, delete_file=True):
                count += 1
        return count

    def orphans(self) -> list[dict[str, Any]]:
        """Artefacts on disk that no manifest references (safe to garbage-collect)."""
        project = self.project_service.project
        known = {item.artifact_id for item in project.artifacts} if project else set()
        return [
            {"artifact_id": item.artifact_id, "artifact_type": item.artifact_type}
            for item in self.store.artifact_store().list_artifacts()
            if item.artifact_id not in known
        ]

    def garbage_collect(self) -> int:
        removed = 0
        for item in self.orphans():
            if self.store.artifact_store().delete(item["artifact_id"]):
                removed += 1
        return removed

    # ------------------------------------------------------------------ deletion verification (§8.3)
    def verify_deletion(self, deleted_ids: list[str]) -> dict[str, Any]:
        """Verify that deleted facial artefacts leave no residue (PR-08, §8.3).

        Returns a report with ``residue`` (list of lingering references) and
        ``clean`` (boolean). Does not modify anything.
        """
        project = self.project_service.project
        report: dict[str, Any] = {
            "deleted_ids": list(deleted_ids),
            "residue": [],
            "clean": True,
            "checked": {
                "manifest": False,
                "graphs": False,
                "journal": False,
                "export_index": False,
                "artifacts_dir": False,
                "thumbnails": False,
            },
        }

        # Callers pass face ids; graph/export/payload checks compare artifact
        # ids, so map faces to their artifact ids first (union with the raw
        # ids in case a caller passed artifact ids directly).
        artifact_ids = set(deleted_ids)
        if project is not None:
            for item in project.artifacts:
                if item.metadata.get("face_id") in set(deleted_ids):
                    artifact_ids.add(item.artifact_id)

        # 1. Manifest and graphs: no references to deleted ids.
        if project is not None:
            for face_id in deleted_ids:
                for item in project.artifacts:
                    if item.metadata.get("face_id") == face_id:
                        report["residue"].append(
                            {"kind": "artifact", "id": item.artifact_id, "face_id": face_id}
                        )
                for face in project.faces:
                    if face.face_id == face_id:
                        report["residue"].append(
                            {"kind": "face", "id": face.face_id, "asset_id": face.asset_id}
                        )
                for record in project.landmarks:
                    if record.face_id == face_id:
                        report["residue"].append(
                            {"kind": "landmark", "id": record.record_id, "face_id": face_id}
                        )
                for record in project.segmentations:
                    if record.face_id == face_id:
                        report["residue"].append(
                            {"kind": "segmentation", "id": record.record_id, "face_id": face_id}
                        )
                for record in project.measurements:
                    if record.face_id == face_id:
                        report["residue"].append(
                            {"kind": "measurement", "id": record.record_id, "face_id": face_id}
                        )
                for record in project.reviews:
                    if record.target_id == face_id:
                        report["residue"].append(
                            {"kind": "review", "id": record.target_id, "face_id": face_id}
                        )
            report["checked"]["manifest"] = True

            # 2. Graphs: no node references deleted artefacts.
            for graph in self.store.graph_store().list_graphs():
                for node in graph.nodes.values():
                    for aid in node.inputs + node.outputs:
                        if aid in artifact_ids:
                            report["residue"].append(
                                {"kind": "graph_node", "node_id": node.node_id, "reference": aid}
                            )
            report["checked"]["graphs"] = True

            # 3. Export index: no entries referencing deleted artefacts.
            for entry in project.exports:
                if entry.get("artifact_id") in artifact_ids:
                    report["residue"].append(
                        {"kind": "export", "export_id": entry.get("export_id"), "artifact_id": entry.get("artifact_id")}
                    )
            report["checked"]["export_index"] = True

        # 4. Artifacts directory: no orphan payload files for deleted ids.
        store = self.store.artifact_store()
        for artifact_id in artifact_ids:
            if store.exists(artifact_id):
                report["residue"].append(
                    {"kind": "payload", "artifact_id": artifact_id}
                )
        report["checked"]["artifacts_dir"] = True

        report["clean"] = len(report["residue"]) == 0
        return report
