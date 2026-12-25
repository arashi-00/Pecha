"""Local model storage, licence records and checksum verification (ADR-032).

Weights live in the application data directory, never in a project. Only ONNX
and explicitly supported baseline assets are accepted; pickle-based checkpoint
formats are rejected by extension and are never imported.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

from pecha.domain.errors import DataIntegrityError, UserInputError
from pecha.domain.models import ModelCard, ModelRegistry, ModelStatus, file_checksum
from pecha.infrastructure.paths import data_home
from pecha.infrastructure.persistence.atomic_io import atomic_write_json, copy_file_atomic

SAFE_EXTENSIONS = {".onnx", ".json", ".tif", ".tiff", ".png", ".npz"}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_id(value: str, kind: str = "model_id") -> str:
    value = str(value)
    if not _ID_RE.match(value) or ".." in value or value.endswith("."):
        raise UserInputError(f"invalid {kind} {value!r}")
    return value
UNSAFE_EXTENSIONS = {
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".ckpt",
    ".safetensors",
    ".h5",
    ".pb",
    ".joblib",
    ".dill",
    ".bin",
}


def default_model_root() -> Path:
    return data_home() / "OSINET" / "Pecha" / "models"


class ModelStore:
    def __init__(self, root: Path | None = None) -> None:
        self._verify_cache: dict[str, tuple[int, int, bool, str]] = {}
        self.root = (root or default_model_root()).expanduser().resolve()
        self.cards_dir = self.root / "cards"
        self.weights_dir = self.root / "weights"
        self.licences_dir = self.root / "licences"

    # ------------------------------------------------------------------ cards
    def _ensure(self) -> None:
        for directory in (self.root, self.cards_dir, self.weights_dir, self.licences_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def save_card(self, card: ModelCard) -> ModelCard:
        _validate_id(card.model_id)
        self._ensure()
        payload = card.to_dict()
        atomic_write_json(self.cards_dir / f"{card.model_id}.json", payload)
        return card

    def load_card(self, model_id: str) -> ModelCard:
        _validate_id(model_id)
        path = self.cards_dir / f"{model_id}.json"
        if not path.is_file():
            raise DataIntegrityError(f"Unknown model card {model_id}")
        return ModelCard.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def load_cards(self) -> list[ModelCard]:
        if not self.cards_dir.exists():
            return []
        cards: list[ModelCard] = []
        for path in sorted(self.cards_dir.glob("*.json")):
            try:
                cards.append(ModelCard.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError):
                continue
        return cards

    def registry(self) -> ModelRegistry:
        return ModelRegistry(self.load_cards())

    def delete_card(self, model_id: str) -> bool:
        _validate_id(model_id)
        path = self.cards_dir / f"{model_id}.json"
        if path.is_file():
            path.unlink()
            return True
        return False

    # ---------------------------------------------------------------- weights
    def weight_path(self, card: ModelCard) -> Path:
        _validate_id(card.model_id)
        suffix = ".onnx" if card.runtime == "onnxruntime" else ".json"
        return self.weights_dir / card.model_id / f"{card.model_id}{suffix}"

    def import_weight(self, card: ModelCard, source: Path) -> Path:
        suffix = source.suffix.casefold()
        if suffix in UNSAFE_EXTENSIONS:
            raise UserInputError(
                f"{source.name} is a pickle or unsafe checkpoint format; "
                "export the model to ONNX instead"
            )
        if suffix not in SAFE_EXTENSIONS:
            raise UserInputError(f"Unsupported model asset extension {suffix!r}")
        if not source.is_file():
            raise UserInputError(f"Model file does not exist: {source}")
        actual = file_checksum(source)
        if not card.checksum:
            card.checksum = actual
        elif actual != card.checksum:
            raise DataIntegrityError(
                "Model checksum does not match the model card; refusing to import"
            )
        destination = self.weight_path(card)
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_file_atomic(source, destination)
        card.size_bytes = destination.stat().st_size
        self.save_card(card)
        return destination

    def verify_weight(self, card: ModelCard) -> bool:
        """Checksum check cached by (size, mtime); re-hashes only on change.

        Hashing a ~100 MB model on every panel refresh/selection was a
        needless stall; the stat signature catches replacement/tampering.
        """
        path = self.weight_path(card)
        if not path.is_file():
            return False
        try:
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            return False
        cached = self._verify_cache.get(str(path))
        if cached is not None and cached[0] == signature[0] and cached[1] == signature[1]:
            # A re-registered card may carry a new expected checksum.
            return cached[2] and card.checksum == cached[3] if len(cached) > 3 else cached[2]
        result = file_checksum(path) == card.checksum
        self._verify_cache[str(path)] = (signature[0], signature[1], result, card.checksum)
        return result

    # --------------------------------------------------------------- licences
    def save_licence_record(self, record: dict[str, Any]) -> None:
        self._ensure()
        record_id = str(record.get("record_id", "")).strip()
        if not record_id:
            raise UserInputError("licence record needs a record_id")
        _validate_id(record_id, "licence record_id")
        atomic_write_json(self.licences_dir / f"{record_id}.json", record)

    def licence_approved(self, record_id: str) -> bool:
        try:
            _validate_id(record_id, "licence record_id")
        except UserInputError:
            return False
        path = self.licences_dir / f"{record_id}.json"
        if not path.is_file():
            return False
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return bool(record.get("approved", False)) and bool(record.get("licence"))

    # ------------------------------------------------------------------ gates
    def problems(self, card: ModelCard) -> list[str]:
        problems = list(card.validate())
        if card.licence_record and not self.licence_approved(card.licence_record):
            problems.append(
                f"licence record {card.licence_record!r} is missing or not approved"
            )
        if card.runtime == "onnxruntime" and not self.verify_weight(card):
            problems.append("model weight file is missing or its checksum does not match")
        return problems

    def admit(self, card: ModelCard) -> ModelCard:
        problems = self.problems(card)
        if problems:
            raise UserInputError("Model cannot be admitted: " + "; ".join(problems))
        card.status = ModelStatus.ADMITTED.value
        self.save_card(card)
        return card

    def require_usable(self, model_id: str) -> tuple[ModelCard, Path]:
        card = self.load_card(model_id)
        problems = self.problems(card)
        if card.status != ModelStatus.ADMITTED.value:
            problems.append(f"model status is {card.status}")
        if problems:
            raise UserInputError("Model cannot run: " + "; ".join(problems))
        return card, self.weight_path(card)

    # ------------------------------------------------------------------- scan
    def scan_candidates(self, directory: Path) -> list[dict[str, Any]]:
        directory = directory.expanduser()
        if not directory.is_dir():
            raise UserInputError(f"Not a directory: {directory}")
        candidates: list[dict[str, Any]] = []
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            suffix = path.suffix.casefold()
            candidates.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "extension": suffix,
                    "safe": suffix not in UNSAFE_EXTENSIONS,
                    "checksum": file_checksum(path) if suffix in SAFE_EXTENSIONS else "",
                    "size_bytes": path.stat().st_size,
                }
            )
        return candidates

    def disk_usage(self) -> int:
        if not self.root.exists():
            return 0
        return sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())

    def delete_model(self, model_id: str) -> bool:
        _validate_id(model_id)
        removed = self.delete_card(model_id)
        directory = self.weights_dir / model_id
        # Containment re-check immediately before the recursive delete.
        if directory.is_dir() and not directory.is_symlink():
            try:
                resolved = directory.resolve()
                resolved.relative_to(self.weights_dir.resolve())
            except ValueError:
                return removed
            if resolved.parent == self.weights_dir.resolve():
                shutil.rmtree(resolved, ignore_errors=True)
                removed = True
        return removed
