"""Model cards, governance checks and typed inference outputs (ADR-032)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable

from pecha.domain.errors import UserInputError
from pecha.domain.vision.taxonomy import assert_any_task_allowed as assert_task_allowed

_CHECKSUM = re.compile(r"^sha256:[0-9a-f]{64}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ModelStatus(str, Enum):
    CANDIDATE = "candidate"
    ADMITTED = "admitted"
    REJECTED = "rejected"
    RETIRED = "retired"


class RuntimeKind(str, Enum):
    ONNX = "onnxruntime"
    BASELINE = "baseline"
    NUMPY = "numpy"


@dataclass(slots=True)
class ModelCard:
    """Everything the product must know before a model may run."""

    model_id: str
    name: str
    version: str
    task: str
    runtime: str = RuntimeKind.ONNX.value
    architecture: str = ""
    input_schema: str = "image.rgb.unit.v1"
    output_schema: str = ""
    taxonomy_id: str = ""
    checksum: str = ""
    licence: str = ""
    licence_record: str = ""
    source: str = ""
    publisher: str = ""
    status: str = ModelStatus.CANDIDATE.value
    input_width: int = 0
    input_height: int = 0
    input_channels: int = 3
    mean: tuple[float, ...] = (0.0, 0.0, 0.0)
    scale: float = 1.0
    colour_order: str = "RGB"
    allow_external_data: bool = False
    size_bytes: int = 0
    created_at: str = field(default_factory=_utc_now)
    notes: str = ""
    intended_use: str = ""
    prohibited_use: str = ""
    evaluation_summary: str = ""
    known_limitations: str = ""
    training_data_summary: str = ""

    def validate(self) -> list[str]:
        problems: list[str] = []
        try:
            assert_task_allowed(self.task)
        except UserInputError as exc:
            problems.append(str(exc))
        if not self.model_id:
            problems.append("model_id is required")
        if not self.version:
            problems.append("version is required")
        if not self.licence:
            problems.append("a licence identifier is required")
        if not self.licence_record:
            problems.append("an approved licence record is required")
        if not self.checksum:
            problems.append("a SHA-256 checksum is required")
        elif not _CHECKSUM.match(self.checksum):
            problems.append("checksum must be sha256:<64 lowercase hex characters>")
        if self.runtime == RuntimeKind.ONNX.value and not self.output_schema:
            problems.append("ONNX models must declare an output schema id")
        if self.input_width < 0 or self.input_height < 0:
            problems.append("input dimensions cannot be negative")
        if self.scale <= 0:
            problems.append("input scale must be positive")
        if self.colour_order not in {"RGB", "BGR"}:
            problems.append("colour_order must be RGB or BGR")
        return problems

    def require_admissible(self) -> None:
        problems = self.validate()
        if self.status != ModelStatus.ADMITTED.value:
            problems.append(f"model status is {self.status}; only admitted models may run")
        if problems:
            raise UserInputError("; ".join(problems))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "version": self.version,
            "task": self.task,
            "runtime": self.runtime,
            "architecture": self.architecture,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "taxonomy_id": self.taxonomy_id,
            "checksum": self.checksum,
            "licence": self.licence,
            "licence_record": self.licence_record,
            "source": self.source,
            "publisher": self.publisher,
            "status": self.status,
            "input_width": self.input_width,
            "input_height": self.input_height,
            "input_channels": self.input_channels,
            "mean": list(self.mean),
            "scale": self.scale,
            "colour_order": self.colour_order,
            "allow_external_data": self.allow_external_data,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "notes": self.notes,
            "intended_use": self.intended_use,
            "prohibited_use": self.prohibited_use,
            "evaluation_summary": self.evaluation_summary,
            "known_limitations": self.known_limitations,
            "training_data_summary": self.training_data_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelCard":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        if "mean" in kwargs:
            kwargs["mean"] = tuple(float(v) for v in kwargs["mean"])
        return cls(**kwargs)


class ModelRegistry:
    """In-memory catalogue; persistence lives in infrastructure."""

    def __init__(self, cards: Iterable[ModelCard] = ()) -> None:
        self._cards: dict[str, ModelCard] = {}
        for card in cards:
            self.register(card)

    def register(self, card: ModelCard) -> ModelCard:
        key = card.model_id
        if key in self._cards:
            raise ValueError(f"model {key} is already registered")
        self._cards[key] = card
        return card

    def replace(self, card: ModelCard) -> ModelCard:
        self._cards[card.model_id] = card
        return card

    def get(self, model_id: str) -> ModelCard | None:
        return self._cards.get(model_id)

    def require(self, model_id: str) -> ModelCard:
        card = self.get(model_id)
        if card is None:
            raise KeyError(f"unknown model {model_id}")
        return card

    def all(self) -> list[ModelCard]:
        return sorted(self._cards.values(), key=lambda card: (card.task, card.name, card.version))

    def by_task(self, task: str) -> list[ModelCard]:
        normalised = assert_task_allowed(task)
        return [card for card in self.all() if card.task == normalised]

    def admitted(self, task: str | None = None) -> list[ModelCard]:
        return [
            card
            for card in self.all()
            if card.status == ModelStatus.ADMITTED.value
            and (task is None or card.task == assert_task_allowed(task))
        ]

    def __len__(self) -> int:
        return len(self._cards)


def file_checksum(path: Any) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


@dataclass(slots=True)
class TypedOutput:
    """A model result that can only be interpreted through its schema id."""

    task: str
    output_schema: str
    payload: dict[str, Any] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    taxonomy_id: str = ""

    def __post_init__(self) -> None:
        self.task = assert_task_allowed(self.task)
        if not self.output_schema:
            raise UserInputError("a typed output must declare its output schema")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "output_schema": self.output_schema,
            "payload": dict(self.payload),
            "confidence": dict(self.confidence),
            "taxonomy_id": self.taxonomy_id,
        }
