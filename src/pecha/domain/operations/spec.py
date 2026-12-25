"""Declarative operation specifications and parameter schemas (ADR-026)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence

from pecha.domain.artifacts import ArtifactInfo, ArtifactType, DtypePolicy, ExecClass
from pecha.domain.errors import UserInputError


class ParamKind(str, Enum):
    FLOAT = "float"
    INT = "int"
    BOOL = "bool"
    CHOICE = "choice"
    STRING = "string"


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """A single validated parameter.

    Ranges are inclusive for integers and floats. ``visible_if`` names another
    parameter and the values for which this one is relevant; hidden parameters
    still validate against their defaults.
    """

    name: str
    kind: ParamKind
    default: Any
    label: str = ""
    description: str = ""
    minimum: float | int | None = None
    maximum: float | int | None = None
    choices: tuple[Any, ...] = ()
    unit: str = ""
    advanced: bool = False
    visible_if: tuple[str, tuple[Any, ...]] | None = None

    def coerce(self, value: Any) -> Any:
        if self.kind is ParamKind.BOOL:
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)) and value in (0, 1):
                return bool(value)
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            raise ValueError(f"{self.label or self.name} must be true or false")
        if self.kind is ParamKind.INT:
            if isinstance(value, bool):
                raise ValueError(f"{self.label or self.name} must be an integer")
            number = int(value)
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{self.label or self.name} must be a whole number")
            return number
        if self.kind is ParamKind.FLOAT:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{self.label or self.name} must be finite")
            return number
        if self.kind is ParamKind.CHOICE:
            for choice in self.choices:
                if value == choice:
                    return choice
            raise ValueError(
                f"{self.label or self.name} must be one of {', '.join(map(str, self.choices))}"
            )
        return str(value)

    def validate(self, value: Any) -> str | None:
        try:
            coerced = self.coerce(value)
        except (TypeError, ValueError) as exc:
            return str(exc)
        if self.kind in (ParamKind.INT, ParamKind.FLOAT):
            if self.minimum is not None and coerced < self.minimum:
                return f"{self.label or self.name} must be ≥ {self.minimum}{self.unit}"
            if self.maximum is not None and coerced > self.maximum:
                return f"{self.label or self.name} must be ≤ {self.maximum}{self.unit}"
        if self.kind is ParamKind.STRING and len(coerced) > 4096:
            return f"{self.label or self.name} is too long"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "default": self.default,
            "label": self.label or self.name.replace("_", " ").title(),
            "description": self.description,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "choices": list(self.choices),
            "unit": self.unit,
            "advanced": self.advanced,
            "visible_if": (
                {"param": self.visible_if[0], "values": list(self.visible_if[1])}
                if self.visible_if
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ParamSchema:
    params: tuple[ParamSpec, ...] = ()

    def __iter__(self) -> Iterable[ParamSpec]:
        return iter(self.params)

    def get(self, name: str) -> ParamSpec | None:
        return next((param for param in self.params if param.name == name), None)

    def defaults(self) -> dict[str, Any]:
        return {param.name: param.default for param in self.params}

    def validate(self, values: Mapping[str, Any] | None) -> dict[str, str]:
        """Return ``{parameter: message}`` for every invalid value."""
        supplied = dict(values or {})
        errors: dict[str, str] = {}
        for param in self.params:
            value = supplied.get(param.name, param.default)
            message = param.validate(value)
            if message is not None:
                errors[param.name] = message
        return errors

    def clean(self, values: Mapping[str, Any] | None) -> dict[str, Any]:
        errors = self.validate(values)
        if errors:
            first = next(iter(errors.items()))
            raise UserInputError(f"Invalid parameter {first[0]}: {first[1]}")
        supplied = dict(values or {})
        return {
            param.name: param.coerce(supplied.get(param.name, param.default))
            for param in self.params
        }

    def canonical(self, values: Mapping[str, Any] | None) -> dict[str, Any]:
        cleaned = self.clean(values)
        return {key: cleaned[key] for key in sorted(cleaned)}

    def to_dict(self) -> dict[str, Any]:
        return {"params": [param.to_dict() for param in self.params]}


@dataclass(frozen=True, slots=True)
class ResourceEstimate:
    peak_bytes: int
    cost_class: str = "normal"  # interactive | normal | slow | whole
    note: str = ""


@dataclass(frozen=True, slots=True)
class ValidationResult:
    ok: bool
    reasons: tuple[str, ...] = ()

    @staticmethod
    def valid() -> "ValidationResult":
        return ValidationResult(True)

    @staticmethod
    def invalid(*reasons: str) -> "ValidationResult":
        return ValidationResult(False, tuple(reasons))


HaloFn = Callable[[Mapping[str, Any]], int]
EstimateFn = Callable[[ArtifactInfo, Mapping[str, Any]], ResourceEstimate]
ExtraValidateFn = Callable[[ArtifactInfo, Mapping[str, Any]], ValidationResult]


@dataclass(frozen=True, slots=True)
class OperationSpec:
    """What an operation means, independent of any backend."""

    operation_id: str
    version: str
    category: str
    display_name: str
    description: str = ""
    keywords: tuple[str, ...] = ()
    params: ParamSchema = field(default_factory=ParamSchema)
    inputs: tuple[ArtifactType, ...] = (ArtifactType.IMAGE,)
    outputs: tuple[ArtifactType, ...] = (ArtifactType.IMAGE,)
    dtype_policy: DtypePolicy = DtypePolicy.PRESERVE
    exec_class: ExecClass = ExecClass.POINTWISE
    accepts_nonfinite: bool = False
    max_megapixels: float | None = 100.0
    halo_fn: HaloFn | None = None
    estimate_fn: EstimateFn | None = None
    extra_validate: ExtraValidateFn | None = None

    def halo(self, params: Mapping[str, Any] | None = None) -> int:
        if self.halo_fn is None:
            return 0
        return max(0, int(self.halo_fn(dict(params or {}))))

    def estimate(
        self, info: ArtifactInfo, params: Mapping[str, Any] | None = None
    ) -> ResourceEstimate:
        if self.estimate_fn is not None:
            return self.estimate_fn(info, dict(params or {}))
        channels = max(1, info.channels)
        base = max(1, info.pixel_count) * channels * 4
        multiplier = 3.0 if self.exec_class in {ExecClass.LOCAL, ExecClass.WHOLE_IMAGE} else 2.0
        return ResourceEstimate(peak_bytes=int(base * multiplier), cost_class="normal")

    def validate(
        self, info: ArtifactInfo, params: Mapping[str, Any] | None = None
    ) -> ValidationResult:
        reasons: list[str] = []
        errors = self.params.validate(params)
        reasons.extend(f"{name}: {message}" for name, message in errors.items())
        # Dimensions only exist for raster inputs; Geometry/Table payloads
        # (e.g. landmark sets for face.measure) legitimately carry none.
        if info.artifact_type in (ArtifactType.IMAGE, ArtifactType.FIELD, ArtifactType.MASK):
            if info.width <= 0 or info.height <= 0:
                reasons.append("input has invalid dimensions")
        if self.max_megapixels is not None and info.megapixels > self.max_megapixels:
            reasons.append(
                f"input is {info.megapixels:.1f} MP; this operation is limited to "
                f"{self.max_megapixels:.0f} MP"
            )
        # NOTE: accepts_nonfinite cannot be decided from dtype alone (ArtifactInfo
        # carries no samples); rejecting every float input made all float
        # operations unusable. Backends propagate/sanitise non-finite values.
        if self.extra_validate is not None:
            extra = self.extra_validate(info, dict(params or {}))
            reasons.extend(extra.reasons)
        return ValidationResult(not reasons, tuple(reasons))

    def search_text(self) -> str:
        return " ".join(
            (
                self.display_name,
                self.operation_id,
                self.category,
                self.description,
                " ".join(self.keywords),
            )
        ).casefold()


class OperationRegistry:
    """The single catalogue used by tools, Studio and workflows."""

    def __init__(self) -> None:
        self._specs: dict[str, OperationSpec] = {}

    def register(self, spec: OperationSpec) -> OperationSpec:
        if spec.operation_id in self._specs:
            raise ValueError(f"operation {spec.operation_id} is already registered")
        self._specs[spec.operation_id] = spec
        return spec

    def get(self, operation_id: str) -> OperationSpec | None:
        return self._specs.get(operation_id)

    def require(self, operation_id: str) -> OperationSpec:
        spec = self.get(operation_id)
        if spec is None:
            raise KeyError(f"unknown operation {operation_id}")
        return spec

    def all(self) -> list[OperationSpec]:
        return sorted(self._specs.values(), key=lambda spec: (spec.category, spec.operation_id))

    def categories(self) -> list[str]:
        return sorted({spec.category for spec in self._specs.values()})

    def by_category(self, category: str) -> list[OperationSpec]:
        return [spec for spec in self.all() if spec.category == category]

    def search(self, query: str) -> list[OperationSpec]:
        needle = (query or "").strip().casefold()
        if not needle:
            return self.all()
        tokens = [token for token in needle.split() if token]
        matches = [
            spec
            for spec in self._specs.values()
            if all(token in spec.search_text() for token in tokens)
        ]
        return sorted(matches, key=lambda spec: (spec.category, spec.operation_id))

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, operation_id: object) -> bool:
        return operation_id in self._specs
