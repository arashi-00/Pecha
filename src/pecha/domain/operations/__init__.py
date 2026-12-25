"""Operation specifications, parameter schemas and normative conventions."""

from pecha.domain.operations.catalog import build_catalogue
from pecha.domain.operations.spec import (
    OperationRegistry,
    OperationSpec,
    ParamKind,
    ParamSchema,
    ParamSpec,
    ResourceEstimate,
    ValidationResult,
)

__all__ = [
    "OperationRegistry",
    "OperationSpec",
    "ParamKind",
    "ParamSchema",
    "ParamSpec",
    "ResourceEstimate",
    "ValidationResult",
    "build_catalogue",
]
