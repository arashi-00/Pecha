"""General-vision task taxonomy: image/text embeddings only.

The facial taxonomy (``domain.facial.taxonomy``) stays closed and
unchanged. This module adds exactly two non-biometric tasks for the
web-search image lane and a combined validator used at model-card
boundaries. Attribute-inference markers from the facial taxonomy are
reused as forbidden substrings so neither taxonomy can express them.
"""

from __future__ import annotations

from pecha.domain.errors import UserInputError
from pecha.domain.facial.taxonomy import (
    FORBIDDEN_TASK_MARKERS,
    _normalise,
    assert_task_allowed,
)

VISION_TASKS: tuple[str, ...] = (
    "image_embedding",
    "text_embedding",
)

VISION_TASK_LABELS = {
    "image_embedding": "Image embedding (general vision)",
    "text_embedding": "Text embedding (general vision)",
}


def assert_vision_task_allowed(task: str) -> str:
    """Return the normalised vision task, or raise ``UserInputError``."""
    normalised = _normalise(task)
    if normalised in VISION_TASKS:
        return normalised
    for marker in FORBIDDEN_TASK_MARKERS:
        if marker in normalised:
            raise UserInputError(
                f"Task {task!r} is outside Pecha's closed task taxonomy"
            )
    raise UserInputError(
        f"Unknown vision task {task!r}; allowed vision tasks are "
        f"{', '.join(VISION_TASKS)}"
    )


def is_vision_task(task: str) -> bool:
    return _normalise(task) in VISION_TASKS


def assert_any_task_allowed(task: str) -> str:
    """Facial taxonomy first, then vision; errors keep facial wording."""
    try:
        return assert_task_allowed(task)
    except UserInputError:
        return assert_vision_task_allowed(task)
