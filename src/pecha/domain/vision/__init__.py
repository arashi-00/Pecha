"""General-vision (non-biometric) task taxonomy.

Deliberately separate from the facial taxonomy: ``image_embedding`` /
``text_embedding`` vectors describe pictures and text, never biometric
templates, and must not enter the encrypted biometric gallery.
"""

from pecha.domain.vision.taxonomy import (
    VISION_TASK_LABELS,
    VISION_TASKS,
    assert_any_task_allowed,
    assert_vision_task_allowed,
)

__all__ = [
    "VISION_TASK_LABELS",
    "VISION_TASKS",
    "assert_any_task_allowed",
    "assert_vision_task_allowed",
]
