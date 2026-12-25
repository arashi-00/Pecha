"""Facial task taxonomy and guard rails (rescoped: geometry + recognition).

Pecha now exposes face recognition (embedding / 1:1 verification / 1:N
identification) alongside the original geometry tasks. Attribute inference
(age, sex, ethnicity, emotion, health, ...) and video-style tracking remain
forbidden: no typed adapter may express them. Recognition additionally
requires project consent and an unlocked encrypted gallery — see
:mod:`pecha.application.biometrics.service`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from pecha.domain.errors import UserInputError

# The only tasks Pecha may expose through any interface.
TASK_TAXONOMY: tuple[str, ...] = (
    "face_detection",
    "face_landmarks",
    "face_parsing",
    "face_embedding",
    "face_verification",
    "face_identification",
)

TASK_LABELS = {
    "face_detection": "Face detection",
    "face_landmarks": "Facial landmarks",
    "face_parsing": "Facial component parsing",
    "face_embedding": "Face embedding (biometric template)",
    "face_verification": "Face verification (1:1)",
    "face_identification": "Face identification (1:N)",
}

# Deliberately forbidden capabilities: attribute inference and tracking can
# never be expressed through a typed adapter, recognition or not.
FORBIDDEN_TASK_MARKERS: tuple[str, ...] = (
    "age",
    "gender",
    "sex",
    "ethnicity",
    "race",
    "emotion",
    "affect",
    "health",
    "attractiveness",
    "trustworthiness",
    "tracking",
)

FACIAL_LABELS: tuple[tuple[str, str, str], ...] = (
    ("background", "Background", "#20242a"),
    ("skin", "Skin", "#d8a47f"),
    ("hair", "Hair", "#6b4a2f"),
    ("eye_left", "Left eye", "#4c9aff"),
    ("eye_right", "Right eye", "#3fb950"),
    ("brow_left", "Left brow", "#8b6cff"),
    ("brow_right", "Right brow", "#c084fc"),
    ("nose", "Nose", "#e0a94a"),
    ("mouth", "Mouth", "#ff6b5e"),
    ("ear_left", "Left ear", "#22d3ee"),
    ("ear_right", "Right ear", "#14b8a6"),
    ("neck", "Neck", "#94a3b8"),
    ("other", "Other", "#64748b"),
)


def _normalise(task: str) -> str:
    return str(task or "").strip().casefold().replace("-", "_").replace(" ", "_")


def assert_task_allowed(task: str) -> str:
    normalised = _normalise(task)
    if normalised in TASK_TAXONOMY:
        return normalised
    for marker in FORBIDDEN_TASK_MARKERS:
        if marker in normalised:
            raise UserInputError(
                f"Task {task!r} is outside Pecha's closed facial task taxonomy"
            )
    raise UserInputError(
        f"Unknown facial task {task!r}; allowed tasks are {', '.join(TASK_TAXONOMY)}"
    )


def assert_tasks_allowed(tasks: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(assert_task_allowed(task) for task in tasks))


@dataclass(frozen=True, slots=True)
class LabelTaxonomy:
    taxonomy_id: str = "pecha.facelabels.v1"
    version: str = "1.0.0"
    labels: tuple[tuple[str, str, str], ...] = FACIAL_LABELS

    @property
    def label_ids(self) -> tuple[str, ...]:
        return tuple(label[0] for label in self.labels)

    def name_for(self, label_id: str) -> str:
        for identifier, name, _colour in self.labels:
            if identifier == label_id:
                return name
        return label_id

    def index_for(self, label_id: str) -> int:
        return self.label_ids.index(label_id)

    def legend(self) -> dict[str, str]:
        return {identifier: name for identifier, name, _colour in self.labels}

    def to_dict(self) -> dict[str, object]:
        return {
            "taxonomy_id": self.taxonomy_id,
            "version": self.version,
            "labels": [
                {"id": identifier, "name": name, "colour": colour}
                for identifier, name, colour in self.labels
            ],
        }


DEFAULT_TAXONOMY = LabelTaxonomy()
