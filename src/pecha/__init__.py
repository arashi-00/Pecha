"""পেঁচা (Pecha) — project-based image inspection.

Architecture (ADR-016): domain -> application -> infrastructure/presentation,
with a composition root in :mod:`pecha.app`.
"""

__version__ = "2.0.0"
APP_NAME = "Pecha"
APP_NAME_EN = APP_NAME
APP_NAME_BANGLA = "পেঁচা"
# The product understands schema 2. Plain projects remain schema 1 until a
# Phase 2 feature adds artefacts, graphs, workflows or facial records; the
# upgrade is purely additive, so the shipped 1.0 regression suite is unchanged.
SCHEMA_VERSION = 2
DEFAULT_PROJECT_SCHEMA_VERSION = 1
PROJECT_FORMAT = "pecha.project"
ORGANISATION = "OSINET"
