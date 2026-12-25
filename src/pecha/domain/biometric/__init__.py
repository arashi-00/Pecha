"""Biometric recognition domain: persons, template metadata, matching."""

from pecha.domain.biometric.matching import (
    DEFAULT_THRESHOLD,
    cosine_similarity,
    identify,
    verify_against_templates,
    verify_embeddings,
)
from pecha.domain.biometric.records import (
    IdentificationCandidate,
    MatchResultRecord,
    MatchRunRecord,
    PersonProfile,
    TemplateRecord,
    TestImageRecord,
    TestSetRecord,
    VerificationResult,
    new_match_run_id,
    new_person_id,
    new_template_id,
    new_test_image_id,
    new_test_set_id,
)

__all__ = [
    "DEFAULT_THRESHOLD",
    "IdentificationCandidate",
    "MatchResultRecord",
    "MatchRunRecord",
    "PersonProfile",
    "TemplateRecord",
    "TestImageRecord",
    "TestSetRecord",
    "VerificationResult",
    "cosine_similarity",
    "identify",
    "new_match_run_id",
    "new_person_id",
    "new_template_id",
    "new_test_image_id",
    "new_test_set_id",
    "verify_against_templates",
    "verify_embeddings",
]
