"""Privacy retention, auto-purge, biometric-template stripping, and body-positive guardrails."""

from .retention import (
    BODY_GUARDRAIL_COPY,
    DEFAULT_RETENTION_HOURS,
    JAWLINE_GUARDRAIL_COPY,
    MINIMUM_AGE_YEARS,
    PRIVACY_CONSENT_HEADLINE,
    PRIVACY_POLICY_CARDS,
    delete_job_data,
    purge_all_data,
    purge_expired_data,
    strip_biometric_templates,
)

__all__ = [
    "BODY_GUARDRAIL_COPY",
    "DEFAULT_RETENTION_HOURS",
    "JAWLINE_GUARDRAIL_COPY",
    "MINIMUM_AGE_YEARS",
    "PRIVACY_CONSENT_HEADLINE",
    "PRIVACY_POLICY_CARDS",
    "delete_job_data",
    "purge_all_data",
    "purge_expired_data",
    "strip_biometric_templates",
]
