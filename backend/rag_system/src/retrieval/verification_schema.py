"""Structured output schema and validation for semantic claim verification.

The LLM is required to return a single JSON object. This module validates that
object strictly and rejects anything that cannot be trusted:

- malformed JSON -> INVALID_OUTPUT
- schema violations -> SCHEMA_VALIDATION_FAILURE
- passage references not present in the request -> UNKNOWN_PASSAGE_REFERENCE
- affirmative labels without a valid evidence reference -> SCHEMA_VALIDATION_FAILURE

Rejected assessments are never silently accepted as support.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.retrieval.evidence_verification import VerificationFailure

_ALLOWED_LABELS = {
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "CONTRADICTED",
    "NOT_FOUND",
    "INSUFFICIENT",
}
# Labels that make a positive/negated evidence assertion and therefore require
# at least one valid passage reference.
_EVIDENCE_REQUIRED_LABELS = {"SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED"}

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class OutputValidationError(Exception):
    """Raised when a provider response cannot be trusted as a result."""

    def __init__(self, kind: VerificationFailure, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


class ClaimAssessment(BaseModel):
    """Validated structured assessment returned by the semantic verifier."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    label: Literal[
        "SUPPORTED",
        "PARTIALLY_SUPPORTED",
        "CONTRADICTED",
        "NOT_FOUND",
        "INSUFFICIENT",
    ]
    evidence_passage_ids: list[int] = Field(default_factory=list)
    rationale: str = ""
    supported_portions: str = ""
    unsupported_portions: str = ""
    engineering_conditions: list[str] = Field(default_factory=list)
    missing_assumptions: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("supported_portions", "unsupported_portions", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return _coerce_text(value)

    @field_validator("engineering_conditions", "missing_assumptions", mode="before")
    @classmethod
    def _list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(";") if part.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    @field_validator("evidence_passage_ids", mode="before")
    @classmethod
    def _ids(cls, value: Any) -> list[int]:
        if value is None:
            return []
        if isinstance(value, (int, str)):
            value = [value]
        ids: list[int] = []
        for item in value:
            try:
                ids.append(int(item))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"non-integer passage id: {item!r}") from exc
        return list(dict.fromkeys(ids))


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract a single JSON object from a provider response.

    Tolerates markdown code fences and surrounding whitespace, but does not
    guess at malformed content.
    """
    if raw is None or not raw.strip():
        raise OutputValidationError(
            VerificationFailure.INVALID_OUTPUT, "provider returned an empty response"
        )
    text = _FENCE_RE.sub("", raw.strip())
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise OutputValidationError(
            VerificationFailure.INVALID_OUTPUT, "no JSON object found in provider response"
        )
    candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise OutputValidationError(
            VerificationFailure.INVALID_OUTPUT, f"invalid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise OutputValidationError(
            VerificationFailure.INVALID_OUTPUT, "provider response is not a JSON object"
        )
    # Accept a wrapper list under "assessments" for single-claim requests.
    if "assessments" in parsed and isinstance(parsed["assessments"], list):
        if len(parsed["assessments"]) != 1:
            raise OutputValidationError(
                VerificationFailure.SCHEMA_VALIDATION_FAILURE,
                "expected exactly one assessment",
            )
        parsed = parsed["assessments"][0]
    return parsed


def parse_assessment(
    raw: str,
    *,
    expected_claim_id: str,
    allowed_passage_ids: set[int],
) -> ClaimAssessment:
    """Parse and validate a provider response against the claim contract."""
    payload = extract_json_object(raw)
    try:
        assessment = ClaimAssessment.model_validate(payload)
    except ValidationError as exc:
        raise OutputValidationError(
            VerificationFailure.SCHEMA_VALIDATION_FAILURE,
            f"schema validation failed: {exc.errors()[:3]}",
        ) from exc

    if assessment.claim_id != expected_claim_id:
        raise OutputValidationError(
            VerificationFailure.SCHEMA_VALIDATION_FAILURE,
            f"claim_id mismatch: expected {expected_claim_id!r}, "
            f"got {assessment.claim_id!r}",
        )

    unknown = [
        pid for pid in assessment.evidence_passage_ids if pid not in allowed_passage_ids
    ]
    if unknown:
        raise OutputValidationError(
            VerificationFailure.UNKNOWN_PASSAGE_REFERENCE,
            f"unknown passage reference(s): {sorted(set(unknown))}",
        )

    if assessment.label in _EVIDENCE_REQUIRED_LABELS and not assessment.evidence_passage_ids:
        raise OutputValidationError(
            VerificationFailure.SCHEMA_VALIDATION_FAILURE,
            f"label {assessment.label} requires at least one valid passage reference",
        )
    if not assessment.rationale.strip():
        raise OutputValidationError(
            VerificationFailure.SCHEMA_VALIDATION_FAILURE,
            "rationale is required",
        )
    return assessment
