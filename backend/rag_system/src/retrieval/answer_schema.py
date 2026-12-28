"""Structured output schema for grounded answer generation (RAG-EVAL-05).

The model returns a single JSON object. Parsing is strict, but citation
validation (which may remove fabricated references) is handled by the
generator so that unsafe references are never attached to the answer.
"""
from __future__ import annotations

import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.retrieval.verification_schema import extract_json_object


class AnswerFailure(str, Enum):
    """Explicit answer-generation failure taxonomy."""

    NONE = "NONE"
    NO_PROVIDER = "NO_PROVIDER"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    VERIFICATION_UNAVAILABLE = "VERIFICATION_UNAVAILABLE"
    AUTH_FAILURE = "AUTH_FAILURE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    RATE_LIMITED = "RATE_LIMITED"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    INVALID_CITATIONS = "INVALID_CITATIONS"
    MISSING_CITATIONS = "MISSING_CITATIONS"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class AnswerOutputError(Exception):
    """Raised when a provider response cannot be trusted as an answer."""

    def __init__(self, kind: AnswerFailure, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def _as_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


class AnswerClaim(BaseModel):
    """One factual claim and the passages that support it."""

    model_config = ConfigDict(extra="forbid")

    text: str
    passage_ids: list[int] = Field(default_factory=list)

    @field_validator("passage_ids", mode="before")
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


class AnswerPayload(BaseModel):
    """Validated structured answer returned by the generator provider."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[int] = Field(default_factory=list)
    claims: list[AnswerClaim] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("citations", mode="before")
    @classmethod
    def _citations(cls, value: Any) -> list[int]:
        if value is None:
            return []
        if isinstance(value, (int, str)):
            value = [value]
        ids: list[int] = []
        for item in value:
            try:
                ids.append(int(item))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"non-integer citation id: {item!r}") from exc
        return list(dict.fromkeys(ids))

    @field_validator("missing_information", "limitations", mode="before")
    @classmethod
    def _lists(cls, value: Any) -> list[str]:
        return _as_text_list(value)


def parse_answer_payload(raw: str) -> AnswerPayload:
    """Parse a provider response into a validated answer payload."""
    try:
        obj = extract_json_object(raw)
    except Exception as exc:
        raise AnswerOutputError(
            AnswerFailure.INVALID_OUTPUT,
            f"answer is not a valid JSON object: {exc}",
        ) from exc
    if not isinstance(obj, dict):  # pragma: no cover - extract_json_object guarantees dict
        raise AnswerOutputError(
            AnswerFailure.INVALID_OUTPUT, "answer response is not a JSON object"
        )
    try:
        payload = AnswerPayload.model_validate(obj)
    except ValidationError as exc:
        raise AnswerOutputError(
            AnswerFailure.INVALID_OUTPUT,
            f"answer schema validation failed: {exc.errors()[:3]}",
        ) from exc
    if not payload.answer.strip():
        raise AnswerOutputError(AnswerFailure.INVALID_OUTPUT, "answer text is empty")
    return payload


def dumps_payload(payload: dict[str, Any]) -> str:
    """Helper for scripted providers/tests."""
    return json.dumps(payload)
