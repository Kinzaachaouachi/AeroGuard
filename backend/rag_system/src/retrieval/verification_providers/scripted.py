"""Scripted provider for deterministic tests and harness self-checks.

This provider does NOT call any model. It returns canned text or raises a
scripted error so the verification contract (parsing, validation, provenance,
failure mapping) can be exercised without a live provider. It must never be
used to represent real semantic-verifier results in evaluation outputs.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

from src.retrieval.evidence_verification import VerificationFailure

from .base import (
    SemanticProvider,
    SemanticProviderResponse,
    SemanticRequest,
    VerificationProviderError,
)


class ScriptedProvider(SemanticProvider):
    provider_name = "scripted"

    def __init__(
        self,
        responses: Iterable[str | VerificationProviderError | Exception] | None = None,
        *,
        responder: Callable[[SemanticRequest], str] | None = None,
        model: str = "scripted-model",
        timeout: float = 1.0,
    ) -> None:
        super().__init__(model=model, timeout=timeout)
        self._responses = list(responses or [])
        self._responder = responder
        self.calls: list[SemanticRequest] = []

    def complete(self, request: SemanticRequest) -> SemanticProviderResponse:
        self.calls.append(request)
        if self._responder is not None:
            return SemanticProviderResponse(
                text=self._responder(request),
                provider=self.provider_name,
                model=request.model or self.model,
                latency_ms=0.0,
                usage={"prompt_tokens": 0, "completion_tokens": 0},
            )
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, VerificationProviderError):
                raise item
            if isinstance(item, Exception):
                raise item
            return SemanticProviderResponse(
                text=item,
                provider=self.provider_name,
                model=request.model or self.model,
                latency_ms=0.0,
                usage={"prompt_tokens": 0, "completion_tokens": 0},
            )
        raise VerificationProviderError(
            VerificationFailure.INTERNAL_ERROR,
            "scripted provider has no response queued",
        )

    def available(self) -> bool:
        return True
