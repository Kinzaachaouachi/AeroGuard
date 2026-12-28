"""Provider-independent interfaces for semantic claim verification.

Both OpenRouter and Ollama implement :class:`SemanticProvider`. Verification
logic depends only on this interface, so provider selection is configuration,
not code. Failures are surfaced with an explicit taxonomy and safe messages
(never API keys or raw credentials).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.retrieval.evidence_verification import VerificationFailure


@dataclass(frozen=True)
class SemanticRequest:
    """A single provider-neutral verification request."""

    system_prompt: str
    user_prompt: str
    model: str
    timeout: float
    prompt_version: str
    max_tokens: int = 900
    temperature: float = 0.0


@dataclass(frozen=True)
class SemanticProviderResponse:
    """Raw provider response plus observable metadata."""

    text: str
    provider: str
    model: str
    latency_ms: float
    usage: dict[str, Any] | None = None
    request_id: str | None = None


class VerificationProviderError(Exception):
    """Provider/transport failure with a safe, non-secret message."""

    def __init__(
        self,
        failure: VerificationFailure,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.failure = failure
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


def sanitize_message(message: str, secret: str | None) -> str:
    """Remove a configured secret from any provider-derived message."""
    if secret:
        message = message.replace(secret, "[REDACTED]")
    return message


class SemanticProvider(ABC):
    """Interface implemented by every semantic verification provider."""

    provider_name: str = "unknown"

    def __init__(self, model: str, timeout: float = 45.0) -> None:
        self.model = model
        self.timeout = timeout

    @abstractmethod
    def complete(self, request: SemanticRequest) -> SemanticProviderResponse:
        """Run one completion. Raises :class:`VerificationProviderError`."""

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "timeout": self.timeout,
        }

    def available(self) -> bool:
        """Best-effort availability probe (does not spend tokens)."""
        return True


class UnavailableProvider(SemanticProvider):
    """Placeholder provider used when configuration is absent or invalid.

    Every call raises an explicit failure; it never pretends verification ran.
    """

    def __init__(
        self,
        model: str = "",
        timeout: float = 45.0,
        *,
        failure: VerificationFailure = VerificationFailure.NO_PROVIDER,
        reason: str = "no semantic verification provider configured",
        provider_name: str = "unavailable",
    ) -> None:
        super().__init__(model=model, timeout=timeout)
        self.provider_name = provider_name
        self.failure = failure
        self.reason = reason

    def complete(self, request: SemanticRequest) -> SemanticProviderResponse:
        raise VerificationProviderError(self.failure, self.reason)

    def available(self) -> bool:
        return False
