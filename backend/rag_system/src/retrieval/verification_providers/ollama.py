"""Local Ollama semantic verification provider.

Uses the Ollama HTTP API (``/api/chat``). No assumption is made that a model is
already downloaded; a missing model or unreachable service is reported as an
explicit failure.
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from src.retrieval.evidence_verification import VerificationFailure

from .base import (
    SemanticProvider,
    SemanticProviderResponse,
    SemanticRequest,
    VerificationProviderError,
)

DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaProvider(SemanticProvider):
    provider_name = "ollama"

    def __init__(
        self,
        *,
        model: str,
        api_base: str | None = None,
        timeout: float = 45.0,
        max_tokens: int = 900,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(model=model, timeout=timeout)
        self.api_base = (api_base or DEFAULT_BASE_URL).rstrip("/")
        self.max_tokens = max_tokens
        self._transport = transport

    def _payload(self, request: SemanticRequest) -> dict[str, Any]:
        return {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens or self.max_tokens,
            },
        }

    def complete(self, request: SemanticRequest) -> SemanticProviderResponse:
        started = time.perf_counter()
        try:
            with httpx.Client(
                timeout=request.timeout or self.timeout, transport=self._transport
            ) as client:
                response = client.post(
                    f"{self.api_base}/api/chat", json=self._payload(request)
                )
        except httpx.TimeoutException as exc:
            raise VerificationProviderError(
                VerificationFailure.TIMEOUT,
                "Ollama request timed out.",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise VerificationProviderError(
                VerificationFailure.PROVIDER_UNAVAILABLE,
                f"Ollama request failed: {exc}",
                retryable=True,
            ) from exc

        latency_ms = (time.perf_counter() - started) * 1000
        status = response.status_code
        body_text = response.text[:300]
        if status == 404 or "model" in body_text.lower() and "not found" in body_text.lower():
            raise VerificationProviderError(
                VerificationFailure.MODEL_UNAVAILABLE,
                f"Ollama model {request.model!r} is not available: {body_text}",
                status_code=status,
            )
        if status >= 400:
            raise VerificationProviderError(
                VerificationFailure.PROVIDER_UNAVAILABLE,
                f"Ollama error {status}: {body_text}",
                status_code=status,
                retryable=status >= 500,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "Ollama returned a non-JSON response envelope.",
            ) from exc

        message = body.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "Ollama response contained no message content.",
            )
        return SemanticProviderResponse(
            text=content,
            provider=self.provider_name,
            model=body.get("model") or request.model,
            latency_ms=round(latency_ms, 3),
            usage={
                "prompt_eval_count": body.get("prompt_eval_count"),
                "eval_count": body.get("eval_count"),
            },
            request_id=body.get("created_at"),
        )

    def available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0, transport=self._transport) as client:
                response = client.get(f"{self.api_base}/api/tags")
            return response.status_code < 400
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        try:
            with httpx.Client(timeout=2.0, transport=self._transport) as client:
                response = client.get(f"{self.api_base}/api/tags")
            if response.status_code >= 400:
                return []
            return [
                item.get("name", "")
                for item in (response.json().get("models") or [])
                if item.get("name")
            ]
        except (httpx.HTTPError, ValueError):
            return []
