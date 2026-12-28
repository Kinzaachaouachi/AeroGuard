"""NVIDIA NIM semantic verification provider (hosted NIM API).

Uses NVIDIA's documented OpenAI-compatible chat-completions interface at
``https://integrate.api.nvidia.com/v1/chat/completions`` with ``Bearer``
authentication from ``AEROGUARD_LLM_API_KEY``.

NVIDIA's chat-completions schema is stricter than OpenAI's
(``additionalProperties: false``), so unsupported parameters such as
``response_format`` are never sent. Temperature is clamped to NVIDIA's
documented range (0-1) so caller settings do not cause 422 rejections. A
request is retried once without structured output only if NVIDIA reports an
unsupported-parameter error; otherwise failures are classified with the shared
taxonomy and surfaced explicitly -- no silent cross-provider fallback.

Failure handling notes
----------------------
NVIDIA may return HTTP 202 while the result is pending (with an ``NVCF-REQID``
header); that is treated as a transient provider error here and surfaced as
``PROVIDER_UNAVAILABLE`` (retryable). RFC-7807 problem-details envelopes are
parsed when present, otherwise the HTTP status drives classification.
"""
from __future__ import annotations

from typing import Any

import httpx

from src.retrieval.evidence_verification import VerificationFailure

from .base import VerificationProviderError
from .openrouter import OpenRouterProvider, _error_details, _classify

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

# NVIDIA documents temperature between 0 and 1 inclusive.
_NVIDIA_TEMP_MIN = 0.0
_NVIDIA_TEMP_MAX = 1.0

# Status codes worth retrying with backoff (transient provider pressure).
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class NvidiaProvider(OpenRouterProvider):
    """NVIDIA-hosted NIM provider backed by the OpenAI-compatible client."""

    provider_name = "nvidia"
    display_name = "NVIDIA NIM"
    supports_response_format = False
    request_id_header = "nvcf-reqid"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        api_base: str | None = None,
        timeout: float = 45.0,
        max_tokens: int = 900,
        app_name: str = "AeroGuard RAG",
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            max_tokens=max_tokens,
            app_name=app_name,
            max_retries=max_retries,
            transport=transport,
        )
        self.api_base = (api_base or DEFAULT_BASE_URL).rstrip("/")

    # ------------------------------------------------------------------
    # request construction
    # ------------------------------------------------------------------
    def _payload(self, request: SemanticRequest, structured: bool) -> dict[str, Any]:
        temperature = request.temperature
        if temperature is not None:
            temperature = max(_NVIDIA_TEMP_MIN, min(_NVIDIA_TEMP_MAX, float(temperature)))
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": request.max_tokens or self.max_tokens,
            "stream": False,
        }
        # NVIDIA's schema rejects unknown fields; response_format is never sent.
        return payload

    def error_details(self, body: Any) -> tuple[str | None, int | None]:
        """Extract ``(message, code)`` from NVIDIA's RFC-7807 error envelope."""
        if isinstance(body, dict):
            message = body.get("detail") or body.get("message")
            status = body.get("status")
            return (
                str(message) if message is not None else None,
                int(status) if status is not None else None,
            )
        return _error_details(body)

    def classify(
        self, status: int, message: str | None, code: int | None
    ) -> VerificationFailure:
        """Map an NVIDIA status/body onto the shared failure taxonomy."""
        low = (message or "").lower()
        # Prefer the body status/code, but fall back to the HTTP status.
        effective = code if code is not None else status
        if effective == 202:
            # NVIDIA async pending invocation - result not yet ready.
            return VerificationFailure.PROVIDER_UNAVAILABLE
        if effective == 404 or "not found" in low or "no endpoints" in low:
            return VerificationFailure.MODEL_UNAVAILABLE
        if (
            effective == 429
            or "rate limit" in low
            or "too many requests" in low
            or "per-day" in low
            or "daily" in low
            or "quota" in low
        ):
            return VerificationFailure.RATE_LIMITED
        if (
            effective in (401, 403)
            or "unauthorized" in low
            or "invalid api key" in low
            or "authentication" in low
            or "token" in low
        ):
            return VerificationFailure.AUTH_FAILURE
        if 500 <= effective < 600:
            return VerificationFailure.PROVIDER_UNAVAILABLE
        return VerificationFailure.PROVIDER_UNAVAILABLE

    # ------------------------------------------------------------------
    # transport / retry layer
    # ------------------------------------------------------------------
    def _is_structured_output_error(self, response: httpx.Response) -> bool:
        """Detect rejection of an unsupported parameter (e.g. response_format).

        NVIDIA never receives ``response_format`` from this provider, so this
        always returns ``False`` and no retry is attempted. Kept to satisfy the
        OpenRouter retry contract without changing shared behaviour.
        """
        return False

    def _request_with_retry(
        self,
        client: httpx.Client,
        request: SemanticRequest,
    ) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._post(client, request, structured=False)
            except httpx.TimeoutException as exc:
                raise VerificationProviderError(
                    VerificationFailure.TIMEOUT,
                    "NVIDIA NIM request timed out.",
                    retryable=True,
                ) from exc
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt)
                    attempt += 1
                    continue
                raise VerificationProviderError(
                    VerificationFailure.PROVIDER_UNAVAILABLE,
                    f"{self.display_name} request failed: {exc}",
                    retryable=True,
                ) from exc

            if response.status_code == 202:
                # NVIDIA async pending invocation - result not ready yet.
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt)
                    attempt += 1
                    continue
                raise VerificationProviderError(
                    VerificationFailure.PROVIDER_UNAVAILABLE,
                    "NVIDIA NIM invocation is pending (202 Accepted); no result available yet.",
                    retryable=True,
                )

            if response.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                self._sleep_backoff(attempt)
                attempt += 1
                continue

            return response

    def available(self) -> bool:
        """Token-free reachability probe via the models endpoint."""
        if not self.api_key:
            return False
        client, owned = self._client()
        try:
            response = client.get(
                f"{self.api_base}/models",
                headers=self._headers(),
                timeout=min(3.0, self.timeout),
            )
        except Exception:  # noqa: BLE001 - best-effort probe
            return False
        finally:
            if owned:
                client.close()
        if response.status_code in (401, 402, 403, 404):
            return False
        return response.status_code < 500
