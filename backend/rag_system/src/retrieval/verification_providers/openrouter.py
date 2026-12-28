"""OpenRouter semantic verification provider.

Uses OpenRouter's documented OpenAI-compatible chat-completions interface.
No OpenAI-hosted service dependency beyond the configured base URL.

Failure handling notes
----------------------
OpenRouter reports some failures with a non-2xx status and others with an
HTTP 200 envelope that still carries an ``error`` object (invalid model,
routing failure, insufficient credits). Both paths are classified with the
same taxonomy so callers never mistake an error for an empty result.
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
    sanitize_message,
)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Status codes worth retrying with backoff (transient provider pressure).
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Tokens that indicate the model rejected structured/JSON output.
_STRUCTURED_OUTPUT_TOKENS = (
    "response_format",
    "structured output",
    "structured_output",
    "json_object",
    "json mode",
    "does not support json",
)

# A single pooled client is reused for real HTTP traffic; custom transports
# (tests) get an isolated client so connection state cannot leak between them.
_SHARED_CLIENT: httpx.Client | None = None


def _shared_client() -> httpx.Client:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None:
        _SHARED_CLIENT = httpx.Client()
    return _SHARED_CLIENT


def close_shared_client() -> None:
    """Release the pooled client (useful for tests and shutdown hooks)."""
    global _SHARED_CLIENT
    if _SHARED_CLIENT is not None:
        _SHARED_CLIENT.close()
        _SHARED_CLIENT = None


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _error_details(body: Any) -> tuple[str | None, int | None]:
    """Extract ``(message, code)`` from an OpenRouter error envelope."""
    if isinstance(body, dict) and body.get("error"):
        err = body["error"]
        if isinstance(err, dict):
            message = err.get("message")
            return (
                str(message) if message is not None else None,
                _as_int(err.get("code")),
            )
        return str(err), None
    return None, None


def _classify(
    status: int,
    message: str | None,
    code: int | None,
) -> VerificationFailure:
    """Map an OpenRouter status/body onto the shared failure taxonomy."""
    low = (message or "").lower()
    # Prefer the body error code, but fall back to the HTTP status so bare
    # non-JSON error responses are still classified correctly.
    effective = code if code is not None else status
    if effective == 404 or "not found" in low or "no endpoints" in low:
        return VerificationFailure.MODEL_UNAVAILABLE
    # Rate limiting must win over credit wording: OpenRouter's daily free-tier
    # 429 mentions "credits" in the same message but is a throttle, not auth.
    if (
        effective == 429
        or "rate limit" in low
        or "too many requests" in low
        or "per-day" in low
        or "daily" in low
    ):
        return VerificationFailure.RATE_LIMITED
    if (
        effective in (401, 402, 403)
        or "unauthorized" in low
        or "invalid api key" in low
        or "authentication" in low
        or "insufficient" in low
        or "credits" in low
        or "payment" in low
        or "quota" in low
    ):
        return VerificationFailure.AUTH_FAILURE
    return VerificationFailure.PROVIDER_UNAVAILABLE


class OpenRouterProvider(SemanticProvider):
    provider_name = "openrouter"
    display_name = "OpenRouter"
    supports_response_format = True
    request_id_header = "x-request-id"

    def request_id_from_response(self, response: httpx.Response) -> str | None:
        """Header name carrying the provider request id."""
        return response.headers.get(self.request_id_header)

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        api_base: str | None = None,
        timeout: float = 45.0,
        max_tokens: int = 900,
        app_name: str = "AeroGuard RAG",
        referer: str | None = None,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(model=model, timeout=timeout)
        self.api_base = (api_base or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or ""
        self.max_tokens = max_tokens
        self.app_name = app_name
        self.referer = referer
        self.max_retries = max(0, int(max_retries))
        self._transport = transport

    # ------------------------------------------------------------------
    # request construction
    # ------------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Title": self.app_name,
        }
        if self.referer:
            headers["HTTP-Referer"] = self.referer
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def error_details(self, body: Any) -> tuple[str | None, int | None]:
        """Extract ``(message, code)`` from an error envelope (subclass override)."""
        return _error_details(body)

    def classify(
        self, status: int, message: str | None, code: int | None
    ) -> VerificationFailure:
        """Map an error status/body onto the shared failure taxonomy."""
        return _classify(status, message, code)

    def _payload(self, request: SemanticRequest, structured: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens or self.max_tokens,
            "stream": False,
        }
        if structured:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(
        self,
        client: httpx.Client,
        request: SemanticRequest,
        structured: bool,
    ) -> httpx.Response:
        return client.post(
            f"{self.api_base}/chat/completions",
            headers=self._headers(),
            json=self._payload(request, structured),
            timeout=request.timeout or self.timeout,
        )

    # ------------------------------------------------------------------
    # transport / retry layer
    # ------------------------------------------------------------------
    def _client(self) -> tuple[httpx.Client, bool]:
        """Return ``(client, owned)``; owned clients must be closed by caller."""
        if self._transport is not None:
            return httpx.Client(
                timeout=self.timeout, transport=self._transport
            ), True
        return _shared_client(), False

    @staticmethod
    def _sleep_backoff(attempt: int) -> None:
        time.sleep(min(2.0, 0.2 * (2 ** attempt)))

    @staticmethod
    def _is_structured_output_error(response: httpx.Response) -> bool:
        """Detect a model rejecting ``response_format`` (400/422 or 200-error)."""
        status = response.status_code
        if status in (400, 422):
            text = response.text.lower()
            return any(tok in text for tok in _STRUCTURED_OUTPUT_TOKENS)
        if 200 <= status < 300:
            try:
                body = response.json()
            except ValueError:
                return False
            if isinstance(body, dict) and body.get("error"):
                text = str(body.get("error")).lower()
                return any(tok in text for tok in _STRUCTURED_OUTPUT_TOKENS)
        return False

    def _request_with_retry(
        self,
        client: httpx.Client,
        request: SemanticRequest,
    ) -> httpx.Response:
        attempt = 0
        structured = True
        while True:
            try:
                response = self._post(client, request, structured)
            except httpx.TimeoutException as exc:
                raise VerificationProviderError(
                    VerificationFailure.TIMEOUT,
                    "OpenRouter request timed out.",
                    retryable=True,
                ) from exc
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt)
                    attempt += 1
                    continue
                raise VerificationProviderError(
                    VerificationFailure.PROVIDER_UNAVAILABLE,
                    sanitize_message(
                        f"OpenRouter request failed: {exc}", self.api_key
                    ),
                    retryable=True,
                ) from exc

            # Some models reject structured output; retry once in plain mode.
            if structured and self._is_structured_output_error(response):
                structured = False
                continue

            if (
                response.status_code in _RETRYABLE_STATUS
                and attempt < self.max_retries
            ):
                self._sleep_backoff(attempt)
                attempt += 1
                continue

            return response

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def complete(self, request: SemanticRequest) -> SemanticProviderResponse:
        if not self.api_key:
            raise VerificationProviderError(
                VerificationFailure.AUTH_FAILURE,
                f"{self.display_name} API key is not configured (AEROGUARD_LLM_API_KEY).",
            )
        started = time.perf_counter()
        client, owned = self._client()
        try:
            response = self._request_with_retry(client, request)
        finally:
            if owned:
                client.close()

        latency_ms = (time.perf_counter() - started) * 1000
        self._raise_for_status(response)

        try:
            body = response.json()
        except ValueError as exc:
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter returned a non-JSON response envelope.",
            ) from exc

        if not isinstance(body, dict):
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter returned an unexpected response envelope.",
            )

        # HTTP 200 carrying an error object (invalid model, routing, credits).
        if body.get("error"):
            message, code = self.error_details(body)
            failure = self.classify(response.status_code, message, code)
            raise VerificationProviderError(
                failure,
                sanitize_message(
                    f"{self.display_name} error: {message or 'unknown error'}",
                    self.api_key,
                ),
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter response contained no choices. Body: "
                + sanitize_message(str(body)[:300], self.api_key),
            )

        first = choices[0]
        if not isinstance(first, dict):
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter response contained a malformed choice entry.",
            )

        finish_reason = first.get("finish_reason")
        if finish_reason == "length":
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter response was truncated (finish_reason=length); "
                "consider raising AEROGUARD_LLM_MAX_TOKENS.",
            )
        if finish_reason == "content_filter":
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter response was blocked by a content filter "
                "(finish_reason=content_filter).",
            )

        message = first.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise VerificationProviderError(
                VerificationFailure.INVALID_OUTPUT,
                "OpenRouter response contained no message content.",
            )

        return SemanticProviderResponse(
            text=content,
            provider=self.provider_name,
            model=body.get("model") or request.model,
            latency_ms=round(latency_ms, 3),
            usage=body.get("usage"),
            request_id=self.request_id_from_response(response) or body.get("id"),
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return
        try:
            body = response.json()
        except ValueError:
            body = None
        message, code = self.error_details(body)
        if message is None:
            message = response.text[:300]
        failure = self.classify(status, message, code)
        raise VerificationProviderError(
            failure,
            f"{self.display_name} error {status}: {sanitize_message(str(message), self.api_key)}",
            status_code=status,
            retryable=status in _RETRYABLE_STATUS,
        )

    def available(self) -> bool:
        """Token-free key/reachability probe (never spends model tokens)."""
        if not self.api_key:
            return False
        client, owned = self._client()
        try:
            response = client.get(
                f"{self.api_base}/key",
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
