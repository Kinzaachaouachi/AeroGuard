"""Semantic verification provider factory (EVAL-04T).

Provider selection is explicit and configuration-driven. An unavailable or
misconfigured provider yields an :class:`UnavailableProvider`, never a silent
cross-provider substitution.
"""
from __future__ import annotations

from typing import Any

from src.retrieval.evidence_verification import VerificationFailure

from .base import (
    SemanticProvider,
    SemanticProviderResponse,
    SemanticRequest,
    UnavailableProvider,
    VerificationProviderError,
)

__all__ = [
    "SemanticProvider",
    "SemanticProviderResponse",
    "SemanticRequest",
    "UnavailableProvider",
    "VerificationProviderError",
    "build_semantic_provider",
    "provider_from_settings",
]

def build_semantic_provider(
    *,
    provider: str | None,
    model: str | None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 45.0,
    max_tokens: int = 900,
) -> SemanticProvider:
    """Build a provider from explicit configuration values."""
    name = (provider or "none").strip().lower()
    model = (model or "").strip() or None

    if name in {"none", "", "off", "disabled"}:
        return UnavailableProvider(
            model=model or "",
            timeout=timeout,
            failure=VerificationFailure.NO_PROVIDER,
            reason="no semantic verification provider configured",
        )

    if name in {"openrouter", "open-router", "or"}:
        if not model:
            return UnavailableProvider(
                model="",
                timeout=timeout,
                failure=VerificationFailure.MODEL_UNAVAILABLE,
                reason="OpenRouter model is not configured (AEROGUARD_LLM_MODEL).",
                provider_name="openrouter",
            )
        if not api_key:
            return UnavailableProvider(
                model=model,
                timeout=timeout,
                failure=VerificationFailure.AUTH_FAILURE,
                reason="OpenRouter API key is not configured (AEROGUARD_LLM_API_KEY).",
                provider_name="openrouter",
            )
        from .openrouter import OpenRouterProvider

        return OpenRouterProvider(
            model=model,
            api_key=api_key,
            api_base=base_url,
            timeout=timeout,
            max_tokens=max_tokens,
        )

    if name == "ollama":
        if not model:
            return UnavailableProvider(
                model="",
                timeout=timeout,
                failure=VerificationFailure.MODEL_UNAVAILABLE,
                reason="Ollama model is not configured (AEROGUARD_LLM_MODEL).",
                provider_name="ollama",
            )
        from .ollama import OllamaProvider

        return OllamaProvider(
            model=model,
            api_base=base_url,
            timeout=timeout,
            max_tokens=max_tokens,
        )

    if name == "nvidia":
        if not model:
            return UnavailableProvider(
                model="",
                timeout=timeout,
                failure=VerificationFailure.MODEL_UNAVAILABLE,
                reason="NVIDIA model is not configured (AEROGUARD_LLM_MODEL).",
                provider_name="nvidia",
            )
        if not api_key:
            return UnavailableProvider(
                model=model,
                timeout=timeout,
                failure=VerificationFailure.AUTH_FAILURE,
                reason="NVIDIA API key is not configured (AEROGUARD_LLM_API_KEY).",
                provider_name="nvidia",
            )
        from .nvidia import NvidiaProvider

        return NvidiaProvider(
            model=model,
            api_key=api_key,
            api_base=base_url,
            timeout=timeout,
            max_tokens=max_tokens,
        )

    return UnavailableProvider(
        model=model or "",
        timeout=timeout,
        failure=VerificationFailure.NO_PROVIDER,
        reason=f"unknown semantic verification provider {provider!r}",
        provider_name=name,
    )


def provider_from_settings(settings: Any) -> SemanticProvider:
    """Build the configured provider from application settings.

    Uses the unified LLM configuration (``AEROGUARD_LLM_*``). Both evidence
    verification and answer generation share this provider; operation-level
    toggles control whether each is enabled.
    """
    return build_semantic_provider(
        provider=getattr(settings, "llm_provider", "none"),
        model=getattr(settings, "llm_model", None),
        base_url=getattr(settings, "llm_base_url", None),
        api_key=getattr(settings, "llm_api_key", None),
        timeout=float(getattr(settings, "llm_timeout", 60.0) or 60.0),
        max_tokens=int(getattr(settings, "llm_max_tokens", 1200) or 1200),
    )
