from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..config import Settings
from .providers import (
    HTTPJSONProvider,
    LLMConfigurationError,
    LLMProvider,
    LLMProviderError,
    MockLLMProvider,
)


def create_llm_provider(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider.strip().lower()
    if provider in {"mock", "none"}:
        return MockLLMProvider()
    if provider == "ollama":
        model = (settings.llm_model or "llama3.1").strip()
        if not model:
            raise LLMConfigurationError("LLM_MODEL must not be empty for Ollama.")
        return HTTPJSONProvider(
            settings.llm_base_url or "http://localhost:11434",
            model,
            protocol="ollama",
            provider_name="ollama",
        )
    if provider == "groq":
        api_key = (settings.groq_api_key or "").strip()
        if not api_key:
            raise LLMConfigurationError("GROQ_API_KEY is required when LLM_PROVIDER is groq.")
        model = (settings.groq_model or "openai/gpt-oss-120b").strip()
        if not model:
            raise LLMConfigurationError("GROQ_MODEL must not be empty for Groq.")
        return HTTPJSONProvider(
            settings.groq_base_url or "https://api.groq.com/openai/v1",
            model,
            api_key,
            protocol="openai-compatible",
            provider_name="groq",
        )
    if provider in {"openrouter", "openai", "openai-compatible", "nvidia"}:
        is_nvidia = provider == "nvidia"
        api_key = (settings.llm_api_key or "").strip()
        if not is_nvidia and not api_key:
            raise LLMConfigurationError("LLM_API_KEY is required when LLM_PROVIDER is OpenRouter or OpenAI-compatible.")
        if is_nvidia and not api_key:
            raise LLMConfigurationError("LLM_API_KEY is required when LLM_PROVIDER is nvidia.")
        model = (settings.llm_model or ("" if is_nvidia else None)).strip() if settings.llm_model else ""
        if not is_nvidia and not model:
            raise LLMConfigurationError("LLM_MODEL is required when LLM_PROVIDER is OpenRouter or OpenAI-compatible.")
        if is_nvidia and not model:
            raise LLMConfigurationError("LLM_MODEL is required when LLM_PROVIDER is nvidia.")
        return HTTPJSONProvider(
            settings.llm_base_url or (
                "https://integrate.api.nvidia.com/v1/chat/completions" if is_nvidia
                else "https://openrouter.ai/api/v1" if provider == "openrouter"
                else "https://api.openai.com/v1/chat/completions"
            ),
            model,
            api_key,
            protocol="openai-compatible",
            provider_name="nvidia" if is_nvidia else provider,
        )
    raise LLMConfigurationError(
        "Unsupported LLM_PROVIDER '" + provider + "'. Choose 'nvidia', 'groq', 'ollama', "
        "'openrouter', or 'openai-compatible' (or 'mock' for tests)."
    )


def create_llm_provider_with_fallback(settings: Settings) -> LLMProvider:
    """Create an ordered LLM provider chain.

    For NVIDIA NIM (or Groq) primaries the order is NVIDIA -> Groq -> Ollama:
    Groq is included only when GROQ_API_KEY is configured; Ollama is the
    final local fallback. Never silently falls back to mock; mock is only
    used when explicitly requested via LLM_PROVIDER=mock.
    """
    primary_name = settings.llm_provider.strip().lower()
    primary = create_llm_provider(settings)

    if primary_name in {"mock", "none", "openrouter"}:
        return primary

    chain: list[LLMProvider] = [primary]

    if primary_name in {"nvidia", "groq"}:
        if primary_name != "groq":
            try:
                chain.append(create_llm_provider(Settings(
                    llm_provider="groq",
                    groq_api_key=settings.groq_api_key,
                    groq_model=settings.groq_model,
                    groq_base_url=settings.groq_base_url,
                )))
            except (LLMConfigurationError, ValueError):
                # No Groq credentials; skip directly to the Ollama fallback.
                pass
        try:
            chain.append(create_llm_provider(Settings(
                llm_provider="ollama",
                llm_model=settings.llm_fallback_model or "llama3.1:8b",
                llm_base_url=settings.llm_fallback_base_url or "http://localhost:11434",
            )))
        except (LLMConfigurationError, ValueError):
            pass
        if len(chain) == 1:
            return primary
        return FallbackLLMProvider(chain[0], chain[1], *chain[2:])

    # Ollama is the primary provider. Attempt OpenRouter as fallback only when
    # an API key and model are explicitly configured.
    openrouter_settings = Settings(
        llm_provider="openrouter",
        llm_model=settings.llm_fallback_model or "openai/gpt-4o-mini",
        llm_base_url=settings.llm_fallback_base_url or "https://openrouter.ai/api/v1",
        llm_api_key=settings.llm_api_key,
    )
    try:
        fallback = create_llm_provider(openrouter_settings)
    except (LLMConfigurationError, ValueError):
        return primary
    return FallbackLLMProvider(primary, fallback)


class FallbackLLMProvider(LLMProvider):
    """Wraps an ordered chain of providers with fallback on provider errors.

    Providers are attempted in order. On the first usable structured response,
    ``last_provider_info`` records which provider handled the request. If all
    providers fail, the collected errors are raised together.
    """

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider,
        *additional_fallbacks: LLMProvider,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.providers: list[LLMProvider] = [primary, fallback, *additional_fallbacks]
        self.last_provider_info: dict[str, Any] | None = None

    def complete_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        errors: list[str] = []
        for index, provider in enumerate(self.providers):
            try:
                result = (
                    provider.complete_structured(prompt, schema, images=images)
                    if images else provider.complete_structured(prompt, schema)
                )
            except LLMProviderError as exc:
                errors.append(str(exc))
                continue
            info = getattr(provider, "last_provider_info", None) or {}
            self.last_provider_info = {
                "provider": info.get("provider", getattr(provider, "name", "unknown")),
                "model": info.get("model", getattr(provider, "model", "unknown")),
                "fallback_used": index > 0,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            return result

        primary_info = getattr(self.primary, "last_provider_info", None) or {}
        self.last_provider_info = {
            "provider": "none",
            "model": primary_info.get("model", getattr(self.primary, "model", "unknown")),
            "fallback_used": False,
            "error": "both_providers_failed" if len(self.providers) == 2 else "all_providers_failed",
            "attempts": len(self.providers),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        raise LLMProviderError("All configured LLM providers failed: " + "; ".join(errors))
