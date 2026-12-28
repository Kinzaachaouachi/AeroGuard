"""Embedding provider factory with graceful offline fallback."""
from __future__ import annotations

from functools import lru_cache

from ..config import get_settings
from ..logging import get_logger
from .base import EmbeddingProvider
from .hashing import HashingEmbedding

logger = get_logger(__name__)


def _build() -> EmbeddingProvider:
    settings = get_settings()
    provider = (settings.embedding_provider or "hashing").lower()
    try:
        if provider in {"hashing", "default", "offline"}:
            return HashingEmbedding(dim=settings.embedding_dim)
        if provider in {"openai", "openai_compatible", "cloud"}:
            from .openai_compatible import OpenAICompatibleEmbedding

            return OpenAICompatibleEmbedding(
                model=settings.embedding_model,
                api_base=settings.embedding_api_base,
                api_key=settings.embedding_api_key,
                dim=settings.embedding_dim,
                timeout=settings.embedding_timeout,
                batch_size=settings.embedding_batch_size,
            )
        if provider == "ollama":
            from .ollama import OllamaEmbedding

            return OllamaEmbedding(
                model=settings.embedding_model,
                api_base=settings.embedding_api_base or "http://localhost:11434",
                dim=settings.embedding_dim,
                timeout=settings.embedding_timeout,
                batch_size=settings.embedding_batch_size,
            )
        if provider in {"sentence_transformer", "st", "local"}:
            from .sentence_transformer import SentenceTransformerEmbedding

            return SentenceTransformerEmbedding(
                model=settings.embedding_local_model or settings.embedding_model,
                dim=settings.embedding_dim,
            )
        logger.warning("unknown embedding provider %r; using hashing", provider)
    except Exception as exc:
        logger.warning("embedding provider %r unavailable (%s); using hashing", provider, exc)
    return HashingEmbedding(dim=settings.embedding_dim)


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    return _build()


def reset_embedding_provider() -> None:
    get_embedding_provider.cache_clear()
