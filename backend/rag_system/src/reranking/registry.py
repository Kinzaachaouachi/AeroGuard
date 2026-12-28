"""Reranker factory with graceful fallback."""
from __future__ import annotations

from functools import lru_cache

from ..config import get_settings
from ..logging import get_logger
from .base import Reranker
from .lexical import LexicalReranker
from .none import NoneReranker

logger = get_logger(__name__)


def _build() -> Reranker:
    settings = get_settings()
    provider = (settings.reranker_provider or "lexical").lower()
    try:
        if provider in {"none", "off", "disabled"}:
            return NoneReranker()
        if provider in {"lexical", "default", "offline"}:
            return LexicalReranker()
        if provider in {"http", "cohere", "jina", "openai"}:
            from .http import HttpReranker

            return HttpReranker(
                model=settings.reranker_model,
                api_base=settings.reranker_api_base,
                api_key=settings.reranker_api_key,
                timeout=settings.reranker_timeout,
            )
        if provider in {"cross_encoder", "cross-encoder", "local"}:
            from .cross_encoder import CrossEncoderReranker

            return CrossEncoderReranker(model=settings.reranker_model)
        logger.warning("unknown reranker provider %r; using lexical", provider)
    except Exception as exc:
        logger.warning("reranker provider %r unavailable (%s); using lexical", provider, exc)
    return LexicalReranker()


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return _build()


def reset_reranker() -> None:
    get_reranker.cache_clear()
