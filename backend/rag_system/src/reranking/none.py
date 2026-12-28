"""No-op reranker (reranking disabled for benchmarking)."""
from __future__ import annotations

from .base import Reranker, RerankCandidate


class NoneReranker(Reranker):
    name = "none"

    def rerank(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        return [0.0 for _ in candidates]
