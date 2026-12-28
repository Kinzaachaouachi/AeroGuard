"""Reranker interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class RerankCandidate:
    chunk_id: int
    text: str
    heading: str | None = None
    lexical_score: float | None = None
    dense_score: float | None = None
    fused_score: float | None = None
    metadata: dict = field(default_factory=dict)


class Reranker(ABC):
    name: str

    @abstractmethod
    def rerank(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        """Return one score per candidate, aligned by index."""
