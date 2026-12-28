"""Embedding provider interface."""
from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one L2-normalised vector per input text."""

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed([text])
        if not vectors:
            raise RuntimeError("embedding provider returned no vectors")
        return vectors[0]
