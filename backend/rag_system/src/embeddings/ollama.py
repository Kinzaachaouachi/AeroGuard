"""Ollama embedding provider (local inference)."""
from __future__ import annotations

import httpx

from ..exceptions import ProviderUnavailableError
from .base import EmbeddingProvider


class OllamaEmbedding(EmbeddingProvider):
    def __init__(
        self,
        *,
        model: str,
        api_base: str = "http://localhost:11434",
        dim: int = 768,
        timeout: float = 60.0,
        batch_size: int = 32,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.dim = dim
        self.timeout = timeout
        self.batch_size = max(1, batch_size)
        self.name = f"ollama:{model}"

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        response = client.post(
            f"{self.api_base}/api/embed", json={"model": self.model, "input": batch}
        )
        if response.status_code == 404:
            return [self._embed_one(client, text) for text in batch]
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                f"ollama embedding error {response.status_code}: {response.text[:300]}"
            )
        vectors = response.json().get("embeddings", [])
        if len(vectors) != len(batch):
            raise ProviderUnavailableError("ollama returned wrong vector count")
        if vectors and len(vectors[0]) != self.dim:
            self.dim = len(vectors[0])
        return vectors

    def _embed_one(self, client: httpx.Client, text: str) -> list[float]:
        response = client.post(
            f"{self.api_base}/api/embeddings", json={"model": self.model, "prompt": text}
        )
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                f"ollama embedding error {response.status_code}: {response.text[:300]}"
            )
        vector = response.json().get("embedding", [])
        if not vector:
            raise ProviderUnavailableError("ollama returned an empty embedding")
        if len(vector) != self.dim:
            self.dim = len(vector)
        return vector

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            with httpx.Client(timeout=self.timeout) as client:
                for start in range(0, len(texts), self.batch_size):
                    vectors.extend(self._embed_batch(client, texts[start : start + self.batch_size]))
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"ollama request failed: {exc}") from exc
        return vectors
