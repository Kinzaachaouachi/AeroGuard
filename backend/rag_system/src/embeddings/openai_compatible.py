"""OpenAI-compatible embedding provider (cloud or self-hosted)."""
from __future__ import annotations

import httpx

from ..exceptions import ProviderUnavailableError
from .base import EmbeddingProvider


class OpenAICompatibleEmbedding(EmbeddingProvider):
    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str = "",
        dim: int = 1536,
        timeout: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        if not api_base:
            raise ProviderUnavailableError("embedding_api_base is required for openai provider")
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.dim = dim
        self.timeout = timeout
        self.batch_size = max(1, batch_size)
        self.name = f"openai:{model}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        response = client.post(
            f"{self.api_base}/embeddings",
            headers=self._headers(),
            json={"model": self.model, "input": batch},
        )
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                f"embedding provider error {response.status_code}: {response.text[:300]}"
            )
        payload = response.json()
        data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        vectors = [item["embedding"] for item in data]
        if len(vectors) != len(batch):
            raise ProviderUnavailableError("embedding provider returned wrong vector count")
        if vectors and len(vectors[0]) != self.dim:
            self.dim = len(vectors[0])
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            with httpx.Client(timeout=self.timeout) as client:
                for start in range(0, len(texts), self.batch_size):
                    batch = texts[start : start + self.batch_size]
                    vectors.extend(self._embed_batch(client, batch))
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"embedding request failed: {exc}") from exc
        return vectors
