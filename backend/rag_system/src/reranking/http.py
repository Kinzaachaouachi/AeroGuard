"""HTTP reranker adapter for Cohere/Jina/self-hosted rerank endpoints."""
from __future__ import annotations

import httpx

from ..exceptions import ProviderUnavailableError
from .base import Reranker, RerankCandidate


class HttpReranker(Reranker):
    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str = "",
        timeout: float = 30.0,
    ) -> None:
        if not api_base:
            raise ProviderUnavailableError("reranker_api_base is required for http reranker")
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.name = f"http:{model}"

    def rerank(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        if not candidates:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [candidate.text for candidate in candidates],
            "top_n": len(candidates),
        }
        try:
            response = httpx.post(
                f"{self.api_base}/rerank", headers=headers, json=payload, timeout=self.timeout
            )
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"rerank request failed: {exc}") from exc
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                f"rerank provider error {response.status_code}: {response.text[:300]}"
            )
        data = response.json()
        results = data.get("results") or data.get("data") or []
        scores = [0.0] * len(candidates)
        for item in results:
            index = item.get("index")
            score = item.get("relevance_score", item.get("score", 0.0))
            if isinstance(index, int) and 0 <= index < len(scores):
                scores[index] = float(score)
        return scores
