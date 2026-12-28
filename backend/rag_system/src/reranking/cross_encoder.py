"""Optional local cross-encoder reranker.

Only used when explicitly configured. Local hardware is limited, so this is not
assumed to be feasible by default and is never required for tests.
"""
from __future__ import annotations

from ..exceptions import ProviderUnavailableError
from .base import Reranker, RerankCandidate


class CrossEncoderReranker(Reranker):
    def __init__(self, *, model: str) -> None:
        if not model:
            raise ProviderUnavailableError("reranker_model is required for cross encoder")
        self.model_name = model
        self.name = f"cross_encoder:{model}"
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ProviderUnavailableError("sentence-transformers is not installed") from exc
        self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        if not candidates:
            return []
        model = self._load()
        pairs = [(query, candidate.text) for candidate in candidates]
        scores = model.predict(pairs)
        return [float(score) for score in scores]
