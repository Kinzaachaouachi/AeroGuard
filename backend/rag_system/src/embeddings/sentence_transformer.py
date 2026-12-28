"""Optional local sentence-transformers embedding provider.

Only used when explicitly configured. The model is loaded lazily and is never a
requirement for tests or the default deployment (local hardware is limited).
"""
from __future__ import annotations

from ..exceptions import ProviderUnavailableError
from .base import EmbeddingProvider


class SentenceTransformerEmbedding(EmbeddingProvider):
    def __init__(self, *, model: str, dim: int = 384) -> None:
        if not model:
            raise ProviderUnavailableError("embedding_local_model is required")
        self.model_name = model
        self.name = f"sentence_transformer:{model}"
        self._model = None
        self.dim = dim

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ProviderUnavailableError(
                "sentence-transformers is not installed"
            ) from exc
        self._model = SentenceTransformer(self.model_name)
        resolved = self._model.get_sentence_embedding_dimension()
        if resolved:
            self.dim = int(resolved)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return [vector.tolist() for vector in vectors]
