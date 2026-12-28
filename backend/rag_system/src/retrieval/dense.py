"""Dense semantic retrieval using persisted embeddings."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..embeddings import EmbeddingProvider
from ..exceptions import ProviderUnavailableError
from ..vector_utils import cosine_similarity_matrix, embed_query
from .repository import IndexSnapshot


@dataclass
class DenseHit:
    chunk_id: int
    score: float


class DenseRetriever:
    def __init__(self, snapshot: IndexSnapshot, embedder: EmbeddingProvider) -> None:
        self.snapshot = snapshot
        self.embedder = embedder

    def available(self) -> bool:
        return self.snapshot.dense_available

    def search(
        self,
        query_text: str,
        *,
        top_k: int,
        allowed_document_ids: set[int] | None = None,
    ) -> list[DenseHit]:
        if not self.snapshot.dense_available or self.snapshot.embedding_matrix is None:
            return []
        try:
            query_vector = embed_query(self.embedder, query_text)
        except ProviderUnavailableError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise ProviderUnavailableError(f"query embedding failed: {exc}") from exc

        matrix = self.snapshot.embedding_matrix
        if query_vector.shape[0] != matrix.shape[1]:
            return []
        sims = cosine_similarity_matrix(query_vector, matrix)

        order = np.argsort(-sims)
        hits: list[DenseHit] = []
        for index in order:
            chunk_id = self.snapshot.embedding_chunk_ids[int(index)]
            if allowed_document_ids is not None:
                chunk = self.snapshot.children.get(chunk_id)
                if chunk is None or chunk.document_id not in allowed_document_ids:
                    continue
            hits.append(DenseHit(chunk_id=chunk_id, score=float(sims[int(index)])))
            if len(hits) >= top_k:
                break
        return hits
