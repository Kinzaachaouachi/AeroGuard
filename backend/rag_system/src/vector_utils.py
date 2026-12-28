"""Vector serialization and similarity helpers."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .embeddings import EmbeddingProvider


def embed_to_matrix(embedder: EmbeddingProvider, texts: Sequence[str]) -> np.ndarray:
    """Embed texts with a provider and return an L2-normalised float32 matrix."""
    if not texts:
        return np.zeros((0, getattr(embedder, "dim", 0)), dtype=np.float32)
    vectors = embedder.embed(list(texts))
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def embed_query(embedder: EmbeddingProvider, text: str) -> np.ndarray:
    vector = np.asarray(embedder.embed_query(text), dtype=np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def serialize_vector(vector: np.ndarray) -> tuple[bytes, int, float]:
    vec = np.asarray(vector, dtype=np.float32)
    return vec.tobytes(), int(vec.shape[0]), float(np.linalg.norm(vec))


def deserialize_vector(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim).astype(np.float32)


def cosine_similarity_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)
    q = query.astype(np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0:
        return np.zeros((matrix.shape[0],), dtype=np.float32)
    sims = (matrix.astype(np.float32) @ q) / q_norm
    return np.clip(sims, -1.0, 1.0)
