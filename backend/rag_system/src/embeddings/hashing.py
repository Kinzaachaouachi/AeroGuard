"""Deterministic hashing embedding.

This is the default, fully-offline embedding provider. It is a signed
feature-hashing bag-of-ngrams with sublinear term weighting and L2
normalisation. It is not a semantic model, but it is deterministic, fast, has no
external dependency, and keeps the system testable without downloading models.
Production deployments should configure a real embedding provider.
"""
from __future__ import annotations

import hashlib
import math
import re

from .base import EmbeddingProvider

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HashingEmbedding(EmbeddingProvider):
    def __init__(self, dim: int = 384, use_bigrams: bool = True) -> None:
        if dim <= 0:
            raise ValueError("embedding dim must be positive")
        self.dim = dim
        self.use_bigrams = use_bigrams
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        features = list(tokens)
        if self.use_bigrams:
            features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
        return features

    @staticmethod
    def _bucket(feature: str, dim: int) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        index = value % dim
        sign = 1.0 if (value >> 63) & 1 else -1.0
        return index, sign

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            counts: dict[str, int] = {}
            for feature in self._features(text):
                counts[feature] = counts.get(feature, 0) + 1
            vector = [0.0] * self.dim
            for feature, count in counts.items():
                index, sign = self._bucket(feature, self.dim)
                vector[index] += sign * (1.0 + math.log(count))
            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors
