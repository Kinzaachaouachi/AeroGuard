"""Deterministic lexical reranker.

A cross-encoder substitute that scores query/passage pairs using term coverage,
term frequency, heading matches, phrase matches, acronym/identifier matches and
numeric-constraint agreement. Deterministic and fully offline.
"""
from __future__ import annotations

import math
import re

from ..embeddings.hashing import tokenize
from .base import Reranker, RerankCandidate

_STOPWORDS = {
    "a", "an", "the", "of", "for", "to", "in", "on", "and", "or", "is", "are",
    "was", "were", "be", "been", "with", "by", "as", "at", "from", "that", "this",
    "what", "which", "how", "does", "do", "can", "could", "would", "should",
    "used", "using", "use", "between", "into", "their", "its", "it", "we",
}
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in _STOPWORDS and len(token) > 1]


class LexicalReranker(Reranker):
    name = "lexical"

    def _score_one(self, query_tokens: list[str], query_numbers: set[str], candidate: RerankCandidate) -> float:
        text = candidate.text or ""
        heading = candidate.heading or ""
        doc_tokens = _content_tokens(text)
        heading_tokens = set(_content_tokens(heading))
        if not doc_tokens:
            return 0.0
        counts: dict[str, int] = {}
        for token in doc_tokens:
            counts[token] = counts.get(token, 0) + 1

        score = 0.0
        matched = 0
        for token in query_tokens:
            tf = counts.get(token, 0)
            if tf:
                matched += 1
                score += 1.0 + math.log(tf)
                if token in heading_tokens:
                    score += 0.5
                if token.isupper() or any(ch.isdigit() for ch in token):
                    score += 0.75
        if not matched:
            return 0.0

        coverage = matched / len(query_tokens)
        score *= 0.5 + coverage
        score /= math.sqrt(1.0 + len(doc_tokens) / 250.0)

        if query_numbers:
            doc_numbers = set(_NUMBER_RE.findall(text))
            overlap = len(query_numbers & doc_numbers)
            score += overlap * 1.5

        phrase = " ".join(query_tokens)
        if len(query_tokens) > 1 and phrase in " ".join(tokenize(text)):
            score += 2.0

        return score

    def rerank(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        query_tokens = _content_tokens(query)
        if not query_tokens:
            return [0.0 for _ in candidates]
        query_numbers = set(_NUMBER_RE.findall(query))
        raw = [self._score_one(query_tokens, query_numbers, candidate) for candidate in candidates]
        peak = max(raw) if raw else 0.0
        if peak <= 0:
            return raw
        return [value / peak for value in raw]
