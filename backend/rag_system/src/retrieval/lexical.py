"""Native BM25 lexical retrieval.

Exact technical terminology, acronyms and identifiers matter for engineering
queries, so a deterministic BM25 implementation is provided instead of relying
on a specific external search engine. It operates over the child chunks.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from ..text_utils import tokenize
from .candidates import ChunkRecord


@dataclass
class LexicalHit:
    chunk_id: int
    score: float


class BM25Index:
    def __init__(
        self,
        children: dict[int, ChunkRecord],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_len: dict[int, int] = {}
        self.doc_document: dict[int, int] = {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_norm_text: dict[int, str] = {}
        total_len = 0

        for chunk_id, chunk in children.items():
            heading_tokens = tokenize(chunk.heading or "", remove_stopwords=True)
            body_tokens = tokenize(chunk.text, remove_stopwords=True)
            tokens = heading_tokens + heading_tokens + body_tokens
            self.doc_len[chunk_id] = max(1, len(tokens))
            self.doc_document[chunk_id] = chunk.document_id
            total_len += self.doc_len[chunk_id]
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, tf in counts.items():
                self.postings[token].append((chunk_id, tf))
            self.doc_norm_text[chunk_id] = " ".join(tokens)

        self.num_docs = max(1, len(children))
        self.avg_doc_len = total_len / self.num_docs if self.doc_len else 1.0

    def _idf(self, df: int) -> float:
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query_tokens: list[str],
        *,
        top_k: int,
        allowed_document_ids: set[int] | None = None,
    ) -> list[LexicalHit]:
        if not query_tokens or not self.postings:
            return []
        unique_terms = list(dict.fromkeys(query_tokens))
        scores: dict[int, float] = defaultdict(float)
        for term in unique_terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self._idf(len(postings))
            for chunk_id, tf in postings:
                if allowed_document_ids is not None and self.doc_document.get(chunk_id) not in allowed_document_ids:
                    continue
                dl = self.doc_len[chunk_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_doc_len)
                scores[chunk_id] += idf * (tf * (self.k1 + 1.0)) / (denom + 1e-9)

        if not scores:
            return []

        # Exact phrase bonus where the query's consecutive tokens appear.
        phrase = " ".join(unique_terms)
        if len(unique_terms) > 1:
            for chunk_id in list(scores):
                if phrase in self.doc_norm_text.get(chunk_id, ""):
                    scores[chunk_id] += 1.5 * len(unique_terms)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [LexicalHit(chunk_id=cid, score=score) for cid, score in ranked[:top_k]]
