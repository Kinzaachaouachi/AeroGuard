"""Near-duplicate removal and source diversity control."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..text_utils import tokenize
from .candidates import Candidate

_SHINGLE_SIZE = 5


def _shingles(text: str) -> set[str]:
    tokens = tokenize(text, remove_stopwords=False)
    if len(tokens) <= _SHINGLE_SIZE:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + _SHINGLE_SIZE]) for i in range(len(tokens) - _SHINGLE_SIZE + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def _similarity(a: str, b: str) -> float:
    """Similarity that stays robust for very short texts.

    Shingle Jaccard is the primary signal. For short texts (too short to form a
    useful shingle set) we additionally use token containment, because a short
    passage that is fully contained in another is a near-duplicate of it.
    """
    shingle_score = _jaccard(_shingles(a), _shingles(b))
    tokens_a = set(tokenize(a, remove_stopwords=False))
    tokens_b = set(tokenize(b, remove_stopwords=False))
    if len(tokens_a) <= _SHINGLE_SIZE or len(tokens_b) <= _SHINGLE_SIZE:
        if tokens_a and tokens_b:
            containment = len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))
            return max(shingle_score, containment)
    return shingle_score


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass
class DedupResult:
    candidates: list[Candidate]
    duplicates_removed: int = 0
    diversity_limited: int = 0


class EvidenceDeduplicator:
    def __init__(self, threshold: float = 0.9, max_per_document: int = 5, enabled: bool = True) -> None:
        self.threshold = threshold
        self.max_per_document = max_per_document
        self.enabled = enabled

    def deduplicate(self, candidates: list[Candidate], *, top_k: int) -> DedupResult:
        ordered = sorted(candidates, key=lambda c: (-c.final_score, c.chunk_id))
        if not self.enabled:
            return DedupResult(candidates=ordered[:top_k])

        selected: list[Candidate] = []
        overflow: list[Candidate] = []
        kept_text_list: list[str] = []
        kept_texts: set[str] = set()
        per_doc: dict[int, int] = {}
        duplicates = 0

        for candidate in ordered:
            normalized = _normalized(candidate.text)
            if normalized in kept_texts:
                duplicates += 1
                continue
            if any(_similarity(candidate.text, other) >= self.threshold for other in kept_text_list):
                duplicates += 1
                continue
            count = per_doc.get(candidate.document_id, 0)
            if count >= self.max_per_document:
                overflow.append(candidate)
                continue
            selected.append(candidate)
            kept_text_list.append(candidate.text)
            kept_texts.add(normalized)
            per_doc[candidate.document_id] = count + 1
            if len(selected) >= top_k:
                break

        diversity_limited = len(overflow)
        if len(selected) < top_k:
            for candidate in overflow:
                # The per-document cap is a hard limit: never exceed it to fill.
                if per_doc.get(candidate.document_id, 0) >= self.max_per_document:
                    continue
                normalized = _normalized(candidate.text)
                if normalized in kept_texts:
                    duplicates += 1
                    continue
                if any(_similarity(candidate.text, other) >= self.threshold for other in kept_text_list):
                    duplicates += 1
                    continue
                selected.append(candidate)
                kept_text_list.append(candidate.text)
                kept_texts.add(normalized)
                per_doc[candidate.document_id] = per_doc.get(candidate.document_id, 0) + 1
                if len(selected) >= top_k:
                    break

        selected.sort(key=lambda c: (-c.final_score, c.chunk_id))
        return DedupResult(
            candidates=selected,
            duplicates_removed=duplicates,
            diversity_limited=diversity_limited,
        )
