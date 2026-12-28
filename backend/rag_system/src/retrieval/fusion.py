"""Reciprocal Rank Fusion of lexical and dense rankings."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FusedHit:
    chunk_id: int
    score: float
    lexical_score: float | None = None
    dense_score: float | None = None
    lexical_rank: int | None = None
    dense_rank: int | None = None
    contributions: dict = field(default_factory=dict)


def merge_variant_hits(
    hit_lists: list[list[tuple[int, float]]],
) -> dict[int, float]:
    """Merge hits from several query variants, keeping the best score per chunk."""
    merged: dict[int, float] = {}
    for hits in hit_lists:
        for chunk_id, score in hits:
            if chunk_id not in merged or score > merged[chunk_id]:
                merged[chunk_id] = score
    return merged


def reciprocal_rank_fusion(
    lexical: list[tuple[int, float]],
    dense: list[tuple[int, float]],
    *,
    k: int = 60,
    lexical_weight: float = 1.0,
    dense_weight: float = 1.0,
    top_k: int | None = None,
) -> list[FusedHit]:
    fused: dict[int, FusedHit] = {}

    for rank, (chunk_id, score) in enumerate(lexical, start=1):
        hit = fused.setdefault(chunk_id, FusedHit(chunk_id=chunk_id, score=0.0))
        hit.lexical_score = score
        hit.lexical_rank = rank
        contribution = lexical_weight / (k + rank)
        hit.score += contribution
        hit.contributions["lexical"] = contribution

    for rank, (chunk_id, score) in enumerate(dense, start=1):
        hit = fused.setdefault(chunk_id, FusedHit(chunk_id=chunk_id, score=0.0))
        hit.dense_score = score
        hit.dense_rank = rank
        contribution = dense_weight / (k + rank)
        hit.score += contribution
        hit.contributions["dense"] = contribution

    ranked = sorted(fused.values(), key=lambda hit: (-hit.score, hit.chunk_id))
    if top_k is not None:
        ranked = ranked[:top_k]
    return ranked
