"""Reranking stage wrapper with graceful degradation."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..exceptions import ProviderUnavailableError
from ..logging_config import get_logger
from ..reranking import RerankCandidate, Reranker, get_reranker
from .candidates import Candidate

logger = get_logger(__name__)


@dataclass
class RerankOutcome:
    scores: dict[int, float] = field(default_factory=dict)
    applied: bool = False
    model: str | None = None
    warning: str | None = None
    latency_ms: float = 0.0


class RetrievalReranker:
    def __init__(self, reranker: Reranker | None = None) -> None:
        self._reranker = reranker

    def _get(self) -> Reranker:
        if self._reranker is None:
            self._reranker = get_reranker()
        return self._reranker

    def rerank(
        self,
        query: str,
        candidates: list[Candidate],
        *,
        top_n: int,
    ) -> RerankOutcome:
        if not candidates:
            return RerankOutcome()
        reranker = self._get()
        if reranker.name in {"none", "off", "disabled"}:
            return RerankOutcome(model=reranker.name)
        subset = candidates[:top_n]
        payload = [
            RerankCandidate(
                chunk_id=candidate.chunk_id,
                text=candidate.text,
                heading=candidate.heading,
                lexical_score=candidate.lexical_score,
                dense_score=candidate.dense_score,
                fused_score=candidate.fused_score,
                metadata=candidate.metadata,
            )
            for candidate in subset
        ]
        try:
            scores = reranker.rerank(query, payload)
        except ProviderUnavailableError as exc:
            logger.warning("reranker unavailable: %s", exc)
            return RerankOutcome(model=reranker.name, warning=str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("reranking failed: %s", exc)
            return RerankOutcome(model=reranker.name, warning=f"reranking failed: {exc}")
        if len(scores) != len(subset):
            return RerankOutcome(
                model=reranker.name, warning="reranker returned unexpected score count"
            )
        return RerankOutcome(
            scores={c.chunk_id: float(s) for c, s in zip(subset, scores)},
            applied=True,
            model=reranker.name,
        )
