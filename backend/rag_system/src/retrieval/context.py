"""Context assembly with a hard token budget and preserved provenance."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..schemas.retrieval import Citation
from ..text_utils import estimate_tokens, truncate_words
from .candidates import Candidate
from .hierarchical import HierarchicalContextResolver


@dataclass
class ContextAssembly:
    context: str
    token_count: int
    included: list[Candidate] = field(default_factory=list)
    truncated: bool = False


class ContextAssembler:
    def __init__(self, token_budget: int, include_parent_text: bool = True) -> None:
        self.token_budget = token_budget
        self.include_parent_text = include_parent_text

    def _block(
        self, candidate: Candidate, resolver: HierarchicalContextResolver
    ) -> tuple[str, int, int]:
        """Return (body, page_start, page_end) keeping provenance truthful.

        When the richer parent text is used, the reported page range must follow
        the parent chunk rather than the child snippet it was retrieved from.
        """
        child = candidate.text
        page_start = candidate.page_start or 0
        page_end = candidate.page_end or page_start
        if not self.include_parent_text:
            return child, page_start, page_end
        parent = getattr(resolver, "parent_chunk", lambda _c: None)(candidate)
        if parent is None or not parent.text or parent.text.strip() == child.strip():
            return child, page_start, page_end
        # Prefer the richer parent context when it is not dramatically larger.
        if len(parent.text) <= max(len(child) * 2, 1400):
            return (
                parent.text,
                parent.page_start or page_start,
                parent.page_end or page_end,
            )
        return child, page_start, page_end

    def assemble(
        self,
        candidates: list[Candidate],
        citations: list[Citation],
        resolver: HierarchicalContextResolver,
    ) -> ContextAssembly:
        citations_by_chunk = {citation.chunk_id: citation for citation in citations}
        blocks: list[str] = []
        included: list[Candidate] = []
        used = 0
        truncated = False

        for candidate in candidates:
            citation = citations_by_chunk.get(candidate.chunk_id)
            if citation is None:
                continue
            marker = citation.citation_id
            document = resolver.document(candidate)
            filename = document.filename if document else "unknown"
            body, page_start, page_end = self._block(candidate, resolver)
            page = (
                f"{page_start}-{page_end}" if page_end and page_end != page_start else f"{page_start}"
            )
            heading = f" — {candidate.heading}" if candidate.heading else ""
            header = f"[{marker}] {filename} — p.{page}{heading}"
            block = f"{header}\n{body}"
            cost = estimate_tokens(block)

            if used + cost > self.token_budget:
                remaining = self.token_budget - used
                if remaining <= 20:
                    truncated = True
                    break
                allowed_words = max(10, int(remaining / 1.3))
                block = f"{header}\n{truncate_words(body, allowed_words)}"
                cost = estimate_tokens(block)
                truncated = True
                if used + cost > self.token_budget:
                    break
            blocks.append(block)
            included.append(candidate)
            used += cost
            if used >= self.token_budget:
                truncated = True
                break

        context = "\n\n".join(blocks)
        return ContextAssembly(
            context=context, token_count=used, included=included, truncated=truncated
        )
