"""Citation construction with full provenance."""
from __future__ import annotations

from ..schemas.retrieval import Citation
from .candidates import Candidate
from .hierarchical import HierarchicalContextResolver


class CitationResolver:
    def resolve(
        self,
        candidates: list[Candidate],
        resolver: HierarchicalContextResolver,
    ) -> list[Citation]:
        citations: list[Citation] = []
        for index, candidate in enumerate(candidates, start=1):
            document = resolver.document(candidate)
            if document is None:
                continue
            citations.append(
                Citation(
                    citation_id=str(index),
                    document_id=document.id,
                    filename=document.filename,
                    title=document.title,
                    page_start=candidate.page_start or 0,
                    page_end=candidate.page_end or candidate.page_start or 0,
                    heading=candidate.heading,
                    chunk_id=candidate.chunk_id,
                    quote=candidate.text,
                    source_path=document.source_path,
                )
            )
        return citations
