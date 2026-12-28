"""Internal retrieval candidate representation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentRecord:
    id: int
    filename: str
    title: str | None = None
    source_path: str | None = None
    year: int | None = None
    authors: list[str] | None = None
    doc_type: str | None = None
    domain: str | None = None
    subdomain: str | None = None
    methodology: str | None = None
    geometry: str | None = None
    flow_regime: str | None = None
    solver: str | None = None
    validation_type: str | None = None
    reynolds_min: float | None = None
    reynolds_max: float | None = None
    mach_min: float | None = None
    mach_max: float | None = None
    needs_ocr: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    id: int
    document_id: int
    text: str
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    parent_id: int | None = None
    section_id: int | None = None
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    chunk_id: int
    document_id: int
    text: str
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    parent_id: int | None = None
    section_id: int | None = None
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    lexical_score: float | None = None
    dense_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0
    lexical_rank: int | None = None
    dense_rank: int | None = None
    fused_rank: int | None = None

    @classmethod
    def from_chunk(cls, chunk: ChunkRecord) -> "Candidate":
        return cls(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            text=chunk.text,
            heading=chunk.heading,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            parent_id=chunk.parent_id,
            section_id=chunk.section_id,
            token_count=chunk.token_count,
            metadata=dict(chunk.metadata or {}),
        )
