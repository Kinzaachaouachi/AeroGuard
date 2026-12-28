"""Document / ingestion response schemas (aligned to the ORM models)."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    heading: str
    level: int
    page_start: int | None = None
    page_end: int | None = None
    ordinal: int


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    section_id: int | None = None
    parent_id: int | None = None
    level: str
    text: str
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    ordinal: int
    token_count: int


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    title: str | None = None
    source_type: str
    content_hash: str
    page_count: int
    year: int | None = None
    authors: list[str] | None = None
    keywords: list[str] | None = None
    doc_type: str | None = None
    domain: str | None = None
    subdomain: str | None = None
    methodology: str | None = None
    geometry: str | None = None
    reynolds_min: float | None = None
    reynolds_max: float | None = None
    mach_min: float | None = None
    mach_max: float | None = None
    flow_regime: str | None = None
    solver: str | None = None
    validation_type: str | None = None
    needs_ocr: bool = False
    text_chars: int = 0
    ingested_at: datetime


class DocumentListResponse(BaseModel):
    total: int
    items: list[DocumentOut]


class IngestionRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    documents_seen: int
    documents_added: int
    documents_updated: int
    documents_skipped: int
    documents_failed: int
    chunks_created: int
    embeddings_created: int
    error: str | None = None
    stats_json: dict | None = None


class IngestRequest(BaseModel):
    directory: str | None = None
    force: bool = False
    recursive: bool = True
