"""In-memory index snapshot loaded from the database.

The corpus is small enough that an exact numpy cosine search and an in-memory
BM25 index are both fast and fully deterministic. Snapshots are cached and
invalidated when document/chunk/embedding counts change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock

import numpy as np
from sqlalchemy import func, select

from ..config import Settings, get_settings
from ..db import Database
from ..logging_config import get_logger
from ..models import Chunk, ChunkEmbedding, Document
from ..vector_utils import deserialize_vector
from .candidates import ChunkRecord, DocumentRecord

logger = get_logger(__name__)


@dataclass
class IndexSnapshot:
    documents: dict[int, DocumentRecord] = field(default_factory=dict)
    children: dict[int, ChunkRecord] = field(default_factory=dict)
    parents: dict[int, ChunkRecord] = field(default_factory=dict)
    embedding_chunk_ids: list[int] = field(default_factory=list)
    embedding_matrix: np.ndarray | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None
    signature: tuple = ()
    warnings: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.children

    @property
    def dense_available(self) -> bool:
        return (
            self.embedding_matrix is not None
            and self.embedding_matrix.size > 0
            and len(self.embedding_chunk_ids) == self.embedding_matrix.shape[0]
        )

    def parent_text(self, parent_id: int | None) -> str | None:
        if parent_id is None:
            return None
        parent = self.parents.get(parent_id)
        return parent.text if parent else None


_CACHE: dict[str, IndexSnapshot] = {}
_LOCK = Lock()


def _row_to_document(row: Document) -> DocumentRecord:
    return DocumentRecord(
        id=row.id,
        filename=row.filename,
        title=row.title,
        source_path=row.source_path,
        year=row.year,
        authors=row.authors,
        doc_type=row.doc_type,
        domain=row.domain,
        subdomain=row.subdomain,
        methodology=row.methodology,
        geometry=row.geometry,
        flow_regime=row.flow_regime,
        solver=row.solver,
        validation_type=row.validation_type,
        reynolds_min=row.reynolds_min,
        reynolds_max=row.reynolds_max,
        mach_min=row.mach_min,
        mach_max=row.mach_max,
        needs_ocr=row.needs_ocr,
        metadata=dict(row.metadata_json or {}),
    )


def _row_to_chunk(row: Chunk) -> ChunkRecord:
    return ChunkRecord(
        id=row.id,
        document_id=row.document_id,
        text=row.text,
        heading=row.heading,
        page_start=row.page_start,
        page_end=row.page_end,
        parent_id=row.parent_id,
        section_id=row.section_id,
        token_count=row.token_count,
        metadata=dict(row.metadata_json or {}),
    )


class IndexRepository:
    def __init__(self, db: Database | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db = db or Database(self.settings)

    def _current_signature(self, session) -> tuple:
        docs = session.scalar(select(func.count(Document.id))) or 0
        chunks = session.scalar(select(func.count(Chunk.id))) or 0
        embeddings = session.scalar(select(func.count(ChunkEmbedding.id))) or 0
        return (docs, chunks, embeddings, self.settings.embedding_provider, self.settings.embedding_dim)

    def get_snapshot(self, embedding_model: str | None = None) -> IndexSnapshot:
        cache_key = self.settings.resolved_database_url
        with self.db.session() as session:
            signature = self._current_signature(session)
        with _LOCK:
            cached = _CACHE.get(cache_key)
            if cached is not None and cached.signature == signature:
                return cached

        snapshot = self._load(session_factory=self.db.session, signature=signature, embedding_model=embedding_model)
        with _LOCK:
            _CACHE[cache_key] = snapshot
        return snapshot

    def invalidate(self) -> None:
        with _LOCK:
            _CACHE.pop(self.settings.resolved_database_url, None)

    def _load(self, session_factory, signature: tuple, embedding_model: str | None) -> IndexSnapshot:
        snap = IndexSnapshot(signature=signature)
        with session_factory() as session:
            for row in session.scalars(select(Document)):
                snap.documents[row.id] = _row_to_document(row)
            for row in session.scalars(select(Chunk)):
                record = _row_to_chunk(row)
                if row.level == "child":
                    snap.children[row.id] = record
                else:
                    snap.parents[row.id] = record

            rows = list(
                session.execute(
                    select(
                        ChunkEmbedding.chunk_id,
                        ChunkEmbedding.model_name,
                        ChunkEmbedding.dim,
                        ChunkEmbedding.vector,
                    ).join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                    .where(Chunk.level == "child")
                )
            )

        if not rows:
            snap.warnings.append("no embeddings found; dense retrieval disabled")
            return snap

        models = {row.model_name for row in rows}
        chosen_model: str | None = None
        if embedding_model and embedding_model in models:
            chosen_model = embedding_model
        elif len(models) == 1:
            chosen_model = next(iter(models))
        else:
            # Prefer the model covering the most chunks when multiple exist.
            counts: dict[str, int] = {}
            for row in rows:
                counts[row.model_name] = counts.get(row.model_name, 0) + 1
            chosen_model = max(counts, key=counts.get)
            snap.warnings.append(
                f"multiple embedding models present; using {chosen_model!r}"
            )

        selected = [row for row in rows if row.model_name == chosen_model]
        if embedding_model and chosen_model != embedding_model:
            snap.warnings.append(
                f"stored embeddings use {chosen_model!r}, current provider is {embedding_model!r}"
            )
        dims = {row.dim for row in selected}
        if len(dims) != 1:
            snap.warnings.append("inconsistent embedding dimensions; dense retrieval disabled")
            return snap
        dim = next(iter(dims))
        matrix = np.empty((len(selected), dim), dtype=np.float32)
        ids: list[int] = []
        for index, row in enumerate(selected):
            matrix[index] = deserialize_vector(row.vector, row.dim)
            ids.append(row.chunk_id)
        snap.embedding_matrix = matrix
        snap.embedding_chunk_ids = ids
        snap.embedding_model = chosen_model
        snap.embedding_dim = dim
        return snap


def clear_index_cache() -> None:
    with _LOCK:
        _CACHE.clear()
