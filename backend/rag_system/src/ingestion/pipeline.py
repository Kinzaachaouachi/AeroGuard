"""End-to-end ingestion orchestration."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete, select

from ..config import Settings, get_settings
from ..db import Database
from ..embeddings import EmbeddingProvider, get_embedding_provider
from ..logging_config import get_logger
from ..vector_utils import embed_to_matrix, serialize_vector
from ..models import (
    Chunk,
    ChunkEmbedding,
    Document,
    IndexMeta,
    IngestionRun,
    Section,
)
from ..text_utils import normalize_whitespace, sha256_bytes, word_count
from .chunker import detect_sections, build_hierarchy
from .metadata import DocumentMetadata, extract_metadata, merge_metadata
from .pdf_extractor import extract_document, iter_document_files

logger = get_logger(__name__)


@dataclass
class IngestResult:
    documents_seen: int = 0
    documents_added: int = 0
    documents_updated: int = 0
    documents_skipped: int = 0
    documents_failed: int = 0
    chunks_created: int = 0
    embeddings_created: int = 0
    errors: list[dict] = field(default_factory=list)
    run_id: int | None = None

    def to_dict(self) -> dict:
        return {
            "documents_seen": self.documents_seen,
            "documents_added": self.documents_added,
            "documents_updated": self.documents_updated,
            "documents_skipped": self.documents_skipped,
            "documents_failed": self.documents_failed,
            "chunks_created": self.chunks_created,
            "embeddings_created": self.embeddings_created,
            "errors": self.errors,
            "run_id": self.run_id,
        }


def _hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _external_id(content_hash: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, content_hash))


class IngestionPipeline:
    def __init__(
        self,
        db: Database | None = None,
        settings: Settings | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or Database(self.settings)
        self.embedder = embedder

    def _embedder(self) -> EmbeddingProvider:
        if self.embedder is None:
            self.embedder = get_embedding_provider()
        return self.embedder

    def ingest_folders(
        self,
        folders: list[str | Path] | None = None,
        *,
        recursive: bool = True,
        force: bool = False,
        metadata_overrides: dict[str, dict] | None = None,
        allowed_filenames: set[str] | None = None,
    ) -> IngestResult:
        folders = folders or [str(p) for p in self.settings.corpus_dir_list]
        files: list[Path] = []
        for folder in folders:
            files.extend(iter_document_files(folder, recursive=recursive))
        if allowed_filenames is not None:
            files = [path for path in files if path.name in allowed_filenames]
        result = IngestResult()
        result.documents_seen = len(files)
        if not files:
            logger.warning("no documents found in configured corpus folders: %s", folders)
            return result

        run_id = self._start_run(", ".join(str(f) for f in folders))
        result.run_id = run_id
        try:
            for path in files:
                self._ingest_file_safe(path, result, force=force, overrides=metadata_overrides)
            self._finish_run(run_id, "completed", result)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("ingestion run failed")
            self._finish_run(run_id, "failed", result, error=str(exc))
            raise
        self._refresh_index_meta()
        return result

    def ingest_file(
        self,
        path: str | Path,
        *,
        force: bool = False,
        metadata_overrides: dict | None = None,
    ) -> IngestResult:
        result = IngestResult(documents_seen=1)
        run_id = self._start_run(str(path))
        result.run_id = run_id
        self._ingest_file_safe(
            Path(path), result, force=force, overrides={str(path): metadata_overrides} if metadata_overrides else None
        )
        self._finish_run(run_id, "completed", result)
        self._refresh_index_meta()
        return result

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _ingest_file_safe(
        self,
        path: Path,
        result: IngestResult,
        *,
        force: bool,
        overrides: dict[str, dict] | None,
    ) -> None:
        try:
            self._ingest_file(path, result, force=force, overrides=overrides)
        except Exception as exc:
            logger.exception("failed to ingest %s", path)
            result.documents_failed += 1
            result.errors.append({"file": str(path), "error": str(exc)})

    def _ingest_file(
        self,
        path: Path,
        result: IngestResult,
        *,
        force: bool,
        overrides: dict[str, dict] | None,
    ) -> None:
        content_hash = _hash_file(path)
        with self.db.session() as session:
            existing = session.scalar(
                select(Document).where(Document.content_hash == content_hash)
            )
            if existing and not force:
                result.documents_skipped += 1
                return
            if existing and force:
                session.execute(delete(Document).where(Document.id == existing.id))
                session.flush()
                result.documents_updated += 1

        extracted = extract_document(path, max_pages=self.settings.max_pdf_pages)
        meta = extract_metadata(extracted)
        override = None
        if overrides:
            override = overrides.get(str(path)) or overrides.get(path.name)
        if override:
            meta = merge_metadata(meta, override)

        sections = detect_sections(extracted.pages)
        drafts = build_hierarchy(
            extracted.pages,
            parent_words=self.settings.chunk_parent_words,
            child_words=self.settings.chunk_child_words,
            child_overlap=self.settings.chunk_child_overlap,
            min_words=self.settings.chunk_min_words,
        )

        with self.db.session() as session:
            document = Document(
                external_id=_external_id(content_hash),
                content_hash=content_hash,
                source_type="local_folder",
                source_path=str(path),
                filename=path.name,
                title=meta.title,
                authors=meta.authors,
                year=meta.year,
                doc_type=meta.doc_type,
                domain=meta.domain,
                subdomain=meta.subdomain,
                methodology=meta.methodology,
                geometry=meta.geometry,
                flow_regime=meta.flow_regime,
                solver=meta.solver,
                validation_type=meta.validation_type,
                reynolds_min=meta.reynolds_min,
                reynolds_max=meta.reynolds_max,
                mach_min=meta.mach_min,
                mach_max=meta.mach_max,
                keywords=meta.keywords,
                metadata_json={
                    **(meta.extra or {}),
                    "pdf_page_count": extracted.page_count,
                    "nonempty_pages": extracted.nonempty_pages,
                },
                page_count=extracted.page_count,
                text_chars=extracted.text_chars,
                needs_ocr=extracted.needs_ocr,
            )
            session.add(document)
            session.flush()

            section_ids: dict[int, int] = {}
            for section in sections:
                row = Section(
                    document_id=document.id,
                    ordinal=section.ordinal,
                    heading=section.heading,
                    level=section.level,
                    page_start=section.page_start,
                    page_end=section.page_end,
                )
                session.add(row)
                session.flush()
                section_ids[section.ordinal] = row.id

            # Insert parents first to obtain ids, then children.
            parent_rows: dict[int, Chunk] = {}
            parent_drafts = [d for d in drafts if d.level == "parent"]
            child_drafts = [d for d in drafts if d.level == "child"]
            for draft in parent_drafts:
                row = Chunk(
                    document_id=document.id,
                    section_id=section_ids.get(draft.section_ordinal),
                    level="parent",
                    ordinal=draft.ordinal,
                    text=draft.text,
                    content_hash=draft.content_hash,
                    token_count=word_count(draft.text),
                    char_count=len(draft.text),
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    heading=draft.heading,
                    metadata_json=draft.metadata,
                )
                session.add(row)
                session.flush()
                parent_rows[draft.ordinal] = row

            child_rows: list[Chunk] = []
            for draft in child_drafts:
                parent_index = draft.parent_index if draft.parent_index is not None else -1
                parent = parent_rows.get(parent_index)
                row = Chunk(
                    document_id=document.id,
                    section_id=section_ids.get(draft.section_ordinal),
                    parent_id=parent.id if parent else None,
                    level="child",
                    ordinal=draft.ordinal,
                    text=draft.text,
                    content_hash=draft.content_hash,
                    token_count=word_count(draft.text),
                    char_count=len(draft.text),
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    heading=draft.heading,
                    metadata_json=draft.metadata,
                )
                session.add(row)
                child_rows.append(row)
            session.flush()

            if child_rows:
                embedder = self._embedder()
                vectors = embed_to_matrix(embedder, [c.text for c in child_rows])
                for chunk, vector in zip(child_rows, vectors):
                    blob, dim, norm = serialize_vector(vector)
                    session.add(
                        ChunkEmbedding(
                            chunk_id=chunk.id,
                            model_name=embedder.name,
                            dim=dim,
                            vector=blob,
                            norm=norm,
                        )
                    )
                result.embeddings_created += len(child_rows)

            result.documents_added += 1
            result.chunks_created += len(parent_drafts) + len(child_drafts)

    def _start_run(self, source: str) -> int:
        with self.db.session() as session:
            run = IngestionRun(source=source, status="running")
            session.add(run)
            session.flush()
            return int(run.id)

    def _finish_run(
        self, run_id: int, status: str, result: IngestResult, error: str | None = None
    ) -> None:
        with self.db.session() as session:
            run = session.get(IngestionRun, run_id)
            if run is None:
                return
            run.status = status
            run.finished_at = datetime.now(timezone.utc)
            run.documents_seen = result.documents_seen
            run.documents_added = result.documents_added
            run.documents_updated = result.documents_updated
            run.documents_skipped = result.documents_skipped
            run.documents_failed = result.documents_failed
            run.chunks_created = result.chunks_created
            run.embeddings_created = result.embeddings_created
            run.error = error
            run.stats_json = result.to_dict()

    def _refresh_index_meta(self) -> None:
        from sqlalchemy import func

        with self.db.session() as session:
            doc_count = session.scalar(select(func.count(Document.id))) or 0
            chunk_count = session.scalar(select(func.count(Chunk.id))) or 0
            child_count = session.scalar(
                select(func.count(Chunk.id)).where(Chunk.level == "child")
            ) or 0
            embedding_count = session.scalar(select(func.count(ChunkEmbedding.id))) or 0
            values = {
                "documents": doc_count,
                "chunks": chunk_count,
                "child_chunks": child_count,
                "embeddings": embedding_count,
                "embedding_signature": self._embedder().name,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            for key, value in values.items():
                row = session.get(IndexMeta, key)
                if row is None:
                    session.add(IndexMeta(key=key, value={"value": value}))
                else:
                    row.value = {"value": value}
