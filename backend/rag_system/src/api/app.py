"""FastAPI application exposing the retrieval service.

The API is intentionally thin: it validates requests, delegates to
:class:`RetrievalService`, and serialises responses. It never re-implements
retrieval logic and never depends on Research Hub.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import func, select
from sqlalchemy.engine import make_url

from ..config import Settings, get_settings
from ..db import Database
from ..ingestion import IngestionPipeline
from ..logging_config import configure_logging, get_logger
from ..models import Chunk, Document, IngestionRun, RetrievalLog, Section
from ..retrieval import RetrievalService
from ..schemas.document import (
    ChunkOut,
    DocumentListResponse,
    DocumentOut,
    IngestionRunOut,
    IngestRequest,
    SectionOut,
)
from ..schemas.retrieval import RetrievalRequest, RetrievalResponse, Strategy

logger = get_logger(__name__)


def _sanitized_database_url(url: str) -> str:
    """Return a database URL safe for operational health responses."""
    try:
        parsed = make_url(url)
    except Exception:
        return "configured"
    if parsed.drivername.startswith("sqlite"):
        return parsed.render_as_string(hide_password=True)
    # Drop credential-bearing query parameters and render the password masked.
    return parsed.set(password=None, query={}).render_as_string(hide_password=True)


def _validate_llm_configuration(settings: Settings) -> None:
    """Log (never raise) non-secret LLM provider configuration problems.

    A misconfigured provider cannot block startup: the deterministic verifier
    works without any LLM provider, and each provider reports its own explicit
    failure when a request is actually attempted. Credential values are never
    logged.
    """
    problems = settings.llm_configuration_problems()
    if problems:
        logger.warning(
            "LLM provider configuration problems: %s",
            "; ".join(problems),
        )


def _redact_exception_text(message: str, settings: Settings) -> str:
    """Redact configured secrets from an exception message before logging."""
    secrets = [
        settings.llm_api_key,
        settings.embedding_api_key,
        settings.reranker_api_key,
    ]
    try:
        parsed = make_url(settings.resolved_database_url)
        if parsed.password:
            secrets.append(parsed.password)
    except Exception:
        pass
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    text = text.replace(
        settings.resolved_database_url,
        _sanitized_database_url(settings.resolved_database_url),
    )
    return text


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
    service: RetrievalService | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    db = db or Database(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.create_all()
        app.state.db = db
        app.state.service = service or RetrievalService(settings=settings, db=db)
        try:
            yield
        finally:
            db.engine.dispose()

    app = FastAPI(
        title="AeroGuard RAG",
        version="3.0.0",
        description="Evidence-centric advanced retrieval for engineering knowledge.",
        lifespan=lifespan,
    )

    # Allow the Vite dev server (and other configured origins) to call the API.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_service() -> RetrievalService:
        return app.state.service

    def get_db() -> Database:
        return app.state.db

    def log_failure(context: str, exc: Exception) -> None:
        logger.error(
            "%s: %s: %s",
            context,
            type(exc).__name__,
            _redact_exception_text(str(exc), settings),
        )

    @app.get("/health/live")
    def health_live() -> dict:
        """Liveness: the process can serve requests; no dependency checks."""
        return {"status": "ok"}

    @app.get("/health/ready")
    def health_ready() -> dict:
        """Readiness: storage is reachable and the index contains evidence."""
        try:
            service_health = get_service().health()
        except Exception as exc:
            log_failure("readiness check failed", exc)
            raise HTTPException(status_code=503, detail="knowledge service not ready")
        if not service_health.get("child_chunks"):
            raise HTTPException(status_code=503, detail="knowledge index is empty")
        return {"status": "ready", "index": service_health}

    @app.get("/health")
    def health() -> dict:
        try:
            service_health = get_service().health()
        except Exception as exc:
            log_failure("health check failed", exc)
            raise HTTPException(status_code=503, detail="retrieval unavailable")
        return {
            "status": "ok",
            "index": service_health,
            "database": _sanitized_database_url(settings.resolved_database_url),
        }

    @app.post("/retrieval/search", response_model=RetrievalResponse)
    def search(request: RetrievalRequest) -> RetrievalResponse:
        try:
            return get_service().retrieve(request)
        except HTTPException:
            raise
        except Exception as exc:
            log_failure("retrieval request failed", exc)
            raise HTTPException(status_code=500, detail="retrieval failed")

    @app.get("/search", response_model=RetrievalResponse)
    def search_get(
        q: str = Query(min_length=1, max_length=4000),
        strategy: Strategy = Query(default="hybrid"),
        limit: int | None = Query(default=None, ge=1, le=100),
        generate_answer: bool | None = Query(default=None),
    ) -> RetrievalResponse:
        from ..schemas.retrieval import RetrievalConfig

        try:
            return get_service().search(
                q,
                config=RetrievalConfig(strategy=strategy),
                limit=limit,
                generate_answer=generate_answer,
            )
        except HTTPException:
            raise
        except Exception as exc:
            log_failure("retrieval request failed", exc)
            raise HTTPException(status_code=500, detail="retrieval failed")

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> dict:
        pipeline = IngestionPipeline(get_db(), settings)
        try:
            if request.directory:
                result = pipeline.ingest_folders(
                    [request.directory], recursive=request.recursive, force=request.force
                )
            else:
                result = pipeline.ingest_folders(recursive=request.recursive, force=request.force)
        except Exception as exc:
            log_failure("ingestion request failed", exc)
            raise HTTPException(status_code=500, detail="ingestion failed")
        get_service().repository.invalidate()
        return result.to_dict()

    @app.get("/documents", response_model=DocumentListResponse)
    def list_documents(
        domain: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> DocumentListResponse:
        with get_db().session() as session:
            stmt = select(Document)
            count_stmt = select(func.count(Document.id))
            if domain:
                stmt = stmt.where(Document.domain == domain)
                count_stmt = count_stmt.where(Document.domain == domain)
            if year_min is not None:
                stmt = stmt.where(Document.year >= year_min)
                count_stmt = count_stmt.where(Document.year >= year_min)
            if year_max is not None:
                stmt = stmt.where(Document.year <= year_max)
                count_stmt = count_stmt.where(Document.year <= year_max)
            total = session.scalar(count_stmt) or 0
            rows = list(
                session.scalars(stmt.order_by(Document.id).limit(limit).offset(offset))
            )
            return DocumentListResponse(
                total=total, items=[DocumentOut.model_validate(row) for row in rows]
            )

    @app.get("/documents/{document_id}")
    def get_document(document_id: int) -> dict:
        with get_db().session() as session:
            document = session.get(Document, document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="document not found")
            sections = list(
                session.scalars(
                    select(Section)
                    .where(Section.document_id == document_id)
                    .order_by(Section.ordinal)
                )
            )
            chunk_count = session.scalar(
                select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
            ) or 0
            return {
                "document": DocumentOut.model_validate(document).model_dump(),
                "sections": [SectionOut.model_validate(s).model_dump() for s in sections],
                "chunk_count": chunk_count,
            }

    @app.get("/documents/{document_id}/chunks", response_model=list[ChunkOut])
    def get_document_chunks(
        document_id: int,
        level: str | None = None,
        limit: int = Query(default=200, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> list[ChunkOut]:
        with get_db().session() as session:
            stmt = select(Chunk).where(Chunk.document_id == document_id)
            if level:
                stmt = stmt.where(Chunk.level == level)
            rows = list(
                session.scalars(stmt.order_by(Chunk.level, Chunk.ordinal).limit(limit).offset(offset))
            )
            return [ChunkOut.model_validate(row) for row in rows]

    @app.get("/ingestion/runs", response_model=list[IngestionRunOut])
    def ingestion_runs(limit: int = Query(default=20, ge=1, le=200)) -> list[IngestionRunOut]:
        with get_db().session() as session:
            rows = list(
                session.scalars(
                    select(IngestionRun).order_by(IngestionRun.id.desc()).limit(limit)
                )
            )
            return [IngestionRunOut.model_validate(row) for row in rows]

    @app.get("/retrieval/logs")
    def retrieval_logs(limit: int = Query(default=20, ge=1, le=200)) -> list[dict]:
        with get_db().session() as session:
            rows = list(
                session.scalars(
                    select(RetrievalLog).order_by(RetrievalLog.id.desc()).limit(limit)
                )
            )
            return [
                {
                    "id": row.id,
                    "query": row.query,
                    "abstained": row.abstained,
                    "result_count": row.result_count,
                    "latency_ms": row.latency_ms,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        template = Path(__file__).with_name("templates") / "index.html"
        if template.exists():
            return HTMLResponse(template.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<h1>AeroGuard RAG</h1><p>See <a href='/docs'>/docs</a> for the API.</p>"
        )

    @app.exception_handler(Exception)
    async def unhandled_exception(_request: Request, exc: Exception) -> JSONResponse:
        log_failure("unhandled API error", exc)
        return JSONResponse(
            status_code=500, content={"detail": "internal server error"}
        )

    return app


app = create_app()
