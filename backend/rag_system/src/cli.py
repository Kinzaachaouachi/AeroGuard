"""Command-line interface for ingestion, retrieval and evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings
from .db import Database
from .ingestion import IngestionPipeline
from .logging_config import configure_logging
from .retrieval import RetrievalService
from .schemas.retrieval import MetadataFilters, RetrievalConfig


def _settings():
    settings = get_settings()
    configure_logging(settings.log_level)
    return settings


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings()
    db = Database(settings)
    db.create_all()
    pipeline = IngestionPipeline(db, settings)
    folders = args.dir or [str(p) for p in settings.corpus_dir_list]
    if not folders:
        print(
            "No corpus directory supplied. Use --dir or set AEROGUARD_CORPUS_DIRS.",
            file=sys.stderr,
        )
        return 2
    result = pipeline.ingest_folders(folders, recursive=not args.no_recursive, force=args.force)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.documents_failed == 0 else 1


def cmd_search(args: argparse.Namespace) -> int:
    settings = _settings()
    db = Database(settings)
    db.create_all()
    service = RetrievalService(settings=settings, db=db)
    filters = None
    if args.domain or args.year_min or args.year_max:
        filters = MetadataFilters(
            domain=[args.domain] if args.domain else None,
            year_min=args.year_min,
            year_max=args.year_max,
        )
    config = RetrievalConfig(
        strategy=args.strategy,
        use_reranker=args.rerank,
        use_query_rewrite=not args.no_rewrite,
    )
    response = service.search(args.query, filters=filters, config=config, limit=args.limit)
    if args.json:
        print(response.model_dump_json(indent=2))
        return 0
    if response.abstained:
        print(f"ABSTAINED: {response.abstain_reason}")
        return 0
    print(
        f"query: {response.query}\n"
        f"strategy: {response.diagnostics.strategy}  "
        f"latency: {response.diagnostics.total_latency_ms:.1f} ms  "
        f"context: {response.diagnostics.context_tokens} tokens\n"
    )
    for passage in response.passages:
        print(f"[{passage.citation_id}] {passage.filename} p.{passage.page_start} — {passage.heading or ''}")
        print(f"    score={passage.final_score:.4f}  {passage.text[:240].replace(chr(10), ' ')}…\n")
    if response.context:
        print("--- assembled context ---")
        print(response.context)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    settings = _settings()
    db = Database(settings)
    db.create_all()
    service = RetrievalService(settings=settings, db=db)
    print(json.dumps(service.health(), indent=2))
    return 0


def cmd_documents(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from .models import Document

    settings = _settings()
    db = Database(settings)
    db.create_all()
    with db.session() as session:
        rows = list(session.scalars(select(Document).order_by(Document.id)))
    for row in rows:
        print(f"{row.id:4d}  {row.year or '----'}  {row.domain or '-':24s}  {row.filename}")
    print(f"\n{len(rows)} document(s)")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from eval.runner import run_evaluation

    settings = _settings()
    report = run_evaluation(
        dataset_path=Path(args.dataset),
        settings=settings,
        strategies=args.strategies.split(","),
        use_reranker=args.rerank,
        output_path=Path(args.output) if args.output else None,
    )
    summary = {name: data["summary"] for name, data in report["strategies"].items()}
    print(json.dumps(summary, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api.app import create_app

    settings = _settings()
    app = create_app(settings=settings)
    uvicorn.run(app, host=args.host or settings.api_host, port=args.port or settings.api_port)
    return 0


def cmd_init_db(_args: argparse.Namespace) -> int:
    settings = _settings()
    db = Database(settings)
    db.create_all()
    print(f"initialised database at {settings.resolved_database_url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aeroguard-rag", description="AeroGuard advanced RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="ingest documents from local folders")
    ingest.add_argument("--dir", action="append", help="folder to ingest (repeatable)")
    ingest.add_argument("--force", action="store_true", help="re-ingest existing documents")
    ingest.add_argument("--no-recursive", action="store_true")
    ingest.set_defaults(func=cmd_ingest)

    search = sub.add_parser("search", help="run a retrieval query")
    search.add_argument("query")
    search.add_argument("--strategy", choices=["lexical", "dense", "hybrid"], default="hybrid")
    search.add_argument("--limit", type=int, default=None)
    search.add_argument("--domain", default=None)
    search.add_argument("--year-min", type=int, default=None)
    search.add_argument("--year-max", type=int, default=None)
    search.add_argument("--rerank", action="store_true")
    search.add_argument("--no-rewrite", action="store_true")
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=cmd_search)

    stats = sub.add_parser("stats", help="show index statistics")
    stats.set_defaults(func=cmd_stats)

    documents = sub.add_parser("documents", help="list ingested documents")
    documents.set_defaults(func=cmd_documents)

    eval_parser = sub.add_parser("eval", help="run the retrieval benchmark")
    eval_parser.add_argument("--dataset", default="eval/dataset.jsonl")
    eval_parser.add_argument("--output", default="eval/report.json")
    eval_parser.add_argument("--strategies", default="lexical,dense,hybrid,hybrid_rerank,hierarchical")
    eval_parser.add_argument("--rerank", action="store_true")
    eval_parser.set_defaults(func=cmd_eval)

    serve = sub.add_parser("serve", help="run the FastAPI server")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.set_defaults(func=cmd_serve)

    init_db = sub.add_parser("init-db", help="create database tables")
    init_db.set_defaults(func=cmd_init_db)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
