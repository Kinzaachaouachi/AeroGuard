"""Retrieval orchestration and the stable service interface."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..config import Settings, get_settings
from ..db import Database
from ..embeddings import EmbeddingProvider, get_embedding_provider
from ..exceptions import ProviderUnavailableError
from ..logging_config import get_logger
from ..models import RetrievalLog
from ..schemas.retrieval import (
    Diagnostics,
    EvidencePassage,
    GeneratedAnswer,
    MetadataFilters,
    RetrievalConfig,
    RetrievalRequest,
    RetrievalResponse,
)
from .answer_generation import build_answer_generator
from .candidates import Candidate
from .citations import CitationResolver
from .context import ContextAssembler
from .dedup import EvidenceDeduplicator
from .dense import DenseRetriever
from .filters import MetadataFilterBuilder
from .fusion import FusedHit, merge_variant_hits, reciprocal_rank_fusion
from .hierarchical import HierarchicalContextResolver
from .lexical import BM25Index
from .query_analysis import QueryAnalyzer
from .query_rewriter import QueryRewriter
from .repository import IndexRepository, IndexSnapshot
from .rerank import RetrievalReranker
from .evidence_assessment import assess_evidence_sufficiency
from .verification_service import EvidenceVerificationService

logger = get_logger(__name__)


@dataclass
class _EffectiveConfig:
    strategy: str
    lexical_top_k: int
    dense_top_k: int
    fusion_top_k: int
    rrf_k: int
    final_top_k: int
    context_budget: int
    max_per_doc: int
    dedup_threshold: float
    reranker_top_n: int
    use_reranker: bool
    use_query_rewrite: bool
    use_parent_context: bool
    include_parent_text: bool
    lexical_weight: float
    dense_weight: float


class RetrievalService:
    """Stable interface for future AeroGuard agents.

    ``retrieve`` accepts a :class:`RetrievalRequest` (or a plain dict) and returns
    a fully provenance-aware :class:`RetrievalResponse`. Internal retrievers can
    change without affecting callers.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        db: Database | None = None,
        repository: IndexRepository | None = None,
        embedder: EmbeddingProvider | None = None,
        reranker: RetrievalReranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or Database(self.settings)
        self.repository = repository or IndexRepository(self.db, self.settings)
        self.embedder = embedder or get_embedding_provider()
        self.reranker = reranker or RetrievalReranker()
        self.analyzer = QueryAnalyzer()
        self.rewriter = QueryRewriter()
        self.filter_builder = MetadataFilterBuilder()
        self._bm25: BM25Index | None = None
        self._bm25_signature: tuple = ()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        filters: MetadataFilters | None = None,
        config: RetrievalConfig | None = None,
        limit: int | None = None,
        generate_answer: bool | None = None,
        log: bool = True,
    ) -> RetrievalResponse:
        request = RetrievalRequest(
            query=query,
            filters=filters,
            config=config or RetrievalConfig(),
            limit=limit,
            generate_answer=generate_answer,
        )
        return self.retrieve(request, log=log)

    def retrieve(
        self,
        request: RetrievalRequest | dict,
        *,
        log: bool = True,
    ) -> RetrievalResponse:
        if not isinstance(request, RetrievalRequest):
            request = RetrievalRequest(**request)
        start = time.perf_counter()
        timings: dict[str, float] = {}
        warnings: list[str] = []

        effective = self._effective_config(request)
        analysis_start = time.perf_counter()
        analysis = self.analyzer.analyze(request.query)
        variants = (
            self.rewriter.rewrite(analysis) if effective.use_query_rewrite else [request.query]
        )
        timings["query_analysis_ms"] = (time.perf_counter() - analysis_start) * 1000

        index_start = time.perf_counter()
        snapshot = self.repository.get_snapshot(embedding_model=self.embedder.name)
        warnings.extend(snapshot.warnings)
        timings["index_load_ms"] = (time.perf_counter() - index_start) * 1000

        filter_start = time.perf_counter()
        filter_result = self.filter_builder.build(request.filters, snapshot.documents)
        timings["filter_ms"] = (time.perf_counter() - filter_start) * 1000
        allowed = filter_result.allowed_document_ids

        diagnostics = Diagnostics(
            strategy=effective.strategy,
            embedding_model=self.embedder.name,
            reranker_model=None,
            vector_backend="numpy" if snapshot.dense_available else "none",
            query_variants=variants,
            filter_summary=filter_result.summary,
            warnings=warnings,
        )

        if snapshot.is_empty:
            return self._abstain(
                request, analysis, diagnostics, "empty_index",
                "The document index is empty. Run ingestion first.", start,
            )
        if filter_result.applied and not allowed:
            return self._abstain(
                request, analysis, diagnostics, "no_documents_match_filters",
                "No documents match the supplied metadata filters.", start,
            )

        # --- out-of-domain abstention -------------------------------------
        if self.settings.abstain_when_out_of_domain and not analysis.domains:
            return self._abstain(
                request, analysis, diagnostics, "out_of_scope",
                "Query does not match any known corpus domain.", start,
            )

        # --- lexical ---------------------------------------------------
        lexical_ranked: list[tuple[int, float]] = []
        if effective.strategy in {"lexical", "hybrid"}:
            lexical_start = time.perf_counter()
            try:
                bm25 = self._bm25_index(snapshot, effective)
                variant_hits = []
                for variant in variants:
                    from ..text_utils import tokenize

                    tokens = tokenize(variant)
                    hits = bm25.search(
                        tokens, top_k=effective.lexical_top_k, allowed_document_ids=allowed
                    )
                    variant_hits.append([(hit.chunk_id, hit.score) for hit in hits])
                merged = merge_variant_hits(variant_hits)
                lexical_ranked = sorted(merged.items(), key=lambda item: (-item[1], item[0]))
                diagnostics.lexical_candidates = len(lexical_ranked)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("lexical retrieval failed: %s", exc)
                warnings.append(f"lexical retrieval failed: {exc}")
            timings["lexical_ms"] = (time.perf_counter() - lexical_start) * 1000

        # --- dense -----------------------------------------------------
        dense_ranked: list[tuple[int, float]] = []
        if effective.strategy in {"dense", "hybrid"}:
            dense_start = time.perf_counter()
            retriever = DenseRetriever(snapshot, self.embedder)
            if not retriever.available():
                warnings.append("dense retrieval unavailable (no compatible embeddings)")
            else:
                try:
                    hits = retriever.search(
                        request.query, top_k=effective.dense_top_k, allowed_document_ids=allowed
                    )
                    dense_ranked = [(hit.chunk_id, hit.score) for hit in hits]
                    diagnostics.dense_candidates = len(dense_ranked)
                except ProviderUnavailableError as exc:
                    warnings.append(f"dense retrieval unavailable: {exc}")
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("dense retrieval failed: %s", exc)
                    warnings.append(f"dense retrieval failed: {exc}")
            timings["dense_ms"] = (time.perf_counter() - dense_start) * 1000

        # --- fusion ----------------------------------------------------
        fusion_start = time.perf_counter()
        candidates = self._fuse(
            effective, snapshot, lexical_ranked, dense_ranked
        )
        diagnostics.fused_candidates = len(candidates)
        timings["fusion_ms"] = (time.perf_counter() - fusion_start) * 1000

        if not candidates:
            return self._abstain(
                request, analysis, diagnostics, "no_relevant_evidence",
                "No candidate evidence was retrieved for this query.", start,
            )

        # --- reranking ------------------------------------------------
        rerank_start = time.perf_counter()
        if effective.use_reranker:
            outcome = self.reranker.rerank(
                request.query, candidates, top_n=effective.reranker_top_n
            )
            diagnostics.reranker_model = outcome.model
            diagnostics.reranker_applied = outcome.applied
            diagnostics.reranked_candidates = len(outcome.scores)
            if outcome.warning:
                warnings.append(outcome.warning)
            if outcome.applied:
                for candidate in candidates:
                    if candidate.chunk_id in outcome.scores:
                        candidate.rerank_score = outcome.scores[candidate.chunk_id]
                        candidate.final_score = candidate.rerank_score
                    else:
                        candidate.final_score = candidate.fused_score or 0.0
                candidates.sort(key=lambda c: (-c.final_score, c.chunk_id))
        timings["rerank_ms"] = (time.perf_counter() - rerank_start) * 1000

        # --- dedup + diversity ----------------------------------------
        dedup_start = time.perf_counter()
        dedup = EvidenceDeduplicator(
            threshold=effective.dedup_threshold,
            max_per_document=effective.max_per_doc,
            enabled=self.settings.enable_dedup,
        )
        dedup_result = dedup.deduplicate(candidates, top_k=effective.final_top_k)
        final_candidates = dedup_result.candidates
        diagnostics.deduplicated = dedup_result.duplicates_removed
        timings["dedup_ms"] = (time.perf_counter() - dedup_start) * 1000

        # --- concept coverage abstention -----------------------------------
        if self.settings.abstain_min_concept_coverage > 0 and analysis.concepts:
            from ..text_utils import tokenize

            passage_text = " ".join(
                (c.text or "") + " " + (c.heading or "") for c in final_candidates
            )
            passage_tokens = set(tokenize(passage_text))
            query_concepts = set(analysis.concepts)
            if query_concepts:
                coverage = len(query_concepts & passage_tokens) / len(query_concepts)
                diagnostics.concept_coverage = round(coverage, 4)
                if coverage < self.settings.abstain_min_concept_coverage:
                    return self._abstain(
                        request,
                        analysis,
                        diagnostics,
                        "insufficient_evidence_coverage",
                        f"Query concept coverage ({coverage:.2f}) below threshold ({self.settings.abstain_min_concept_coverage:.2f}).",
                        start,
                    )

        best_score = max((c.final_score for c in final_candidates), default=0.0)
        if not final_candidates or (
            effective.strategy == "lexical" and best_score <= 0.0
        ):
            return self._abstain(
                request, analysis, diagnostics, "no_relevant_evidence",
                "Retrieved passages did not meet the relevance threshold.", start,
            )
        if self.settings.min_relevance_score > 0 and best_score < self.settings.min_relevance_score:
            return self._abstain(
                request, analysis, diagnostics, "below_relevance_threshold",
                "Best evidence score is below the configured relevance threshold.", start,
            )

        # --- provenance + context -------------------------------------
        resolver = HierarchicalContextResolver(
            snapshot, enabled=effective.use_parent_context
        )
        citations = CitationResolver().resolve(final_candidates, resolver)

        # --- evidence sufficiency assessment ----------------------------------
        # Build provisional response for assessment
        provisional_passages = self._passages(final_candidates, snapshot, resolver, citations)
        provisional_response = RetrievalResponse(
            query=request.query,
            analysis=analysis,
            passages=provisional_passages,
            citations=citations,
            context=None,
            abstained=False,
            diagnostics=diagnostics,
        )
        assessment = assess_evidence_sufficiency(
            provisional_response,
            entity_coverage_threshold=self.settings.evidence_entity_coverage_threshold,
            min_top_passage_score=self.settings.evidence_min_top_passage_score,
        )
        diagnostics.evidence_assessment = {
            "state": assessment.state.value,
            "abstained": assessment.abstained,
            "reason_code": assessment.reason_code,
            "explanation": assessment.explanation,
            "supporting_passage_ids": assessment.supporting_passage_ids,
            "signals": assessment.signals,
            "version": assessment.version,
        }
        if assessment.abstained:
            return self._abstain(
                request, analysis, diagnostics, assessment.reason_code,
                assessment.explanation, start,
            )

        context_start = time.perf_counter()
        assembler = ContextAssembler(
            token_budget=effective.context_budget,
            include_parent_text=effective.include_parent_text,
        )
        assembly = assembler.assemble(final_candidates, citations, resolver)
        timings["context_ms"] = (time.perf_counter() - context_start) * 1000

        passages = self._passages(final_candidates, snapshot, resolver, citations)
        diagnostics.returned = len(passages)
        diagnostics.context_tokens = assembly.token_count
        diagnostics.total_latency_ms = (time.perf_counter() - start) * 1000
        diagnostics.timings_ms = {k: round(v, 3) for k, v in timings.items()}
        diagnostics.warnings = warnings

        response = RetrievalResponse(
            query=request.query,
            analysis=analysis,
            passages=passages,
            citations=citations,
            context=assembly.context or None,
            abstained=False,
            diagnostics=diagnostics,
        )
        verified = self._apply_evidence_verification(
            request, response, diagnostics, start, log=log
        )
        return self._apply_answer_generation(request, verified, start)

    # ------------------------------------------------------------------
    # helpers

    def _apply_evidence_verification(
        self,
        request: RetrievalRequest,
        response: RetrievalResponse,
        diagnostics: Diagnostics,
        start: float,
        *,
        log: bool,
    ) -> RetrievalResponse:
        """Optionally apply claim-level evidence verification.

        Opt-in via ``evidence_verification_enabled``. When disabled the
        response is returned unchanged, preserving existing behaviour and
        avoiding any dependence on a verification backend.
        """
        verifier_enabled = bool(self.settings.verifier_enabled)
        if not (self.settings.evidence_verification_enabled or verifier_enabled):
            if log:
                self._log_retrieval(request, response)
            return response

        backend = self.settings.evidence_verification_backend
        if verifier_enabled and not self.settings.evidence_verification_enabled:
            # AEROGUARD_VERIFIER_ENABLED enables the semantic provider path.
            backend = "semantic"
        model = self.settings.llm_model
        service = EvidenceVerificationService(
            backend=backend,
            model=model,
            settings=self.settings,
        )
        result = service.verify(
            response.query,
            response.passages,
            domains=response.analysis.domains,
            concepts=response.analysis.concepts,
        )

        verif_dict = self._verification_payload(result)

        new_diagnostics = diagnostics.model_copy()
        new_diagnostics.evidence_verification = verif_dict

        # A failed/unavailable semantic verifier never destroys or rewrites the
        # retrieval result. Retrieval success and verification success are
        # reported separately; the original passages and citations are kept.
        if not result.verification_available:
            verified_response = RetrievalResponse(
                query=response.query,
                analysis=response.analysis,
                passages=response.passages,
                citations=response.citations,
                context=response.context,
                abstained=response.abstained,
                abstain_reason=response.abstain_reason,
                diagnostics=new_diagnostics,
            )
            if log:
                self._log_retrieval(request, verified_response)
            return verified_response

        if (
            self.settings.evidence_verification_abstain
            and result.decision.abstain
            and not response.abstained
        ):
            return self._abstain_preserving_evidence(
                request,
                response,
                new_diagnostics,
                "insufficient_evidence_verification",
                result.decision.rationale,
                start,
            )

        verified_response = RetrievalResponse(
            query=response.query,
            analysis=response.analysis,
            passages=response.passages,
            citations=response.citations,
            context=response.context,
            abstained=response.abstained,
            abstain_reason=response.abstain_reason,
            diagnostics=new_diagnostics,
        )
        if log:
            self._log_retrieval(request, verified_response)
        return verified_response

    @staticmethod
    def _verification_payload(result) -> dict[str, Any]:
        """Serialise an EVAL-04T verification result for diagnostics/generation."""
        return {
            "backend": result.backend,
            "model": result.model,
            "provider": result.provider,
            "prompt_version": result.prompt_version,
            "verification_available": result.verification_available,
            "semantic_available": result.semantic_available,
            "failure_kind": result.failure_kind,
            "used_fallback": result.used_fallback,
            "fallback_reason": result.fallback_reason,
            "decision": {
                "state": result.decision.state.value,
                "abstain": result.decision.abstain,
                "rationale": result.decision.rationale,
                "supported_essential": result.decision.supported_essential,
                "total_essential": result.decision.total_essential,
                "unsupported_essential": list(result.decision.unsupported_essential),
                "contradiction_claims": list(result.decision.contradiction_claims),
            },
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "text": c.text,
                    "claim_type": c.claim_type.value,
                    "essential": c.essential,
                    "entities": c.entities,
                }
                for c in result.claims
            ],
            "verifications": {
                cid: {
                    "label": v.label.value,
                    "passage_ids": v.passage_ids,
                    "document_ids": v.document_ids,
                    "page_numbers": v.page_numbers,
                    "rationale": v.rationale,
                    "method": v.method,
                    "status": v.status.value,
                    "backend": v.backend,
                    "failure_kind": getattr(v, "failure_kind", None).value
                    if getattr(v, "failure_kind", None) is not None
                    else None,
                    "confidence": getattr(v, "confidence", None),
                    "supported_portions": getattr(v, "supported_portions", ""),
                    "unsupported_portions": getattr(v, "unsupported_portions", ""),
                    "prompt_version": getattr(v, "prompt_version", None),
                    "provider": getattr(v, "provider", None),
                }
                for cid, v in result.verifications.items()
            },
        }

    def _apply_answer_generation(
        self,
        request: RetrievalRequest,
        response: RetrievalResponse,
        start: float,
    ) -> RetrievalResponse:
        """Optionally generate a grounded answer after evidence assessment.

        Generation is opt-in. When disabled (or explicitly not requested) the
        response is returned unchanged, preserving retrieval-only behaviour.
        """
        requested = request.generate_answer
        if requested is False:
            return response

        if not self.settings.answer_generation_enabled:
            if requested is True:
                answer = GeneratedAnswer(
                    status="DISABLED",
                    answer=None,
                    limitations=[
                        "Answer generation is disabled by configuration "
                        "(AEROGUARD_ANSWER_GENERATION_ENABLED=false)."
                    ],
                    generation_available=False,
                )
                return self._attach_answer(response, answer, start)
            return response

        payload = response.diagnostics.evidence_verification
        verification_was_none = payload is None
        if payload is None:
            # Generation requires an evidence decision. Use the deterministic
            # verifier unless verification was explicitly configured already.
            service = EvidenceVerificationService(
                backend="deterministic", model=None, settings=self.settings
            )
            result = service.verify(
                response.query,
                response.passages,
                domains=response.analysis.domains,
                concepts=response.analysis.concepts,
            )
            payload = self._verification_payload(result)
            diagnostics = response.diagnostics.model_copy()
            diagnostics.evidence_verification = payload
            response = response.model_copy(update={"diagnostics": diagnostics})

        generator = build_answer_generator(self.settings)
        # Answer generation is explicitly requested by the user. Do not block
        # generation merely because evidence verification (semantic provider)
        # failed or was unavailable — the generator itself handles every
        # evidence state (SUFFICIENT, PARTIAL, INSUFFICIENT, CONTRADICTED,
        # CONFLICTING_EVIDENCE) gracefully, producing a deterministic
        # explanation without calling the model when evidence is insufficient.
        if requested is True:
            verification_available = True
        elif verification_was_none:
            # Verification was run on-demand for answer generation
            # (deterministic); it is always available.
            verification_available = True
        else:
            verification_available = bool(
                payload.get("verification_available", True)
            )
        answer = generator.generate(
            response.query,
            response.passages,
            decision=payload.get("decision") or {},
            verification_available=verification_available,
            claims=payload.get("claims") or [],
            verifications=payload.get("verifications") or {},
        )
        return self._attach_answer(response, answer, start)

    def _attach_answer(
        self,
        response: RetrievalResponse,
        answer: GeneratedAnswer,
        start: float,
    ) -> RetrievalResponse:
        diagnostics = response.diagnostics.model_copy()
        diagnostics.answer_generation = answer.model_dump()
        diagnostics.total_latency_ms = (time.perf_counter() - start) * 1000
        timings = dict(diagnostics.timings_ms)
        if answer.latency_ms is not None:
            timings["answer_generation_ms"] = answer.latency_ms
        diagnostics.timings_ms = {k: round(v, 3) for k, v in timings.items()}
        return response.model_copy(
            update={"answer": answer, "diagnostics": diagnostics}
        )

    def _abstain_preserving_evidence(
        self,
        request: RetrievalRequest,
        response: RetrievalResponse,
        diagnostics: Diagnostics,
        reason: str,
        message: str,
        start: float,
    ) -> RetrievalResponse:
        """Abstain while preserving retrieved passages and citations.

        Used for verification-driven abstention so evidence provenance is not
        discarded when a verifier cannot affirmatively support a claim.
        """
        diagnostics.total_latency_ms = (time.perf_counter() - start) * 1000
        diagnostics.timings_ms = {
            k: round(v, 3) for k, v in diagnostics.timings_ms.items()
        }
        abstained = RetrievalResponse(
            query=response.query,
            analysis=response.analysis,
            passages=response.passages,
            citations=response.citations,
            context=response.context,
            abstained=True,
            abstain_reason=f"{reason}: {message}",
            diagnostics=diagnostics,
        )
        self._log_retrieval(request, abstained)
        return abstained
    # ------------------------------------------------------------------
    def _effective_config(self, request: RetrievalRequest) -> _EffectiveConfig:
        config = request.config
        s = self.settings
        final_top_k = request.limit or config.final_top_k or s.final_top_k
        return _EffectiveConfig(
            strategy=config.strategy,
            lexical_top_k=config.lexical_top_k or s.lexical_top_k,
            dense_top_k=config.dense_top_k or s.dense_top_k,
            fusion_top_k=config.fusion_top_k or s.fusion_top_k,
            rrf_k=config.rrf_k or s.rrf_k,
            final_top_k=final_top_k,
            context_budget=config.context_token_budget or s.max_context_tokens,
            max_per_doc=config.max_chunks_per_document or s.max_per_document,
            dedup_threshold=config.dedup_similarity_threshold or s.dedup_threshold,
            reranker_top_n=config.reranker_top_n or s.reranker_top_n,
            use_reranker=config.use_reranker if config.use_reranker is not None else s.reranker_enabled,
            use_query_rewrite=config.use_query_rewrite if config.use_query_rewrite is not None else True,
            use_parent_context=config.use_parent_context if config.use_parent_context is not None else s.enable_hierarchical,
            include_parent_text=config.include_parent_text,
            lexical_weight=config.rrf_lexical_weight if config.rrf_lexical_weight is not None else s.rrf_lexical_weight,
            dense_weight=config.rrf_dense_weight if config.rrf_dense_weight is not None else s.rrf_dense_weight,
        )

    def _bm25_index(self, snapshot: IndexSnapshot, effective: _EffectiveConfig) -> BM25Index:
        signature = snapshot.signature
        if self._bm25 is None or self._bm25_signature != signature:
            self._bm25 = BM25Index(
                snapshot.children,
                k1=self.settings.bm25_k1,
                b=self.settings.bm25_b,
            )
            self._bm25_signature = signature
        return self._bm25

    def _fuse(
        self,
        effective: _EffectiveConfig,
        snapshot: IndexSnapshot,
        lexical_ranked: list[tuple[int, float]],
        dense_ranked: list[tuple[int, float]],
    ) -> list[Candidate]:
        if effective.strategy == "lexical":
            hits = [
                FusedHit(chunk_id=cid, score=score, lexical_score=score, lexical_rank=rank)
                for rank, (cid, score) in enumerate(lexical_ranked[: effective.fusion_top_k], start=1)
            ]
        elif effective.strategy == "dense":
            hits = [
                FusedHit(chunk_id=cid, score=score, dense_score=score, dense_rank=rank)
                for rank, (cid, score) in enumerate(dense_ranked[: effective.fusion_top_k], start=1)
            ]
        else:
            hits = reciprocal_rank_fusion(
                lexical_ranked,
                dense_ranked,
                k=effective.rrf_k,
                lexical_weight=effective.lexical_weight,
                dense_weight=effective.dense_weight,
                top_k=effective.fusion_top_k,
            )

        candidates: list[Candidate] = []
        for rank, hit in enumerate(hits, start=1):
            chunk = snapshot.children.get(hit.chunk_id)
            if chunk is None:
                continue
            candidate = Candidate.from_chunk(chunk)
            candidate.lexical_score = hit.lexical_score
            candidate.dense_score = hit.dense_score
            candidate.fused_score = hit.score
            candidate.lexical_rank = hit.lexical_rank
            candidate.dense_rank = hit.dense_rank
            candidate.fused_rank = rank
            candidate.final_score = hit.score
            candidates.append(candidate)
        return candidates

    def _passages(
        self,
        candidates: list[Candidate],
        snapshot: IndexSnapshot,
        resolver: HierarchicalContextResolver,
        citations: list,
    ) -> list[EvidencePassage]:
        citation_by_chunk = {citation.chunk_id: citation for citation in citations}
        passages: list[EvidencePassage] = []
        for candidate in candidates:
            document = resolver.document(candidate)
            if document is None:
                continue
            citation = citation_by_chunk.get(candidate.chunk_id)
            passages.append(
                EvidencePassage(
                    citation_id=citation.citation_id if citation else "",
                    chunk_id=candidate.chunk_id,
                    document_id=candidate.document_id,
                    filename=document.filename,
                    title=document.title,
                    source_path=document.source_path,
                    heading=candidate.heading,
                    section_heading=candidate.heading,
                    section_id=candidate.section_id,
                    page_start=candidate.page_start or 0,
                    page_end=candidate.page_end or candidate.page_start or 0,
                    chunk_type="child",
                    parent_chunk_id=candidate.parent_id,
                    text=candidate.text,
                    parent_text=resolver.parent_text(candidate),
                    lexical_score=candidate.lexical_score,
                    dense_score=candidate.dense_score,
                    fused_score=candidate.fused_score,
                    rerank_score=candidate.rerank_score,
                    final_score=candidate.final_score,
                    lexical_rank=candidate.lexical_rank,
                    dense_rank=candidate.dense_rank,
                    metadata={
                        **candidate.metadata,
                        "year": document.year,
                        "domain": document.domain,
                    },
                )
            )
        return passages

    def _abstain(
        self,
        request: RetrievalRequest,
        analysis,
        diagnostics: Diagnostics,
        reason: str,
        message: str,
        start: float,
    ) -> RetrievalResponse:
        diagnostics.total_latency_ms = (time.perf_counter() - start) * 1000
        diagnostics.timings_ms = {
            k: round(v, 3) for k, v in diagnostics.timings_ms.items()
        }
        response = RetrievalResponse(
            query=request.query,
            analysis=analysis,
            passages=[],
            citations=[],
            context=None,
            abstained=True,
            abstain_reason=f"{reason}: {message}",
            diagnostics=diagnostics,
        )
        self._log_retrieval(request, response)
        return response

    def _log_retrieval(self, request: RetrievalRequest, response: RetrievalResponse) -> None:
        try:
            with self.db.session() as session:
                session.add(
                    RetrievalLog(
                        query=request.query,
                        rewritten_queries=response.diagnostics.query_variants,
                        filters_json=request.filters.model_dump(exclude_none=True)
                        if request.filters
                        else None,
                        config_json=request.config.model_dump(exclude_none=True),
                        diagnostics_json=response.diagnostics.model_dump(),
                        result_count=len(response.passages),
                        abstained=response.abstained,
                        latency_ms=response.diagnostics.total_latency_ms,
                        top_doc_ids=[p.document_id for p in response.passages],
                    )
                )
        except Exception as exc:  # pragma: no cover - logging must not break retrieval
            logger.warning("failed to persist retrieval log: %s", exc)

    def health(self) -> dict:
        snapshot = self.repository.get_snapshot(embedding_model=self.embedder.name)
        return {
            "documents": len(snapshot.documents),
            "child_chunks": len(snapshot.children),
            "parent_chunks": len(snapshot.parents),
            "embeddings": len(snapshot.embedding_chunk_ids),
            "dense_available": snapshot.dense_available,
            "embedding_model": self.embedder.name,
        }
