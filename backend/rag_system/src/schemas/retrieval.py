"""Retrieval request / response schemas.

These are the stable contracts future AeroGuard agents will consume.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Strategy = Literal["lexical", "dense", "hybrid"]

AnswerStatus = Literal[
    "ANSWERED",
    "PARTIAL",
    "ABSTAINED",
    "CONTRADICTED",
    "CONFLICTING_EVIDENCE",
    "GENERATION_FAILED",
    "DISABLED",
]


class MetadataFilters(BaseModel):
    """Optional metadata filters.

    Filters are *soft* by default: documents with missing metadata are not
    excluded. Set ``strict=True`` to require metadata to match.
    """

    model_config = ConfigDict(extra="forbid")

    domain: list[str] | None = None
    subdomain: list[str] | None = None
    doc_type: list[str] | None = None
    author: str | None = None
    methodology: list[str] | None = None
    geometry: list[str] | None = None
    flow_regime: list[str] | None = None
    solver: list[str] | None = None
    validation_type: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    reynolds_min: float | None = None
    reynolds_max: float | None = None
    mach_min: float | None = None
    mach_max: float | None = None
    document_ids: list[int] | None = None
    strict: bool = False

    def is_empty(self) -> bool:
        data = self.model_dump(exclude_none=True)
        data.pop("strict", None)
        return not data


class RetrievalConfig(BaseModel):
    strategy: Strategy = "hybrid"
    use_reranker: bool | None = None
    use_query_rewrite: bool | None = None
    use_parent_context: bool | None = None
    final_top_k: int | None = None
    candidate_limit: int | None = None
    lexical_top_k: int | None = None
    dense_top_k: int | None = None
    fusion_top_k: int | None = None
    rrf_k: int | None = None
    rrf_lexical_weight: float | None = None
    rrf_dense_weight: float | None = None
    context_token_budget: int | None = None
    max_chunks_per_document: int | None = None
    dedup_similarity_threshold: float | None = None
    reranker_top_n: int | None = None
    include_context: bool = True
    include_parent_text: bool = True


class NumericConstraint(BaseModel):
    kind: str
    operator: str
    value: float
    value_high: float | None = None
    raw: str


class QueryAnalysis(BaseModel):
    original_query: str
    domains: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    acronyms: dict[str, str] = Field(default_factory=dict)
    numeric_constraints: list[NumericConstraint] = Field(default_factory=list)
    intent: str = "general"
    answer_type: str = "explanation"
    suggested_filters: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    filters: MetadataFilters | None = None
    config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    limit: int | None = Field(default=None, ge=1, le=100)
    generate_answer: bool | None = Field(
        default=None,
        description=(
            "Request a grounded answer. None uses the service default; False "
            "forces retrieval-only even when generation is enabled."
        ),
    )


class EvidencePassage(BaseModel):
    citation_id: str
    chunk_id: int
    document_id: int
    filename: str
    title: str | None = None
    source_path: str | None = None
    heading: str | None = None
    section_heading: str | None = None
    section_id: int | None = None
    page_start: int
    page_end: int
    chunk_type: str = "child"
    parent_chunk_id: int | None = None
    text: str
    parent_text: str | None = None
    lexical_score: float | None = None
    dense_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    final_score: float | None = None
    lexical_rank: int | None = None
    dense_rank: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    citation_id: str
    document_id: int
    filename: str
    title: str | None = None
    page_start: int
    page_end: int
    heading: str | None = None
    chunk_id: int
    quote: str
    source_path: str | None = None


class AnswerCitation(BaseModel):
    """A validated answer citation with provenance derived from retrieval.

    ``passage_id`` is the retrieved chunk id. Document, page, title, and
    heading values are copied from the retrieved passage, never invented by
    the model.
    """

    citation_id: str
    passage_id: int
    document_id: int
    filename: str
    title: str | None = None
    page_start: int
    page_end: int
    heading: str | None = None
    source_path: str | None = None


class GeneratedAnswer(BaseModel):
    """Grounded answer with validated citations and explicit limitations."""

    status: AnswerStatus
    answer: str | None = None
    citations: list[AnswerCitation] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    evidence_state: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    generation_available: bool = False
    fully_grounded: bool = False
    failure_kind: str | None = None
    invalid_citations_removed: int = 0
    latency_ms: float | None = None
    usage: dict[str, Any] | None = None


class Diagnostics(BaseModel):
    strategy: str = "hybrid"
    embedding_model: str | None = None
    reranker_model: str | None = None
    reranker_applied: bool = False
    vector_backend: str | None = None
    query_variants: list[str] = Field(default_factory=list)
    lexical_candidates: int = 0
    dense_candidates: int = 0
    fused_candidates: int = 0
    reranked_candidates: int = 0
    deduplicated: int = 0
    returned: int = 0
    context_tokens: int = 0
    concept_coverage: float | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    filter_summary: dict[str, Any] = Field(default_factory=dict)
    evidence_assessment: dict[str, Any] | None = None
    evidence_verification: dict[str, Any] | None = None
    answer_generation: dict[str, Any] | None = None


class RetrievalResponse(BaseModel):
    query: str
    analysis: QueryAnalysis
    passages: list[EvidencePassage] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    context: str | None = None
    abstained: bool = False
    abstain_reason: str | None = None
    answer: GeneratedAnswer | None = None
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)
