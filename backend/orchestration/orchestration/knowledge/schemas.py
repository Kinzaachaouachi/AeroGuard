from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeRequest(BaseModel):
    """Request body accepted by the RAG service's POST /retrieval/search API."""

    query: str = Field(min_length=1, max_length=4000)
    filters: dict[str, Any] | None = None
    config: dict[str, Any] = Field(default_factory=lambda: {"strategy": "hybrid"})
    limit: int = Field(default=5, ge=1, le=100)
    generate_answer: bool = False


class KnowledgePassage(BaseModel):
    model_config = ConfigDict(extra="allow")

    citation_id: str
    chunk_id: int
    document_id: int
    filename: str
    page_start: int
    page_end: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeCitation(BaseModel):
    model_config = ConfigDict(extra="allow")

    citation_id: str
    document_id: int
    filename: str
    page_start: int
    page_end: int
    chunk_id: int
    quote: str


class KnowledgeResponse(BaseModel):
    """RAG retrieval response; unknown fields remain available for future API fields."""

    model_config = ConfigDict(extra="allow")

    query: str
    analysis: dict[str, Any]
    passages: list[KnowledgePassage] = Field(default_factory=list)
    citations: list[KnowledgeCitation] = Field(default_factory=list)
    context: str | None = None
    abstained: bool = False
    abstain_reason: str | None = None
    answer: dict[str, Any] | None = None
    diagnostics: dict[str, Any]

    @property
    def retrieval_status(self) -> Literal["succeeded", "no_results"]:
        return "no_results" if not self.passages else "succeeded"
