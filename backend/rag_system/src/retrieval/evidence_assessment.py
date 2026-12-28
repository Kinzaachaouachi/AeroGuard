"""Deterministic evidence sufficiency assessment for retrieval results.

This module assesses whether retrieved passages contain sufficient evidence
to answer a query, based on explicit signals from the retrieval pipeline.
It does NOT use LLM-based verification - only deterministic heuristics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..schemas.retrieval import EvidencePassage, QueryAnalysis, RetrievalResponse


class EvidenceState(str, Enum):
    """Explicit evidence assessment states."""
    SUFFICIENT = "sufficient"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    OUT_OF_DOMAIN = "out_of_domain"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


@dataclass(frozen=True)
class EvidenceAssessment:
    """Result of evidence sufficiency assessment."""
    state: EvidenceState
    abstained: bool
    reason_code: str
    explanation: str
    supporting_passage_ids: list[int]
    signals: dict[str, Any]
    version: str = "1.0"


# --- Entity extraction ------------------------------------------------------

# Entity types that are REQUIRED to appear in passages for sufficient evidence.
_REQUIRED_ENTITY_TYPES = {"model_name", "technical_condition", "specific_claim", "config_term"}

# Entity types that are OPTIONAL - their absence does not trigger abstention.
_OPTIONAL_ENTITY_TYPES = {"year", "concept"}

_ENTITY_PATTERNS = [
    # Model names: AeroGuard X1, NACA 0018, etc.
    # Require at least one lowercase letter to avoid matching pure acronyms like "FAR 23".
    (r"\b[A-Z][a-z]+\s*[A-Z]?\d+[A-Z]?\b", "model_name", True),
    # Specific configurations: "hybrid-electric", "variable-pitch"
    (r"\b(?:hybrid[- ]electric|variable[- ]pitch|micro[- ]slat|leading[- ]edge|trailing[- ]edge)\b", "config_term", True),
    # Proper noun sequences: "AeroGuard X1", "AeroGuard 2030"
    (r"\b[A-Z][a-z]+\s+(?:X\d+|\d{4})\b", "proper_noun_version", True),
    # Specific technical conditions: "uniform shear flow", "hydrostatic pressure"
    (r"\b(?:uniform shear|shear flow|hydrostatic pressure|laminated composite|basic elasticity)\b", "technical_condition", True),
    # Proprietary/specific: "proprietary", "certified maximum takeoff weight"
    (r"\b(?:proprietary|certified maximum takeoff|fatigue life of)\b", "specific_claim", True),
]

# Standalone years are too common to be required entities.
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

# Keywords that indicate a query is asking for a specific fact/entity.
_SPECIFIC_CLAIM_KEYWORDS = {
    "what is", "what are", "which", "what specific", "what exact",
    "certified", "certification", "maximum", "minimum", "exact",
    "proprietary", "specific", "particular", "named", "called",
    "explain", "describe", "how does", "what does", "tell me",
}

_STOPWORDS = {
    "what", "which", "how", "why", "when", "where", "who",
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "for", "of", "in", "on", "to", "with", "by", "from", "as",
    "does", "do", "can", "could", "would", "should", "will",
    "and", "or", "but", "if", "then", "than", "that", "this",
    "does", "say", "tell", "explain", "describe", "give", "show",
}


def extract_query_entities(query: str, analysis: QueryAnalysis) -> list[tuple[str, str, bool]]:
    """Extract specific entities/claims from the query.

    Returns list of (entity_text, entity_type, is_required) tuples.
    Only entity types that indicate specific claims are marked required.
    """
    entities: list[tuple[str, str, bool]] = []

    # Pattern-based extraction (only required types).
    # Note: case-sensitive matching so that lowercase "far" does not match
    # the model-name pattern (which requires an initial capital letter).
    for pattern, etype, required in _ENTITY_PATTERNS:
        for match in re.finditer(pattern, query):
            entity = match.group(0).strip()
            if entity and len(entity) > 2:
                entities.append((entity.lower(), etype, required))

    # Skip standalone years entirely - they are too common to be required.
    # Concepts from analysis are also skipped as they are too noisy.

    # Deduplicate preserving order
    seen = set()
    unique = []
    for ent, typ, req in entities:
        if ent not in seen:
            seen.add(ent)
            unique.append((ent, typ, req))

    return unique


def has_specific_claim_intent(query: str) -> bool:
    """Check if query appears to ask for a specific fact/entity."""
    lowered = query.lower()
    return any(kw in lowered for kw in _SPECIFIC_CLAIM_KEYWORDS)


# --- Passage evidence checking ----------------------------------------------

def _normalize_text(text: str) -> str:
    """Normalize text for entity matching: lowercase, replace hyphens with spaces, collapse whitespace."""
    text = text.lower()
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _entity_matches_text(entity_norm: str, text: str) -> bool:
    """Check if an entity matches text with flexible hyphen/space handling."""
    # Direct normalized match
    if entity_norm in text:
        return True
    # Split hyphenated entity into parts - match if ANY part appears
    parts = entity_norm.split()
    if len(parts) > 1:
        for part in parts:
            if len(part) > 3 and part in text:
                return True
    return False


def check_entity_in_passages(
    entities: list[tuple[str, str, bool]],
    passages: list[EvidencePassage],
    top_k: int = 10,
) -> dict[str, Any]:
    """Check if query entities appear in retrieved passages.

    Returns dict with coverage info for required entities only.
    """
    required_entities = [(e, t) for e, t, r in entities if r]
    optional_entities = [(e, t) for e, t, r in entities if not r]

    if not required_entities:
        return {
            "entities_found": [],
            "entities_missing": [],
            "best_passage_idx_for_entity": {},
            "coverage_ratio": 1.0,
            "total_required": 0,
            "total_optional": len(optional_entities),
        }

    # Search in top-k passages
    search_passages = passages[:top_k]
    passage_texts = [
        _normalize_text((p.text or "") + " " + (p.heading or ""))
        for p in search_passages
    ]

    found = []
    missing = []
    best_idx = {}

    for entity, etype in required_entities:
        entity_norm = _normalize_text(entity)
        entity_found = False
        for idx, text in enumerate(passage_texts):
            if _entity_matches_text(entity_norm, text):
                found.append((entity, etype))
                best_idx[entity] = idx
                entity_found = True
                break
        if not entity_found:
            missing.append((entity, etype))

    return {
        "entities_found": found,
        "entities_missing": missing,
        "best_passage_idx_for_entity": best_idx,
        "coverage_ratio": len(found) / len(required_entities) if required_entities else 1.0,
        "total_required": len(required_entities),
        "total_optional": len(optional_entities),
    }


def compute_passage_quality_signals(passages: list[EvidencePassage], top_k: int = 5) -> dict[str, Any]:
    """Compute quality signals from top passages."""
    if not passages:
        return {
            "best_score": 0.0,
            "avg_top5_score": 0.0,
            "score_drop_off": 0.0,
            "num_passages": 0,
            "distinct_docs_top5": 0,
        }

    top = passages[:top_k]
    scores = [p.final_score or 0.0 for p in top]
    best_score = max(scores) if scores else 0.0
    avg_score = sum(scores) / len(scores) if scores else 0.0
    score_drop_off = scores[0] - scores[-1] if len(scores) > 1 else 0.0
    distinct_docs = len(set(p.document_id for p in top))

    return {
        "best_score": round(best_score, 4),
        "avg_top5_score": round(avg_score, 4),
        "score_drop_off": round(score_drop_off, 4),
        "num_passages": len(passages),
        "distinct_docs_top5": distinct_docs,
    }


# --- Main assessment --------------------------------------------------------

def assess_evidence_sufficiency(
    response: RetrievalResponse,
    *,
    entity_coverage_threshold: float = 0.5,
    min_top_passage_score: float = 0.0,
    require_entity_for_specific_claims: bool = True,
) -> EvidenceAssessment:
    """Assess whether retrieved evidence is sufficient to answer the query.

    This is the main entry point for evidence assessment.
    """
    query = response.query
    analysis = response.analysis
    passages = response.passages

    # 1. Out-of-domain check
    if not analysis.domains and passages:
        return EvidenceAssessment(
            state=EvidenceState.NO_RELEVANT_EVIDENCE,
            abstained=True,
            reason_code="NO_DOMAIN_MATCH",
            explanation="Query matched no known corpus domain but passages were retrieved.",
            supporting_passage_ids=[],
            signals={"domains": analysis.domains, "concepts": analysis.concepts},
        )

    if not analysis.domains and not passages:
        return EvidenceAssessment(
            state=EvidenceState.OUT_OF_DOMAIN,
            abstained=True,
            reason_code="OUT_OF_DOMAIN",
            explanation="Query does not match any known corpus domain and no evidence was retrieved.",
            supporting_passage_ids=[],
            signals={"domains": analysis.domains, "concepts": analysis.concepts},
        )

    # 2. No passages retrieved
    if not passages:
        return EvidenceAssessment(
            state=EvidenceState.NO_RELEVANT_EVIDENCE,
            abstained=True,
            reason_code="NO_RELEVANT_EVIDENCE",
            explanation="No candidate evidence was retrieved for this query.",
            supporting_passage_ids=[],
            signals={"domains": analysis.domains, "concepts": analysis.concepts},
        )

    # 3. Extract query entities (only required types)
    entities = extract_query_entities(query, analysis)
    specific_claim = has_specific_claim_intent(query)

    # 4. Check entity coverage in passages (required entities only)
    entity_check = check_entity_in_passages(entities, passages, top_k=10)
    coverage = entity_check["coverage_ratio"]

    # 5. Passage quality signals
    quality = compute_passage_quality_signals(passages, top_k=5)

    # 6. Decision logic
    signals = {
        "query": query,
        "domains": analysis.domains,
        "concepts": analysis.concepts,
        "entities_extracted": [e for e, _, _ in entities],
        "required_entities": [e for e, _, r in entities if r],
        "entity_coverage": round(coverage, 4),
        "entities_found": [e for e, _ in entity_check["entities_found"]],
        "entities_missing": [e for e, _ in entity_check["entities_missing"]],
        "specific_claim_intent": specific_claim,
        "passage_quality": quality,
        "concept_coverage": response.diagnostics.concept_coverage,
    }

    # Support passage IDs for citations
    supporting_ids = [
        p.chunk_id for p in passages[:5]
        if p.final_score and p.final_score >= min_top_passage_score
    ]

    # --- Decision tree ---

    # If specific entities are required but missing from passages -> insufficient
    if specific_claim and require_entity_for_specific_claims:
        if coverage < entity_coverage_threshold and entity_check["total_required"] > 0:
            missing_entities = [e for e, _ in entity_check["entities_missing"][:3]]
            return EvidenceAssessment(
                state=EvidenceState.INSUFFICIENT_EVIDENCE,
                abstained=True,
                reason_code="INSUFFICIENT_ENTITY_COVERAGE",
                explanation=(
                    f"Query asks for specific information ({', '.join(missing_entities)}) "
                    f"but retrieved passages do not contain these entities."
                ),
                supporting_passage_ids=supporting_ids,
                signals=signals,
            )

    # If no entities extracted but low passage quality -> insufficient
    if not entities and quality["best_score"] < min_top_passage_score:
        return EvidenceAssessment(
            state=EvidenceState.INSUFFICIENT_EVIDENCE,
            abstained=True,
            reason_code="LOW_EVIDENCE_QUALITY",
            explanation="No specific entities identified in query, and best evidence score is below threshold.",
            supporting_passage_ids=supporting_ids,
            signals=signals,
        )

    # If concept coverage is very low and no entities matched -> insufficient
    cc = response.diagnostics.concept_coverage
    if cc is not None and cc < 0.1 and coverage == 0.0 and entity_check["total_required"] > 0:
        return EvidenceAssessment(
            state=EvidenceState.INSUFFICIENT_EVIDENCE,
            abstained=True,
            reason_code="LOW_CONCEPT_AND_ENTITY_COVERAGE",
            explanation="Both query concept coverage and entity coverage are very low.",
            supporting_passage_ids=supporting_ids,
            signals=signals,
        )

    # Default: sufficient evidence
    return EvidenceAssessment(
        state=EvidenceState.SUFFICIENT,
        abstained=False,
        reason_code="SUFFICIENT_EVIDENCE",
        explanation="Retrieved passages contain relevant evidence for the query.",
        supporting_passage_ids=supporting_ids,
        signals=signals,
    )


# --- Integration helper -----------------------------------------------------

def apply_evidence_assessment(response: RetrievalResponse, **kwargs) -> RetrievalResponse:
    """Apply evidence assessment to a retrieval response."""
    assessment = assess_evidence_sufficiency(response, **kwargs)

    new_diagnostics = response.diagnostics.model_copy()
    new_diagnostics.evidence_assessment = {
        "state": assessment.state.value,
        "abstained": assessment.abstained,
        "reason_code": assessment.reason_code,
        "explanation": assessment.explanation,
        "supporting_passage_ids": assessment.supporting_passage_ids,
        "signals": assessment.signals,
        "version": assessment.version,
    }

    final_abstained = response.abstained or assessment.abstained
    final_reason = response.abstain_reason
    if assessment.abstained and not response.abstained:
        final_reason = f"{assessment.reason_code}: {assessment.explanation}"
    elif response.abstained and assessment.abstained:
        final_reason = f"{response.abstain_reason}; {assessment.reason_code}: {assessment.explanation}"

    return RetrievalResponse(
        query=response.query,
        analysis=response.analysis,
        passages=response.passages,
        citations=response.citations,
        context=response.context,
        abstained=final_abstained,
        abstain_reason=final_reason,
        diagnostics=new_diagnostics,
    )