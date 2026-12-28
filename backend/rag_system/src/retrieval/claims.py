"""Claim-level evidence representation and extraction.

This module introduces a structured internal representation for the engineering
claims/requirements expressed in a retrieval query, plus deterministic claim
extraction and claim<->passage evidence association.

It does NOT use semantic embeddings or LLMs. Claim decomposition is
rule-based and conservative: when a query cannot be reliably decomposed, the
original query is preserved as a single claim rather than inventing claims.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.retrieval.evidence_assessment import extract_query_entities, _SPECIFIC_CLAIM_KEYWORDS
from src.schemas.retrieval import EvidencePassage, QueryAnalysis


class ClaimType(str, __import__("enum").Enum):
    CONFIGURATION = "configuration"
    ATTRIBUTE_VALUE = "attribute_value"
    CERTIFICATION = "certification"
    PERFORMANCE = "performance"
    COMPARISON = "comparison"
    GENERAL = "general"


# Technical attributes the extractor recognises as atomic attribute claims.
_ATTRIBUTE_PATTERNS = [
    (r"\bmaximum takeoff weight\b|\bmtow\b|\bmax takeoff\b", "maximum takeoff weight"),
    (r"\bfatigue life\b", "fatigue life"),
    (r"\bdrag reduction\b", "drag reduction"),
    (r"\bstall (?:behaviour|behavior|speed|onset)\b", "stall behaviour"),
    (r"\blift\b", "lift"),
    (r"\bpower\b", "power"),
    (r"\bspeed\b", "speed"),
    (r"\befficiency\b", "efficiency"),
]

# Certification / airworthiness / compliance signals.
_CERT_PATTERNS = [
    r"\bcertified\b", r"\bcertification\b", r"\bairworthiness\b",
    r"\bcompliance\b", r"\b(easa|far|cs-)\s*\d+\b",
]

# Configuration signals (aircraft / component identity).
_CONFIG_SIGNALS = [
    r"\bhybrid[- ]electric\b", r"\bnaca\s*[- ]?\d{3,4}\b",
    r"\baeroguard\s*\w*\b", r"\bwing.?spar\b", r"\blastup\b",
]

# Numerical value with optional unit, bounded to avoid matching ids like "X1".
_NUM_UNIT_RE = re.compile(
    r"\b([0-9]+(?:\.[0-9]+)?)\b\s*([a-zA-Z%/.\-]+)?", re.IGNORECASE
)


@dataclass(frozen=True)
class NumericalValue:
    value: float
    unit: str | None
    raw: str


@dataclass(frozen=True)
class Claim:
    """A single atomic engineering claim/requirement to verify."""
    claim_id: str
    query: str
    text: str
    normalized_text: str
    claim_type: ClaimType
    essential: bool
    entities: list[str] = field(default_factory=list)
    numerical_values: list[NumericalValue] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PassageEvidence:
    """A retrieved passage associated with a claim."""
    chunk_id: int
    document_id: int
    filename: str
    page_start: int
    page_end: int
    text: str
    normalized_text: str
    score: float | None = None
    heading: str | None = None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _extract_numerical_values(text: str) -> list[NumericalValue]:
    values: list[NumericalValue] = []
    for match in _NUM_UNIT_RE.finditer(text):
        raw = match.group(0)
        num = match.group(1)
        unit = match.group(2)
        try:
            value = float(num)
        except ValueError:
            continue
        # Skip bare small integers (ids, section numbers) without a unit.
        if unit is None and value == int(value) and value < 100:
            continue
        # Skip bare years.
        if unit is None and value == int(value) and 1800 <= value <= 2100:
            continue
        if unit is not None:
            unit = unit.strip(".,;:)")
        values.append(NumericalValue(value=value, unit=(unit or "").strip() or None, raw=raw))
    return values


def _detect_claim_type(text: str) -> ClaimType:
    lowered = text.lower()
    if any(re.search(p, lowered) for p in _CERT_PATTERNS):
        return ClaimType.CERTIFICATION
    for pat, _label in _ATTRIBUTE_PATTERNS:
        if re.search(pat, lowered):
            return ClaimType.ATTRIBUTE_VALUE
    if any(re.search(p, lowered) for p in _CONFIG_SIGNALS):
        return ClaimType.CONFIGURATION
    if any(w in lowered for w in ("compare", "versus", "vs ", "difference", "differ")):
        return ClaimType.COMPARISON
    return ClaimType.GENERAL


def _is_essential(claim_type: ClaimType) -> bool:
    return claim_type in {
        ClaimType.ATTRIBUTE_VALUE,
        ClaimType.CERTIFICATION,
        ClaimType.PERFORMANCE,
        ClaimType.GENERAL,
    }


def extract_claims(query: str, analysis: QueryAnalysis | None = None) -> list[Claim]:
    """Decompose a query into atomic claims.

    Conservative rule-based decomposition. Returns a single claim holding the
    whole query when no specific claim structure is detected.
    """
    lowered = query.lower()
    entities = [e for e, _, _ in extract_query_entities(query, analysis or QueryAnalysis(
        original_query=query, domains=[], concepts=[], acronyms={},
        numeric_constraints=[], intent="general", answer_type="explanation",
        suggested_filters={}, notes=[],
    ))]

    claims: list[Claim] = []
    claim_idx = 0

    def add(text: str, ctype: ClaimType, essential: bool, extra_entities: list[str] | None = None) -> None:
        nonlocal claim_idx
        ents = list(dict.fromkeys((extra_entities or []) + entities))
        claims.append(
            Claim(
                claim_id=f"claim-{claim_idx}",
                query=query,
                text=text,
                normalized_text=_norm(text),
                claim_type=ctype,
                essential=essential,
                entities=ents,
                numerical_values=_extract_numerical_values(text),
                assumptions=[],
                conditions=[],
            )
        )
        claim_idx += 1

    has_cert = any(re.search(p, lowered) for p in _CERT_PATTERNS)
    has_attribute = any(re.search(p, lowered) for p, _ in _ATTRIBUTE_PATTERNS)
    has_config = any(re.search(p, lowered) for p in _CONFIG_SIGNALS)

    # Certification claim.
    if has_cert:
        add(query, ClaimType.CERTIFICATION, essential=True)

    # Attribute value claims (one per recognised attribute).
    for pat, label in _ATTRIBUTE_PATTERNS:
        if re.search(pat, lowered):
            add(f"{label} of the subject", ClaimType.ATTRIBUTE_VALUE, essential=True)

    # Configuration claims.
    if has_config:
        add(query, ClaimType.CONFIGURATION, essential=False)

    if not claims:
        # No reliable decomposition: preserve the whole query as one claim.
        add(query, ClaimType.GENERAL, essential=True)

    return claims


def associate_evidence(
    claims: list[Claim],
    passages: list[EvidencePassage],
    top_k_per_claim: int = 5,
) -> dict[str, list[PassageEvidence]]:
    """Associate retrieved passages with claims by entity/condition overlap.

    A passage is associated with a claim when it shares at least one claim
    entity or a meaningful numerical/condition token. This is a candidate
    generator for the verifier, not a verification decision.
    """
    mapping: dict[str, list[PassageEvidence]] = {c.claim_id: [] for c in claims}
    for claim in claims:
        claim_entities = set(claim.entities)
        claim_nums = claim.numerical_values
        claim_terms = set(claim.normalized_text.split())
        for p in passages[: max(1, top_k_per_claim * len(claims))]:
            ptext = _norm(p.text or "")
            pterms = set(ptext.split())
            matched_entities = claim_entities & {
                e for e in claim_entities if e in ptext
            }
            matched_terms = claim_terms & pterms
            num_match = any(
                n.raw.lower() in ptext for n in claim_nums if n.raw
            )
            if matched_entities or (matched_terms and len(matched_terms) >= 2) or num_match:
                mapping[claim.claim_id].append(
                    PassageEvidence(
                        chunk_id=p.chunk_id,
                        document_id=p.document_id,
                        filename=p.filename,
                        page_start=p.page_start,
                        page_end=p.page_end,
                        text=p.text or "",
                        normalized_text=ptext,
                        score=getattr(p, "final_score", getattr(p, "score", None)),
                        heading=getattr(p, "heading", None),
                    )
                )
    return mapping
