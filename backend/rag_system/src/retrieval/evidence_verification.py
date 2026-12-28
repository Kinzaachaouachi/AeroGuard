"""Claim-level evidence verification interface and implementations.

Provides a modular verification layer that assesses whether retrieved passages
support, partially support, contradict, or fail to support individual
engineering claims.

Backends:
  - MockVerifier: programmable deterministic verifier for testing.
  - DeterministicVerifier: rule-based verification (entities, numerical
    values, units, conditions). No LLM, no embeddings.
  - LLMVerifier: interface stub. The repository has no LLM/provider
    integration suitable for claim verification, so this backend is not
    wired into routine retrieval and raises NotImplementedError until a
    provider is configured. Documented, not faked.

Routine retrieval does NOT depend on any verifier backend; verification is
opt-in via configuration.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.retrieval.claims import Claim, ClaimType, NumericalValue, PassageEvidence
from src.retrieval.evidence_assessment import _normalize_text


class EvidenceLabel(str, __import__("enum").Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_FOUND = "NOT_FOUND"
    INSUFFICIENT = "INSUFFICIENT"


class VerificationStatus(str, __import__("enum").Enum):
    COMPLETED = "COMPLETED"
    UNVERIFIABLE = "UNVERIFIABLE"
    ERROR = "ERROR"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"


class VerificationFailure(str, __import__("enum").Enum):
    """Explicit verification failure taxonomy (EVAL-04T).

    A failure is never silently converted into a reliable semantic result.
    """
    NONE = "NONE"
    NO_PROVIDER = "NO_PROVIDER"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    AUTH_FAILURE = "AUTH_FAILURE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    RATE_LIMITED = "RATE_LIMITED"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    UNKNOWN_PASSAGE_REFERENCE = "UNKNOWN_PASSAGE_REFERENCE"
    SCHEMA_VALIDATION_FAILURE = "SCHEMA_VALIDATION_FAILURE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


@dataclass(frozen=True)
class ClaimVerification:
    """Result of verifying one claim against associated passages."""
    claim_id: str
    label: EvidenceLabel
    passage_ids: list[int]
    document_ids: list[int]
    page_numbers: list[int]
    rationale: str
    assumptions: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    method: str = "deterministic"
    status: VerificationStatus = VerificationStatus.COMPLETED
    backend: str = "deterministic"
    model: str | None = None
    # --- EVAL-04T semantic verification metadata (all optional) ------------
    supported_portions: str = ""
    unsupported_portions: str = ""
    confidence: float | None = None
    failure_kind: VerificationFailure = VerificationFailure.NONE
    prompt_version: str | None = None
    provider: str | None = None
    usage: dict[str, Any] | None = None
    latency_ms: float | None = None
    raw_label: str | None = None

    @property
    def failed(self) -> bool:
        return (
            self.status in {
                VerificationStatus.ERROR,
                VerificationStatus.BACKEND_UNAVAILABLE,
            }
            or self.failure_kind != VerificationFailure.NONE
        )


class ClaimVerifier(ABC):
    """Interface for claim-level evidence verification."""

    @property
    @abstractmethod
    def name(self) -> str:  # pragma: no cover - interface
        ...

    @abstractmethod
    def verify(
        self,
        claim: Claim,
        passages: list[PassageEvidence],
    ) -> ClaimVerification:  # pragma: no cover - interface
        ...


# ---------------------------------------------------------------------------
# Mock verifier (deterministic, for testing)
# ---------------------------------------------------------------------------


class MockVerifier(ClaimVerifier):
    """Programmable verifier returning canned results keyed by claim text."""

    def __init__(self, responses: dict[str, ClaimVerification] | None = None) -> None:
        self._responses = responses or {}
        self.calls: list[tuple[str, int]] = []

    @property
    def name(self) -> str:
        return "mock"

    def set(self, claim_text_or_id: str, verification: ClaimVerification) -> None:
        self._responses[claim_text_or_id] = verification

    def verify(self, claim: Claim, passages: list[PassageEvidence]) -> ClaimVerification:
        self.calls.append((claim.claim_id, len(passages)))
        key = claim.claim_id
        if key in self._responses:
            return self._responses[key]
        if claim.normalized_text in self._responses:
            return self._responses[claim.normalized_text]
        return ClaimVerification(
            claim_id=claim.claim_id,
            label=EvidenceLabel.INSUFFICIENT,
            passage_ids=[p.chunk_id for p in passages],
            document_ids=list(dict.fromkeys(p.document_id for p in passages)),
            page_numbers=[p.page_start for p in passages],
            rationale="No canned response for this claim.",
            method="mock",
            status=VerificationStatus.COMPLETED,
            backend="mock",
        )


# ---------------------------------------------------------------------------
# Deterministic verifier (rule-based, no LLM / embeddings)
# ---------------------------------------------------------------------------


_NUM_RE = re.compile(r"\b([0-9]+(?:\.[0-9]+)?)\b\s*([a-zA-Z%/.\-]+)?", re.IGNORECASE)

# Certification / airworthiness / compliance terms required to support a
# certification claim. Mere configuration mention is not certification evidence.
_CERT_TERMS = [
    r"\bcertified\b", r"\bcertification\b", r"\bairworthiness\b",
    r"\bcompliance\b", r"\bfar\b", r"\beasa\b", r"\bcs-\s*\d\b",
    r"\bpart\s*\d+\b",
]

# Words that signal the passage qualifies a value under a specific
# configuration / condition (so a differing value is conditional evidence,
# not an automatic contradiction).
_CONDITION_DIFF_RE = re.compile(
    r"\b(variant|model|version|configuration|derivative|series|at mach|under|for the|in the)\b",
    re.IGNORECASE,
)


def _numbers(text: str) -> list[tuple[float, str | None, str]]:
    out: list[tuple[float, str | None, str]] = []
    for match in _NUM_RE.finditer(text):
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        unit = match.group(2)
        # Skip bare small integers (ids, section numbers) without a unit.
        if unit is None and value == int(value) and value < 100:
            continue
        if unit is not None:
            unit = unit.strip(".,;:)")
        out.append((value, (unit or "").strip() or None, match.group(0)))
    return out


class DeterministicVerifier(ClaimVerifier):
    """Rule-based claim verification.

    Heuristics:
    - SUPPORTED: claim entities and key numerical values/conditions appear in
      an associated passage under comparable conditions.
    - PARTIALLY_SUPPORTED: entities appear but a required condition/value is
      absent, or support comes from a passage under different conditions.
    - CONTRADICTED: a passage gives a conflicting numerical value for the same
      claim under comparable conditions.
    - NOT_FOUND: no associated passage.
    - INSUFFICIENT: evidence exists but cannot establish/refute reliably.
    """

    def __init__(self, numerical_tolerance: float = 0.05) -> None:
        self.numerical_tolerance = numerical_tolerance

    @property
    def name(self) -> str:
        return "deterministic"

    def verify(self, claim: Claim, passages: list[PassageEvidence]) -> ClaimVerification:
        if not passages:
            return ClaimVerification(
                claim_id=claim.claim_id,
                label=EvidenceLabel.NOT_FOUND,
                passage_ids=[],
                document_ids=[],
                page_numbers=[],
                rationale=(
                    f"No retrieved passages associated with claim '{claim.text}'."
                ),
                method="deterministic",
                status=VerificationStatus.COMPLETED,
                backend="deterministic",
                model=None,
            )

        claim_text = claim.normalized_text
        claim_entities = set(claim.entities)
        claim_nums = claim.numerical_values
        claim_type = claim.claim_type
        cert_required = claim_type == ClaimType.CERTIFICATION

        best_label = EvidenceLabel.INSUFFICIENT
        best_rationale = "Evidence present but insufficient to establish the claim reliably."
        best_passages: list[PassageEvidence] = []
        contradicted = False
        partially = False

        for p in passages:
            ptext = p.normalized_text
            matched_entities = [e for e in claim_entities if e in ptext]
            p_nums = _numbers(ptext)

            # Certification claims require certification/airworthiness terms in
            # the passage; mere configuration mention is not certification evidence.
            cert_ok = True
            if cert_required:
                cert_ok = any(
                    re.search(term, ptext) for term in _CERT_TERMS
                )

            # Does the passage qualify the value under a specific configuration
            # or condition? If so, a differing value is conditional evidence,
            # not an automatic contradiction.
            condition_diff = bool(_CONDITION_DIFF_RE.search(ptext))

            # Entity coverage.
            entity_ok = bool(claim_entities) and all(
                e in ptext for e in claim_entities
            )

            # Numerical consistency: claim values vs passage values.
            num_consistent = True
            num_conflict = False
            num_present = False
            for cn in claim_nums:
                cval, cunit, _craw = cn.value, cn.unit, cn.raw
                found_match = False
                for pval, punit, _praw in p_nums:
                    if cunit and punit and cunit.lower() != punit.lower():
                        continue  # different units -> not directly comparable
                    if abs(cval - pval) <= max(self.numerical_tolerance * abs(cval), 1e-9):
                        found_match = True
                        num_present = True
                        break
                    if cunit == punit and abs(cval - pval) > max(self.numerical_tolerance * abs(cval), 1e-9):
                        num_conflict = True  # same units, different value
                if not found_match:
                    num_consistent = False

            if num_conflict:
                if condition_diff:
                    # Same quantity under a different configuration/condition:
                    # conditional evidence, not an automatic contradiction.
                    partially = True
                    if best_label != EvidenceLabel.SUPPORTED:
                        best_label = EvidenceLabel.PARTIALLY_SUPPORTED
                        best_rationale = (
                            f"Passage {p.chunk_id} reports a different value for "
                            f"claim '{claim.text}' under a different configuration "
                            f"or condition."
                        )
                        best_passages = [p]
                else:
                    contradicted = True
                    best_label = EvidenceLabel.CONTRADICTED
                    best_rationale = (
                        f"Passage {p.chunk_id} reports a conflicting numerical value "
                        f"for claim '{claim.text}' under comparable conditions."
                    )
                    best_passages = [p]
                continue

            support_ok = (
                entity_ok
                and num_consistent
                and cert_ok
                and (not claim_nums or num_present)
            )
            if support_ok:
                best_label = EvidenceLabel.SUPPORTED
                best_rationale = (
                    f"Passage {p.chunk_id} contains the claim entities and "
                    f"numerical values for '{claim.text}'."
                )
                best_passages = [p]
                break  # direct support found
            elif matched_entities or num_present:
                if cert_required and not cert_ok:
                    # Configuration mentioned but certification evidence absent:
                    # does not establish the certification claim.
                    if best_label == EvidenceLabel.INSUFFICIENT:
                        best_rationale = (
                            f"Passage {p.chunk_id} mentions the configuration of "
                            f"claim '{claim.text}' but no certification evidence."
                        )
                        best_passages = [p]
                else:
                    partially = True
                    if best_label != EvidenceLabel.SUPPORTED:
                        best_label = EvidenceLabel.PARTIALLY_SUPPORTED
                        best_rationale = (
                            f"Passage {p.chunk_id} mentions some entities of "
                            f"'{claim.text}' but lacks a required condition or value."
                        )
                        best_passages = [p]
            else:
                if best_label == EvidenceLabel.INSUFFICIENT:
                    best_rationale = (
                        f"Passage {p.chunk_id} is associated with claim "
                        f"'{claim.text}' but does not establish it."
                    )
                    best_passages = [p]

        if contradicted:
            label = EvidenceLabel.CONTRADICTED
            rationale = best_rationale
        elif best_label == EvidenceLabel.SUPPORTED:
            label = EvidenceLabel.SUPPORTED
            rationale = best_rationale
        elif partially:
            label = EvidenceLabel.PARTIALLY_SUPPORTED
            rationale = best_rationale
        else:
            label = EvidenceLabel.INSUFFICIENT
            rationale = best_rationale

        return ClaimVerification(
            claim_id=claim.claim_id,
            label=label,
            passage_ids=[p.chunk_id for p in best_passages],
            document_ids=list(dict.fromkeys(p.document_id for p in best_passages)),
            page_numbers=[p.page_start for p in best_passages],
            rationale=rationale,
            assumptions=list(claim.assumptions),
            conditions=list(claim.conditions),
            method="deterministic",
            status=VerificationStatus.COMPLETED,
            backend="deterministic",
            model=None,
        )


# ---------------------------------------------------------------------------
# LLM verifier stub (no provider available in repository)
# ---------------------------------------------------------------------------


class LLMVerifier(ClaimVerifier):
    """Claim verification via an LLM provider.

    NOT IMPLEMENTED: the repository exposes only embedding providers
    (src/embeddings/*); there is no LLM/chat provider abstraction suitable
    for claim verification. This stub preserves the interface so a future
    provider can be plugged in without changing callers. Routine retrieval
    does not use this backend.
    """

    def __init__(self, provider: Any = None, model: str | None = None) -> None:
        self._provider = provider
        self.model = model

    @property
    def name(self) -> str:
        return "llm"

    def verify(self, claim: Claim, passages: list[PassageEvidence]) -> ClaimVerification:
        raise NotImplementedError(
            "LLM-based claim verification is not implemented: no LLM/provider "
            "abstraction exists in the repository. Configure a provider or use "
            "the deterministic/mock verifier instead."
        )
