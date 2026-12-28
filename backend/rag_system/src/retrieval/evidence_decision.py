"""Overall evidence decision aggregation from claim-level verifications.

Aggregates per-claim verification labels into an overall evidence state and a
safe abstention recommendation.

Recommended overall states:
  - SUFFICIENT: all essential claims supported.
  - PARTIALLY_SUFFICIENT: some essential claims only partially supported,
    none contradicted/not-found.
  - INSUFFICIENT: one or more essential claims not found or insufficient;
    no reliable determination.
  - CONTRADICTED: one or more essential claims contradicted.
  - CONFLICTING_EVIDENCE: genuinely incompatible evidence under comparable
    conditions (only when real contradiction detected).

Supplementary claims never compensate for an unsupported essential claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.retrieval.claims import Claim
from src.retrieval.evidence_verification import (
    ClaimVerification,
    EvidenceLabel,
)


class OverallState(str, __import__("enum").Enum):
    SUFFICIENT = "SUFFICIENT"
    PARTIALLY_SUFFICIENT = "PARTIALLY_SUFFICIENT"
    INSUFFICIENT = "INSUFFICIENT"
    CONTRADICTED = "CONTRADICTED"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


@dataclass(frozen=True)
class OverallDecision:
    state: OverallState
    abstain: bool
    rationale: str
    essential_claims: list[str] = field(default_factory=list)
    supported_essential: int = 0
    total_essential: int = 0
    per_claim: dict[str, EvidenceLabel] = field(default_factory=dict)
    contradiction_claims: list[str] = field(default_factory=list)
    unsupported_essential: list[str] = field(default_factory=list)


def aggregate(
    claims: list[Claim],
    verifications: dict[str, ClaimVerification],
) -> OverallDecision:
    """Aggregate claim verifications into an overall evidence decision."""
    essential = [c for c in claims if c.essential]
    per_claim = {v.claim_id: v.label for v in verifications.values()}

    supported_essential = 0
    unsupported_essential: list[str] = []
    contradiction_claims: list[str] = []
    any_partial_essential = False
    any_not_found_essential = False
    any_insufficient_essential = False

    for c in essential:
        v = verifications.get(c.claim_id)
        label = v.label if v is not None else EvidenceLabel.NOT_FOUND
        if label == EvidenceLabel.SUPPORTED:
            supported_essential += 1
        elif label == EvidenceLabel.CONTRADICTED:
            contradiction_claims.append(c.claim_id)
        elif label == EvidenceLabel.NOT_FOUND:
            unsupported_essential.append(c.claim_id)
            any_not_found_essential = True
        elif label == EvidenceLabel.INSUFFICIENT:
            unsupported_essential.append(c.claim_id)
            any_insufficient_essential = True
        elif label == EvidenceLabel.PARTIALLY_SUPPORTED:
            unsupported_essential.append(c.claim_id)
            any_partial_essential = True

    total_essential = len(essential)

    # Decision rules.
    if contradiction_claims:
        state = OverallState.CONTRADICTED
        abstain = True
        rationale = (
            "One or more essential claims are contradicted by retrieved evidence."
        )
    elif any_not_found_essential or any_insufficient_essential:
        state = OverallState.INSUFFICIENT
        abstain = True
        rationale = (
            "One or more essential claims are not found or insufficiently "
            "supported; no reliable determination can be made."
        )
    elif any_partial_essential:
        state = OverallState.PARTIALLY_SUFFICIENT
        abstain = True
        rationale = (
            "Some essential claims are only partially supported; evidence is "
            "not sufficient for an affirmative conclusion."
        )
    elif supported_essential == total_essential and total_essential > 0:
        state = OverallState.SUFFICIENT
        abstain = False
        rationale = "All essential claims are supported by retrieved evidence."
    else:
        # No essential claims (or none verifiable): treat as insufficient.
        state = OverallState.INSUFFICIENT
        abstain = True
        rationale = "No essential claims were verified as supported."

    return OverallDecision(
        state=state,
        abstain=abstain,
        rationale=rationale,
        essential_claims=[c.claim_id for c in essential],
        supported_essential=supported_essential,
        total_essential=total_essential,
        per_claim=per_claim,
        contradiction_claims=contradiction_claims,
        unsupported_essential=unsupported_essential,
    )
