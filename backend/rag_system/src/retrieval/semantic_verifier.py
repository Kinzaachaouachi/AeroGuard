"""LLM-backed semantic claim verifier (RAG-EVAL-04T).

Implements the existing :class:`~src.retrieval.evidence_verification.ClaimVerifier`
contract on top of a provider-independent :class:`SemanticProvider`.

The verifier never invents provenance: document IDs and page numbers are
derived from the passage objects that were actually supplied, not from the
model. Any output that references an unknown passage, violates the schema,
or comes from a failed provider is rejected and mapped to an explicit failure
with an ``INSUFFICIENT`` label. A failed semantic verification is never
reported as success.
"""
from __future__ import annotations

import time

from src.retrieval.claims import Claim, PassageEvidence
from src.retrieval.evidence_verification import (
    ClaimVerification,
    ClaimVerifier,
    EvidenceLabel,
    VerificationFailure,
    VerificationStatus,
)
from src.retrieval.verification_prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from src.retrieval.verification_providers import (
    SemanticProvider,
    SemanticRequest,
    VerificationProviderError,
)
from src.retrieval.verification_schema import OutputValidationError, parse_assessment

_BACKEND_FAILURES = {
    VerificationFailure.NO_PROVIDER,
    VerificationFailure.PROVIDER_UNAVAILABLE,
    VerificationFailure.AUTH_FAILURE,
    VerificationFailure.MODEL_UNAVAILABLE,
}


class SemanticVerifier(ClaimVerifier):
    """Semantic claim verification backed by a configurable provider."""

    def __init__(
        self,
        provider: SemanticProvider,
        *,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.provider = provider
        self.prompt_version = prompt_version

    @property
    def name(self) -> str:
        return f"semantic:{self.provider.provider_name}"

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def model(self) -> str:
        return self.provider.model

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "provider": self.provider.provider_name,
            "model": self.provider.model,
            "prompt_version": self.prompt_version,
            "provider_available": self.provider.available(),
        }

    def verify(self, claim: Claim, passages: list[PassageEvidence]) -> ClaimVerification:
        if not passages:
            return ClaimVerification(
                claim_id=claim.claim_id,
                label=EvidenceLabel.NOT_FOUND,
                passage_ids=[],
                document_ids=[],
                page_numbers=[],
                rationale=(
                    f"No retrieved passages were associated with claim "
                    f"'{claim.text}'; semantic verifier was not invoked."
                ),
                method="semantic",
                status=VerificationStatus.COMPLETED,
                backend=self.name,
                model=self.provider.model,
                prompt_version=self.prompt_version,
                provider=self.provider.provider_name,
            )

        request = SemanticRequest(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(claim, passages),
            model=self.provider.model,
            timeout=self.provider.timeout,
            prompt_version=self.prompt_version,
        )
        by_chunk = {p.chunk_id: p for p in passages}
        allowed_ids = set(by_chunk)
        started = time.perf_counter()

        try:
            response = self.provider.complete(request)
        except VerificationProviderError as exc:
            return self._failure(claim, exc.failure, exc.message)
        except Exception as exc:  # pragma: no cover - defensive
            return self._failure(
                claim,
                VerificationFailure.INTERNAL_ERROR,
                f"unexpected verifier error: {type(exc).__name__}",
            )

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        try:
            assessment = parse_assessment(
                response.text,
                expected_claim_id=claim.claim_id,
                allowed_passage_ids=allowed_ids,
            )
        except OutputValidationError as exc:
            return self._failure(
                claim,
                exc.kind,
                exc.message,
                latency_ms=latency_ms,
                usage=response.usage,
                provider_model=response.model,
            )
        except Exception as exc:  # pragma: no cover - defensive
            return self._failure(
                claim,
                VerificationFailure.INTERNAL_ERROR,
                f"unexpected validation error: {type(exc).__name__}",
                latency_ms=latency_ms,
                usage=response.usage,
            )

        referenced = [by_chunk[pid] for pid in assessment.evidence_passage_ids]
        return ClaimVerification(
            claim_id=claim.claim_id,
            label=EvidenceLabel(assessment.label),
            passage_ids=[p.chunk_id for p in referenced],
            document_ids=list(dict.fromkeys(p.document_id for p in referenced)),
            page_numbers=list(dict.fromkeys(p.page_start for p in referenced)),
            rationale=assessment.rationale,
            assumptions=list(assessment.missing_assumptions),
            conditions=list(assessment.engineering_conditions),
            method="semantic",
            status=VerificationStatus.COMPLETED,
            backend=self.name,
            model=response.model or self.provider.model,
            supported_portions=assessment.supported_portions,
            unsupported_portions=assessment.unsupported_portions,
            confidence=assessment.confidence,
            failure_kind=VerificationFailure.NONE,
            prompt_version=self.prompt_version,
            provider=self.provider.provider_name,
            usage=response.usage,
            latency_ms=latency_ms,
            raw_label=assessment.label,
        )

    def _failure(
        self,
        claim: Claim,
        failure: VerificationFailure,
        message: str,
        *,
        latency_ms: float | None = None,
        usage: dict | None = None,
        provider_model: str | None = None,
    ) -> ClaimVerification:
        status = (
            VerificationStatus.BACKEND_UNAVAILABLE
            if failure in _BACKEND_FAILURES
            else VerificationStatus.ERROR
        )
        return ClaimVerification(
            claim_id=claim.claim_id,
            label=EvidenceLabel.INSUFFICIENT,
            passage_ids=[],
            document_ids=[],
            page_numbers=[],
            rationale=(
                f"Semantic verification did not produce a trustworthy result "
                f"({failure.value}): {message}"
            ),
            method="semantic",
            status=status,
            backend=self.name,
            model=provider_model or self.provider.model,
            failure_kind=failure,
            prompt_version=self.prompt_version,
            provider=self.provider.provider_name,
            usage=usage,
            latency_ms=latency_ms,
        )
