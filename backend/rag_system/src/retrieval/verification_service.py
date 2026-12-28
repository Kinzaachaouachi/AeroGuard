"""Evidence verification service.

Orchestrates claim extraction, claim<->passage evidence association, per-claim
verification, and overall evidence decision aggregation.

Backends:
  - deterministic : rule-based (always available, offline).
  - mock          : programmable, for tests.
  - semantic / openrouter / ollama / nvidia : LLM-backed via a provider (EVAL-04T).

The service is independently callable so the retrieval orchestrator can consume
it without coupling retrieval to a provider. Verification remains opt-in.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from src.retrieval.claims import Claim, associate_evidence, extract_claims
from src.retrieval.evidence_decision import OverallDecision, aggregate
from src.retrieval.evidence_verification import (
    ClaimVerification,
    ClaimVerifier,
    DeterministicVerifier,
    EvidenceLabel,
    LLMVerifier,
    MockVerifier,
    VerificationFailure,
    VerificationStatus,
)
from src.retrieval.semantic_verifier import SemanticVerifier
from src.retrieval.verification_providers import (
    SemanticProvider,
    build_semantic_provider,
    provider_from_settings,
)
from src.schemas.retrieval import EvidencePassage

_SEMANTIC_BACKENDS = {"semantic", "openrouter", "ollama", "nvidia", "llm"}


@dataclass
class VerificationResult:
    claims: list[Claim]
    verifications: dict[str, Any]  # claim_id -> ClaimVerification
    decision: OverallDecision
    backend: str
    model: str | None
    # --- EVAL-04T observability (defaults preserve EVAL-04S callers) -------
    provider: str | None = None
    prompt_version: str | None = None
    verification_available: bool = True
    semantic_available: bool = False
    failure_kind: str | None = None
    used_fallback: bool = False
    fallback_reason: str | None = None

    @property
    def failures(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for cid, v in self.verifications.items():
            fk = getattr(v, "failure_kind", VerificationFailure.NONE)
            if fk != VerificationFailure.NONE:
                out[cid] = fk.value
        return out


def _make_provider(
    backend: str,
    model: str | None,
    *,
    settings: Any = None,
    provider: SemanticProvider | None = None,
) -> SemanticProvider:
    if provider is not None:
        return provider
    if settings is not None:
        built = provider_from_settings(settings)
        # Explicit backend selection (openrouter/ollama) overrides settings.
        name = backend.strip().lower()
        if name in {"openrouter", "ollama", "nvidia"} and built.provider_name != name:
            return build_semantic_provider(
                provider=name,
                model=model or getattr(settings, "llm_model", None),
                base_url=getattr(settings, "llm_base_url", None),
                api_key=getattr(settings, "llm_api_key", None),
                timeout=float(getattr(settings, "llm_timeout", 60.0) or 60.0),
                max_tokens=int(getattr(settings, "llm_max_tokens", 1200) or 1200),
            )
        if model and built.model != model:
            return build_semantic_provider(
                provider=built.provider_name,
                model=model,
                base_url=getattr(settings, "llm_base_url", None),
                api_key=getattr(settings, "llm_api_key", None),
                timeout=float(getattr(settings, "llm_timeout", 60.0) or 60.0),
                max_tokens=int(getattr(settings, "llm_max_tokens", 1200) or 1200),
            )
        return built
    name = backend.strip().lower()
    if name in {"openrouter", "ollama", "nvidia"}:
        return build_semantic_provider(provider=name, model=model)
    return build_semantic_provider(
        provider=(name if name == "semantic" else "none"), model=model
    )


def build_verifier(
    backend: str = "deterministic",
    model: str | None = None,
    *,
    settings: Any = None,
    provider: SemanticProvider | None = None,
) -> ClaimVerifier:
    """Build a verifier backend.

    ``deterministic`` and ``mock`` are always available offline. Semantic
    backends require an explicitly configured provider; if configuration is
    missing an unavailable provider is returned and verification fails safely
    rather than silently substituting another backend.
    """
    name = (backend or "deterministic").strip().lower()
    if name == "mock":
        return MockVerifier()
    if name == "deterministic":
        return DeterministicVerifier()
    if name == "llm":
        # Preserve the historical interface; the stub raises if invoked.
        return LLMVerifier(provider=None, model=model)
    if name in _SEMANTIC_BACKENDS:
        chosen = _make_provider(name, model, settings=settings, provider=provider)
        return SemanticVerifier(chosen)
    raise ValueError(f"unknown verification backend: {backend!r}")


class EvidenceVerificationService:
    """Claim-level evidence verification service."""

    def __init__(
        self,
        backend: str = "deterministic",
        model: str | None = None,
        *,
        settings: Any = None,
        provider: SemanticProvider | None = None,
        fallback: str | None = None,
    ) -> None:
        self.backend = backend
        self.model = model
        self.settings = settings
        self.verifier = build_verifier(
            backend, model, settings=settings, provider=provider
        )
        configured_fallback = (
            fallback
            if fallback is not None
            else getattr(settings, "verifier_fallback", "none")
        )
        self.fallback = (configured_fallback or "none").strip().lower()

    @property
    def _is_semantic(self) -> bool:
        return isinstance(self.verifier, SemanticVerifier) or self.backend.lower() in _SEMANTIC_BACKENDS

    def verify(
        self,
        query: str,
        passages: list[EvidencePassage],
        domains: list[str] | None = None,
        concepts: list[str] | None = None,
    ) -> VerificationResult:
        from src.schemas.retrieval import QueryAnalysis

        analysis = QueryAnalysis(
            original_query=query,
            domains=domains or [],
            concepts=concepts or [],
            acronyms={},
            numeric_constraints=[],
            intent="general",
            answer_type="explanation",
            suggested_filters={},
            notes=[],
        )
        claims = extract_claims(query, analysis)
        evidence_map = associate_evidence(claims, passages)

        verifications: dict[str, ClaimVerification] = {}
        for claim in claims:
            passages_for_claim = evidence_map.get(claim.claim_id, [])
            try:
                verifications[claim.claim_id] = self.verifier.verify(
                    claim, passages_for_claim
                )
            except Exception as exc:  # pragma: no cover - defensive
                verifications[claim.claim_id] = ClaimVerification(
                    claim_id=claim.claim_id,
                    label=EvidenceLabel.INSUFFICIENT,
                    passage_ids=[],
                    document_ids=[],
                    page_numbers=[],
                    rationale=(
                        "Verification raised an unexpected error: "
                        f"{type(exc).__name__}"
                    ),
                    method=self.verifier.name,
                    status=VerificationStatus.ERROR,
                    backend=self.verifier.name,
                    model=self.model,
                    failure_kind=VerificationFailure.INTERNAL_ERROR,
                )

        provider = getattr(self.verifier, "provider_name", None)
        prompt_version = getattr(self.verifier, "prompt_version", None)
        model = getattr(self.verifier, "model", None) or self.model

        primary_successful = self._successful(verifications)
        failure_kind = self._first_failure(verifications)
        used_fallback = False
        fallback_reason = None

        # Explicit, observable fallback only. Never silent.
        if (
            self._is_semantic
            and not primary_successful
            and self.fallback == "deterministic"
        ):
            used_fallback = True
            fallback_reason = (
                f"semantic provider failed ({failure_kind or 'unknown'}); "
                "deterministic fallback was explicitly configured"
            )
            det = DeterministicVerifier()
            for claim in claims:
                passages_for_claim = evidence_map.get(claim.claim_id, [])
                base = det.verify(claim, passages_for_claim)
                verifications[claim.claim_id] = replace(
                    base,
                    method="deterministic-fallback",
                    provider=provider,
                )

        decision = aggregate(claims, verifications)
        final_successful = self._successful(verifications)
        return VerificationResult(
            claims=claims,
            verifications=verifications,
            decision=decision,
            backend=self.verifier.name,
            model=model,
            provider=provider,
            prompt_version=prompt_version,
            verification_available=bool(final_successful),
            semantic_available=bool(self._is_semantic and primary_successful),
            failure_kind=failure_kind,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    def verify_claim(
        self,
        claim: Claim,
        passages: list[EvidencePassage],
    ) -> Any:
        """Verify a single claim against its associated passages."""
        return self.verifier.verify(
            claim, [_to_passage_evidence(p) for p in passages]
        )

    @staticmethod
    def _successful(verifications: dict[str, ClaimVerification]) -> list[str]:
        return [
            cid
            for cid, v in verifications.items()
            if v.status == VerificationStatus.COMPLETED
            and getattr(v, "failure_kind", VerificationFailure.NONE)
            == VerificationFailure.NONE
        ]

    @staticmethod
    def _first_failure(verifications: dict[str, ClaimVerification]) -> str | None:
        for v in verifications.values():
            fk = getattr(v, "failure_kind", VerificationFailure.NONE)
            if fk != VerificationFailure.NONE:
                return fk.value
        return None


def _to_passage_evidence(p: EvidencePassage):
    from src.retrieval.claims import PassageEvidence

    return PassageEvidence(
        chunk_id=p.chunk_id,
        document_id=p.document_id,
        filename=p.filename,
        page_start=p.page_start,
        page_end=p.page_end,
        text=p.text or "",
        normalized_text="",
        score=p.final_score,
        heading=getattr(p, "heading", None),
    )
