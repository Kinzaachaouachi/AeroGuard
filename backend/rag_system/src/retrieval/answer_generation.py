"""Grounded answer generation over retrieved, verified evidence (RAG-EVAL-05).

The generator consumes the existing provider abstraction from EVAL-04T; it does
not retrieve, does not modify evidence, and never invents provenance. Citation
ids produced by the model are validated against the actually supplied passages,
and document/page metadata is copied from those passages.

Unsafe evidence states (INSUFFICIENT / CONTRADICTED / CONFLICTING_EVIDENCE) are
answered with a deterministic explanation instead of a model call. Provider and
parsing failures never produce a fabricated answer.
"""
from __future__ import annotations

import re
import time
from typing import Any

from src.config import Settings
from src.retrieval.answer_prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from src.retrieval.answer_schema import (
    AnswerFailure,
    AnswerOutputError,
    parse_answer_payload,
)
from src.retrieval.evidence_verification import VerificationFailure
from src.retrieval.verification_providers import (
    SemanticProvider,
    SemanticRequest,
    VerificationProviderError,
    build_semantic_provider,
)
from src.schemas.retrieval import AnswerCitation, EvidencePassage, GeneratedAnswer

_MARKER_RE = re.compile(r"\[P(\d+)\]")
_ANSWERABLE_STATES = {"SUFFICIENT", "PARTIALLY_SUFFICIENT"}
_UNSAFE_STATES = {"INSUFFICIENT", "CONTRADICTED", "CONFLICTING_EVIDENCE"}


def _map_failure(failure: VerificationFailure) -> AnswerFailure:
    try:
        return AnswerFailure(failure.value)
    except ValueError:  # pragma: no cover - defensive
        return AnswerFailure.INTERNAL_ERROR


def _provider_message(message: str) -> str:
    """Keep reused EVAL-04T provider errors answer-generation specific."""
    return message.replace("semantic verification provider", "answer-generation provider")


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = (item or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _citation(passage: EvidencePassage) -> AnswerCitation:
    return AnswerCitation(
        citation_id=passage.citation_id or f"P{passage.chunk_id}",
        passage_id=passage.chunk_id,
        document_id=passage.document_id,
        filename=passage.filename,
        title=passage.title,
        page_start=passage.page_start,
        page_end=passage.page_end,
        heading=passage.heading or passage.section_heading,
        source_path=passage.source_path,
    )


class AnswerGenerator:
    """Generate a grounded answer from retrieved passages and a decision."""

    def __init__(
        self,
        provider: SemanticProvider,
        *,
        prompt_version: str = PROMPT_VERSION,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> None:
        self.provider = provider
        self.prompt_version = prompt_version
        self.max_tokens = max_tokens
        self.temperature = temperature

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def model(self) -> str:
        return self.provider.model

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider.provider_name,
            "model": self.provider.model,
            "prompt_version": self.prompt_version,
            "provider_available": self.provider.available(),
        }

    # ------------------------------------------------------------------
    def generate(
        self,
        question: str,
        passages: list[EvidencePassage],
        *,
        decision: dict[str, Any],
        verification_available: bool = True,
        claims: list[dict[str, Any]] | None = None,
        verifications: dict[str, dict[str, Any]] | None = None,
    ) -> GeneratedAnswer:
        state = str(decision.get("state") or "").upper()
        claims = claims or []
        verifications = verifications or {}

        if not verification_available:
            return self._failure(
                AnswerFailure.VERIFICATION_UNAVAILABLE,
                "Evidence verification was unavailable; no grounded answer is produced.",
                state=state or None,
            )

        if state in _UNSAFE_STATES or state not in _ANSWERABLE_STATES:
            return self._evidence_explanation(
                state=state,
                decision=decision,
                passages=passages,
                claims=claims,
                verifications=verifications,
            )

        selected = self._select_passages(state, passages, verifications)
        if not selected:
            return GeneratedAnswer(
                status="ABSTAINED",
                answer=(
                    "A supported answer cannot be provided because no passage "
                    "was selected as supporting evidence."
                ),
                missing_information=_dedupe(
                    self._derived_missing_information(decision, claims, verifications)
                )
                or ["Supporting evidence was not available."],
                evidence_state=state,
                prompt_version=self.prompt_version,
                generation_available=False,
            )

        supported_claims = [
            _claim_text(cid, claims)
            for cid, v in verifications.items()
            if v.get("label") == "SUPPORTED"
        ]
        missing_before = self._derived_missing_information(decision, claims, verifications)
        prompt = build_user_prompt(
            question,
            selected,
            evidence_state=state,
            decision_rationale=str(decision.get("rationale") or ""),
            supported_claims=supported_claims,
            missing_information=missing_before,
        )
        request = SemanticRequest(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            model=self.provider.model,
            timeout=self.provider.timeout,
            prompt_version=self.prompt_version,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        started = time.perf_counter()
        try:
            response = self.provider.complete(request)
        except VerificationProviderError as exc:
            return self._failure(
                _map_failure(exc.failure),
                _provider_message(exc.message),
                state=state,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        except Exception as exc:  # pragma: no cover - defensive
            return self._failure(
                AnswerFailure.INTERNAL_ERROR,
                f"unexpected answer-provider error: {type(exc).__name__}",
                state=state,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        try:
            payload = parse_answer_payload(response.text)
        except AnswerOutputError as exc:
            return self._failure(
                exc.kind,
                exc.message,
                state=state,
                latency_ms=latency_ms,
                usage=response.usage,
                provider_model=response.model,
            )
        except Exception as exc:  # pragma: no cover - defensive
            return self._failure(
                AnswerFailure.INTERNAL_ERROR,
                f"unexpected answer validation error: {type(exc).__name__}",
                state=state,
                latency_ms=latency_ms,
                usage=response.usage,
            )

        return self._validated_answer(
            state=state,
            payload=payload,
            selected=selected,
            decision=decision,
            claims=claims,
            verifications=verifications,
            latency_ms=latency_ms,
            provider=response.provider,
            model=response.model or self.provider.model,
            usage=response.usage,
        )

    # ------------------------------------------------------------------
    def _validated_answer(
        self,
        *,
        state: str,
        payload,
        selected: list[EvidencePassage],
        decision: dict[str, Any],
        claims: list[dict[str, Any]],
        verifications: dict[str, dict[str, Any]],
        latency_ms: float,
        provider: str,
        model: str,
        usage: dict[str, Any] | None,
    ) -> GeneratedAnswer:
        by_id = {p.chunk_id: p for p in selected}
        invalid_ids: set[int] = set()

        valid_ids: list[int] = []
        for cid in payload.citations:
            if cid in by_id:
                if cid not in valid_ids:
                    valid_ids.append(cid)
            else:
                invalid_ids.add(cid)

        unsupported_claims: list[str] = []
        for claim in payload.claims:
            good = [pid for pid in claim.passage_ids if pid in by_id]
            invalid_ids.update(pid for pid in claim.passage_ids if pid not in by_id)
            if not good:
                unsupported_claims.append(claim.text)
                continue
            for pid in good:
                if pid not in valid_ids:
                    valid_ids.append(pid)

        def _marker(match: re.Match[str]) -> str:
            pid = int(match.group(1))
            if pid in by_id:
                return match.group(0)
            invalid_ids.add(pid)
            return ""

        cleaned_answer, removed_markers = _MARKER_RE.subn(_marker, payload.answer)
        cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

        if not valid_ids:
            return self._failure(
                AnswerFailure.MISSING_CITATIONS,
                "The generated answer did not cite any valid retrieved passage.",
                state=state,
                latency_ms=latency_ms,
                usage=usage,
                provider_model=model,
            )

        limitations = list(payload.limitations)
        if invalid_ids:
            limitations.append(
                f"Removed {len(invalid_ids)} citation reference(s) that did not "
                "match retrieved passages."
            )
        if removed_markers:
            limitations.append(
                f"Removed {removed_markers} inline citation marker(s) that did "
                "not match retrieved passages."
            )
        if unsupported_claims:
            limitations.append(
                "Some generated claims were not supported by a retrieved passage."
            )

        missing = _dedupe(
            list(payload.missing_information)
            + self._derived_missing_information(decision, claims, verifications)
            + [f"Unsupported by retrieved evidence: {text}" for text in unsupported_claims]
        )

        fully_grounded = (
            state == "SUFFICIENT" and not unsupported_claims and not invalid_ids
        )
        if state == "SUFFICIENT" and fully_grounded:
            status = "ANSWERED"
        else:
            status = "PARTIAL"
            if state == "SUFFICIENT" and not fully_grounded:
                limitations.append(
                    "The answer is not fully grounded because not every claim "
                    "could be tied to a retrieved passage."
                )

        return GeneratedAnswer(
            status=status,
            answer=cleaned_answer,
            citations=[_citation(by_id[cid]) for cid in valid_ids],
            missing_information=missing,
            limitations=_dedupe(limitations),
            unsupported_claims=_dedupe(unsupported_claims),
            evidence_state=state,
            provider=provider,
            model=model,
            prompt_version=self.prompt_version,
            generation_available=True,
            fully_grounded=fully_grounded,
            failure_kind=None,
            invalid_citations_removed=len(invalid_ids),
            latency_ms=latency_ms,
            usage=usage,
        )

    def _evidence_explanation(
        self,
        *,
        state: str,
        decision: dict[str, Any],
        passages: list[EvidencePassage],
        claims: list[dict[str, Any]],
        verifications: dict[str, dict[str, Any]],
    ) -> GeneratedAnswer:
        rationale = str(decision.get("rationale") or "").strip()
        missing = self._derived_missing_information(decision, claims, verifications)
        by_id = {p.chunk_id: p for p in passages}

        if state == "CONTRADICTED":
            status = "CONTRADICTED"
            contradiction_texts = [
                _claim_text(cid, claims)
                for cid, v in verifications.items()
                if v.get("label") == "CONTRADICTED"
            ]
            detail = "; ".join(contradiction_texts) or "the requested claim"
            answer = (
                "A single supported answer is not provided because the retrieved "
                f"evidence contradicts {detail}."
            )
            if rationale:
                answer += f" {rationale}"
            citations = self._citations_for_labels(
                by_id, verifications, {"CONTRADICTED"}
            )
            limitations = [
                "The contradictory evidence was not resolved by choosing one conclusion.",
                "Deterministic evidence explanation; no generation model was called.",
            ]
        elif state == "CONFLICTING_EVIDENCE":
            status = "CONFLICTING_EVIDENCE"
            answer = (
                "The retrieved sources disagree, so a single conclusion is not "
                "asserted. Preserve the differing operating conditions, "
                "assumptions, and configurations when interpreting this evidence."
            )
            if rationale:
                answer += f" {rationale}"
            citations = self._citations_for_labels(
                by_id, verifications, {"CONTRADICTED", "SUPPORTED", "PARTIALLY_SUPPORTED"}
            )
            limitations = [
                "The disagreement was not resolved arbitrarily.",
                "Deterministic evidence explanation; no generation model was called.",
            ]
        else:
            status = "ABSTAINED"
            answer = (
                "A supported technical answer cannot be provided because the "
                "retrieved evidence is insufficient or unverified."
            )
            if rationale:
                answer += f" {rationale}"
            if missing:
                answer += " Missing information: " + "; ".join(missing)
            citations = []
            limitations = [
                "No answer was generated from unsupported evidence.",
                "Deterministic evidence explanation; no generation model was called.",
            ]

        return GeneratedAnswer(
            status=status,
            answer=answer,
            citations=citations,
            missing_information=_dedupe(missing),
            limitations=_dedupe(limitations),
            evidence_state=state or None,
            prompt_version=None,
            generation_available=False,
            fully_grounded=False,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _select_passages(
        state: str,
        passages: list[EvidencePassage],
        verifications: dict[str, dict[str, Any]],
    ) -> list[EvidencePassage]:
        if state == "SUFFICIENT" or not verifications:
            return list(passages)
        supported_ids: set[int] = set()
        any_ids: set[int] = set()
        for verification in verifications.values():
            ids = set(verification.get("passage_ids") or [])
            any_ids.update(ids)
            if verification.get("label") in {"SUPPORTED", "PARTIALLY_SUPPORTED"}:
                supported_ids.update(ids)
        chosen = supported_ids or any_ids
        selected = [p for p in passages if p.chunk_id in chosen]
        return selected or list(passages)

    @staticmethod
    def _citations_for_labels(
        by_id: dict[int, EvidencePassage],
        verifications: dict[str, dict[str, Any]],
        labels: set[str],
    ) -> list[AnswerCitation]:
        ids: list[int] = []
        for verification in verifications.values():
            if verification.get("label") not in labels:
                continue
            for pid in verification.get("passage_ids") or []:
                if pid in by_id and pid not in ids:
                    ids.append(pid)
        return [_citation(by_id[pid]) for pid in ids]

    @staticmethod
    def _derived_missing_information(
        decision: dict[str, Any],
        claims: list[dict[str, Any]],
        verifications: dict[str, dict[str, Any]],
    ) -> list[str]:
        missing: list[str] = []
        for cid in decision.get("unsupported_essential") or []:
            missing.append(f"Unresolved evidence for claim: {_claim_text(cid, claims)}")
        for cid, verification in verifications.items():
            if verification.get("label") in {
                "PARTIALLY_SUPPORTED",
                "NOT_FOUND",
                "INSUFFICIENT",
            }:
                text = _claim_text(cid, claims)
                rationale = str(verification.get("rationale") or "").strip()
                item = f"Unresolved evidence for claim: {text}"
                if rationale:
                    item += f" ({rationale})"
                missing.append(item)
        # decision/claim_text only used for lookup; keep deterministic order.
        return _dedupe(missing)

    def _failure(
        self,
        failure: AnswerFailure,
        message: str,
        *,
        state: str | None = None,
        latency_ms: float | None = None,
        usage: dict[str, Any] | None = None,
        provider_model: str | None = None,
    ) -> GeneratedAnswer:
        return GeneratedAnswer(
            status="GENERATION_FAILED",
            answer=None,
            missing_information=[],
            limitations=[message],
            evidence_state=state or None,
            provider=self.provider.provider_name,
            model=provider_model or self.provider.model,
            prompt_version=self.prompt_version,
            generation_available=False,
            fully_grounded=False,
            failure_kind=failure.value,
            latency_ms=latency_ms,
            usage=usage,
        )


def _claim_text(claim_id: str, claims: list[dict[str, Any]]) -> str:
    for claim in claims:
        if claim.get("claim_id") == claim_id:
            return str(claim.get("text") or claim_id)
    return claim_id


def build_answer_provider(settings: Settings) -> SemanticProvider:
    """Build the configured answer provider from the unified LLM configuration.

    Reuses the EVAL-04T factory; both answer generation and evidence
    verification share the same ``AEROGUARD_LLM_*`` settings.
    """
    return build_semantic_provider(
        provider=settings.llm_provider,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )


def build_answer_generator(settings: Settings) -> AnswerGenerator:
    return AnswerGenerator(
        build_answer_provider(settings),
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )
