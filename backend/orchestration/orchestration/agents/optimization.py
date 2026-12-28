from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from ..knowledge.client import KnowledgeClient, KnowledgeServiceError
from ..knowledge.schemas import KnowledgeRequest
from ..llm.providers import LLMProvider, LLMProviderError
from ..state.models import (
    AgentExecutionStatus,
    AgentFinding,
    AgentResult,
    AgentTaskInput,
    EvidenceReference,
    FindingOrigin,
)


_DIRECTIONS = {
    "minimize": "minimize", "minimise": "minimize", "min": "minimize",
    "maximize": "maximize", "maximise": "maximize", "max": "maximize",
}


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _metric_key(value: str) -> str:
    normalized = _key(value)
    if normalized in {"mass", "componentmass"}:
        return "mass"
    return normalized


class ObjectiveRecord(BaseModel):
    name: str = Field(min_length=1)
    metric_key: str = Field(min_length=1)
    direction: Literal["minimize", "maximize"] | None
    unit: str | None = None
    definition: str | None = None
    source_reference: str = Field(min_length=1)


class OptimizationGuidanceFinding(BaseModel):
    claim: str
    citation_ids: list[str] = Field(default_factory=list)


class OptimizationGuidance(BaseModel):
    evidence_findings: list[OptimizationGuidanceFinding] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def keep_interpretations_qualitative(self) -> "OptimizationGuidance":
        for text in self.interpretations + self.tradeoffs:
            if re.search(r"\d", text):
                raise ValueError("Optimization interpretations cannot supply numerical results.")
            if re.search(r"\b(?:optimal|optimum|best design|best candidate|globally optimal)\b", text, re.IGNORECASE):
                raise ValueError("Optimization interpretations cannot claim an optimal candidate.")
        return self


_OPTIMAL_CLAIM_RE = re.compile(
    r"\b(?:optimal|optimum|best design|best candidate|globally optimal)\b",
    re.IGNORECASE,
)


def _sanitize_guidance(raw: Any) -> tuple[OptimizationGuidance, list[str]]:
    """Filter rule-violating LLM narrative without discarding deterministic results.

    The LLM is only allowed to add qualitative trade-off commentary. A local
    model occasionally includes numbers or claims an optimal candidate; those
    items are dropped and recorded as limitations instead of failing the whole
    optimization assessment.
    """
    notes: list[str] = []
    if not isinstance(raw, dict):
        return OptimizationGuidance(), [
            "Qualitative optimization guidance was omitted because the provider "
            "returned a non-object response."
        ]

    findings: list[OptimizationGuidanceFinding] = []
    raw_findings = raw.get("evidence_findings") or []
    if isinstance(raw_findings, list):
        for item in raw_findings:
            if not isinstance(item, dict):
                continue
            claim = item.get("claim")
            citation_ids = item.get("citation_ids") or []
            if not isinstance(claim, str) or not claim.strip():
                continue
            if not isinstance(citation_ids, list):
                notes.append(
                    "Discarded a qualitative optimization finding whose citation list was invalid."
                )
                continue
            ids = [str(value).strip() for value in citation_ids if isinstance(value, str) and value.strip()]
            if not ids:
                notes.append(
                    "Discarded a qualitative optimization finding without citation IDs."
                )
                continue
            findings.append(OptimizationGuidanceFinding(claim=claim.strip(), citation_ids=ids))

    qualitative: dict[str, list[str]] = {"interpretations": [], "tradeoffs": []}
    discarded_qualitative = False
    for key in ("interpretations", "tradeoffs"):
        raw_items = raw.get(key) or []
        if not isinstance(raw_items, list):
            continue
        for text in raw_items:
            if not isinstance(text, str) or not text.strip():
                continue
            cleaned = text.strip()
            if re.search(r"\d", cleaned) or _OPTIMAL_CLAIM_RE.search(cleaned):
                discarded_qualitative = True
                continue
            qualitative[key].append(cleaned)
    if discarded_qualitative:
        notes.append(
            "Discarded qualitative optimization commentary that contained numerical "
            "claims or optimal-candidate language."
        )

    raw_missing = raw.get("missing_information") or []
    missing = (
        [str(item).strip() for item in raw_missing if isinstance(item, str) and item.strip()]
        if isinstance(raw_missing, list)
        else []
    )
    guidance = OptimizationGuidance(
        evidence_findings=findings,
        interpretations=qualitative["interpretations"],
        tradeoffs=qualitative["tradeoffs"],
        missing_information=missing,
    )
    return guidance, list(dict.fromkeys(notes))


def _directions_in_text(text: str) -> list[tuple[str, str]]:
    pattern = re.compile(
        r"\b(minimize|minimise|maximize|maximise|reduce|decrease|lower|increase|improve)\b"
        r"\s+(?:the\s+)?([a-z][a-z0-9 _-]{0,42})",
        flags=re.IGNORECASE,
    )
    terms = (
        "mass", "weight", "drag", "lift", "stiffness", "efficiency",
        "range", "endurance", "stress", "strength", "cost",
    )
    found: list[tuple[str, str]] = []
    for match in pattern.finditer(text):
        action, following = match.groups()
        metric = next((term for term in terms if re.search(rf"\b{re.escape(term)}\b", following, re.IGNORECASE)), None)
        if metric is None:
            continue
        verb = action.casefold()
        direction = (
            "minimize" if verb in {"minimize", "minimise", "reduce", "decrease", "lower"}
            else "maximize" if verb in {"maximize", "maximise", "increase"}
            else None
        )
        if direction:
            found.append((metric, direction))
    return found


def _objective_records(task: AgentTaskInput, context: dict[str, Any], missing: list[str]) -> list[ObjectiveRecord]:
    raw_objectives = context.get("objectives")
    if isinstance(raw_objectives, (str, dict)):
        raw_objectives = [raw_objectives]
    if not isinstance(raw_objectives, list):
        raw_objectives = []
    source_texts = [task.user_request]
    for prior in task.prior_results:
        if not isinstance(prior, dict) or prior.get("agent", "requirements") != "requirements":
            continue
        objective = prior.get("design_objective")
        if isinstance(objective, str):
            source_texts.append(objective)
        source_texts.extend(str(item) for item in prior.get("explicit_requirements", []) if item)
    inferred = _directions_in_text(" ".join(source_texts))
    records: list[ObjectiveRecord] = []
    for index, item in enumerate(raw_objectives):
        if isinstance(item, str):
            name = item.strip()
            candidates = _directions_in_text(item)
            direction = candidates[0][1] if candidates else None
            if candidates:
                name = candidates[0][0]
            record = {
                "name": name,
                "direction": direction,
                "source_reference": f"component_context.objectives[{index}]",
            }
        elif isinstance(item, dict):
            name = str(item.get("name") or item.get("metric") or item.get("objective") or "").strip()
            direction = _DIRECTIONS.get(str(item.get("direction") or item.get("goal") or "").casefold())
            if direction is None:
                direction = next(
                    (found_direction for found_name, found_direction in inferred if _metric_key(found_name) == _metric_key(name)),
                    None,
                )
            record = {
                "name": name,
                "direction": direction,
                "unit": item.get("unit"),
                "definition": item.get("definition"),
                "source_reference": str(item.get("source_reference") or f"component_context.objectives[{index}]"),
            }
        else:
            continue
        if not record["name"]:
            missing.append(f"Objective {index + 1} has no explicit metric name.")
            continue
        try:
            records.append(ObjectiveRecord(
                name=record["name"], metric_key=_metric_key(record["name"]),
                direction=record["direction"], unit=record.get("unit"),
                definition=record.get("definition"), source_reference=record["source_reference"],
            ))
        except ValidationError as exc:
            missing.append(f"Invalid objective {record['name']}: {exc}")
    for metric, direction in inferred:
        if _metric_key(metric) not in {item.metric_key for item in records}:
            records.append(ObjectiveRecord(
                name=metric, metric_key=_metric_key(metric), direction=direction,
                source_reference="explicit optimization objective in request/requirements",
            ))
    for item in records:
        if item.direction is None:
            missing.append(f"Optimization direction for objective {item.name!r} is not explicit.")
    if not records:
        missing.append("No explicit objective metric and direction were available for optimization.")
    return records


def _design_variables(context: dict[str, Any], missing: list[str]) -> list[dict[str, Any]]:
    raw = context.get("design_variables", [])
    if isinstance(raw, dict):
        raw = [{"name": name, **(value if isinstance(value, dict) else {"value": value})}
               for name, value in raw.items()]
    if not isinstance(raw, list):
        missing.append("Design variables were supplied in an unsupported format.")
        return []
    variables: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or not item.get("name"):
            missing.append(f"Design variable {index + 1} is missing an explicit name.")
            continue
        record = dict(item)
        record["source_reference"] = str(item.get("source_reference") or f"component_context.design_variables[{index}]")
        for bound in ("minimum", "maximum"):
            if item.get(bound) is not None:
                try:
                    value = float(item[bound])
                    if not math.isfinite(value):
                        raise ValueError("bound must be finite")
                    record[bound] = value
                except (TypeError, ValueError) as exc:
                    missing.append(f"Invalid {bound} bound for design variable {item['name']}: {exc}")
                    record.pop(bound, None)
        if record.get("minimum") is not None and record.get("maximum") is not None:
            if record["minimum"] > record["maximum"]:
                missing.append(f"Minimum exceeds maximum for design variable {item['name']}.")
                continue
        variables.append(record)
    return variables


def _metric_record(raw: Any, name: str, source: str, origin: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("value") is None or raw.get("unit") is None:
        return None
    try:
        number = float(raw["value"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return {
        "name": str(raw.get("name") or name),
        "metric_key": _metric_key(str(raw.get("name") or name)),
        "value": number,
        "unit": str(raw["unit"]).strip(),
        "definition": str(raw["definition"]).strip() if raw.get("definition") else None,
        "source_reference": str(raw.get("source_reference") or source),
        "origin": origin,
    }


def _candidate_records(task: AgentTaskInput, context: dict[str, Any], missing: list[str]) -> list[dict[str, Any]]:
    raw_candidates = context.get("candidates", [])
    if isinstance(raw_candidates, dict):
        raw_candidates = [dict(value, name=name) if isinstance(value, dict) else {"name": name}
                         for name, value in raw_candidates.items()]
    if not isinstance(raw_candidates, list):
        missing.append("Candidate configurations were supplied in an unsupported format.")
        raw_candidates = []
    candidates: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(raw_candidates):
        if not isinstance(item, dict) or not item.get("name"):
            missing.append(f"Candidate configuration {index + 1} has no explicit name.")
            continue
        name = str(item["name"])
        candidate = candidates.setdefault(name, {
            "name": name,
            "design_variables": item.get("design_variables", {}),
            "metrics": [],
        })
        raw_metrics = item.get("metrics", {})
        if isinstance(raw_metrics, dict):
            metric_items = raw_metrics.items()
        elif isinstance(raw_metrics, list):
            metric_items = ((str(value.get("name", "")), value) for value in raw_metrics if isinstance(value, dict))
        else:
            metric_items = ()
            missing.append(f"Metrics for candidate {name} are in an unsupported format.")
        for metric_name, value in metric_items:
            metric = _metric_record(
                value, str(metric_name), f"component_context.candidates[{index}].metrics.{metric_name}",
                "user_information",
            )
            if metric:
                candidate["metrics"].append(metric)
            else:
                missing.append(f"Metric {metric_name!r} for candidate {name} is unavailable or lacks a value/unit.")

    expected_agents = task.execution_constraints.get("expected_upstream_agents", [])
    seen_agents: set[str] = set()
    for prior_index, prior in enumerate(task.prior_results):
        if not isinstance(prior, dict):
            continue
        agent = str(prior.get("agent") or str(prior.get("kind", "")).removesuffix("_result"))
        if agent not in {"aerodynamics", "structures", "materials"}:
            continue
        seen_agents.add(agent)
        status = str(prior.get("status", "unknown")).casefold()
        if status == "failed":
            missing.append(f"Upstream {agent} result failed and was excluded from optimization inputs.")
            continue
        if status not in {"completed", "degraded"}:
            missing.append(f"Upstream {agent} result is {status} and was excluded from optimization inputs.")
            continue
        if agent != "materials":
            continue
        for material_name in prior.get("material_candidates", []):
            if not isinstance(material_name, str) or not material_name.strip():
                continue
            candidates.setdefault(material_name, {
                "name": material_name, "design_variables": {}, "metrics": [],
            })
        for number in prior.get("numerical_results", []):
            if not isinstance(number, dict) or number.get("origin") != "deterministic_calculation":
                continue
            number_name = str(number.get("name", ""))
            if not number_name.startswith("component_mass_"):
                continue
            candidate = next((
                value for name, value in candidates.items()
                if number_name == f"component_mass_{_key(name)}"
            ), None)
            if candidate is None:
                missing.append(f"Material mass result {number_name} has no matching explicit material candidate.")
                continue
            metric = _metric_record(
                {**number, "name": "mass"}, "mass",
                f"materials result {number_name}: {number.get('source_reference', 'source unavailable')}",
                "deterministic_calculation",
            )
            if metric:
                metric["definition"] = "component mass estimate"
                candidate["metrics"].append(metric)
            else:
                missing.append(f"Material mass result {number_name} is unavailable or has no compatible unit.")
    for agent in expected_agents:
        if agent not in seen_agents:
            missing.append(f"Expected upstream {agent} result was missing; no metric was inferred.")
    return list(candidates.values())


def _compare_objectives(
    objectives: list[ObjectiveRecord],
    candidates: list[dict[str, Any]],
    missing: list[str],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for objective in objectives:
        values: list[dict[str, Any]] = []
        excluded: list[dict[str, str]] = []
        for candidate in candidates:
            matching = [item for item in candidate["metrics"] if item["metric_key"] == objective.metric_key]
            if len(matching) != 1:
                excluded.append({
                    "candidate_name": candidate["name"],
                    "reason": "objective metric is missing or ambiguous for this candidate",
                })
                continue
            metric = matching[0]
            if objective.unit and metric["unit"].casefold() != objective.unit.casefold():
                excluded.append({
                    "candidate_name": candidate["name"],
                    "reason": f"unit {metric['unit']!r} is incompatible with objective unit {objective.unit!r}",
                })
                continue
            if objective.definition and _key(metric["definition"] or "") != _key(objective.definition):
                excluded.append({
                    "candidate_name": candidate["name"],
                    "reason": "metric definition is missing or does not match the objective definition",
                })
                continue
            values.append({
                "candidate_name": candidate["name"],
                "value": metric["value"],
                "unit": metric["unit"],
                "definition": metric["definition"],
                "source_reference": metric["source_reference"],
                "origin": metric["origin"],
            })
        definitions = {_key(item["definition"] or "") for item in values}
        units = {item["unit"].casefold() for item in values}
        if len(definitions) > 1 or len(units) > 1:
            incompatible = values
            values = []
            excluded.extend({
                "candidate_name": item["candidate_name"],
                "reason": "metric unit or definition is incompatible with other candidate data",
            } for item in incompatible)
        order: list[str] = []
        if objective.direction and len(values) >= 2:
            order = [
                item["candidate_name"] for item in sorted(
                    values,
                    key=lambda item: (
                        item["value"] if objective.direction == "minimize" else -item["value"],
                        item["candidate_name"].casefold(),
                    ),
                )
            ]
        elif len(values) < 2:
            missing.append(
                f"At least two comparable candidate values are required for objective {objective.name!r}."
            )
        if objective.direction is None:
            missing.append(f"Objective {objective.name!r} has no explicit minimize/maximize direction.")
        comparisons.append({
            "objective_name": objective.name,
            "direction": objective.direction,
            "unit": objective.unit or (values[0]["unit"] if values else None),
            "candidate_values": values,
            "ordered_candidates": order,
            "excluded_candidates": excluded,
            "comparison_basis": "Per-objective deterministic ordering only; this does not identify an overall optimum.",
        })
    return comparisons


def _constraints(context: dict[str, Any], task: AgentTaskInput) -> list[Any]:
    values: list[Any] = []
    for source in (context.get("constraints"),):
        if isinstance(source, list):
            values.extend(source)
        elif isinstance(source, dict):
            values.append(source)
        elif isinstance(source, str) and source.strip():
            values.append(source)
    for prior in task.prior_results:
        if isinstance(prior, dict) and prior.get("agent", "requirements") == "requirements":
            for item in prior.get("constraints_and_limitations", []):
                if item:
                    values.append(str(item))
    return values


def _assess_constraints(
    constraints: list[Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    assessments: list[dict[str, Any]] = []
    operators = {"<=", "<", ">=", ">", "=="}
    for constraint in constraints:
        if not isinstance(constraint, dict):
            assessments.append({
                "constraint": str(constraint), "candidate_name": None,
                "status": "unknown", "reason": "explicit metric, operator, value, and unit are required for deterministic assessment",
            })
            continue
        name = str(constraint.get("name") or constraint.get("metric") or "unnamed constraint")
        metric_key = _metric_key(str(constraint.get("metric") or ""))
        operator = str(constraint.get("operator") or "")
        value = constraint.get("value")
        unit = str(constraint.get("unit") or "").strip()
        try:
            limit = float(value)
            valid_limit = math.isfinite(limit)
        except (TypeError, ValueError):
            valid_limit = False
            limit = 0.0
        if not candidates:
            assessments.append({
                "constraint": name, "candidate_name": None, "status": "unknown",
                "reason": "no candidate metric data is available to assess the explicit constraint",
                "source_reference": str(constraint.get("source_reference") or "component_context.constraints"),
            })
            continue
        for candidate in candidates:
            matching = [item for item in candidate["metrics"] if item["metric_key"] == metric_key]
            if len(matching) != 1 or not unit or not valid_limit or operator not in operators:
                status = "unknown"
                reason = "required explicit constraint or candidate metric data is missing or ambiguous"
            else:
                metric = matching[0]
                if metric["unit"].casefold() != unit.casefold():
                    status = "unknown"
                    reason = "constraint and candidate metric units are incompatible"
                elif constraint.get("definition") and _key(metric["definition"] or "") != _key(str(constraint["definition"])):
                    status = "unknown"
                    reason = "constraint and candidate metric definitions do not match"
                else:
                    actual = metric["value"]
                    passed = {
                        "<=": actual <= limit, "<": actual < limit,
                        ">=": actual >= limit, ">": actual > limit,
                        "==": math.isclose(actual, limit, rel_tol=1e-12, abs_tol=1e-12),
                    }[operator]
                    status = "satisfied" if passed else "violated"
                    reason = f"explicit candidate value {actual:g} {metric['unit']} compared with {operator} {limit:g} {unit}"
            assessments.append({
                "constraint": name, "candidate_name": candidate["name"], "status": status,
                "reason": reason, "source_reference": str(constraint.get("source_reference") or "component_context.constraints"),
            })
    return assessments


class OptimizationAgent:
    """Deterministic per-objective comparison with cited qualitative interpretation."""

    def __init__(self, llm: LLMProvider, knowledge: KnowledgeClient) -> None:
        self.llm = llm
        self.knowledge = knowledge

    @staticmethod
    def _query(task: AgentTaskInput, objectives: list[ObjectiveRecord]) -> str:
        return ("aircraft component design optimization tradeoffs: " + json.dumps({
            "request": task.user_request,
            "objectives": [item.model_dump(mode="json") for item in objectives],
            "component_context": task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True),
            "upstream_results": task.prior_results,
        }, sort_keys=True, ensure_ascii=False, default=str))[:4000]

    @staticmethod
    def _prompt(
        task: AgentTaskInput,
        objectives: list[ObjectiveRecord],
        comparisons: list[dict[str, Any]],
        constraints: list[dict[str, Any]],
        retrieval: dict[str, Any],
        missing: list[str],
    ) -> str:
        return (
            "Explain qualitative trade-offs only using the supplied objectives, candidate comparisons, constraints, "
            "and retrieved evidence. Do not create candidates, design variables, constraints, numerical values, "
            "rankings, feasibility claims, or an optimal-design recommendation. The deterministic comparison is "
            "the only source of candidate order; preserve uncertainty and identify missing data. Put claims grounded "
            "in Knowledge in evidence_findings and cite exact citation IDs. Put generated reasoning in interpretations "
            "or tradeoffs. Return only the given schema.\n\nINPUT_DATA_JSON:\n"
            + json.dumps({
                "request": task.user_request,
                "objectives": [item.model_dump(mode="json") for item in objectives],
                "candidate_comparisons": comparisons,
                "constraints": constraints,
                "retrieval": retrieval,
                "missing_information": missing,
                "upstream_results": task.prior_results,
            }, sort_keys=True, ensure_ascii=False, default=str)
        )

    def assess(self, task: AgentTaskInput) -> AgentResult:
        context = task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True)
        missing: list[str] = []
        objectives = _objective_records(task, context, missing)
        variables = _design_variables(context, missing)
        candidates = _candidate_records(task, context, missing)
        if not candidates:
            missing.append("No explicit candidate configurations or comparable upstream alternatives were available.")
        comparisons = _compare_objectives(objectives, candidates, missing)
        constraint_assessments = _assess_constraints(_constraints(context, task), candidates)

        try:
            response = self.knowledge.query(KnowledgeRequest(
                query=self._query(task, objectives),
                config={"strategy": "hybrid", "include_context": True},
                limit=5, generate_answer=False,
            ))
            retrieval_status = response.retrieval_status
            retrieval = {"retrieval_status": retrieval_status, "response": response.model_dump(mode="json")}
            citations = response.citations
        except KnowledgeServiceError as exc:
            retrieval_status = "failed"
            retrieval = {"retrieval_status": "failed", "error": str(exc), "response": None}
            citations = []

        guidance_notes: list[str] = []
        try:
            raw_guidance = self.llm.complete_structured(
                self._prompt(task, objectives, comparisons, constraint_assessments, retrieval, missing),
                OptimizationGuidance.model_json_schema(),
            )
            self._last_provider_provenance = getattr(self.llm, "last_provider_info", None)
            guidance, sanitize_notes = _sanitize_guidance(raw_guidance)
            guidance_notes.extend(sanitize_notes)
        except (LLMProviderError, ValidationError, ValueError, TypeError) as exc:
            self._last_provider_provenance = getattr(self.llm, "last_provider_info", None)
            guidance = OptimizationGuidance()
            guidance_notes.append(
                "Qualitative optimization guidance was omitted because the configured "
                f"LLM provider did not return usable commentary ({type(exc).__name__})."
            )
        citation_map = {item.citation_id: item for item in citations}
        citation_map.update({
            item.citation_id: item for item in task.evidence if item.citation_id is not None
        })
        grounded_findings: list[OptimizationGuidanceFinding] = []
        discarded_unknown_citation = False
        for finding in guidance.evidence_findings:
            if not finding.citation_ids or not set(finding.citation_ids).issubset(citation_map):
                discarded_unknown_citation = True
                continue
            grounded_findings.append(finding)
        if discarded_unknown_citation:
            guidance_notes.append(
                "Discarded qualitative optimization findings that referenced unknown citation IDs."
            )

        evidence = [EvidenceReference(
            document_id=item.document_id, filename=item.filename,
            pages=list(dict.fromkeys([item.page_start, item.page_end])),
            excerpt=item.quote, citation_id=item.citation_id, origin=FindingOrigin.KNOWLEDGE_SERVICE,
        ) for item in citations]
        evidence.extend(task.evidence)
        structured: list[AgentFinding] = []
        for item in grounded_findings:
            structured.append(AgentFinding(
                kind="knowledge_grounded_optimization_finding", summary=item.claim,
                origin=FindingOrigin.AGENT_INTERPRETATION, source_refs=item.citation_ids,
            ))
        for item in guidance.interpretations:
            structured.append(AgentFinding(
                kind="optimization_interpretation", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))
        for item in guidance.tradeoffs:
            structured.append(AgentFinding(
                kind="optimization_tradeoff", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))

        missing.extend(guidance.missing_information)
        missing.extend(
            f"Constraint {item['constraint']!r} for candidate {item['candidate_name'] or 'unspecified'} is unknown: {item['reason']}."
            for item in constraint_assessments if item["status"] == "unknown"
        )
        missing = list(dict.fromkeys(missing))
        comparison_count = sum(bool(item["ordered_candidates"]) for item in comparisons)
        optimization_status = (
            "insufficient_data" if not comparisons or comparison_count == 0
            else "compared" if comparison_count == len(comparisons)
            else "incomplete"
        )
        findings = [{
            "kind": "deterministic_candidate_comparisons",
            "summary": "Candidate ordering is reported independently for each explicit objective; no overall optimum is selected.",
            "details": {
                "objectives": [item.model_dump(mode="json") for item in objectives],
                "design_variables": variables,
                "candidate_comparisons": comparisons,
                "constraints": constraint_assessments,
                "optimization_status": optimization_status,
                "optimal_candidate": None,
            },
        }]
        return AgentResult(
            task_id=task.task_id, agent="optimization",
            status=AgentExecutionStatus.DEGRADED.value if retrieval_status == "failed" else AgentExecutionStatus.COMPLETED.value,
            findings=findings, structured_findings=structured, evidence=evidence,
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="bounded_candidate_comparison",
            knowledge_retrieval_status=retrieval_status,
            optimization_objectives=[item.model_dump(mode="json") for item in objectives],
            design_variables=variables,
            candidate_comparisons=comparisons,
            constraint_assessments=constraint_assessments,
            optimization_status=optimization_status,
            optimal_candidate=None,
            missing_information=missing,
            unavailable_analyses=[
                "candidate generation or design-space search",
                "gradient-based, genetic, or other iterative optimization",
                "CFD/FEA/MDAO execution or coupled analysis",
                "proof of global or local optimality",
            ],
            assumptions=["Only explicitly supplied candidate metrics and eligible deterministic Materials mass estimates were compared."],
            limitations=[
                "Per-objective ordering does not establish feasibility or an overall best design.",
                "No objective aggregation, candidate generation, or engineering solver was run.",
                *list(dict.fromkeys(guidance_notes)),
            ],
            unresolved_questions=missing,
            recommended_next_action=(
                "Provide explicit candidate configurations, comparable objective metrics, and numeric constraint thresholds."
                if optimization_status != "compared"
                else "Review the objective-specific orderings and verify all constraints with suitable engineering analyses."
            ),
            provider_provenance=self._last_provider_provenance,
        )
