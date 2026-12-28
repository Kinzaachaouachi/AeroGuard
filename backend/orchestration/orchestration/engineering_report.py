"""Final engineering report generation (AGENT-03).

Produces a comprehensive engineering report that combines requirements,
engineering evaluation, optimization, validation, and coordination results
into a single document with full provenance for every result.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .engineering_criteria import EngineeringEvaluation
from .engineering_coordination import CoordinationResult
from .optimization_problem import OptimizationProblem
from .state.models import AgentResult


class ReportSection(BaseModel):
    """A single section of the final engineering report."""

    model_config = ConfigDict(extra="forbid")

    section_id: str = Field(default_factory=lambda: str(__import__("uuid").uuid4()))
    title: str = Field(min_length=1, max_length=128)
    content: dict[str, Any] = Field(default_factory=dict)
    status: str = Field(
        default="not_assessed",
        description="passed, failed, warning, not_assessed, or not_applicable.",
    )
    evidence_count: int = Field(default=0)
    limitations: list[str] = Field(default_factory=list)


class EngineeringReport(BaseModel):
    """Comprehensive final engineering report (AGENT-03)."""

    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(default_factory=lambda: str(__import__("uuid").uuid4()))
    execution_id: str
    component_identity: str | None = None
    overall_status: str = Field(
        default="not_assessed",
        description="passed, failed, warning, or not_assessed.",
    )
    summary: str = ""
    sections: list[ReportSection] = Field(default_factory=list)
    key_results: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[str] = Field(default_factory=list)
    evidence_references: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    generated_at: str | None = None


def _section_status_from_evaluation(evaluation: EngineeringEvaluation | None) -> str:
    """Map EngineeringEvaluation overall_status to a report section status."""
    if evaluation is None:
        return "not_assessed"
    mapping = {
        "PASS": "passed",
        "FAIL": "failed",
        "INDETERMINATE": "warning",
        "NOT_ASSESSED": "not_assessed",
    }
    return mapping.get(evaluation.overall_status, "not_assessed")


def _section_status_from_coordination(coordination: CoordinationResult | None) -> str:
    """Map CoordinationResult overall_status to a report section status."""
    if coordination is None:
        return "not_assessed"
    mapping = {
        "coordinated": "passed",
        "partially_coordinated": "warning",
        "not_coordinated": "failed",
    }
    return mapping.get(coordination.overall_status, "not_assessed")


def generate_engineering_report(
    *,
    execution_id: str,
    component_identity: str | None,
    agent_results: list[AgentResult],
    engineering_evaluation: EngineeringEvaluation | None,
    coordination: CoordinationResult | None,
    optimization_problem: OptimizationProblem | None,
    optimization_result: Any | None,
    validation_report: Any | None,
    requirements_data: dict[str, Any] | None,
) -> EngineeringReport:
    """Generate the final engineering report (AGENT-03).

    Combines all phase results into a single document with full provenance.

    Parameters
    ----------
    execution_id:
        Current workflow execution ID.
    component_identity:
        Identity of the component being analyzed.
    agent_results:
        All AgentResult objects from the workflow.
    engineering_evaluation:
        ENG-03 evaluation result (may be None).
    coordination:
        AGENT-02 coordination result (may be None).
    optimization_problem:
        OPT-01 problem definition (may be None).
    optimization_result:
        OPT-04 result (may be None).
    validation_report:
        ValidationAgent report (may be None).
    requirements_data:
        Serialized requirements extraction and review (may be None).

    Returns
    -------
    EngineeringReport
        Complete report with sections, key results, recommendations, and provenance.
    """
    sections: list[ReportSection] = []

    # Section 1: Requirements
    requirements_section = ReportSection(
        title="Requirements",
        content=requirements_data or {},
        status="passed" if requirements_data else "not_assessed",
    )
    if requirements_data:
        requirements_section.evidence_count = len(
            requirements_data.get("explicit_requirements", [])
        ) + len(requirements_data.get("numerical_parameters", []))
        requirements_section.limitations = list(
            requirements_data.get("missing_information", [])
        )[:5]
    sections.append(requirements_section)

    # Section 2: Engineering Evaluation (ENG-03)
    evaluation_section = ReportSection(
        title="Engineering Evaluation",
        content=engineering_evaluation.model_dump(mode="json")
        if engineering_evaluation else {},
        status=_section_status_from_evaluation(engineering_evaluation),
    )
    if engineering_evaluation:
        evaluation_section.evidence_count = len(
            engineering_evaluation.criterion_evaluations
        )
        evaluation_section.limitations = list(
            engineering_evaluation.recommendations
        )[:5]
    sections.append(evaluation_section)

    # Section 3: Engineering Coordination (AGENT-02)
    coordination_section = ReportSection(
        title="Engineering Coordination",
        content=coordination.model_dump(mode="json") if coordination else {},
        status=_section_status_from_coordination(coordination),
    )
    if coordination:
        coordination_section.evidence_count = len(
            coordination.evidence_references
        )
        coordination_section.limitations = list(coordination.limitations)[:5]
    sections.append(coordination_section)

    # Section 4: Optimization (OPT-01 to OPT-04)
    optimization_section = ReportSection(
        title="Design Optimization",
        content={
            "problem": optimization_problem.model_dump(mode="json")
            if optimization_problem else None,
            "result": optimization_result if isinstance(optimization_result, dict)
            else (optimization_result.model_dump(mode="json")
                  if optimization_result is not None else None),
        },
        status="passed" if optimization_result else "not_assessed",
    )
    if optimization_result and isinstance(optimization_result, dict):
        optimization_section.evidence_count = optimization_result.get(
            "total_candidates", 0
        )
        optimization_section.limitations = [
            "Optimization uses deterministic comparison only; no global optimality claim."
        ]
    sections.append(optimization_section)

    # Section 5: Validation
    validation_section = ReportSection(
        title="Validation",
        content=validation_report.model_dump(mode="json")
        if hasattr(validation_report, "model_dump")
        else (validation_report if isinstance(validation_report, dict) else {}),
        status="passed" if validation_report else "not_assessed",
    )
    if hasattr(validation_report, "counts"):
        validation_section.evidence_count = sum(
            validation_report.counts.values()
        )
    sections.append(validation_section)

    # Build key results.
    key_results: dict[str, Any] = {}
    for result in agent_results:
        agent = str(result.agent)
        agent_key_results: dict[str, Any] = {
            "status": result.status,
            "knowledge_retrieval_status": result.knowledge_retrieval_status,
        }
        for nr in result.numerical_results:
            agent_key_results[nr.name] = {
                "value": nr.value,
                "unit": nr.unit,
                "origin": nr.origin,
                "source_reference": nr.source_reference,
                "tool_execution_ref": nr.tool_execution_ref,
            }
        key_results[agent] = agent_key_results

    if engineering_evaluation:
        key_results["engineering_evaluation"] = {
            "overall_status": engineering_evaluation.overall_status,
            "passed_count": engineering_evaluation.passed_count,
            "failed_count": engineering_evaluation.failed_count,
            "indeterminate_count": engineering_evaluation.indeterminate_count,
            "summary": engineering_evaluation.summary,
        }

    if coordination:
        key_results["coordination"] = {
            "overall_status": coordination.overall_status,
            "agents_consulted": coordination.agents_consulted,
            "conflict_count": len(coordination.cross_agent_conflicts),
            "recommendation": coordination.coordinated_recommendation,
        }

    # Build overall status.
    section_statuses = [s.status for s in sections]
    passed_count = sum(1 for s in section_statuses if s == "passed")
    not_assessed_count = sum(1 for s in section_statuses if s == "not_assessed")
    if "failed" in section_statuses:
        overall_status = "failed"
    elif "warning" in section_statuses:
        overall_status = "warning"
    elif passed_count > 0 and not_assessed_count == len(section_statuses) - passed_count:
        # At least one section passed, rest are not_assessed (no data).
        overall_status = "passed"
    elif all(s == "passed" for s in section_statuses):
        overall_status = "passed"
    else:
        overall_status = "not_assessed"

    # Build summary.
    optimization_summary = (
        optimization_result.get("summary")
        if isinstance(optimization_result, dict)
        else None
    )
    summary_parts: list[str] = []
    if engineering_evaluation:
        summary_parts.append(engineering_evaluation.summary)
    if optimization_summary:
        summary_parts.append(str(optimization_summary))
    if coordination:
        summary_parts.append(coordination.coordinated_recommendation)
    if not summary_parts:
        summary_parts.append(
            "Engineering report generated from available agent results."
        )
    summary = " ".join(summary_parts)

    # Build recommendations.
    recommendations: list[str] = []
    best_candidate = (
        optimization_result.get("best_candidate")
        if isinstance(optimization_result, dict)
        else None
    )
    if engineering_evaluation:
        evaluation_recommendations = list(engineering_evaluation.recommendations)
        if best_candidate is not None:
            # The directly evaluated baseline may fail while a separate
            # optimization candidate satisfies the same criteria.
            evaluation_recommendations = [
                item
                for item in evaluation_recommendations
                if "Revise the design to address failed criteria" not in item
            ]
        recommendations.extend(evaluation_recommendations)
    if (
        coordination
        and coordination.overall_status != "coordinated"
        and coordination.unresolved_questions
    ):
        recommendations.append(
            "Resolve unresolved coordination questions before finalizing the design."
        )
    if optimization_result and isinstance(optimization_result, dict):
        if isinstance(best_candidate, dict) and best_candidate.get("candidate_id"):
            recommendations.append(
                f"Proceed with optimized candidate '{best_candidate.get('candidate_id')}' "
                "and re-verify its detailed design before release."
            )
        else:
            recommendations.append(
                "No feasible optimized candidate found; review constraints and bounds."
            )

    # Collect all evidence references.
    evidence_refs: list[dict[str, Any]] = []
    seen_citation_ids: set[str] = set()
    for result in agent_results:
        for ref in result.evidence:
            if ref.citation_id and ref.citation_id in seen_citation_ids:
                continue
            if ref.citation_id:
                seen_citation_ids.add(ref.citation_id)
            evidence_refs.append({
                "agent": result.agent,
                "citation_id": ref.citation_id,
                "filename": ref.filename,
                "document_id": ref.document_id,
                "excerpt": ref.excerpt,
                "origin": str(ref.origin) if ref.origin else None,
            })

    # Build provenance.
    provenance: dict[str, Any] = {
        "agents_executed": [str(r.agent) for r in agent_results],
        "agent_count": len(agent_results),
        "sections": [s.title for s in sections],
        "generated_from": "workflow_state",
    }
    if engineering_evaluation:
        provenance["engineering_evaluation_id"] = engineering_evaluation.evaluation_id
    if coordination:
        provenance["coordination_id"] = coordination.coordination_id

    # Collect all limitations.
    all_limitations: list[str] = []
    for result in agent_results:
        all_limitations.extend(result.limitations)
    if engineering_evaluation:
        all_limitations.extend(engineering_evaluation.recommendations)
    if coordination:
        all_limitations.extend(coordination.limitations)

    # Deduplicate while preserving order.
    seen_limitations: set[str] = set()
    unique_limitations: list[str] = []
    for item in all_limitations:
        if item not in seen_limitations:
            seen_limitations.add(item)
            unique_limitations.append(item)

    return EngineeringReport(
        execution_id=execution_id,
        component_identity=component_identity,
        overall_status=overall_status,
        summary=summary,
        sections=sections,
        key_results=key_results,
        recommendations=recommendations,
        evidence_references=evidence_refs,
        provenance=provenance,
        limitations=unique_limitations,
    )
