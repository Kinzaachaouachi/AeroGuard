"""Engineering coordination (AGENT-02).

Synthesizes results from all engineering agents (aerodynamics, structures,
materials, optimization) into a coherent engineering assessment.  Identifies
cross-agent conflicts, resolves trade-offs, and produces a coordinated
coordination result that feeds into validation and the final report.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .state.models import AgentResult


class CrossAgentConflict(BaseModel):
    """A conflict or tension between two or more agent results."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(default_factory=lambda: str(__import__("uuid").uuid4()))
    agents: list[str] = Field(
        min_length=2,
        description="Agent IDs involved in the conflict.",
    )
    description: str = Field(min_length=1)
    severity: str = Field(
        default="medium",
        description="low, medium, high, or critical.",
    )
    resolution: str | None = Field(
        default=None,
        description="How the conflict was resolved (if at all).",
    )
    unresolved: bool = Field(
        default=False,
        description="True when no automated resolution was possible.",
    )


class CoordinationResult(BaseModel):
    """Result of engineering coordination (AGENT-02)."""

    model_config = ConfigDict(extra="forbid")

    coordination_id: str = Field(default_factory=lambda: str(__import__("uuid").uuid4()))
    agents_consulted: list[str] = Field(default_factory=list)
    agent_statuses: dict[str, str] = Field(default_factory=dict)
    cross_agent_conflicts: list[CrossAgentConflict] = Field(default_factory=list)
    trade_off_summary: list[str] = Field(default_factory=list)
    coordinated_recommendation: str | None = Field(
        default=None,
        description="Overall engineering recommendation after coordination.",
    )
    overall_status: str = Field(
        default="not_assessed",
        description="coordinated, partially_coordinated, or not_coordinated.",
    )
    evidence_references: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)


def _agent_result_summaries(results: list[AgentResult]) -> dict[str, dict[str, Any]]:
    """Extract a concise summary from each agent result."""
    summaries: dict[str, dict[str, Any]] = {}
    for result in results:
        agent = str(result.agent)
        summaries[agent] = {
            "status": result.status,
            "knowledge_retrieval_status": result.knowledge_retrieval_status,
            "numerical_result_count": len(result.numerical_results),
            "finding_count": len(result.findings),
            "evidence_count": len(result.evidence),
            "limitations": list(result.limitations),
            "unresolved_questions": list(result.unresolved_questions),
            "recommended_next_action": result.recommended_next_action,
        }
        # Extract key numerical values.
        key_values: dict[str, str | float | None] = {}
        for nr in result.numerical_results:
            key_values[nr.name] = nr.value
        summaries[agent]["key_values"] = key_values
    return summaries


def _detect_cross_agent_conflicts(
    summaries: dict[str, dict[str, Any]],
) -> list[CrossAgentConflict]:
    """Detect obvious conflicts between agent results.

    This is a heuristic check: if one agent recommends a design direction
    that another agent's numerical results suggest is problematic, flag it.
    """
    conflicts: list[CrossAgentConflict] = []

    # Get structures max stress and aerodynamics key values.
    structures = summaries.get("structures", {})
    aerodynamics = summaries.get("aerodynamics", {})
    materials = summaries.get("materials", {})

    structures_stress = structures.get("key_values", {}).get("fea_maximum_von_mises_stress_pa")
    aero_values = aerodynamics.get("key_values", {})

    # If both structures and aerodynamics were actually consulted and structures
    # reports high stress, there is a potential tension between structural
    # margin and aerodynamic efficiency.  A structural-only workflow must not
    # fabricate an aerodynamics position that was never analysed.
    if structures_stress is not None and "aerodynamics" in summaries:
        try:
            stress_value = float(structures_stress)
            if stress_value > 500e6:  # 500 MPa threshold
                conflicts.append(CrossAgentConflict(
                    agents=["structures", "aerodynamics"],
                    description=(
                        "Structures reports high von Mises stress "
                        f"({stress_value:g} Pa) while aerodynamics was analysed "
                        "for the same design. Trade-off between structural "
                        "margin and aerodynamic efficiency."
                    ),
                    severity="high",
                    unresolved=True,
                ))
        except (TypeError, ValueError):
            pass

    # Materials vs structures: if materials has few candidates but structures
    # needs high strength, flag it.
    materials_candidates = materials.get("material_candidates", [])
    if materials_candidates and len(materials_candidates) < 2:
        conflicts.append(CrossAgentConflict(
            agents=["materials", "structures"],
            description=(
                "Materials agent reports few candidate materials, which may "
                "limit structural margin options."
            ),
            severity="medium",
            unresolved=False,
        ))

    return conflicts


def _summarize_trade_offs(
    summaries: dict[str, dict[str, Any]],
    conflicts: list[CrossAgentConflict],
) -> list[str]:
    """Produce human-readable trade-off summaries."""
    trade_offs: list[str] = []

    structures = summaries.get("structures", {})
    aerodynamics = summaries.get("aerodynamics", {})
    materials = summaries.get("materials", {})
    optimization = summaries.get("optimization", {})

    structures_stress = structures.get("key_values", {}).get("fea_maximum_von_mises_stress_pa")
    structures_disp = structures.get("key_values", {}).get("fea_maximum_displacement_m")

    if structures_stress is not None:
        trade_offs.append(
            f"Structural maximum von Mises stress: {structures_stress} Pa."
        )
    if structures_disp is not None:
        trade_offs.append(
            f"Structural maximum displacement: {structures_disp} m."
        )

    if conflicts:
        for conflict in conflicts:
            trade_offs.append(
                f"Conflict ({conflict.severity}): {conflict.description}"
            )

    if optimization:
        opt_status = optimization.get("status", "unknown")
        trade_offs.append(f"Optimization status: {opt_status}.")

    return trade_offs


def coordinate_engineering_agents(
    *,
    agent_results: list[AgentResult],
) -> CoordinationResult:
    """Coordinate engineering agent results into a coherent assessment (AGENT-02).

    Parameters
    ----------
    agent_results:
        List of AgentResult objects from aerodynamics, structures, materials,
        and optimization agents.

    Returns
    -------
    CoordinationResult
        Coordinated assessment with conflicts, trade-offs, and recommendation.
    """
    summaries = _agent_result_summaries(agent_results)
    agents_consulted = list(summaries.keys())
    agent_statuses = {
        agent: summary["status"] for agent, summary in summaries.items()
    }

    conflicts = _detect_cross_agent_conflicts(summaries)
    trade_offs = _summarize_trade_offs(summaries, conflicts)

    # Determine overall coordination status.
    completed = sum(
        1 for s in agent_statuses.values() if s == "completed"
    )
    degraded = sum(
        1 for s in agent_statuses.values() if s == "degraded"
    )
    failed = sum(
        1 for s in agent_statuses.values() if s == "failed"
    )
    unresolved = sum(1 for c in conflicts if c.unresolved)

    if failed > 0:
        overall_status = "not_coordinated"
    elif unresolved > 0:
        overall_status = "partially_coordinated"
    elif completed == len(agent_statuses) and len(agent_statuses) > 0:
        overall_status = "coordinated"
    elif degraded > 0 or completed > 0:
        overall_status = "partially_coordinated"
    else:
        overall_status = "not_coordinated"

    # Build coordinated recommendation.
    recommendation_parts: list[str] = []
    if overall_status == "coordinated":
        recommendation_parts.append(
            "All engineering agents completed successfully; results are mutually consistent."
        )
    elif overall_status == "partially_coordinated":
        recommendation_parts.append(
            "Engineering agents completed with some degradation or unresolved conflicts; "
            "review trade-offs before proceeding."
        )
    else:
        recommendation_parts.append(
            "Engineering coordination could not be completed; review agent failures."
        )

    if conflicts:
        unresolved_conflicts = [c for c in conflicts if c.unresolved]
        if unresolved_conflicts:
            recommendation_parts.append(
                f"{len(unresolved_conflicts)} conflict(s) remain unresolved "
                "and require manual engineering review."
            )

    # Collect evidence references.
    evidence_refs: list[dict[str, Any]] = []
    for result in agent_results:
        for ref in result.evidence:
            evidence_refs.append({
                "agent": result.agent,
                "citation_id": ref.citation_id,
                "filename": ref.filename,
                "document_id": ref.document_id,
                "excerpt": ref.excerpt,
                "origin": str(ref.origin) if ref.origin else None,
            })

    # Collect unresolved questions.
    unresolved: list[str] = []
    for result in agent_results:
        unresolved.extend(result.unresolved_questions)

    # Collect limitations.
    limitations: list[str] = []
    for result in agent_results:
        limitations.extend(result.limitations)

    return CoordinationResult(
        agents_consulted=agents_consulted,
        agent_statuses=agent_statuses,
        cross_agent_conflicts=conflicts,
        trade_off_summary=trade_offs,
        coordinated_recommendation=" ".join(recommendation_parts),
        overall_status=overall_status,
        evidence_references=evidence_refs,
        limitations=limitations,
        unresolved_questions=list(dict.fromkeys(unresolved)),
    )
