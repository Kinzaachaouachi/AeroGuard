"""Candidate selection for design optimization (OPT-04).

Filters infeasible candidates based on ENG-01 engineering constraints,
ranks feasible candidates by optimization objectives, and selects the
best feasible candidate.  Produces an optimization report with per-
candidate feasibility, objective values, and selection rationale.

The selection is deterministic: feasible candidates are ranked by their
objective values (minimize → lower is better, maximize → higher is
better), with constraint violations used as tiebreakers.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .engineering_criteria import EngineeringCriterion
from .optimization_loop import CandidateEvaluation, OptimizationLoopResult
from .optimization_problem import (
    OptimizationConstraint,
    OptimizationObjective,
    OptimizationProblem,
)


class CandidateSelection(BaseModel):
    """Selection result for one candidate design."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    design_variables: dict[str, float]
    feasible: bool
    constraint_violations: list[str] = Field(default_factory=list)
    objective_values: dict[str, float | None] = Field(default_factory=dict)
    rank: int | None = None
    score: float | None = Field(
        default=None,
        description="Composite score for ranking (lower is better).",
    )
    improvement_over_baseline: float | None = Field(
        default=None,
        description="Relative improvement vs baseline candidate (first candidate).",
    )
    selected: bool = False
    rejection_reason: str | None = None


class OptimizationReport(BaseModel):
    """Complete optimization report (OPT-04)."""

    model_config = ConfigDict(extra="forbid")

    problem_id: str
    problem_name: str
    total_candidates: int = 0
    feasible_candidates: int = 0
    infeasible_candidates: int = 0
    best_candidate: CandidateSelection | None = None
    baseline_candidate: CandidateSelection | None = None
    all_selections: list[CandidateSelection] = Field(default_factory=list)
    pareto_frontier: list[str] = Field(
        default_factory=list,
        description="Candidate IDs on the Pareto frontier (non-dominated).",
    )
    summary: str = ""
    recommendations: list[str] = Field(default_factory=list)


def _objective_value_for_candidate(
    candidate: CandidateEvaluation,
    objective: OptimizationObjective,
) -> float | None:
    """Look up an objective metric value from a candidate's numerical results."""
    return _metric_value_from_key(candidate, objective.metric_key)


def _metric_value_for_criterion(
    candidate: CandidateEvaluation,
    criterion: EngineeringCriterion,
) -> float | None:
    """Look up a metric value keyed on an ENG-01 criterion's quantity name."""
    return _metric_value_from_key(candidate, criterion.quantity)


def _metric_value_from_key(candidate: CandidateEvaluation, key: str) -> float | None:
    """Look up a numeric result value for an objective/criterion metric key."""
    # Try direct key match first.
    if key in candidate.numerical_results:
        return candidate.numerical_results[key]
    # Try fuzzy name match.
    normalized_key = key.casefold().replace("_", "").replace("-", "")
    for name, value in candidate.numerical_results.items():
        if value is None:
            continue
        normalized = name.casefold().replace("_", "").replace("-", "")
        if normalized == normalized_key:
            return value
    # Try substring match.
    for name, value in candidate.numerical_results.items():
        if value is None:
            continue
        normalized = name.casefold().replace("_", "").replace("-", "")
        if normalized_key in normalized or normalized in normalized_key:
            return value
    return None

    # Try direct metric_key match first.
    if objective.metric_key in candidate.numerical_results:
        return candidate.numerical_results[objective.metric_key]
    # Try fuzzy name match.
    for name, value in candidate.numerical_results.items():
        if value is None:
            continue
        normalized = name.casefold().replace("_", "").replace("-", "")
        if normalized == objective.metric_key.casefold().replace("_", "").replace("-", ""):
            return value
    # Try substring match.
    key = objective.metric_key.casefold().replace("_", "").replace("-", "")
    for name, value in candidate.numerical_results.items():
        if value is None:
            continue
        normalized = name.casefold().replace("_", "").replace("-", "")
        if key in normalized or normalized in key:
            return value
    return None


def _constraint_satisfaction(
    candidate: CandidateEvaluation,
    constraint: OptimizationConstraint,
    engineering_criteria: list[EngineeringCriterion] | None = None,
) -> tuple[bool, str | None]:
    """Check whether a candidate satisfies one constraint.

    Checks both the optimization problem constraint and any matching
    ENG-01 engineering criterion.
    """
    # 1. Check optimization problem constraint.
    measured = _objective_value_for_candidate(candidate, constraint)
    if measured is not None:
        satisfied, reason = constraint.is_satisfied(measured)
        if not satisfied:
            return False, f"{constraint.name}: {reason} (violated)"

    # 2. Check matching ENG-01 criterion if provided.
    if engineering_criteria:
        for criterion in engineering_criteria:
            criterion_key = criterion.quantity.casefold().replace("_", "").replace("-", "")
            constraint_key = constraint.metric_key.casefold().replace("_", "").replace("-", "")
            if criterion_key == constraint_key or criterion_key in constraint_key or constraint_key in criterion_key:
                measured_crit = _metric_value_for_criterion(candidate, criterion)
                if measured_crit is not None:
                    crit_satisfied, crit_reason = criterion.evaluates(measured_crit), ""
                    # EngineeringCriterion.evaluates returns a status string.
                    status = criterion.evaluates(measured_crit)
                    if status == "FAIL":
                        return False, (
                            f"{criterion.name}: {measured_crit:g} {criterion.unit or ''} "
                            f"{criterion.operator} {criterion.threshold:g} "
                            f"{criterion.unit or ''} (ENG-01 criterion failed)"
                        )
    return True, None


def _compute_score(
    candidate: CandidateEvaluation,
    objectives: list[OptimizationObjective],
    feasible: bool,
) -> float | None:
    """Compute a composite score for ranking feasible candidates.

    Lower is better.  For minimize objectives, the raw value contributes
    positively.  For maximize objectives, the negated value contributes
    (so higher values get lower scores).  Objectives are weighted and
    normalized by their threshold/target when available.
    """
    if not objectives:
        return None

    score = 0.0
    used_objectives = 0
    for objective in objectives:
        value = _objective_value_for_candidate(candidate, objective)
        if value is None:
            continue
        # Normalize by target or threshold if available.
        scale = abs(objective.target) if objective.target else 1.0
        if scale == 0:
            scale = 1.0
        normalized = value / scale
        if objective.direction == "maximize":
            normalized = -normalized
        score += objective.weight * normalized
        used_objectives += 1

    if used_objectives == 0:
        return None

    # Add a large penalty for infeasible candidates so they rank last.
    if not feasible:
        score += 1e6

    return score


def _is_dominated(
    candidate_a: CandidateEvaluation,
    candidate_b: CandidateEvaluation,
    objectives: list[OptimizationObjective],
) -> bool:
    """Return True if candidate_a is dominated by candidate_b.

    A dominates B if A is at least as good as B on all objectives and
    strictly better on at least one.  Only compares candidates that both
    have all objective values available.
    """
    values_a: dict[str, float] = {}
    values_b: dict[str, float] = {}
    for objective in objectives:
        va = _objective_value_for_candidate(candidate_a, objective)
        vb = _objective_value_for_candidate(candidate_b, objective)
        if va is None or vb is None:
            return False  # Cannot compare missing values.
        values_a[objective.objective_id] = va
        values_b[objective.objective_id] = vb

    at_least_as_good = False
    strictly_better = False
    for objective in objectives:
        va = values_a[objective.objective_id]
        vb = values_b[objective.objective_id]
        if objective.direction == "minimize":
            if vb <= va:
                at_least_as_good = True
                if vb < va - 1e-12:
                    strictly_better = True
            else:
                return False  # A is better on this objective.
        else:  # maximize
            if vb >= va:
                at_least_as_good = True
                if vb > va + 1e-12:
                    strictly_better = True
            else:
                return False  # A is better on this objective.
    return at_least_as_good and strictly_better


def compute_pareto_frontier(
    evaluations: list[CandidateEvaluation],
    objectives: list[OptimizationObjective],
) -> list[str]:
    """Return candidate IDs on the Pareto frontier (non-dominated).

    Only considers candidates that have all objective values available.
    """
    frontier: list[str] = []
    evaluable = [e for e in evaluations if e.status == "succeeded"]
    for i, ea in enumerate(evaluable):
        dominated = False
        for j, eb in enumerate(evaluable):
            if i == j:
                continue
            if _is_dominated(ea, eb, objectives):
                dominated = True
                break
        if not dominated:
            frontier.append(ea.candidate_id)
    return frontier


def select_best_candidate(
    *,
    problem: OptimizationProblem,
    loop_result: OptimizationLoopResult,
    engineering_criteria: list[EngineeringCriterion] | None = None,
) -> OptimizationReport:
    """Select the best feasible candidate (OPT-04 core).

    Parameters
    ----------
    problem:
        OptimizationProblem with design variables, objectives, constraints.
    loop_result:
        OptimizationLoopResult with per-candidate evaluations.
    engineering_criteria:
        Optional ENG-01 criteria used as additional constraints.

    Returns
    -------
    OptimizationReport
        Per-candidate feasibility, rankings, and best candidate selection.
    """
    report = OptimizationReport(
        problem_id=problem.problem_id,
        problem_name=problem.name,
        total_candidates=loop_result.total_candidates,
    )

    selections: list[CandidateSelection] = []
    feasible_selections: list[CandidateSelection] = []

    for evaluation in loop_result.candidate_evaluations:
        if evaluation.status != "succeeded":
            selection = CandidateSelection(
                candidate_id=evaluation.candidate_id,
                design_variables=evaluation.design_variables,
                feasible=False,
                rejection_reason=f"Evaluation failed: {evaluation.error or 'unknown error'}",
            )
            selections.append(selection)
            report.all_selections.append(selection)
            report.infeasible_candidates += 1
            continue

        # Check all constraints.
        violations: list[str] = []
        for constraint in problem.constraints:
            satisfied, reason = _constraint_satisfaction(
                evaluation, constraint, engineering_criteria
            )
            if not satisfied:
                violations.append(reason or f"Constraint '{constraint.name}' violated.")

        feasible = len(violations) == 0

        # Collect objective values.
        objective_values: dict[str, float | None] = {}
        for objective in problem.objectives:
            objective_values[objective.name] = _objective_value_for_candidate(
                evaluation, objective
            )

        score = _compute_score(evaluation, problem.objectives, feasible)

        selection = CandidateSelection(
            candidate_id=evaluation.candidate_id,
            design_variables=evaluation.design_variables,
            feasible=feasible,
            constraint_violations=violations,
            objective_values=objective_values,
            score=score,
        )
        selections.append(selection)
        report.all_selections.append(selection)

        if feasible:
            report.feasible_candidates += 1
            feasible_selections.append(selection)
        else:
            report.infeasible_candidates += 1

    # Rank feasible candidates by score (lower is better).
    feasible_selections.sort(key=lambda s: (s.score if s.score is not None else float("inf")))
    for rank, selection in enumerate(feasible_selections, start=1):
        selection.rank = rank

    # Compute improvement over baseline (first candidate). Only compare scores
    # when the baseline itself is feasible: an infeasible baseline carries a
    # large penalty, so its score difference would not be a meaningful
    # engineering improvement percentage.
    if selections:
        baseline = selections[0]
        report.baseline_candidate = baseline
        baseline_score = (
            baseline.score
            if baseline.feasible and baseline.score is not None
            else float("inf")
        )
        for selection in feasible_selections:
            if baseline_score != float("inf") and selection.score is not None:
                improvement = (baseline_score - selection.score) / abs(baseline_score) * 100.0
                selection.improvement_over_baseline = improvement

    # Select best feasible candidate.
    if feasible_selections:
        best = feasible_selections[0]
        best.selected = True
        report.best_candidate = best
    else:
        report.best_candidate = None

    # Compute Pareto frontier among feasible candidates with all objectives.
    # Infeasible candidates are excluded even when they have the lowest mass.
    feasible_ids = {selection.candidate_id for selection in feasible_selections}
    feasible_evaluations = [
        e for e in loop_result.candidate_evaluations
        if e.status == "succeeded" and e.candidate_id in feasible_ids
    ]
    if feasible_evaluations and problem.objectives:
        frontier_ids = compute_pareto_frontier(feasible_evaluations, problem.objectives)
        report.pareto_frontier = frontier_ids

    # Build summary.
    if report.best_candidate:
        best = report.best_candidate
        obj_parts = []
        for objective in problem.objectives:
            val = best.objective_values.get(objective.name)
            if val is not None:
                obj_parts.append(f"{objective.name}={val:g}{objective.unit or ''}")
        report.summary = (
            f"Selected candidate '{best.candidate_id}' ({' / '.join(obj_parts) if obj_parts else 'no objective data'}). "
            f"{report.feasible_candidates}/{report.total_candidates} candidates feasible."
        )
        report.recommendations.append(
            f"Proceed with candidate '{best.candidate_id}', the highest-ranked feasible "
            "candidate on the evaluated grid; this is not a global optimality claim."
        )
    elif report.infeasible_candidates == report.total_candidates:
        report.summary = (
            f"No feasible candidates found ({report.infeasible_candidates} total, "
            f"all infeasible or failed)."
        )
        report.recommendations.append(
            "Relax constraints or expand design variable bounds and re-run optimization."
        )
    else:
        report.summary = (
            f"No candidates could be evaluated successfully "
            f"({loop_result.failed_candidates} failed)."
        )
        report.recommendations.append(
            "Check solver configuration and design variable bounds."
        )

    return report
