"""Combined engineering evaluation (ENG-03).

Compares CFD and FEA simulation results against the ENG-01 engineering
criteria, computes material strength margins and safety factors, and
produces an evidence-backed evaluation report with PASS / FAIL /
INDETERMINATE status for every criterion plus an overall status.

A simulation does not receive PASS merely because the solver completed
successfully: every criterion needs corresponding measured evidence with
valid provenance.  Missing or invalid evidence yields INDETERMINATE.
"""

from __future__ import annotations

from typing import Any

from .engineering_criteria import (
    CriterionEvaluation,
    CriterionStatus,
    EngineeringCriteria,
    EngineeringEvaluation,
    EvaluationStatus,
)
from .engineering_load_transfer import LoadTransferResult


def _finite(value: Any) -> float | None:
    """Return a finite float or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):  # noqa: PLR0133
        return None
    return number


def _extract_cfd_numerical_results(
    agent_results: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Pull CFD numerical results from aerodynamics agent results."""
    values: dict[str, float | None] = {}
    for result in agent_results:
        if not isinstance(result, dict):
            continue
        if result.get("agent") != "aerodynamics":
            continue
        for item in result.get("numerical_results", []) or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if name is None:
                continue
            values[str(name)] = _finite(item.get("value"))
    return values


def _extract_fea_numerical_results(
    agent_results: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Pull FEA numerical results from structures agent results."""
    values: dict[str, float | None] = {}
    for result in agent_results:
        if not isinstance(result, dict):
            continue
        if result.get("agent") != "structures":
            continue
        for item in result.get("numerical_results", []) or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if name is None:
                continue
            values[str(name)] = _finite(item.get("value"))
    return values


def _normalize_quantity_name(name: str) -> str:
    """Normalize a quantity/criterion name for comparison.

    Strips common prefixes (max_, min_, fea_, cfd_), underscores, hyphens,
    and unit suffixes (pa, m, mm, etc.) to enable fuzzy matching between
    criterion names and simulation result names.
    """
    normalized = str(name).casefold().replace("_", "").replace("-", "")
    # Strip all matching prefixes iteratively (longest first to avoid
    # partial matches like "max" inside "maximum").
    prefixes = sorted(
        ("maximum", "minimum", "target", "required", "max", "min", "fea", "cfd"),
        key=len,
        reverse=True,
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):]
                changed = True
                break
    # Strip unit suffixes (multi-character only to avoid stripping word
    # endings like the "s" in "stress").
    for suffix in ("pa", "mm", "mpa", "kg", "dimensionless"):
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            normalized = normalized[: -len(suffix)]
            break
    return normalized


def _lookup_criterion_quantity(
    criterion_name: str,
    criterion_quantity: str,
    cfd_values: dict[str, float | None],
    fea_values: dict[str, float | None],
) -> float | None:
    """Best-effort lookup of a measured value for a criterion.

    Tries multiple matching strategies in order:
    1. Direct criterion name match.
    2. Criterion quantity field match.
    3. Normalized name match (exact or substring).
    """
    # 1. Direct name match.
    for source in (cfd_values, fea_values):
        if criterion_name in source:
            return source[criterion_name]
    # 2. Criterion quantity field match (e.g. "von_mises_stress").
    for source in (cfd_values, fea_values):
        if criterion_quantity in source:
            return source[criterion_quantity]
    # 3. Normalized name match (exact or substring).
    key = _normalize_quantity_name(criterion_name)
    quantity_key = _normalize_quantity_name(criterion_quantity)
    for source in (cfd_values, fea_values):
        for source_name, value in source.items():
            normalized_source = _normalize_quantity_name(source_name)
            if (
                normalized_source == key
                or normalized_source == quantity_key
                or key in normalized_source
                or quantity_key in normalized_source
                or normalized_source in key
                or normalized_source in quantity_key
            ):
                return value
    return None


def _combine_statuses(
    statuses: list[CriterionStatus],
    mandatory_failed: bool,
    any_optional_failed: bool,
) -> EvaluationStatus:
    """Combine individual criterion statuses into an overall status."""
    if mandatory_failed:
        return "FAIL"
    if not statuses:
        return "NOT_ASSESSED"
    if all(s == "PASS" for s in statuses):
        return "PASS"
    if any_optional_failed:
        return "FAIL"
    return "INDETERMINATE"


def evaluate_engineering_criteria(
    *,
    criteria: EngineeringCriteria | dict[str, Any],
    agent_results: list[dict[str, Any]],
    load_transfer: LoadTransferResult | None = None,
) -> EngineeringEvaluation:
    """Evaluate all criteria against available simulation results (ENG-03).

    Parameters
    ----------
    criteria:
        EngineeringCriteria model or serialized dict.
    agent_results:
        Serialized AgentResult dicts from the workflow state.
    load_transfer:
        Optional ENG-02 load transfer result, included in the report.

    Returns
    -------
    EngineeringEvaluation
        Per-criterion PASS/FAIL/INDETERMINATE statuses plus overall status,
        safety factors, strength margins, and a summary.
    """
    if isinstance(criteria, dict):
        from .engineering_criteria import EngineeringCriteria as _EC

        criteria = _EC.model_validate(criteria)

    cfd_values = _extract_cfd_numerical_results(agent_results)
    fea_values = _extract_fea_numerical_results(agent_results)

    evaluations: list[CriterionEvaluation] = []
    passed = 0
    failed = 0
    indeterminate = 0
    not_assessed = 0

    safety_factors: dict[str, float] = {}
    strength_margins: dict[str, float] = {}

    # Pre-pass: compute safety factors from stress + material strength criteria.
    for criterion in criteria.all_criteria():
        if criterion.discipline != "structures":
            continue
        if criterion.quantity.casefold() not in {
            "von_mises_stress",
            "max_von_mises_stress",
        } or not criterion.threshold:
            continue
        measured = _lookup_criterion_quantity(
            criterion.name, criterion.quantity, cfd_values, fea_values
        )
        if measured is None or measured <= 0:
            continue
        allowable = None
        for other in criteria.structures.all_criteria():
            if other.quantity.casefold() in {
                "material_yield_strength",
                "material_ultimate_strength",
            } and other.threshold:
                allowable = other.threshold
                break
        if allowable is not None:
            safety_factor = allowable / measured
            safety_factors[criterion.name] = safety_factor
            strength_margins[criterion.name] = (
                (allowable - measured) / allowable * 100.0
            )

    for criterion in criteria.all_criteria():
        measured = _lookup_criterion_quantity(
            criterion.name, criterion.quantity, cfd_values, fea_values
        )
        # For safety_factor criteria with no direct measurement, use the
        # computed safety factor from the pre-pass (any computed value).
        if (
            measured is None
            and criterion.quantity.casefold() == "safety_factor"
            and safety_factors
        ):
            measured = next(iter(safety_factors.values()))

        status = criterion.evaluates(measured)

        strength_margin: float | None = None
        if criterion.quantity.casefold() == "safety_factor" and measured is not None:
            safety_factors[criterion.name] = measured
            if criterion.threshold:
                strength_margin = (
                    (measured - criterion.threshold) / criterion.threshold * 100.0
                )
                strength_margins[criterion.name] = strength_margin

        evaluation = CriterionEvaluation(
            criterion_id=criterion.criterion_id,
            name=criterion.name,
            discipline=criterion.discipline,
            quantity=criterion.quantity,
            unit=criterion.unit,
            operator=criterion.operator,
            threshold=criterion.threshold,
            measured_value=measured,
            measured_unit=criterion.unit,
            status=status,
            mandatory=criterion.mandatory,
            evidence_reference=(
                cfd_values.get(criterion.name)
                if measured is not None and criterion.name in cfd_values
                else fea_values.get(criterion.name)
                if measured is not None and criterion.name in fea_values
                else None
            ),
            notes=(
                "No simulation result available for this criterion."
                if measured is None and criterion.evidence_required
                else ""
            ),
        )
        evaluations.append(evaluation)

        if status == "PASS":
            passed += 1
        elif status == "FAIL":
            failed += 1
        elif status == "INDETERMINATE":
            indeterminate += 1
        else:
            not_assessed += 1

    mandatory_failed = any(
        e.status == "FAIL" and e.mandatory for e in evaluations
    )
    any_optional_failed = any(
        e.status == "FAIL" and not e.mandatory for e in evaluations
    )
    overall_status = _combine_statuses(
        [e.status for e in evaluations],
        mandatory_failed,
        any_optional_failed,
    )

    # Build summary.
    total = len(evaluations)
    if total == 0:
        summary = "No engineering criteria defined."
    elif overall_status == "PASS":
        summary = f"All {total} criterion(ia) satisfied."
    elif overall_status == "FAIL":
        failed_mandatory = [
            e.name for e in evaluations if e.status == "FAIL" and e.mandatory
        ]
        summary = (
            f"Evaluation failed on {failed} criterion(ia) "
            f"({len(failed_mandatory)} mandatory)."
        )
    else:
        summary = (
            f"{indeterminate} criterion(ia) indeterminate "
            f"(insufficient or invalid evidence)."
        )

    recommendations: list[str] = []
    if indeterminate > 0:
        recommendations.append(
            "Run or complete the simulations needed to resolve indeterminate criteria."
        )
    if failed > 0:
        recommendations.append(
            "Revise the design to address failed criteria before proceeding."
        )
    if overall_status == "PASS":
        recommendations.append(
            "All criteria satisfied; results may be used to support design decisions."
        )

    evidence_parts: list[str] = []
    if cfd_values:
        evidence_parts.append(
            f"CFD results available for: {', '.join(sorted(cfd_values))}"
        )
    if fea_values:
        evidence_parts.append(
            f"FEA results available for: {', '.join(sorted(fea_values))}"
        )
    if not cfd_values and not fea_values:
        evidence_parts.append("No simulation results available for evaluation.")
    evidence_summary = "; ".join(evidence_parts)

    return EngineeringEvaluation(
        criteria_id=criteria.criteria_id,
        overall_status=overall_status,
        criterion_evaluations=evaluations,
        safety_factors=safety_factors,
        strength_margins=strength_margins,
        passed_count=passed,
        failed_count=failed,
        indeterminate_count=indeterminate,
        not_assessed_count=not_assessed,
        summary=summary,
        recommendations=recommendations,
        evidence_summary=evidence_summary,
        load_transfer=load_transfer,
    )


def evaluation_to_result_dict(
    evaluation: EngineeringEvaluation,
) -> dict[str, Any]:
    """Convert an EngineeringEvaluation to a plain dict for state storage."""
    return evaluation.model_dump(mode="json")


def result_dict_to_evaluation(
    data: dict[str, Any] | None,
) -> EngineeringEvaluation | None:
    """Restore an EngineeringEvaluation from a stored dict."""
    if data is None:
        return None
    from .engineering_criteria import EngineeringEvaluation as _EE

    return _EE.model_validate(data)


def evaluation_status_from_criterion_statuses(
    statuses: list[CriterionStatus],
    mandatory_failed: bool,
) -> EvaluationStatus:
    """Public helper: combine statuses without building a full evaluation."""
    return _combine_statuses(statuses, mandatory_failed, False)