from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from ..state.models import (
    AgentExecutionStatus,
    AgentFinding,
    AgentResult,
    AgentTaskInput,
    EvidenceReference,
    FindingOrigin,
    ValidationFinding,
    ValidationReport,
)


_ENGINEERING_AGENTS = ("aerodynamics", "structures", "materials", "optimization")
_STATUS = Literal["passed", "failed", "warning", "not_assessed"]
_CALCULATION_INPUT_UNITS = {
    "dynamicpressure": {"rho": {"kg/m^3", "kg/m³", "kg/m3"}, "V": {"m/s", "m s^-1", "m s-1"}},
    "reynoldsnumber": {
        "rho": {"kg/m^3", "kg/m³", "kg/m3"}, "V": {"m/s", "m s^-1", "m s-1"},
        "L": {"m", "meter", "metre"}, "mu": {"Pa*s", "Pa·s", "Pa s", "kg/(m*s)"},
    },
    "wingaspectratio": {"b": {"m", "meter", "metre"}, "S": {"m^2", "m²", "m2"}},
    "normalstress": {"F": {"N"}, "A": {"m^2", "m²", "m2"}},
    "bendingstress": {
        "M": {"N*m", "N·m", "N m"}, "c": {"m", "meter", "metre"},
        "I": {"m^4", "m⁴", "m4"},
    },
    "averageshearstress": {"V": {"N"}, "A": {"m^2", "m²", "m2"}},
    "factorofsafety": {"allowable_strength": {"Pa"}, "applied_stress": {"Pa"}},
}
_CALCULATION_OUTPUT_UNITS = {
    "dynamicpressure": {"Pa"}, "reynoldsnumber": {"dimensionless"},
    "wingaspectratio": {"dimensionless"}, "normalstress": {"Pa"},
    "bendingstress": {"Pa"}, "averageshearstress": {"Pa"},
    "factorofsafety": {"dimensionless"},
}


def _metric_key(name: Any) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", str(name).casefold()).split()
    while words and words[0] in {"maximum", "minimum", "max", "min", "required", "target"}:
        words.pop(0)
    return "".join(words)


def _number(value: Any) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None


def _operator(source: str, name: str) -> str | None:
    text = f"{source} {name}".casefold()
    for token, operator in (("<=", "<="), ("≤", "<="), ("at most", "<="), ("no more than", "<="),
                            (">=", ">="), ("≥", ">="), ("at least", ">="), ("no less than", ">="),
                            ("<", "<"), (">", ">")):
        if token in text:
            return operator
    if re.search(r"\b(maximum|max)\b", text):
        return "<="
    if re.search(r"\b(minimum|min)\b", text):
        return ">="
    if re.search(r"\b(?:equal to|equals|exactly)\b", text):
        return "=="
    return None


class ValidationAgent:
    """Audits persisted agent evidence without recomputing engineering analyses."""

    def assess(self, task: AgentTaskInput) -> AgentResult:
        prior = [item for item in task.prior_results if isinstance(item, dict)]
        requirements = next((
            item for item in prior if item.get("kind") == "requirements_extraction"
            or item.get("agent") == "requirements" and "numerical_parameters" in item
        ), {})
        results = {
            str(item.get("agent") or str(item.get("kind", "")).removesuffix("_result")): item
            for item in prior if str(item.get("agent") or str(item.get("kind", "")).removesuffix("_result"))
            in _ENGINEERING_AGENTS
        }
        evidence = list(task.evidence)
        for result in results.values():
            for raw in result.get("evidence", []):
                try:
                    reference = EvidenceReference.model_validate(raw)
                except (TypeError, ValueError):
                    continue
                if reference not in evidence:
                    evidence.append(reference)

        findings: list[ValidationFinding] = []
        selected = set(task.execution_constraints.get("selected_agents", [])) & set(_ENGINEERING_AGENTS)
        for agent in sorted(selected):
            result = results.get(agent)
            result_status = str(result.get("status", "failed")) if result else "missing"
            if result is None or result_status not in {"completed", "degraded"}:
                findings.append(ValidationFinding(
                    check_id="upstream_agent_availability", status="not_assessed", severity="medium",
                    summary=f"The selected {agent} result could not be validated.",
                    explanation=f"The selected upstream result is {result_status}; its unavailable values were not inferred.",
                    source_refs=[agent], missing_information=[f"A completed or degraded {agent} result is required for these checks."],
                ))

        metrics = self._numerical_results(results)
        context = task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True)
        findings.extend(self._check_requirements(requirements, metrics, evidence, context.get("constraints", [])))
        findings.extend(self._check_calculations(results))
        findings.extend(self._check_calculation_outputs(results))
        findings.extend(self._check_result_provenance(results))
        findings.extend(self._check_cross_agent_values(results))
        findings.extend(self._check_optimization(results))

        if not any(item.status in {"passed", "failed", "warning"} for item in findings):
            findings.append(ValidationFinding(
                check_id="available_results", status="not_assessed", severity="informational",
                summary="No engineering check could be completed from the available results.",
                explanation="No assessable requirements comparison, traceable calculation, or cross-agent comparison was available.",
                missing_information=["Select relevant analyses or provide comparable, traceable engineering results."],
            ))

        if evidence:
            citation_ids = list(dict.fromkeys(item.citation_id for item in evidence if item.citation_id))
            findings.append(ValidationFinding(
                check_id="evidence_provenance", status="passed", severity="informational",
                summary="Existing evidence references were preserved for review.",
                explanation="Citations remain source references and are not treated as proof of engineering correctness.",
                source_refs=list(dict.fromkeys(item.filename or str(item.document_id or "evidence") for item in evidence)),
                citation_ids=citation_ids,
            ))

        counts = {status: sum(item.status == status for item in findings)
                  for status in ("passed", "failed", "warning", "not_assessed")}
        overall: _STATUS
        if counts["failed"]:
            overall = "failed"
        elif counts["warning"]:
            overall = "warning"
        elif counts["not_assessed"]:
            overall = "warning" if counts["passed"] else "not_assessed"
        else:
            overall = "passed"
        summary = (
            f"Validation found {counts['failed']} confirmed problem(s), {counts['warning']} warning(s), "
            f"{counts['not_assessed']} check(s) not assessed, and {counts['passed']} passed check(s). "
            "This assessment is not a safety, airworthiness, certification, or engineering approval."
        )
        report = ValidationReport(
            overall_status=overall, summary=summary, counts=counts, findings=findings,
        )
        return AgentResult(
            task_id=task.task_id,
            agent="validation",
            status=AgentExecutionStatus.COMPLETED.value,
            findings=[{
                "kind": "engineering_validation",
                "summary": summary,
                "details": report.model_dump(mode="json"),
            }],
            structured_findings=[AgentFinding(
                kind="engineering_validation",
                summary=summary,
                origin=FindingOrigin.VALIDATION_CHECK,
                source_refs=list(dict.fromkeys(ref for item in findings for ref in item.source_refs)),
                details={"overall_status": overall, "counts": counts},
            )],
            evidence=evidence,
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="engineering_output_consistency_and_provenance_review",
            validation_report=report,
            limitations=[
                "Validation checks use only supplied results, explicit requirements, units, and provenance.",
                "No certification, safety, airworthiness, or independent solver verification is performed.",
            ],
            unresolved_questions=list(dict.fromkeys(
                question for item in findings for question in item.missing_information
            )),
            recommended_next_action=(
                "Resolve confirmed inconsistencies and supply missing evidence, then rerun validation."
                if overall in {"failed", "warning", "not_assessed"}
                else "Review this consistency assessment alongside appropriate engineering review."
            ),
        )

    @staticmethod
    def _numerical_results(results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        for agent, result in results.items():
            if str(result.get("status", "failed")) not in {"completed", "degraded"}:
                continue
            for raw in result.get("numerical_results", []):
                if not isinstance(raw, dict):
                    continue
                value = _number(raw.get("value"))
                if value is None or not raw.get("name"):
                    continue
                metric_key = _metric_key(raw["name"])
                assumptions: list[str] = []
                for finding in result.get("findings", []):
                    if not isinstance(finding, dict):
                        continue
                    details = finding.get("details")
                    if (str(finding.get("kind", "")).startswith("screening_calculation")
                            and isinstance(details, dict) and details.get("status") == "calculated"
                            and _metric_key(details.get("name")) == metric_key):
                        assumptions = [str(item) for item in details.get("assumptions", []) if item]
                        break
                values.append({
                    "agent": agent,
                    "name": str(raw["name"]),
                    "metric_key": metric_key,
                    "value": value,
                    "unit": str(raw.get("unit") or "").strip(),
                    "source_reference": str(raw.get("source_reference") or ""),
                    "origin": str(raw.get("origin") or "unknown"),
                    "tool_execution_ref": raw.get("tool_execution_ref"),
                    "assumptions": assumptions,
                })
        return values

    @staticmethod
    def _check_requirements(
        requirements: dict[str, Any], metrics: list[dict[str, Any]], evidence: list[EvidenceReference],
        explicit_constraints: Any = None,
    ) -> list[ValidationFinding]:
        parameters = requirements.get("numerical_parameters", [])
        explicit = requirements.get("explicit_requirements", [])
        if not isinstance(parameters, list):
            parameters = []
        if isinstance(explicit_constraints, dict):
            explicit_constraints = [explicit_constraints]
        raw_constraints = explicit_constraints if isinstance(explicit_constraints, list) else []
        constraints = raw_constraints
        checks = list(parameters) + [{
            "name": item.get("metric") or item.get("name") or f"unnamed constraint {index + 1}",
            "value": item.get("value"),
            "unit": item.get("unit"),
            "source_text": item.get("source_reference") or f"component_context.constraints[{index}]",
            "operator": item.get("operator"),
        } for index, item in enumerate(constraints) if isinstance(item, dict)]
        findings: list[ValidationFinding] = []
        covered_sources: set[str] = set()
        operators = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b,
                     ">=": lambda a, b: a >= b, ">": lambda a, b: a > b,
                     "==": lambda a, b: a == b}
        for index, parameter in enumerate(checks):
            if not isinstance(parameter, dict) or not parameter.get("name"):
                continue
            name = str(parameter["name"])
            source = str(parameter.get("source_text") or parameter.get("source_reference") or name)
            covered_sources.add(source.casefold())
            key = _metric_key(name)
            matching = [item for item in metrics if item["metric_key"] == key]
            missing: list[str] = []
            source_refs = [source]
            if len(matching) != 1:
                reason = "No unique comparable engineering result matches this explicit numerical requirement."
                missing.append(f"A single result for {name} with a compatible unit is required.")
                status: _STATUS = "not_assessed"
            else:
                actual = matching[0]
                source_refs.append(actual["source_reference"] or f"{actual['agent']}:{actual['name']}")
                required_unit = str(parameter.get("unit") or "").strip()
                if not required_unit or not actual["unit"]:
                    status = "not_assessed"
                    reason = "The requirement or result has no unit, so compatibility cannot be established."
                    missing.append("Provide compatible units for the requirement and result.")
                elif required_unit.casefold() != actual["unit"].casefold():
                    status = "not_assessed"
                    reason = f"Requirement unit {required_unit!r} is incompatible with result unit {actual['unit']!r}."
                    missing.append("Provide values in compatible units before comparing them.")
                else:
                    operator = parameter.get("operator") or _operator(source, name)
                    expected = _number(parameter.get("value"))
                    if operator not in operators or expected is None:
                        status = "not_assessed"
                        reason = "An explicit comparison operator and numeric threshold are required."
                        missing.append("State the numerical threshold and whether it is a minimum, maximum, or equality requirement.")
                    else:
                        passed = operators[operator](actual["value"], expected)
                        status = "passed" if passed else "failed"
                        reason = (
                            f"The {actual['agent']} result {actual['value']} {actual['unit']} "
                            f"{'meets' if passed else 'violates'} the explicit {operator} {expected} {required_unit} requirement."
                        )
            citation_ids = [item.citation_id for item in evidence
                            if item.citation_id and any(ref and (ref in source or source in ref) for ref in
                                                       (item.excerpt or "", item.filename or ""))]
            findings.append(ValidationFinding(
                check_id=f"requirement_{index + 1}", status=status,
                severity="high" if status == "failed" else "medium",
                summary=f"Explicit requirement checked: {name}.", explanation=reason,
                source_refs=list(dict.fromkeys(ref for ref in source_refs if ref)),
                citation_ids=citation_ids, missing_information=missing,
            ))
        for requirement in explicit if isinstance(explicit, list) else []:
            text = str(requirement)
            if text.casefold() in covered_sources:
                continue
            findings.append(ValidationFinding(
                check_id="qualitative_requirement_coverage", status="not_assessed", severity="low",
                summary="A qualitative requirement could not be checked deterministically.",
                explanation="No direct, traceable result-to-requirement mapping was available; no satisfaction claim was made.",
                source_refs=[text], missing_information=["Provide a traceable measurable criterion or review evidence for this requirement."],
            ))
        for constraint in requirements.get("constraints_and_limitations", []):
            text = str(constraint)
            if text.casefold() in covered_sources:
                continue
            findings.append(ValidationFinding(
                check_id="qualitative_constraint_coverage", status="not_assessed", severity="low",
                summary="A textual constraint could not be checked deterministically.",
                explanation="No explicit metric, operator, threshold, unit, and matching result were available; no compliance claim was made.",
                source_refs=[text], missing_information=["Provide a structured, measurable constraint or traceable review evidence."],
            ))
        for constraint in raw_constraints:
            if not isinstance(constraint, str) or not constraint.strip():
                continue
            text = constraint.strip()
            if text.casefold() in covered_sources:
                continue
            findings.append(ValidationFinding(
                check_id="qualitative_constraint_coverage", status="not_assessed", severity="low",
                summary="A textual component constraint could not be checked deterministically.",
                explanation="No structured metric, operator, threshold, and unit were provided; no compliance claim was made.",
                source_refs=[text], missing_information=["Provide a structured, measurable constraint or traceable review evidence."],
            ))
        return findings

    @staticmethod
    def _check_calculations(results: dict[str, dict[str, Any]]) -> list[ValidationFinding]:
        findings: list[ValidationFinding] = []
        for agent, result in results.items():
            if str(result.get("status", "failed")) not in {"completed", "degraded"}:
                continue
            for raw in result.get("findings", []):
                if not isinstance(raw, dict) or not str(raw.get("kind", "")).startswith("screening_calculation"):
                    continue
                details = raw.get("details")
                if not isinstance(details, dict):
                    continue
                if details.get("status") == "unavailable":
                    missing = [str(item) for item in details.get("missing_inputs", [])]
                    findings.append(ValidationFinding(
                        check_id="calculation_availability", status="not_assessed", severity="low",
                        summary=f"The {agent} calculation {details.get('name', raw.get('summary', 'unknown'))} was unavailable.",
                        explanation="The upstream agent did not produce a numerical result for this calculation.",
                        source_refs=[f"{agent}:{details.get('name', raw.get('summary', 'unknown'))}"],
                        missing_information=missing or ["Required calculation inputs were unavailable."],
                    ))
                    continue
                if details.get("status") != "calculated":
                    continue
                inputs = details.get("inputs")
                issues: list[str] = []
                if not isinstance(inputs, dict) or not inputs:
                    issues.append("calculated result has no recorded inputs")
                else:
                    for name, item in inputs.items():
                        if not isinstance(item, dict) or item.get("value") is None:
                            issues.append(f"input {name} has no recorded value")
                        elif not item.get("unit"):
                            issues.append(f"input {name} has no unit")
                        elif not item.get("source_reference"):
                            issues.append(f"input {name} has no source reference")
                        calc_name = _metric_key(details.get("name"))
                        expected = _CALCULATION_INPUT_UNITS.get(calc_name, {}).get(str(name))
                        if calc_name.startswith("componentmass"):
                            expected = {
                                "density": {"kg/m^3", "kg/m³", "kg/m3"},
                                "volume": {"m^3", "m³", "m3"},
                            }.get(str(name))
                        elif calc_name.startswith("specificstrength"):
                            expected = {"density": {"kg/m^3", "kg/m³", "kg/m3"},
                                        "yield_strength": {"Pa"},
                                        "ultimate_tensile_strength": {"Pa"}}.get(str(name))
                        if expected and item.get("unit") and str(item["unit"]).casefold() not in {
                            unit.casefold() for unit in expected
                        }:
                            issues.append(f"input {name} has unsupported unit {item['unit']!r}")
                assumptions = details.get("assumptions")
                if not isinstance(assumptions, list) or not assumptions:
                    findings.append(ValidationFinding(
                        check_id="calculation_assumptions", status="warning", severity="low",
                        summary=f"Assumptions were not recorded for {agent} calculation {details.get('name', raw.get('summary', 'unknown'))}.",
                        explanation="The calculation output does not state its assumptions.",
                        source_refs=[f"{agent}:{details.get('name', raw.get('summary', 'unknown'))}"],
                        missing_information=["Record the assumptions applicable to this calculation."],
                    ))
                findings.append(ValidationFinding(
                    check_id="calculation_input_traceability",
                    status="failed" if issues else "passed",
                    severity="high" if issues else "informational",
                    summary=f"Input traceability checked for {agent} calculation {details.get('name', raw.get('summary', 'unknown'))}.",
                    explanation="; ".join(issues) if issues else "Every recorded calculation input has a value, unit, and source reference.",
                    source_refs=[f"{agent}:{details.get('name', raw.get('summary', 'unknown'))}"],
                    missing_information=issues,
                ))
        return findings

    @staticmethod
    def _check_calculation_outputs(results: dict[str, dict[str, Any]]) -> list[ValidationFinding]:
        findings: list[ValidationFinding] = []
        for agent, result in results.items():
            if str(result.get("status", "failed")) not in {"completed", "degraded"}:
                continue
            numerical = [item for item in result.get("numerical_results", []) if isinstance(item, dict)]
            for raw in result.get("findings", []):
                if not isinstance(raw, dict) or not str(raw.get("kind", "")).startswith("screening_calculation"):
                    continue
                details = raw.get("details")
                if not isinstance(details, dict) or details.get("status") != "calculated":
                    continue
                name = str(details.get("name") or raw.get("summary") or "")
                matches = [item for item in numerical if _metric_key(item.get("name")) == _metric_key(name)]
                refs = [f"{agent}:{name}"]
                if len(matches) != 1:
                    status: _STATUS = "not_assessed"
                    explanation = "No unique top-level numerical result corresponds to this recorded calculation."
                    missing = ["Preserve one matching numerical result with the calculation's value and unit."]
                else:
                    output = matches[0]
                    output_source = str(output.get("source_reference") or "")
                    if output_source:
                        refs.append(output_source)
                    calculated_value = _number(details.get("value"))
                    reported_value = _number(output.get("value"))
                    calc_name = _metric_key(name)
                    expected_units = _CALCULATION_OUTPUT_UNITS.get(calc_name)
                    if calc_name.startswith("componentmass"):
                        expected_units = {"kg"}
                    elif calc_name.startswith("specificstrength"):
                        expected_units = {"m^2/s^2", "m²/s²", "m2/s2"}
                    if expected_units and str(details.get("unit") or "").casefold() not in {
                        unit.casefold() for unit in expected_units
                    }:
                        status = "failed"
                        explanation = f"The calculation output has unsupported unit {details.get('unit')!r}."
                        missing = []
                    elif not details.get("unit") or str(details.get("unit")).casefold() != str(output.get("unit") or "").casefold():
                        status = "failed"
                        explanation = "The calculation details and reported numerical result use different or missing units."
                        missing = []
                    elif calculated_value is None or reported_value is None:
                        status = "not_assessed"
                        explanation = "The calculation or numerical result does not contain a finite value."
                        missing = ["Provide both finite values to compare the calculation record and reported result."]
                    elif abs(float(calculated_value - reported_value)) > max(abs(float(calculated_value)), 1.0) * 5e-12:
                        status = "failed"
                        explanation = "The top-level numerical result differs from the value recorded in the calculation details."
                        missing = []
                    else:
                        status = "passed"
                        explanation = "The top-level numerical result matches its calculation details and unit."
                        missing = []
                findings.append(ValidationFinding(
                    check_id="calculation_output_consistency", status=status,
                    severity="high" if status == "failed" else "medium" if status == "not_assessed" else "informational",
                    summary=f"Reported output consistency checked for {agent} calculation {name}.",
                    explanation=explanation,
                    source_refs=[ref for ref in refs if ref], missing_information=missing,
                ))
        return findings

    @staticmethod
    def _check_result_provenance(results: dict[str, dict[str, Any]]) -> list[ValidationFinding]:
        values = [(agent, item) for agent, result in results.items()
                  if str(result.get("status", "failed")) in {"completed", "degraded"}
                  for item in result.get("numerical_results", []) if isinstance(item, dict)]
        issues = [f"{agent}:{item.get('name', 'unnamed')} lacks " + " and ".join(
            label for label, absent in (("a unit", not item.get("unit")),
                                         ("a source reference", not item.get("source_reference")),
                                         ("a tool execution reference", item.get("origin") == "engineering_tool" and not item.get("tool_execution_ref")))
            if absent
        ) for agent, item in values if not item.get("unit") or not item.get("source_reference")
             or item.get("origin") == "engineering_tool" and not item.get("tool_execution_ref")]
        if not values:
            return []
        for agent, result in results.items():
            if any(value_agent == agent for value_agent, _ in values) and not result.get("assumptions"):
                issues.append(f"{agent} numerical results have no recorded assumptions")
        return [ValidationFinding(
            check_id="numerical_result_traceability",
            status="warning" if issues else "passed",
            severity="medium" if issues else "informational",
            summary="Numerical result units and provenance were checked.",
            explanation="; ".join(issues) if issues else "All reported numerical results include units and source references.",
            source_refs=list(dict.fromkeys(f"{agent}:{item.get('name', 'unnamed')}" for agent, item in values)),
            missing_information=issues,
        )]

    @staticmethod
    def _check_cross_agent_values(results: dict[str, dict[str, Any]]) -> list[ValidationFinding]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in ValidationAgent._numerical_results(results):
            if item["agent"] in {"aerodynamics", "structures", "materials"}:
                grouped[item["metric_key"]].append(item)
        findings: list[ValidationFinding] = []
        for key, values in grouped.items():
            if len({item["agent"] for item in values}) < 2:
                continue
            refs = [item["source_reference"] or f"{item['agent']}:{item['name']}" for item in values]
            units = {item["unit"].casefold() for item in values}
            if len(units) != 1 or "" in units:
                status: _STATUS = "not_assessed"
                explanation = "The agents reported the same named quantity with missing or incompatible units; no conversion was assumed."
                missing = ["Supply values in matching units before comparing these results."]
            elif len({item["source_reference"] for item in values}) > 1:
                status = "not_assessed"
                explanation = "The agents reported the same named quantity, but their source references differ, so shared conditions and definitions could not be established."
                missing = ["Provide a shared source or explicit metric definition and conditions before treating the difference as a contradiction."]
            elif all(item["assumptions"] for item in values) and len({tuple(item["assumptions"]) for item in values}) > 1:
                status = "not_assessed"
                explanation = "The agents used incompatible assumptions for the same named quantity, so the values cannot be treated as directly comparable."
                missing = ["Reconcile the calculation assumptions before comparing these values."]
            elif len({item["value"] for item in values}) > 1:
                status = "failed"
                explanation = "Agents reported different values for the same named quantity in the same unit."
                missing = []
            else:
                status = "passed"
                explanation = "Agents reported matching values for the same named quantity and unit."
                missing = []
            findings.append(ValidationFinding(
                check_id="cross_agent_value_consistency", status=status,
                severity="high" if status == "failed" else "medium" if status == "not_assessed" else "informational",
                summary=f"Cross-agent values for {key} were compared.", explanation=explanation,
                source_refs=refs, missing_information=missing,
            ))
        return findings

    @staticmethod
    def _check_optimization(results: dict[str, dict[str, Any]]) -> list[ValidationFinding]:
        optimization = results.get("optimization")
        materials = results.get("materials")
        if not optimization:
            return []
        if str(optimization.get("status", "failed")) not in {"completed", "degraded"}:
            return []
        material_masses: dict[str, dict[str, Any]] = {}
        if materials and str(materials.get("status", "failed")) in {"completed", "degraded"}:
            for raw in materials.get("numerical_results", []):
                if isinstance(raw, dict) and str(raw.get("name", "")).startswith("component_mass_"):
                    candidate = str(raw["name"])[len("component_mass_"):]
                    material_masses[candidate] = raw
        comparisons = optimization.get("candidate_comparisons", [])
        findings: list[ValidationFinding] = []
        for comparison in comparisons if isinstance(comparisons, list) else []:
            if not isinstance(comparison, dict) or _metric_key(comparison.get("objective_name")) != "mass":
                continue
            for candidate in comparison.get("candidate_values", []):
                if not isinstance(candidate, dict):
                    continue
                key = _metric_key(candidate.get("candidate_name"))
                source = material_masses.get(key)
                if source is None:
                    continue
                source_value = _number(source.get("value"))
                candidate_value = _number(candidate.get("value"))
                refs = [str(source.get("source_reference") or "materials mass result"),
                        str(candidate.get("source_reference") or "optimization candidate value")]
                if not source.get("unit") or source.get("unit", "").casefold() != str(candidate.get("unit") or "").casefold():
                    status: _STATUS = "not_assessed"
                    explanation = "Materials and Optimization mass units are missing or incompatible."
                    missing = ["Provide the same explicit unit in both results."]
                elif source_value is None or candidate_value is None:
                    status = "not_assessed"
                    explanation = "One of the compared mass values is not a finite number."
                    missing = ["Provide valid numerical values in both results."]
                elif source_value != candidate_value:
                    status = "failed"
                    explanation = "The Optimization candidate mass differs from the Materials Agent's estimate for the same named candidate."
                    missing = []
                else:
                    status = "passed"
                    explanation = "The Optimization candidate mass matches the Materials Agent's estimate for the same named candidate."
                    missing = []
                findings.append(ValidationFinding(
                    check_id="optimization_material_mass_consistency", status=status,
                    severity="high" if status == "failed" else "medium" if status == "not_assessed" else "informational",
                    summary=f"Materials and Optimization mass values for {candidate.get('candidate_name')} were compared.",
                    explanation=explanation, source_refs=refs, missing_information=missing,
                ))

        optimum = optimization.get("optimal_candidate")
        if optimum:
            violations = [item for item in optimization.get("constraint_assessments", [])
                          if isinstance(item, dict) and item.get("candidate_name") == optimum
                          and item.get("status") == "violated"]
            if violations:
                findings.append(ValidationFinding(
                    check_id="optimization_constraint_consistency", status="failed", severity="critical",
                    summary="The reported optimal candidate violates an explicit constraint.",
                    explanation="Optimization identifies this candidate as optimal while its own constraint assessment marks it violated.",
                    source_refs=[str(item.get("source_reference") or item.get("constraint", "optimization constraint")) for item in violations],
                ))
        return findings
