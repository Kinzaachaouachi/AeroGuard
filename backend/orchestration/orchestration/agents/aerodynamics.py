from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from ..knowledge.client import KnowledgeClient, KnowledgeServiceError
from ..knowledge.schemas import KnowledgeRequest
from ..llm.providers import LLMProvider
from ..state.models import (
    AgentExecutionStatus,
    AgentFinding,
    AgentNumericalResult,
    AgentResult,
    AgentTaskInput,
    EvidenceReference,
    FindingOrigin,
)
from .screening import (
    EngineeringMeasurement as AerodynamicMeasurement,
    ScreeningCalculation,
    input_record,
    unavailable_calculation as _unavailable,
    validate_positive as _validate_positive,
    validate_unit as _validate_unit,
)


def _input(name: str, measurement: AerodynamicMeasurement | None) -> dict[str, Any] | None:
    return input_record(measurement)

class AerodynamicEvidenceFinding(BaseModel):
    claim: str
    citation_ids: list[str] = Field(min_length=1)


class AerodynamicGuidance(BaseModel):
    evidence_findings: list[AerodynamicEvidenceFinding] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    engineering_considerations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


def calculate_dynamic_pressure(
    air_density: AerodynamicMeasurement | None,
    velocity: AerodynamicMeasurement | None,
) -> ScreeningCalculation:
    formula = "q = 0.5 * rho * V^2"
    inputs = {key: value for key, value in (
        ("rho", _input("rho", air_density)), ("V", _input("V", velocity)),
    ) if value is not None}
    missing = [label for label, item in (("air density", air_density), ("velocity", velocity)) if item is None]
    if missing:
        return _unavailable("dynamic_pressure", formula, "Pa", inputs, missing)
    assert air_density is not None and velocity is not None
    _validate_unit("Air density", air_density, {"kg/m^3", "kg/m³", "kg/m3"})
    _validate_unit("Velocity", velocity, {"m/s", "m s^-1", "m s-1"})
    _validate_positive("Air density", air_density)
    _validate_positive("Velocity", velocity, allow_zero=True)
    return ScreeningCalculation(
        name="dynamic_pressure", formula=formula, status="calculated", inputs=inputs,
        value=0.5 * air_density.value * velocity.value**2, unit="Pa",
        assumptions=["Inputs are uniform freestream air density and relative flow velocity."],
        limitations=["Dynamic pressure alone is not a lift or drag prediction."],
    )


def calculate_reynolds_number(
    air_density: AerodynamicMeasurement | None,
    velocity: AerodynamicMeasurement | None,
    characteristic_length: AerodynamicMeasurement | None,
    dynamic_viscosity: AerodynamicMeasurement | None,
) -> ScreeningCalculation:
    formula = "Re = rho * V * L / mu"
    inputs = {key: value for key, value in (
        ("rho", _input("rho", air_density)), ("V", _input("V", velocity)),
        ("L", _input("L", characteristic_length)), ("mu", _input("mu", dynamic_viscosity)),
    ) if value is not None}
    missing = [label for label, item in (
        ("air density", air_density), ("velocity", velocity),
        ("characteristic length", characteristic_length), ("dynamic viscosity", dynamic_viscosity),
    ) if item is None]
    if missing:
        return _unavailable("reynolds_number", formula, "dimensionless", inputs, missing)
    assert air_density is not None and velocity is not None
    assert characteristic_length is not None and dynamic_viscosity is not None
    _validate_unit("Air density", air_density, {"kg/m^3", "kg/m³", "kg/m3"})
    _validate_unit("Velocity", velocity, {"m/s", "m s^-1", "m s-1"})
    _validate_unit("Characteristic length", characteristic_length, {"m", "meter", "metre"})
    _validate_unit("Dynamic viscosity", dynamic_viscosity, {"Pa*s", "Pa·s", "Pa s", "kg/(m*s)"})
    _validate_positive("Air density", air_density)
    _validate_positive("Velocity", velocity, allow_zero=True)
    _validate_positive("Characteristic length", characteristic_length)
    _validate_positive("Dynamic viscosity", dynamic_viscosity)
    return ScreeningCalculation(
        name="reynolds_number", formula=formula, status="calculated", inputs=inputs,
        value=(air_density.value * velocity.value * characteristic_length.value) / dynamic_viscosity.value,
        unit="dimensionless",
        assumptions=["Inputs describe the same flow condition and characteristic length."],
        limitations=["Reynolds number does not determine transition, separation, or aerodynamic coefficients by itself."],
    )


def calculate_wing_aspect_ratio(
    span: AerodynamicMeasurement | None,
    reference_area: AerodynamicMeasurement | None,
) -> ScreeningCalculation:
    formula = "AR = b^2 / S"
    inputs = {key: value for key, value in (
        ("b", _input("b", span)), ("S", _input("S", reference_area)),
    ) if value is not None}
    missing = [label for label, item in (("wing span", span), ("wing reference area", reference_area)) if item is None]
    if missing:
        return _unavailable("wing_aspect_ratio", formula, "dimensionless", inputs, missing)
    assert span is not None and reference_area is not None
    _validate_unit("Wing span", span, {"m", "meter", "metre"})
    _validate_unit("Wing reference area", reference_area, {"m^2", "m²", "m2"})
    _validate_positive("Wing span", span)
    _validate_positive("Wing reference area", reference_area)
    return ScreeningCalculation(
        name="wing_aspect_ratio", formula=formula, status="calculated", inputs=inputs,
        value=span.value**2 / reference_area.value, unit="dimensionless",
        assumptions=["Span and area refer to the same wing planform and reference-area convention."],
        limitations=["Aspect ratio alone does not predict lift, drag, or stability."],
    )


_INPUT_ALIASES: dict[str, set[str]] = {
    "air_density": {"airdensity", "density", "rho"},
    "velocity": {"velocity", "airspeed", "flightvelocity", "flowvelocity"},
    "characteristic_length": {
        "characteristiclength", "referencelength", "chord", "chordlength",
        "meanaerodynamicchord", "meanchord",
    },
    "dynamic_viscosity": {"dynamicviscosity", "viscosity", "mu"},
    "wing_span": {"wingspan", "span"},
    "reference_area": {"wingreferencearea", "referencearea", "wingarea", "planformarea", "area"},
}


def _normalized_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _measurement_candidates(task: AgentTaskInput, aliases: set[str]) -> list[AerodynamicMeasurement]:
    candidates: list[AerodynamicMeasurement] = []
    context = task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True)

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                child_path = f"{path}.{key}" if path else key
                if _normalized_key(str(key)) in aliases and isinstance(item, dict) and "value" in item and "unit" in item:
                    candidates.append(AerodynamicMeasurement(
                        value=item["value"],
                        unit=str(item["unit"]),
                        source_reference=str(item.get("source_reference") or item.get("source_text") or child_path),
                    ))
                walk(item, child_path)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(context, "component_context")
    for result in task.prior_results:
        parameters = result.get("numerical_parameters", []) if isinstance(result, dict) else []
        if not isinstance(parameters, list):
            continue
        for parameter in parameters:
            if not isinstance(parameter, dict) or parameter.get("value") is None or parameter.get("unit") is None:
                continue
            name = str(parameter.get("name", ""))
            normalized_name = _normalized_key(name)
            if normalized_name in aliases:
                candidates.append(AerodynamicMeasurement(
                    value=parameter["value"],
                    unit=str(parameter["unit"]),
                    source_reference=str(parameter.get("source_text") or f"requirements.numerical_parameters.{name}"),
                ))
    return candidates


def _resolve_measurement(task: AgentTaskInput, key: str) -> AerodynamicMeasurement | None:
    candidates = _measurement_candidates(task, _INPUT_ALIASES[key])
    if not candidates:
        return None
    first = candidates[0]
    # Ambiguous duplicate inputs are not silently selected.
    if any((item.value, item.unit.strip().casefold()) != (first.value, first.unit.strip().casefold()) for item in candidates[1:]):
        return None
    if len(candidates) == 1:
        return first
    return AerodynamicMeasurement(
        value=first.value, unit=first.unit,
        source_reference="; ".join(dict.fromkeys(item.source_reference for item in candidates)),
    )


class AerodynamicsAgent:
    """Cited aerodynamic guidance plus transparent SI screening calculations."""

    SOLVER_UNAVAILABLE = [
        "CFD or other detailed flow-field predictions",
        "pressure distributions",
        "stall behavior or stall speed prediction",
        "validated lift and drag polars",
    ]

    def __init__(self, llm: LLMProvider, knowledge: KnowledgeClient) -> None:
        self.llm = llm
        self.knowledge = knowledge

    @staticmethod
    def _component_is_wing(task: AgentTaskInput) -> bool:
        identity = task.component_context.component_identity
        label = str(identity) if identity is not None else task.user_request
        return "wing" in label.casefold() or "airfoil" in label.casefold()

    @staticmethod
    def _knowledge_query(task: AgentTaskInput) -> str:
        component = str(task.component_context.component_identity or "aircraft component")
        details = {
            "objective": task.objective,
            "request": task.user_request,
            "component_context": task.component_context.model_dump(
                mode="json", exclude_unset=True, exclude_none=True,
            ),
            "requirements": task.prior_results,
        }
        return (f"{component} aerodynamics: " + json.dumps(
            details, sort_keys=True, ensure_ascii=False, default=str
        ))[:4000]

    @staticmethod
    def _guidance_prompt(task: AgentTaskInput, retrieval: dict[str, Any]) -> str:
        return (
            "Provide concise aerodynamic guidance for this component, grounded in the supplied Knowledge response. "
            "Put claims supported by retrieved passages in evidence_findings and cite only exact citation_ids from "
            "that response. Put any general reasoning in interpretations, never label it retrieved evidence. Do not "
            "invent citation IDs or numerical aerodynamic predictions. Do not report CFD, pressure fields, stall, or "
            "lift/drag polars as results. Identify relevant engineering considerations and missing input information. "
            "The separate screening calculations are deterministic and will be supplied independently. Never "
            "cite a citation_id that is not present in the supplied Knowledge response; when it contains no "
            "citations, evidence_findings must be an empty list. Return only the given schema."
            "\n\nINPUT_DATA_JSON:\n"
            + json.dumps({
                "user_request": task.user_request,
                "objective": task.objective,
                "component_context": task.component_context.model_dump(
                    mode="json", exclude_unset=True, exclude_none=True,
                ),
                "requirements_agent_output": task.prior_results,
                "knowledge_retrieval": retrieval,
            }, sort_keys=True, ensure_ascii=False, default=str)
        )

    @staticmethod
    def _run_calculation(function, *inputs) -> ScreeningCalculation:
        try:
            return function(*inputs)
        except ValueError as exc:
            # Invalid input only blocks calculations that depend on it.
            name = function.__name__.removeprefix("calculate_")
            formula = {
                "dynamic_pressure": "q = 0.5 * rho * V^2",
                "reynolds_number": "Re = rho * V * L / mu",
                "wing_aspect_ratio": "AR = b^2 / S",
            }[name]
            input_names = {
                "dynamic_pressure": ("rho", "V"),
                "reynolds_number": ("rho", "V", "L", "mu"),
                "wing_aspect_ratio": ("b", "S"),
            }[name]
            return ScreeningCalculation(
                name=name, formula=formula, status="unavailable",
                inputs={key: _input(key, item) for key, item in zip(input_names, inputs) if item is not None},
                unit="Pa" if name == "dynamic_pressure" else "dimensionless",
                missing_inputs=[str(exc)], limitations=["Calculation rejected invalid or unsupported input."],
            )

    def assess(self, task: AgentTaskInput) -> AgentResult:
        try:
            response = self.knowledge.query(KnowledgeRequest(
                query=self._knowledge_query(task),
                config={"strategy": "hybrid", "include_context": True},
                limit=5,
                generate_answer=False,
            ))
            retrieval_status = response.retrieval_status
            retrieval = {"retrieval_status": retrieval_status, "response": response.model_dump(mode="json")}
            citations = response.citations
        except KnowledgeServiceError as exc:
            retrieval_status = "failed"
            retrieval = {"retrieval_status": "failed", "error": str(exc), "response": None}
            citations = []

        guidance_data = self.llm.complete_structured(
            self._guidance_prompt(task, retrieval), AerodynamicGuidance.model_json_schema(),
        )
        self._last_provider_provenance = getattr(self.llm, "last_provider_info", None)
        guidance = AerodynamicGuidance.model_validate(guidance_data)
        citation_ids = {item.citation_id for item in citations}
        guidance_issues: list[str] = []
        grounded_findings: list[AerodynamicEvidenceFinding] = []
        for finding in guidance.evidence_findings:
            unknown = set(finding.citation_ids) - citation_ids
            if unknown:
                guidance_issues.append(
                    "Discarded aerodynamic evidence finding citing unknown citation IDs: "
                    + ", ".join(sorted(unknown)) + "."
                )
                continue
            grounded_findings.append(finding)
        guidance.evidence_findings = grounded_findings

        is_wing = self._component_is_wing(task)
        calculations: list[ScreeningCalculation] = []
        if is_wing:
            rho = _resolve_measurement(task, "air_density")
            velocity = _resolve_measurement(task, "velocity")
            length = _resolve_measurement(task, "characteristic_length")
            viscosity = _resolve_measurement(task, "dynamic_viscosity")
            span = _resolve_measurement(task, "wing_span")
            area = _resolve_measurement(task, "reference_area")
            calculations = [
                self._run_calculation(calculate_dynamic_pressure, rho, velocity),
                self._run_calculation(calculate_reynolds_number, rho, velocity, length, viscosity),
                self._run_calculation(calculate_wing_aspect_ratio, span, area),
            ]

        structured_findings: list[AgentFinding] = []
        for item in guidance.evidence_findings:
            structured_findings.append(AgentFinding(
                kind="knowledge_grounded_aerodynamic_finding",
                summary=item.claim,
                # The prose is generated by the agent; citations point to the separate source evidence.
                origin=FindingOrigin.AGENT_INTERPRETATION,
                source_refs=item.citation_ids,
            ))
        for item in guidance.interpretations:
            structured_findings.append(AgentFinding(
                kind="aerodynamic_interpretation", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))

        numerical_results: list[AgentNumericalResult] = []
        findings: list[dict[str, Any]] = []
        for calculation in calculations:
            calculation_data = calculation.model_dump(mode="json")
            kind = "screening_calculation" if calculation.status == "calculated" else "screening_calculation_unavailable"
            findings.append({"kind": kind, "summary": calculation.name, "details": calculation_data})
            structured_findings.append(AgentFinding(
                kind=kind,
                summary=calculation.name,
                origin=FindingOrigin.DETERMINISTIC_CALCULATION,
                source_refs=[
                    value["source_reference"] for value in calculation.inputs.values()
                    if value.get("source_reference")
                ],
                details=calculation_data,
            ))
            if calculation.status == "calculated" and calculation.value is not None:
                source_reference = "; ".join(
                    f"{key} from {value['source_reference']}"
                    for key, value in calculation.inputs.items()
                )
                numerical_results.append(AgentNumericalResult(
                    name=calculation.name,
                    value=f"{calculation.value:.12g}",
                    unit=calculation.unit,
                    origin="deterministic_calculation",
                    source_reference=source_reference,
                ))

        evidence = [EvidenceReference(
            document_id=item.document_id,
            filename=item.filename,
            pages=list(dict.fromkeys([item.page_start, item.page_end])),
            excerpt=item.quote,
            citation_id=item.citation_id,
            origin=FindingOrigin.KNOWLEDGE_SERVICE,
        ) for item in citations]
        evidence.extend(task.evidence)
        assumptions = [
            str(item) for result in task.prior_results if isinstance(result, dict)
            for item in result.get("assumptions", [])
        ]
        assumptions.extend(
            assumption for calculation in calculations for assumption in calculation.assumptions
        )
        requirement_missing: list[str] = []
        for prior_result in task.prior_results:
            if not isinstance(prior_result, dict):
                continue
            requirement_missing.extend(str(item) for item in prior_result.get("missing_information", []))
            requirement_missing.extend(str(item) for item in prior_result.get("ambiguities", []))
            review = prior_result.get("completeness_review")
            if isinstance(review, dict):
                requirement_missing.extend(str(item) for item in review.get("critical_missing_information", []))
                requirement_missing.extend(str(item) for item in review.get("clarification_questions", []))
        missing = list(dict.fromkeys(
            requirement_missing
            + guidance.missing_information
            + [item for calculation in calculations for item in calculation.missing_inputs]
        ))
        unresolved = list(missing)
        if not is_wing:
            unresolved.append("Wing-specific screening calculations were not applied because the component is not identified as a wing.")
        for calculation in calculations:
            if calculation.status == "unavailable":
                unresolved.extend(calculation.missing_inputs)

        return AgentResult(
            task_id=task.task_id,
            agent="aerodynamics",
            status=(
                AgentExecutionStatus.DEGRADED.value
                if retrieval_status == "failed" or guidance_issues
                else AgentExecutionStatus.COMPLETED.value
            ),
            findings=findings,
            structured_findings=structured_findings,
            evidence=evidence,
            numerical_results=numerical_results,
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="wing_aerodynamic_screening" if is_wing else "general_aerodynamic_guidance",
            knowledge_retrieval_status=retrieval_status,
            missing_information=list(dict.fromkeys(missing)),
            unavailable_analyses=list(self.SOLVER_UNAVAILABLE),
            assumptions=list(dict.fromkeys(assumptions)),
            limitations=[
                "Screening calculations use only explicitly supplied SI measurements and do not predict aerodynamic coefficients or forces.",
                "No CFD or aerodynamic solver was executed.",
            ] + guidance_issues,
            unresolved_questions=list(dict.fromkeys(unresolved)),
            recommended_next_action=(
                "Resolve missing measurements and use an appropriate validated aerodynamic solver for detailed predictions."
                if any(item.status == "unavailable" for item in calculations)
                else "Review the cited guidance and screening values; use a validated solver for detailed flow predictions."
            ),
            provider_provenance=self._last_provider_provenance,
        )
