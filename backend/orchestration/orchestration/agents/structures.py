from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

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
    EngineeringMeasurement,
    ScreeningCalculation,
    input_record,
    unavailable_calculation,
    validate_positive,
    validate_unit,
)


class StructuralEvidenceFinding(BaseModel):
    claim: str
    citation_ids: list[str] = Field(min_length=1)


class StructuralGuidance(BaseModel):
    evidence_findings: list[StructuralEvidenceFinding] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    engineering_considerations: list[str] = Field(default_factory=list)
    structural_risks: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


def calculate_normal_stress(
    axial_force: EngineeringMeasurement | None,
    cross_sectional_area: EngineeringMeasurement | None,
) -> ScreeningCalculation:
    formula = "sigma = F / A"
    inputs = {key: record for key, record in (
        ("F", input_record(axial_force)), ("A", input_record(cross_sectional_area)),
    ) if record is not None}
    missing = [name for name, item in (("axial force", axial_force), ("cross-sectional area", cross_sectional_area)) if item is None]
    if missing:
        return unavailable_calculation("normal_stress", formula, "Pa", inputs, missing, failure_mode="axial")
    assert axial_force is not None and cross_sectional_area is not None
    validate_unit("Axial force", axial_force, {"N"})
    validate_unit("Cross-sectional area", cross_sectional_area, {"m^2", "m²", "m2"})
    validate_positive("Cross-sectional area", cross_sectional_area)
    return ScreeningCalculation(
        name="normal_stress", formula=formula, status="calculated", inputs=inputs,
        value=axial_force.value / cross_sectional_area.value, unit="Pa", failure_mode="axial",
        assumptions=["The force is axial and uniformly distributed over the supplied area."],
        limitations=["This average axial stress estimate ignores local concentrations, eccentricity, and load redistribution."],
    )


def calculate_bending_stress(
    bending_moment: EngineeringMeasurement | None,
    outer_fiber_distance: EngineeringMeasurement | None,
    second_moment_of_area: EngineeringMeasurement | None,
) -> ScreeningCalculation:
    formula = "sigma = M * c / I"
    inputs = {key: record for key, record in (
        ("M", input_record(bending_moment)), ("c", input_record(outer_fiber_distance)),
        ("I", input_record(second_moment_of_area)),
    ) if record is not None}
    missing = [name for name, item in (
        ("bending moment", bending_moment), ("outer-fiber distance", outer_fiber_distance),
        ("second moment of area", second_moment_of_area),
    ) if item is None]
    if missing:
        return unavailable_calculation("bending_stress", formula, "Pa", inputs, missing, failure_mode="bending")
    assert bending_moment is not None and outer_fiber_distance is not None and second_moment_of_area is not None
    validate_unit("Bending moment", bending_moment, {"N*m", "N·m", "N m"})
    validate_unit("Outer-fiber distance", outer_fiber_distance, {"m", "meter", "metre"})
    validate_unit("Second moment of area", second_moment_of_area, {"m^4", "m⁴", "m4"})
    validate_positive("Outer-fiber distance", outer_fiber_distance)
    validate_positive("Second moment of area", second_moment_of_area)
    return ScreeningCalculation(
        name="bending_stress", formula=formula, status="calculated", inputs=inputs,
        value=(bending_moment.value * outer_fiber_distance.value) / second_moment_of_area.value,
        unit="Pa", failure_mode="bending",
        assumptions=["Linear-elastic beam bending with a known section inertia and outer-fiber distance."],
        limitations=["This simplified beam formula does not resolve local, composite, anisotropic, or three-dimensional stress fields."],
    )


def calculate_average_shear_stress(
    shear_force: EngineeringMeasurement | None,
    shear_area: EngineeringMeasurement | None,
) -> ScreeningCalculation:
    formula = "tau = V / A"
    inputs = {key: record for key, record in (
        ("V", input_record(shear_force)), ("A", input_record(shear_area)),
    ) if record is not None}
    missing = [name for name, item in (("shear force", shear_force), ("shear area", shear_area)) if item is None]
    if missing:
        return unavailable_calculation("average_shear_stress", formula, "Pa", inputs, missing, failure_mode="shear")
    assert shear_force is not None and shear_area is not None
    validate_unit("Shear force", shear_force, {"N"})
    validate_unit("Shear area", shear_area, {"m^2", "m²", "m2"})
    validate_positive("Shear area", shear_area)
    return ScreeningCalculation(
        name="average_shear_stress", formula=formula, status="calculated", inputs=inputs,
        value=shear_force.value / shear_area.value, unit="Pa", failure_mode="shear",
        assumptions=["Shear stress is approximated as uniform over the supplied effective shear area."],
        limitations=["The estimate does not provide a shear-stress distribution or account for section-specific shear flow."],
    )


def calculate_factor_of_safety(
    allowable_strength: EngineeringMeasurement | None,
    applied_stress: EngineeringMeasurement | None,
) -> ScreeningCalculation:
    formula = "FoS = allowable strength / applied stress"
    inputs = {key: record for key, record in (
        ("allowable_strength", input_record(allowable_strength)),
        ("applied_stress", input_record(applied_stress)),
    ) if record is not None}
    missing = [name for name, item in (
        ("allowable strength", allowable_strength), ("applied stress", applied_stress),
    ) if item is None]
    if missing:
        return unavailable_calculation("factor_of_safety", formula, "dimensionless", inputs, missing)
    assert allowable_strength is not None and applied_stress is not None
    validate_unit("Allowable strength", allowable_strength, {"Pa"})
    validate_unit("Applied stress", applied_stress, {"Pa"})
    validate_positive("Allowable strength", allowable_strength)
    validate_positive("Applied stress", applied_stress)
    allowable_mode = (allowable_strength.failure_mode or "").casefold().strip()
    applied_mode = (applied_stress.failure_mode or "").casefold().strip()
    if not allowable_mode or not applied_mode or allowable_mode != applied_mode:
        raise ValueError("Allowable strength and applied stress must have the same explicit failure mode.")
    if allowable_mode not in {"axial", "bending", "shear"}:
        raise ValueError("Failure mode must be axial, bending, or shear.")
    return ScreeningCalculation(
        name="factor_of_safety", formula=formula, status="calculated", inputs=inputs,
        value=allowable_strength.value / applied_stress.value, unit="dimensionless",
        failure_mode=allowable_mode,
        assumptions=["Allowable strength and applied stress use the same explicitly identified failure mode."],
        limitations=["This ratio is a screening value, not a validated structural safety assessment."],
    )


_ALIASES = {
    "axial_force": {"axialforce", "axialload", "normalforce", "force"},
    "cross_sectional_area": {"crosssectionalarea", "axialarea", "area"},
    "bending_moment": {"bendingmoment", "rootbendingmoment"},
    "outer_fiber_distance": {"outerfiberdistance", "distancefromneutralaxis", "extremefiberdistance"},
    "second_moment_of_area": {"secondmomentofarea", "areamomentofinertia", "sectioninertia"},
    "shear_force": {"shearforce", "shearload", "verticalshear"},
    "shear_area": {"sheararea", "webarea"},
    "allowable_strength": {
        "allowablestrength", "axialallowablestrength", "bendingallowablestrength", "shearallowablestrength",
    },
    "applied_stress": {"appliedstress", "axialstress", "bendingstress", "shearstress"},
}


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _measurement_candidates(
    task: AgentTaskInput,
    input_name: str,
    input_issues: list[str] | None = None,
) -> list[EngineeringMeasurement]:
    aliases = _ALIASES[input_name]
    found: list[EngineeringMeasurement] = []
    context = task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True)

    def add(raw: dict[str, Any], path: str) -> None:
        if raw.get("value") is None or raw.get("unit") is None:
            return
        try:
            found.append(EngineeringMeasurement(
                value=raw["value"], unit=str(raw["unit"]),
                source_reference=str(raw.get("source_reference") or raw.get("source_text") or path),
                failure_mode=raw.get("failure_mode") or raw.get("mode"),
            ))
        except (ValidationError, TypeError, ValueError) as exc:
            if input_issues is not None:
                input_issues.append(f"Invalid {input_name} input at {path}: {exc}")

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{path}.{key}" if path else str(key)
                if _normalize(str(key)) in aliases and isinstance(item, dict):
                    add(item, child)
                walk(item, child)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(context, "component_context")
    for result in task.prior_results:
        if not isinstance(result, dict):
            continue
        for collection_name in ("numerical_parameters", "numerical_results"):
            values = result.get(collection_name, [])
            if not isinstance(values, list):
                continue
            for item in values:
                if not isinstance(item, dict):
                    continue
                name = _normalize(str(item.get("name", "")))
                if name in aliases:
                    add(item, f"prior_results.{collection_name}.{item.get('name', '')}")
    return found


def _resolve(
    task: AgentTaskInput,
    input_name: str,
    input_issues: list[str] | None = None,
) -> EngineeringMeasurement | None:
    issue_count = len(input_issues) if input_issues is not None else 0
    candidates = _measurement_candidates(task, input_name, input_issues)
    if input_issues is not None and len(input_issues) > issue_count:
        return None
    if not candidates:
        return None
    first = candidates[0]
    if any(
        (item.value, item.unit.strip().casefold(), (item.failure_mode or "").casefold())
        != (first.value, first.unit.strip().casefold(), (first.failure_mode or "").casefold())
        for item in candidates[1:]
    ):
        return None
    return EngineeringMeasurement(
        value=first.value,
        unit=first.unit,
        source_reference="; ".join(dict.fromkeys(item.source_reference for item in candidates)),
        failure_mode=first.failure_mode,
    )


class StructuresAgent:
    """Cited structural guidance and deterministic screening calculations."""

    SOLVER_UNAVAILABLE = [
        "FEA/FEM stress distributions",
        "complex deformation and displacement fields",
        "buckling analysis",
        "fatigue and fracture analysis",
        "nonlinear structural behavior",
        "detailed failure prediction",
        "validated structural safety assessment",
    ]

    def __init__(self, llm: LLMProvider, knowledge: KnowledgeClient) -> None:
        self.llm = llm
        self.knowledge = knowledge

    @staticmethod
    def _is_wing(task: AgentTaskInput) -> bool:
        label = str(task.component_context.component_identity or task.user_request)
        return "wing" in label.casefold()

    @staticmethod
    def _query(task: AgentTaskInput) -> str:
        component = str(task.component_context.component_identity or "aircraft component")
        payload = {
            "objective": task.objective,
            "request": task.user_request,
            "component_context": task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True),
            "prior_results": task.prior_results,
        }
        return (f"{component} structural assessment: " + json.dumps(
            payload, sort_keys=True, ensure_ascii=False, default=str
        ))[:4000]

    @staticmethod
    def _prompt(task: AgentTaskInput, retrieval: dict[str, Any]) -> str:
        return (
            "Provide preliminary structural engineering guidance for the supplied component and inputs. "
            "Only put source-supported claims in evidence_findings and cite exact citation_ids in the supplied "
            "Knowledge response. Put generated reasoning in interpretations, not retrieved evidence. Do not invent "
            "loads, load cases, material properties, allowable strengths, stress, deformation, or safety conclusions. "
            "Discuss applicable boundary conditions and identify missing inputs, risks, and relevant methods only "
            "when supported by citations. Do not claim to run FEA/FEM or predict detailed stress/displacement fields, "
            "buckling, fatigue, fracture, nonlinear behavior, or validated safety. Deterministic screening values "
            "are calculated separately. Never cite a citation_id that is not present in the supplied "
            "Knowledge response; when it contains no citations, evidence_findings must be an empty list. "
            "Return only the given schema.\n\nINPUT_DATA_JSON:\n"
            + json.dumps({
                "request": task.user_request,
                "objective": task.objective,
                "component_context": task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True),
                "requirements_and_prior_results": task.prior_results,
                "knowledge_retrieval": retrieval,
            }, sort_keys=True, ensure_ascii=False, default=str)
        )

    @staticmethod
    def _safe_calc(function, *inputs, **kwargs) -> ScreeningCalculation:
        try:
            return function(*inputs, **kwargs)
        except ValueError as exc:
            name = function.__name__.removeprefix("calculate_")
            definitions = {
                "normal_stress": ("sigma = F / A", "Pa", ("F", "A"), "axial"),
                "bending_stress": ("sigma = M * c / I", "Pa", ("M", "c", "I"), "bending"),
                "average_shear_stress": ("tau = V / A", "Pa", ("V", "A"), "shear"),
                "factor_of_safety": ("FoS = allowable strength / applied stress", "dimensionless", ("allowable_strength", "applied_stress"), None),
            }
            formula, unit, input_names, mode = definitions[name]
            if name == "factor_of_safety":
                values = [kwargs.get("allowable_strength"), kwargs.get("applied_stress")]
            else:
                values = list(inputs)
            return unavailable_calculation(
                name, formula, unit,
                {key: input_record(value) for key, value in zip(input_names, values) if value is not None},
                [str(exc)], failure_mode=mode,
            )

    def assess(self, task: AgentTaskInput) -> AgentResult:
        try:
            response = self.knowledge.query(KnowledgeRequest(
                query=self._query(task), config={"strategy": "hybrid", "include_context": True},
                limit=5, generate_answer=False,
            ))
            retrieval_status = response.retrieval_status
            retrieval = {"retrieval_status": retrieval_status, "response": response.model_dump(mode="json")}
            citations = response.citations
        except KnowledgeServiceError as exc:
            retrieval_status = "failed"
            retrieval = {"retrieval_status": "failed", "error": str(exc), "response": None}
            citations = []

        guidance = StructuralGuidance.model_validate(self.llm.complete_structured(
            self._prompt(task, retrieval), StructuralGuidance.model_json_schema(),
        ))
        self._last_provider_provenance = getattr(self.llm, "last_provider_info", None)
        valid_citations = {item.citation_id for item in citations}
        guidance_issues: list[str] = []
        grounded_findings: list[StructuralEvidenceFinding] = []
        for finding in guidance.evidence_findings:
            unknown = set(finding.citation_ids) - valid_citations
            if unknown:
                guidance_issues.append(
                    "Discarded structural evidence finding citing unknown citation IDs: "
                    + ", ".join(sorted(unknown)) + "."
                )
                continue
            grounded_findings.append(finding)
        guidance.evidence_findings = grounded_findings

        is_wing = self._is_wing(task)
        calculations: list[ScreeningCalculation] = []
        input_issues: list[str] = []
        if is_wing:
            resolve = lambda name: _resolve(task, name, input_issues)
            axial = self._safe_calc(calculate_normal_stress,
                resolve("axial_force"), resolve("cross_sectional_area"))
            bending = self._safe_calc(calculate_bending_stress,
                resolve("bending_moment"), resolve("outer_fiber_distance"),
                resolve("second_moment_of_area"))
            shear_area_candidates = _measurement_candidates(task, "shear_area", input_issues)
            shear_area = (
                resolve("shear_area") if shear_area_candidates
                else resolve("cross_sectional_area")
            )
            shear = self._safe_calc(calculate_average_shear_stress,
                resolve("shear_force"), shear_area)
            calculations.extend([axial, bending, shear])
            stress_results = (axial, bending, shear)
            for stress in stress_results:
                if not stress.failure_mode:
                    continue
                allowables = [
                    item for item in _measurement_candidates(task, "allowable_strength", input_issues)
                    if (item.failure_mode or "").casefold().strip() == stress.failure_mode
                ]
                if not allowables:
                    calculations.append(unavailable_calculation(
                        f"factor_of_safety_{stress.failure_mode}",
                        "FoS = allowable strength / applied stress", "dimensionless",
                        ({"applied_stress": {
                            "value": abs(stress.value), "unit": stress.unit,
                            "source_reference": f"screening calculation {stress.name}",
                            "failure_mode": stress.failure_mode,
                        }} if stress.status == "calculated" and stress.value is not None else {}),
                        [
                            f"applied stress unavailable: {', '.join(stress.missing_inputs)}"
                            if stress.status == "unavailable" else
                            f"allowable strength for {stress.failure_mode} failure mode"
                        ],
                        failure_mode=stress.failure_mode,
                    ))
                    continue
                allowable = self._resolve_allowable(allowables)
                if stress.status != "calculated" or stress.value is None:
                    calculations.append(unavailable_calculation(
                        f"factor_of_safety_{stress.failure_mode}",
                        "FoS = allowable strength / applied stress", "dimensionless",
                        {"allowable_strength": input_record(allowable)} if allowable is not None else {},
                        [f"applied stress unavailable: {', '.join(stress.missing_inputs)}"],
                        failure_mode=stress.failure_mode,
                    ))
                    continue
                applied = EngineeringMeasurement(
                    value=abs(stress.value), unit=stress.unit,
                    source_reference=(
                        f"screening calculation {stress.name} using "
                        + "; ".join(value["source_reference"] for value in stress.inputs.values())
                    ),
                    failure_mode=stress.failure_mode,
                )
                result = self._safe_calc(
                    calculate_factor_of_safety,
                    allowable_strength=allowable,
                    applied_stress=applied,
                )
                result.name = f"factor_of_safety_{stress.failure_mode}"
                calculations.append(result)

        structured: list[AgentFinding] = []
        for item in guidance.evidence_findings:
            structured.append(AgentFinding(
                kind="knowledge_grounded_structural_finding", summary=item.claim,
                origin=FindingOrigin.AGENT_INTERPRETATION, source_refs=item.citation_ids,
            ))
        for item in guidance.interpretations:
            structured.append(AgentFinding(
                kind="structural_interpretation", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))
        for item in guidance.engineering_considerations:
            structured.append(AgentFinding(
                kind="structural_engineering_consideration", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))
        for item in guidance.structural_risks:
            structured.append(AgentFinding(
                kind="structural_risk", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))

        findings: list[dict[str, Any]] = []
        numerical_results: list[AgentNumericalResult] = []
        for calculation in calculations:
            details = calculation.model_dump(mode="json")
            kind = "screening_calculation" if calculation.status == "calculated" else "screening_calculation_unavailable"
            findings.append({"kind": kind, "summary": calculation.name, "details": details})
            structured.append(AgentFinding(
                kind=kind, summary=calculation.name,
                origin=FindingOrigin.DETERMINISTIC_CALCULATION,
                source_refs=[
                    value["source_reference"] for value in calculation.inputs.values()
                    if value.get("source_reference")
                ],
                details=details,
            ))
            if calculation.status == "calculated" and calculation.value is not None:
                sources = "; ".join(
                    f"{name} from {value['source_reference']}"
                    for name, value in calculation.inputs.items()
                )
                numerical_results.append(AgentNumericalResult(
                    name=calculation.name, value=f"{calculation.value:.12g}", unit=calculation.unit,
                    origin="deterministic_calculation",
                    source_reference=sources + (f"; failure mode {calculation.failure_mode}" if calculation.failure_mode else ""),
                ))

        evidence = [EvidenceReference(
            document_id=item.document_id, filename=item.filename,
            pages=list(dict.fromkeys([item.page_start, item.page_end])), excerpt=item.quote,
            citation_id=item.citation_id, origin=FindingOrigin.KNOWLEDGE_SERVICE,
        ) for item in citations]
        evidence.extend(task.evidence)
        assumptions = [
            str(item) for prior in task.prior_results if isinstance(prior, dict)
            for item in prior.get("assumptions", [])
        ]
        assumptions.extend(
            item for calculation in calculations for item in calculation.assumptions
        )
        missing = list(dict.fromkeys(
            [str(item) for prior in task.prior_results if isinstance(prior, dict)
             for item in prior.get("missing_information", []) + prior.get("ambiguities", [])]
            + [
                str(item)
                for prior in task.prior_results if isinstance(prior, dict)
                and isinstance(prior.get("completeness_review"), dict)
                for item in (
                    prior["completeness_review"].get("critical_missing_information", [])
                    + prior["completeness_review"].get("clarification_questions", [])
                )
            ]
            + guidance.missing_information
            + [item for calculation in calculations for item in calculation.missing_inputs]
            + input_issues
        ))
        unresolved = list(missing)
        if not is_wing:
            unresolved.append("Wing-specific screening calculations were not applied because the component is not identified as a wing.")
        risks = list(dict.fromkeys(guidance.structural_risks))
        return AgentResult(
            task_id=task.task_id, agent="structures",
            status=(
                AgentExecutionStatus.DEGRADED.value
                if retrieval_status == "failed" or guidance_issues
                else AgentExecutionStatus.COMPLETED.value
            ),
            findings=findings, structured_findings=structured, evidence=evidence,
            numerical_results=numerical_results,
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="wing_structural_screening" if is_wing else "general_structural_guidance",
            knowledge_retrieval_status=retrieval_status,
            missing_information=list(dict.fromkeys(missing)), structural_risks=risks,
            unavailable_analyses=list(self.SOLVER_UNAVAILABLE),
            assumptions=list(dict.fromkeys(assumptions)),
            limitations=[
                "The formulas are simplified screening estimates and do not replace structural analysis.",
                "No FEA/FEM solver was executed; LLM-generated guidance is not a validated safety conclusion.",
            ] + guidance_issues,
            unresolved_questions=list(dict.fromkeys(unresolved + risks)),
            recommended_next_action="Confirm load cases, boundary conditions, and material allowables; use a verified FEA tool for detailed structural assessment.",
            provider_provenance=self._last_provider_provenance,
        )

    @staticmethod
    def _resolve_allowable(candidates: list[EngineeringMeasurement]) -> EngineeringMeasurement | None:
        if not candidates:
            return None
        first = candidates[0]
        if any((item.value, item.unit.casefold()) != (first.value, first.unit.casefold()) for item in candidates[1:]):
            return None
        return EngineeringMeasurement(
            value=first.value, unit=first.unit, failure_mode=first.failure_mode,
            source_reference="; ".join(dict.fromkeys(item.source_reference for item in candidates)),
        )
