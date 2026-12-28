from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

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


_PROPERTY_UNITS: dict[str, set[str]] = {
    "density": {"kg/m^3", "kg/m³", "kg/m3"},
    "youngs_modulus": {"Pa"},
    "yield_strength": {"Pa"},
    "ultimate_tensile_strength": {"Pa"},
    "minimum_operating_temperature": {"K", "°C", "degC", "C"},
    "maximum_operating_temperature": {"K", "°C", "degC", "C"},
}

_PROPERTY_ALIASES = {
    "density": "density", "massdensity": "density",
    "youngsmodulus": "youngs_modulus", "modulusofelasticity": "youngs_modulus",
    "elasticmodulus": "youngs_modulus",
    "yieldstrength": "yield_strength", "yieldstress": "yield_strength",
    "ultimatetensilestrength": "ultimate_tensile_strength", "uts": "ultimate_tensile_strength",
    "minimumoperatingtemperature": "minimum_operating_temperature",
    "minoperatingtemperature": "minimum_operating_temperature",
    "maximumoperatingtemperature": "maximum_operating_temperature",
    "maxoperatingtemperature": "maximum_operating_temperature",
}


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _citation_supports_property(prop: "MaterialPropertyClaim", quote: str) -> bool:
    if prop.material_name.casefold() not in quote.casefold():
        return False
    property_patterns = {
        "density": r"\bdensit(?:y|ies)\b",
        "youngs_modulus": r"(?:young'?s\s+modulus|modulus\s+of\s+elasticity|elastic\s+modulus)",
        "yield_strength": r"yield\s+(?:strength|stress)",
        "ultimate_tensile_strength": r"(?:ultimate\s+tensile\s+(?:strength|stress)|\bUTS\b)",
        "minimum_operating_temperature": r"(?:minimum|min)\s+operating\s+temperature",
        "maximum_operating_temperature": r"(?:maximum|max)\s+operating\s+temperature",
    }
    if re.search(property_patterns[prop.property_name], quote, flags=re.IGNORECASE) is None:
        return False
    numbers = re.findall(
        r"(?<![A-Za-z])[-+]?(?:\d+(?:,\d{3})*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
        quote,
    )
    try:
        number_found = any(
            math.isclose(float(value.replace(",", "")), prop.value, rel_tol=1e-12, abs_tol=1e-12)
            for value in numbers
        )
    except ValueError:
        number_found = False
    if not number_found:
        return False
    unit_patterns = {
        "density": r"kg\s*/\s*m(?:\s*\^?\s*3|³)",
        "youngs_modulus": r"\bPa\b",
        "yield_strength": r"\bPa\b",
        "ultimate_tensile_strength": r"\bPa\b",
        "minimum_operating_temperature": r"(?:\bK\b|°\s*C|\bdegC\b|\bC\b)",
        "maximum_operating_temperature": r"(?:\bK\b|°\s*C|\bdegC\b|\bC\b)",
    }
    return re.search(unit_patterns[prop.property_name], quote, flags=re.IGNORECASE) is not None


class MaterialPropertyValue(BaseModel):
    material_name: str = Field(min_length=1)
    property_name: str
    value: float
    unit: str = Field(min_length=1)
    source_reference: str = Field(min_length=1)
    origin: Literal["user_information", "knowledge_service", "explicit_assumption"]
    citation_id: str | None = None

    @field_validator("property_name")
    @classmethod
    def supported_property(cls, value: str) -> str:
        normalized = _normalize(value)
        if normalized not in _PROPERTY_ALIASES:
            raise ValueError(f"Unsupported material property: {value!r}.")
        return _PROPERTY_ALIASES[normalized]

    @field_validator("value")
    @classmethod
    def finite_property(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Material property value must be finite.")
        return value

    @model_validator(mode="after")
    def check_source(self) -> "MaterialPropertyValue":
        if self.origin == "knowledge_service" and not self.citation_id:
            raise ValueError("Knowledge-sourced material properties require a citation ID.")
        validate_unit(self.property_name.replace("_", " "), EngineeringMeasurement(
            value=self.value, unit=self.unit, source_reference=self.source_reference,
        ), _PROPERTY_UNITS[self.property_name])
        if self.property_name in {
            "density", "youngs_modulus", "yield_strength", "ultimate_tensile_strength",
        } and self.value <= 0:
            raise ValueError(f"{self.property_name.replace('_', ' ')} must be positive.")
        return self


class MaterialPropertyComparison(BaseModel):
    property_name: str
    comparable: bool
    values: list[MaterialPropertyValue]
    ordered_materials: list[str] = Field(default_factory=list)
    comparison_basis: str


class MaterialEvidenceFinding(BaseModel):
    claim: str
    citation_ids: list[str] = Field(min_length=1)


class MaterialCandidateClaim(BaseModel):
    material_name: str = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)


MaterialPropertyName = Literal[
    "density",
    "youngs_modulus",
    "yield_strength",
    "ultimate_tensile_strength",
    "minimum_operating_temperature",
    "maximum_operating_temperature",
]


class MaterialPropertyClaim(BaseModel):
    material_name: str = Field(min_length=1)
    property_name: MaterialPropertyName
    value: float
    unit: str
    citation_id: str = Field(min_length=1)

    @field_validator("property_name", mode="before")
    @classmethod
    def normalize_property(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = _normalize(value)
            if normalized in _PROPERTY_ALIASES:
                return _PROPERTY_ALIASES[normalized]
        return value

    @field_validator("value")
    @classmethod
    def finite_property(cls, value: float) -> float:
        return MaterialPropertyValue.finite_property(value)


class MaterialGuidance(BaseModel):
    evidence_findings: list[MaterialEvidenceFinding] = Field(default_factory=list)
    material_candidates: list[MaterialCandidateClaim] = Field(default_factory=list)
    material_properties: list[MaterialPropertyClaim] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    manufacturing_considerations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    material_risks: list[str] = Field(default_factory=list)


def _parse_guidance_items(
    model: type[BaseModel], raw: Any, label: str, issues: list[str],
) -> list[Any]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        issues.append(f"Discarded material {label}: the provider response was not a list.")
        return []
    items: list[Any] = []
    for index, entry in enumerate(raw):
        try:
            items.append(model.model_validate(entry))
        except (ValidationError, TypeError, ValueError) as exc:
            issues.append(
                f"Discarded unsupported {label} entry {index + 1}: "
                f"{_short_validation_error(exc)}"
            )
    return items


def _parse_guidance_strings(raw: Any, label: str, issues: list[str]) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        issues.append(f"Discarded material {label}: the provider response was not a list.")
        return []
    values = [str(item) for item in raw if isinstance(item, (str, int, float))]
    if len(values) != len(raw):
        issues.append(f"Discarded non-text material {label} entries.")
    return values


def _short_validation_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors()[:2]:
            location = ".".join(str(item) for item in error.get("loc", ()))
            message = str(error.get("msg", "invalid value"))
            parts.append(f"{location}: {message}" if location else message)
        return "; ".join(parts)
    return str(exc)


def parse_material_guidance(raw: Any) -> tuple[MaterialGuidance, list[str]]:
    """Validate provider output leniently, discarding unsupported entries.

    The live model occasionally emits property names outside the supported set or
    malformed list entries. Those claims are dropped and reported as issues so the
    rest of the assessment still runs instead of failing the whole execution.
    """
    issues: list[str] = []
    data = raw if isinstance(raw, dict) else {}
    if not isinstance(raw, dict):
        issues.append("Discarded material guidance: the provider response was not a JSON object.")
    return MaterialGuidance(
        evidence_findings=_parse_guidance_items(
            MaterialEvidenceFinding, data.get("evidence_findings"), "evidence findings", issues,
        ),
        material_candidates=_parse_guidance_items(
            MaterialCandidateClaim, data.get("material_candidates"), "material candidates", issues,
        ),
        material_properties=_parse_guidance_items(
            MaterialPropertyClaim, data.get("material_properties"), "material properties", issues,
        ),
        interpretations=_parse_guidance_strings(
            data.get("interpretations"), "interpretations", issues,
        ),
        manufacturing_considerations=_parse_guidance_strings(
            data.get("manufacturing_considerations"), "manufacturing considerations", issues,
        ),
        missing_information=_parse_guidance_strings(
            data.get("missing_information"), "missing information", issues,
        ),
        material_risks=_parse_guidance_strings(data.get("material_risks"), "material risks", issues),
    ), issues


def _canonical_value(property_name: str, value: float, unit: str) -> float:
    validate_unit(property_name.replace("_", " "), EngineeringMeasurement(
        value=value, unit=unit, source_reference="comparison",
    ), _PROPERTY_UNITS[property_name])
    normalized_unit = unit.strip().casefold()
    if property_name in {"minimum_operating_temperature", "maximum_operating_temperature"}:
        if normalized_unit in {"°c", "degc", "c"}:
            return value + 273.15
    return value


def compare_material_properties(
    properties: list[MaterialPropertyValue],
) -> list[MaterialPropertyComparison]:
    groups: dict[str, list[MaterialPropertyValue]] = {}
    for item in properties:
        groups.setdefault(item.property_name, []).append(item)
    comparisons: list[MaterialPropertyComparison] = []
    for name, values in groups.items():
        by_material: dict[str, list[MaterialPropertyValue]] = {}
        for item in values:
            by_material.setdefault(item.material_name, []).append(item)
        valid = True
        canonical: dict[str, float] = {}
        try:
            for material, entries in by_material.items():
                canonical_values = {_canonical_value(name, item.value, item.unit) for item in entries}
                if len(canonical_values) != 1:
                    valid = False
                canonical[material] = next(iter(canonical_values))
        except (ValueError, ValidationError):
            valid = False
        comparable = valid and len(by_material) >= 2
        ordered: list[str] = []
        if comparable:
            reverse = name not in {"density", "minimum_operating_temperature"}
            ordered = sorted(canonical, key=lambda material: canonical[material], reverse=reverse)
        comparisons.append(MaterialPropertyComparison(
            property_name=name,
            comparable=comparable,
            values=values,
            ordered_materials=ordered,
            comparison_basis=(
                (
                    "Ascending numeric order; property-specific comparison only, not a material suitability score."
                    if name in {"density", "minimum_operating_temperature"} else
                    "Descending numeric order; property-specific comparison only, not a material suitability score."
                )
                if comparable else
                "Comparison unavailable: at least two materials with unambiguous compatible values are required."
            ),
        ))
    return comparisons


def calculate_component_mass(
    material_name: str,
    density: EngineeringMeasurement | None,
    component_volume: EngineeringMeasurement | None,
) -> ScreeningCalculation:
    formula = "m = rho * V"
    inputs = {key: record for key, record in (
        ("density", input_record(density)), ("volume", input_record(component_volume)),
    ) if record is not None}
    missing = [name for name, item in (("density", density), ("component volume", component_volume)) if item is None]
    if missing:
        return unavailable_calculation(f"component_mass_{_normalize(material_name)}", formula, "kg", inputs, missing)
    assert density is not None and component_volume is not None
    validate_unit("Density", density, _PROPERTY_UNITS["density"])
    validate_unit("Component volume", component_volume, {"m^3", "m³", "m3"})
    validate_positive("Density", density)
    validate_positive("Component volume", component_volume)
    return ScreeningCalculation(
        name=f"component_mass_{_normalize(material_name)}", formula=formula, status="calculated", inputs=inputs,
        value=density.value * component_volume.value, unit="kg",
        assumptions=["The supplied volume represents the complete component made from this material."],
        limitations=["The estimate excludes joints, coatings, fittings, voids, and manufacturing variation unless included in the supplied volume or density."],
    )


def calculate_specific_strength(
    material_name: str,
    strength_property: str,
    strength: EngineeringMeasurement | None,
    density: EngineeringMeasurement | None,
) -> ScreeningCalculation:
    supported_strengths = {"yield_strength", "ultimate_tensile_strength"}
    if strength_property not in supported_strengths:
        raise ValueError("Strength property must be yield_strength or ultimate_tensile_strength.")
    formula = "specific strength = strength / density"
    name = f"specific_strength_{strength_property}_{_normalize(material_name)}"
    inputs = {key: record for key, record in (
        (strength_property, input_record(strength)), ("density", input_record(density)),
    ) if record is not None}
    missing = [label for label, item in ((strength_property, strength), ("density", density)) if item is None]
    if missing:
        return unavailable_calculation(name, formula, "m^2/s^2", inputs, missing)
    assert strength is not None and density is not None
    validate_unit(strength_property.replace("_", " "), strength, {"Pa"})
    validate_unit("Density", density, _PROPERTY_UNITS["density"])
    validate_positive(strength_property.replace("_", " "), strength)
    validate_positive("Density", density)
    return ScreeningCalculation(
        name=name, formula=formula, status="calculated", inputs=inputs,
        value=strength.value / density.value, unit="m^2/s^2",
        assumptions=[f"The strength input is explicitly identified as {strength_property}."],
        limitations=["Specific strength is a material screening ratio, not a component strength or design allowable."],
    )


def _as_measurement(item: MaterialPropertyValue) -> EngineeringMeasurement:
    return EngineeringMeasurement(value=item.value, unit=item.unit, source_reference=item.source_reference)


def _context_properties(task: AgentTaskInput, issues: list[str]) -> list[MaterialPropertyValue]:
    materials = task.component_context.materials
    values: list[MaterialPropertyValue] = []

    def add(material_name: str, property_name: str, raw: Any, path: str) -> None:
        if not isinstance(raw, dict) or raw.get("value") is None or raw.get("unit") is None:
            return
        alias = _PROPERTY_ALIASES.get(_normalize(property_name))
        if alias is None:
            return
        try:
            values.append(MaterialPropertyValue(
                material_name=material_name, property_name=alias, value=raw["value"], unit=str(raw["unit"]),
                source_reference=str(raw.get("source_reference") or raw.get("source_text") or path),
                origin="explicit_assumption" if raw.get("assumed") is True else "user_information",
            ))
        except (ValidationError, TypeError, ValueError) as exc:
            issues.append(f"Invalid material property at {path}: {exc}")

    def walk_candidate(material_name: str, value: Any, path: str) -> None:
        if isinstance(value, dict):
            candidate = str(value.get("name") or value.get("material_name") or material_name)
            props = value.get("properties", value)
            if isinstance(props, dict):
                for key, item in props.items():
                    if _normalize(str(key)) in _PROPERTY_ALIASES:
                        add(candidate, str(key), item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk_candidate(material_name, item, f"{path}[{index}]")

    if isinstance(materials, dict):
        if "name" in materials or "material_name" in materials or "properties" in materials:
            walk_candidate("unspecified material", materials, "component_context.materials")
        else:
            for candidate, value in materials.items():
                walk_candidate(str(candidate), value, f"component_context.materials.{candidate}")
    else:
        walk_candidate("unspecified material", materials, "component_context.materials")

    for prior in task.prior_results:
        if not isinstance(prior, dict):
            continue
        parameters = prior.get("numerical_parameters", [])
        if not isinstance(parameters, list):
            continue
        for index, item in enumerate(parameters):
            if not isinstance(item, dict) or item.get("value") is None or item.get("unit") is None:
                continue
            raw_name = str(item.get("name", ""))
            normalized_name = _normalize(raw_name)
            match = next(
                ((alias, canonical) for alias, canonical in _PROPERTY_ALIASES.items()
                 if normalized_name.endswith(alias)),
                None,
            )
            if match is None:
                continue
            alias, canonical = match
            material_name = str(item.get("material_name") or raw_name[:len(raw_name) - len(alias)].strip(" -_:") or "unspecified material")
            try:
                values.append(MaterialPropertyValue(
                    material_name=material_name, property_name=canonical, value=item["value"],
                    unit=str(item["unit"]),
                    source_reference=str(item.get("source_text") or f"requirements.numerical_parameters[{index}]"),
                    origin="user_information",
                ))
            except (ValidationError, TypeError, ValueError) as exc:
                issues.append(f"Invalid material property from Requirements output ({raw_name}): {exc}")
    return values


def _context_candidate_names(task: AgentTaskInput) -> list[str]:
    materials = task.component_context.materials
    if isinstance(materials, list):
        return list(dict.fromkeys(
            str(item.get("name") or item.get("material_name"))
            if isinstance(item, dict) and (item.get("name") or item.get("material_name"))
            else str(item)
            for item in materials if isinstance(item, (str, dict))
        ))
    if isinstance(materials, dict):
        if materials.get("name") or materials.get("material_name"):
            return [str(materials.get("name") or materials.get("material_name"))]
        candidates = materials.get("candidates")
        if isinstance(candidates, list):
            names = [
                str(item.get("name") or item.get("material_name"))
                if isinstance(item, dict) and (item.get("name") or item.get("material_name"))
                else str(item)
                for item in candidates if isinstance(item, (str, dict))
            ]
            return list(dict.fromkeys(names))
        return [str(name) for name in materials if name not in {"properties", "candidates"}]
    return []


class MaterialsAgent:
    """Cited material guidance, property comparison, and transparent screening."""

    UNAVAILABLE_ANALYSES = [
        "material certification or aircraft-use approval",
        "composite laminate or failure analysis",
        "fatigue, fracture, or durability life prediction",
        "temperature-dependent property simulation",
        "manufacturing process simulation and qualification",
    ]

    def __init__(self, llm: LLMProvider, knowledge: KnowledgeClient) -> None:
        self.llm = llm
        self.knowledge = knowledge

    @staticmethod
    def _query(task: AgentTaskInput) -> str:
        payload = {
            "request": task.user_request,
            "objective": task.objective,
            "component_context": task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True),
            "prior_results": task.prior_results,
        }
        return ("aircraft component material assessment: " + json.dumps(
            payload, sort_keys=True, ensure_ascii=False, default=str
        ))[:4000]

    @staticmethod
    def _prompt(task: AgentTaskInput, retrieval: dict[str, Any]) -> str:
        return (
            "Assess material options using the supplied component requirements and retrieved Knowledge response. "
            "Only use material_candidates, evidence_findings, and material_properties for claims directly supported by retrieved passages; "
            "cite exact citation IDs. Supported property_name values are exactly: density, youngs_modulus, yield_strength, "
            "ultimate_tensile_strength, minimum_operating_temperature, maximum_operating_temperature; omit any other property. "
            "Do not invent values, property definitions, units, candidates, certification, "
            "qualification, or a single best material. Preserve yield strength and ultimate tensile strength as "
            "separate properties. Put generated reasoning in interpretations and manufacturing_considerations, "
            "not retrieved evidence. Identify missing data and risks. Numerical comparisons and screening are "
            "calculated separately from explicit or cited values. Never cite a citation_id that is not present "
            "in the supplied Knowledge response; when it contains no citations, evidence_findings and "
            "material_properties must be empty lists. Return only the given schema.\n\nINPUT_DATA_JSON:\n"
            + json.dumps({
                "request": task.user_request,
                "objective": task.objective,
                "component_context": task.component_context.model_dump(mode="json", exclude_unset=True, exclude_none=True),
                "prior_results": task.prior_results,
                "knowledge_retrieval": retrieval,
            }, sort_keys=True, ensure_ascii=False, default=str)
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

        guidance, guidance_issues = parse_material_guidance(self.llm.complete_structured(
            self._prompt(task, retrieval), MaterialGuidance.model_json_schema(),
        ))
        self._last_provider_provenance = getattr(self.llm, "last_provider_info", None)
        citation_map = {item.citation_id: item for item in citations}
        grounded_findings: list[MaterialEvidenceFinding] = []
        for finding in guidance.evidence_findings:
            unknown = set(finding.citation_ids) - set(citation_map)
            if unknown:
                guidance_issues.append(
                    "Discarded material evidence finding citing unknown citation IDs: "
                    + ", ".join(sorted(unknown)) + "."
                )
                continue
            grounded_findings.append(finding)
        guidance.evidence_findings = grounded_findings
        grounded_candidates: list[MaterialCandidateClaim] = []
        for candidate in guidance.material_candidates:
            unknown = set(candidate.citation_ids) - set(citation_map)
            if unknown:
                guidance_issues.append(
                    f"Discarded material candidate {candidate.material_name!r} citing unknown "
                    "citation IDs: " + ", ".join(sorted(unknown)) + "."
                )
                continue
            if not any(candidate.material_name.casefold() in citation_map[item].quote.casefold()
                       for item in candidate.citation_ids):
                guidance_issues.append(
                    f"Discarded material candidate {candidate.material_name!r}: the cited passage "
                    "does not identify the named material."
                )
                continue
            grounded_candidates.append(candidate)
        guidance.material_candidates = grounded_candidates
        retrieved_properties: list[MaterialPropertyValue] = []
        for prop in guidance.material_properties:
            citation = citation_map.get(prop.citation_id)
            if citation is None:
                guidance_issues.append(
                    f"Discarded material property {prop.material_name!r} {prop.property_name} citing "
                    f"unknown citation {prop.citation_id!r}."
                )
                continue
            if not _citation_supports_property(prop, citation.quote):
                guidance_issues.append(
                    f"Discarded material property {prop.material_name!r} {prop.property_name}: "
                    f"citation {prop.citation_id} does not support the named material, value, and unit."
                )
                continue
            retrieved_properties.append(MaterialPropertyValue(
                material_name=prop.material_name, property_name=prop.property_name, value=prop.value,
                unit=prop.unit,
                source_reference=f"{citation.filename or 'Knowledge source'} p.{citation.page_start}: {citation.quote}",
                origin="knowledge_service", citation_id=prop.citation_id,
            ))

        property_issues: list[str] = []
        properties = _context_properties(task, property_issues) + retrieved_properties
        comparisons = compare_material_properties(properties)
        missing = list(guidance.missing_information) + property_issues
        if not properties:
            missing.append("No explicit or cited material property values were available for comparison.")
        calculations: list[ScreeningCalculation] = []
        geometry = task.component_context.geometry
        volume = None
        if isinstance(geometry, dict):
            for key, raw in geometry.items():
                if _normalize(str(key)) in {"volume", "componentvolume"} and isinstance(raw, dict):
                    if raw.get("value") is not None and raw.get("unit") is not None:
                        try:
                            volume = EngineeringMeasurement(
                                value=raw["value"], unit=str(raw["unit"]),
                                source_reference=str(raw.get("source_reference") or raw.get("source_text") or f"component_context.geometry.{key}"),
                            )
                        except (ValidationError, ValueError, TypeError) as exc:
                            missing.append(f"Invalid component volume: {exc}")
        material_names = list(dict.fromkeys(
            _context_candidate_names(task)
            + [item.material_name for item in properties]
            + [item.material_name for item in guidance.material_candidates]
        ))
        for name in material_names:
            candidate_properties = [item for item in properties if item.material_name == name]
            density = self._unambiguous_measurement([item for item in candidate_properties if item.property_name == "density"])
            calculations.append(self._safe_calculation(calculate_component_mass, name, density, volume))
            for strength_name in ("yield_strength", "ultimate_tensile_strength"):
                strength = self._unambiguous_measurement([item for item in candidate_properties if item.property_name == strength_name])
                if strength is not None or density is not None:
                    calculations.append(self._safe_calculation(
                        calculate_specific_strength, name, strength_name, strength, density,
                    ))

        evidence = [EvidenceReference(
            document_id=item.document_id, filename=item.filename,
            pages=list(dict.fromkeys([item.page_start, item.page_end])), excerpt=item.quote,
            citation_id=item.citation_id, origin=FindingOrigin.KNOWLEDGE_SERVICE,
        ) for item in citations]
        evidence.extend(task.evidence)
        structured: list[AgentFinding] = []
        for item in guidance.material_candidates:
            structured.append(AgentFinding(
                kind="knowledge_grounded_material_candidate", summary=item.material_name,
                origin=FindingOrigin.AGENT_INTERPRETATION, source_refs=item.citation_ids,
            ))
        for item in guidance.evidence_findings:
            structured.append(AgentFinding(
                kind="knowledge_grounded_material_finding", summary=item.claim,
                origin=FindingOrigin.AGENT_INTERPRETATION, source_refs=item.citation_ids,
            ))
        for item in guidance.interpretations:
            structured.append(AgentFinding(
                kind="material_interpretation", summary=item, origin=FindingOrigin.AGENT_INTERPRETATION,
            ))
        for item in guidance.manufacturing_considerations:
            structured.append(AgentFinding(
                kind="material_manufacturing_consideration", summary=item,
                origin=FindingOrigin.AGENT_INTERPRETATION,
            ))

        findings: list[dict[str, Any]] = [{
            "kind": "material_property_comparisons",
            "summary": "Property-by-property material comparisons; no aggregate suitability score.",
            "details": {
                "material_properties": [item.model_dump(mode="json") for item in properties],
                "comparisons": [item.model_dump(mode="json") for item in comparisons],
                "knowledge_supported_candidates": [item.model_dump(mode="json") for item in guidance.material_candidates],
            },
        }]
        numerical_results: list[AgentNumericalResult] = []
        for calc in calculations:
            details = calc.model_dump(mode="json")
            findings.append({
                "kind": "screening_calculation" if calc.status == "calculated" else "screening_calculation_unavailable",
                "summary": calc.name, "details": details,
            })
            structured.append(AgentFinding(
                kind="screening_calculation" if calc.status == "calculated" else "screening_calculation_unavailable",
                summary=calc.name, origin=FindingOrigin.DETERMINISTIC_CALCULATION,
                source_refs=[item["source_reference"] for item in calc.inputs.values()], details=details,
            ))
            if calc.status == "calculated" and calc.value is not None:
                sources = "; ".join(f"{key} from {value['source_reference']}" for key, value in calc.inputs.items())
                numerical_results.append(AgentNumericalResult(
                    name=calc.name, value=f"{calc.value:.12g}", unit=calc.unit,
                    origin="deterministic_calculation", source_reference=sources,
                ))

        candidate_names = list(dict.fromkeys(material_names + [item.material_name for item in retrieved_properties]))
        risks = list(dict.fromkeys(guidance.material_risks))
        missing.extend(
            f"Comparable {comparison.property_name} values are incomplete or use incompatible units."
            for comparison in comparisons if not comparison.comparable
        )
        missing.extend(text for calc in calculations for text in calc.missing_inputs)
        return AgentResult(
            task_id=task.task_id, agent="materials",
            status=(
                AgentExecutionStatus.DEGRADED.value
                if retrieval_status == "failed" or guidance_issues
                else AgentExecutionStatus.COMPLETED.value
            ),
            findings=findings, structured_findings=structured, evidence=evidence,
            numerical_results=numerical_results,
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="component_material_assessment",
            knowledge_retrieval_status=retrieval_status,
            material_candidates=candidate_names,
            material_properties=[item.model_dump(mode="json") for item in properties],
            material_comparisons=[item.model_dump(mode="json") for item in comparisons],
            manufacturing_considerations=guidance.manufacturing_considerations,
            material_risks=risks,
            missing_information=list(dict.fromkeys(missing)),
            unavailable_analyses=list(self.UNAVAILABLE_ANALYSES),
            assumptions=[
                "No typical or handbook material property values are supplied by the agent.",
                "Property ordering is specific to one property and is not an overall material recommendation.",
            ] + [
                f"{item.material_name} {item.property_name} is an explicitly identified assumption from {item.source_reference}."
                for item in properties if item.origin == "explicit_assumption"
            ],
            limitations=[
                "Retrieved properties are source evidence, not design allowables unless the source and property explicitly identify them as such.",
                "No material qualification, certification, composite, fatigue, fracture, or process simulation was performed.",
            ] + guidance_issues,
            unresolved_questions=list(dict.fromkeys(missing + risks)),
            recommended_next_action="Confirm property definitions, allowables, operating environment, and manufacturing route against authoritative project data.",
            provider_provenance=self._last_provider_provenance,
        )

    @staticmethod
    def _unambiguous_measurement(items: list[MaterialPropertyValue]) -> EngineeringMeasurement | None:
        if not items:
            return None
        first = items[0]
        if any((item.value, item.unit.casefold()) != (first.value, first.unit.casefold()) for item in items[1:]):
            return None
        return _as_measurement(first)

    @staticmethod
    def _safe_calculation(function, *args) -> ScreeningCalculation:
        try:
            return function(*args)
        except (ValueError, ValidationError) as exc:
            if function is calculate_component_mass:
                name = f"component_mass_{_normalize(args[0])}"
                formula, unit = "m = rho * V", "kg"
                input_names = ("density", "volume")
                measurements = args[1:]
            else:
                _, strength_name = args[:2]
                name = f"specific_strength_{strength_name}_{_normalize(args[0])}"
                formula, unit = "specific strength = strength / density", "m^2/s^2"
                input_names = (strength_name, "density")
                measurements = args[2:]
            inputs = {
                key: record for key, value in zip(input_names, measurements)
                if (record := input_record(value)) is not None
            }
            return unavailable_calculation(name, formula, unit, inputs, [str(exc)])
