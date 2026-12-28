"""Conversational requirements assistant with deterministic validation.

The language model only interprets the conversation and proposes structured
field updates. This module deterministically merges those updates into the
canonical requirements JSON, records field provenance, validates units/ranges/
consistency, and builds the approval summary. It never fabricates an assistant
reply or performs engineering validation.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from ..geometry.spec import COMPONENT_TYPE_TO_GEOMETRY_KIND
from ..llm.providers import LLMProvider


DesignMode = Literal["strict", "creative"]
Provenance = Literal["user_provided", "ai_proposed", "assumed", "derived", "missing"]
ValidationStatus = Literal["validated", "invalid", "unvalidated"]

FieldKey = Literal[
    "component_type",
    "design_objective",
    "dimensions.length",
    "dimensions.width",
    "dimensions.thickness",
    "dimensions.span",
    "dimensions.height",
    "dimensions.flange_width",
    "dimensions.web_thickness",
    "dimensions.flange_thickness",
    "operating_conditions",
    "material_preference",
    "applied_load",
    "max_allowable_stress",
    "max_weight",
    "performance_requirements",
    "manufacturing_constraints",
    "other_constraints",
]

SUPPORTED_COMPONENT_TYPES: tuple[str, ...] = (
    "Wing rib",
    "Spar beam",
    "Fuselage frame",
    "Engine mount",
    "Landing gear bracket",
    "Control surface hinge",
    "Bulkhead",
)

FIELD_KEYS: tuple[str, ...] = (
    "component_type",
    "design_objective",
    "dimensions.length",
    "dimensions.width",
    "dimensions.thickness",
    "dimensions.span",
    "dimensions.height",
    "dimensions.flange_width",
    "dimensions.web_thickness",
    "dimensions.flange_thickness",
    "operating_conditions",
    "material_preference",
    "applied_load",
    "max_allowable_stress",
    "max_weight",
    "performance_requirements",
    "manufacturing_constraints",
    "other_constraints",
)

CRITICAL_FIELDS: tuple[str, ...] = (
    "component_type",
    "design_objective",
    "dimensions.length",
    "dimensions.width",
    "operating_conditions",
    "material_preference",
    "applied_load",
    "max_allowable_stress",
)

OPTIONAL_FIELDS: tuple[str, ...] = tuple(
    key for key in FIELD_KEYS if key not in CRITICAL_FIELDS
)

FIELD_LABELS: dict[str, str] = {
    "component_type": "Component type",
    "design_objective": "Design objective",
    "dimensions.length": "Envelope length",
    "dimensions.width": "Envelope width",
    "dimensions.thickness": "Envelope thickness",
    "dimensions.span": "Envelope span",
    "dimensions.height": "Section height",
    "dimensions.flange_width": "Flange width",
    "dimensions.web_thickness": "Web thickness",
    "dimensions.flange_thickness": "Flange thickness",
    "operating_conditions": "Operating conditions",
    "material_preference": "Material preference",
    "applied_load": "Applied load",
    "max_allowable_stress": "Maximum allowable stress",
    "max_weight": "Maximum weight",
    "performance_requirements": "Performance requirements",
    "manufacturing_constraints": "Manufacturing constraints",
    "other_constraints": "Other constraints",
}

NUMERIC_FIELDS: dict[str, dict[str, Any]] = {
    "dimensions.length": {"label": "Envelope length", "unit": "mm", "max": 100_000.0},
    "dimensions.width": {"label": "Envelope width", "unit": "mm", "max": 100_000.0},
    "dimensions.thickness": {"label": "Envelope thickness", "unit": "mm", "max": 100_000.0},
    "dimensions.span": {"label": "Envelope span", "unit": "mm", "max": 100_000.0},
    "dimensions.height": {"label": "Section height", "unit": "mm", "max": 100_000.0},
    "dimensions.flange_width": {"label": "Flange width", "unit": "mm", "max": 100_000.0},
    "dimensions.web_thickness": {"label": "Web thickness", "unit": "mm", "max": 100_000.0},
    "dimensions.flange_thickness": {"label": "Flange thickness", "unit": "mm", "max": 100_000.0},
    "applied_load": {"label": "Applied load", "unit": "kN", "max": 1_000_000.0},
    "max_allowable_stress": {"label": "Maximum allowable stress", "unit": "MPa", "max": 1_000_000.0},
    "max_weight": {"label": "Maximum weight", "unit": "kg", "max": 1_000_000.0},
}

CLARIFICATION_TEMPLATES: dict[str, str] = {
    "component_type": (
        "Which aircraft component are we designing? Supported types: "
        + ", ".join(SUPPORTED_COMPONENT_TYPES)
        + "."
    ),
    "design_objective": "What is the primary design objective for this component?",
    "dimensions.length": "What is the required envelope length in millimetres (mm)?",
    "dimensions.width": "What is the required envelope width or chord in millimetres (mm)?",
    "operating_conditions": (
        "What operating conditions should the design satisfy (flight regime, "
        "load factor, temperature environment)?"
    ),
    "material_preference": (
        "Is there a preferred material, or should material selection be left to "
        "the Materials Agent?"
    ),
    "applied_load": "What maximum applied load must the component carry, in kilonewtons (kN)?",
    "max_allowable_stress": "What is the maximum allowable stress in megapascals (MPa)?",
}

_SCALAR_ATTRS: dict[str, str] = {
    "component_type": "component_type",
    "design_objective": "design_objective",
    "operating_conditions": "operating_conditions",
    "material_preference": "material_preference",
    "applied_load": "applied_load_kn",
    "max_allowable_stress": "max_allowable_stress_mpa",
    "max_weight": "max_weight_kg",
    "performance_requirements": "performance_requirements",
    "manufacturing_constraints": "manufacturing_constraints",
    "other_constraints": "other_constraints",
}

_DIM_ATTRS: dict[str, str] = {
    "dimensions.length": "length_mm",
    "dimensions.width": "width_mm",
    "dimensions.thickness": "thickness_mm",
    "dimensions.span": "span_mm",
    "dimensions.height": "height_mm",
    "dimensions.flange_width": "flange_width_mm",
    "dimensions.web_thickness": "web_thickness_mm",
    "dimensions.flange_thickness": "flange_thickness_mm",
}

_CLEAR_HINT_RE = re.compile(
    r"(remove|clear|delete|drop|unset|forget|no longer|don't need|do not need|without)",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(
    r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
)
_NUMERIC_VALUE_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z%°]*)\s*$"
)


# ---------------------------------------------------------------------------
# Schema models
# ---------------------------------------------------------------------------


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class DimensionsSpecification(BaseModel):
    length_mm: float | None = Field(default=None, allow_inf_nan=False)
    width_mm: float | None = Field(default=None, allow_inf_nan=False)
    thickness_mm: float | None = Field(default=None, allow_inf_nan=False)
    span_mm: float | None = Field(default=None, allow_inf_nan=False)
    height_mm: float | None = Field(default=None, allow_inf_nan=False)
    flange_width_mm: float | None = Field(default=None, allow_inf_nan=False)
    web_thickness_mm: float | None = Field(default=None, allow_inf_nan=False)
    flange_thickness_mm: float | None = Field(default=None, allow_inf_nan=False)


class CanonicalRequirements(BaseModel):
    component_type: str | None = Field(default=None, max_length=200)
    design_objective: str | None = Field(default=None, max_length=4000)
    dimensions: DimensionsSpecification = Field(default_factory=DimensionsSpecification)
    operating_conditions: str | None = Field(default=None, max_length=4000)
    material_preference: str | None = Field(default=None, max_length=200)
    applied_load_kn: float | None = Field(default=None, allow_inf_nan=False)
    max_allowable_stress_mpa: float | None = Field(default=None, allow_inf_nan=False)
    max_weight_kg: float | None = Field(default=None, allow_inf_nan=False)
    performance_requirements: str | None = Field(default=None, max_length=4000)
    manufacturing_constraints: str | None = Field(default=None, max_length=4000)
    other_constraints: str | None = Field(default=None, max_length=4000)

    @field_validator(
        "component_type",
        "design_objective",
        "operating_conditions",
        "material_preference",
        "performance_requirements",
        "manufacturing_constraints",
        "other_constraints",
        mode="before",
    )
    @classmethod
    def _clean_text(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value


class FieldState(BaseModel):
    provenance: Provenance = "missing"
    validation: ValidationStatus = "unvalidated"
    note: str | None = Field(default=None, max_length=1000)


class RequirementsImage(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    mime_type: Literal["image/jpeg", "image/png", "image/webp"]
    data_base64: str = Field(min_length=8, max_length=1_500_000)

    @field_validator("data_base64")
    @classmethod
    def _validate_image_data(cls, value: str) -> str:
        try:
            decoded = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Image data must be valid base64.") from exc
        if not decoded or len(decoded) > 1_000_000:
            raise ValueError("Each attached image must contain between 1 byte and 1 MB of image data.")
        return value


class RequirementsChatRequest(BaseModel):
    mode: DesignMode = "strict"
    conversation: list[ConversationTurn] = Field(min_length=1, max_length=80)
    specification: CanonicalRequirements = Field(default_factory=CanonicalRequirements)
    field_states: dict[str, FieldState] = Field(default_factory=dict)
    project_name: str | None = Field(default=None, max_length=200)
    images: list[RequirementsImage] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def _require_user_turn(self) -> "RequirementsChatRequest":
        if not any(turn.role == "user" for turn in self.conversation):
            raise ValueError("Conversation must contain at least one user message.")
        if self.conversation[-1].role != "user":
            raise ValueError("The latest conversation message must be from the user.")
        return self


class RequirementsValidateRequest(BaseModel):
    mode: DesignMode = "strict"
    specification: CanonicalRequirements = Field(default_factory=CanonicalRequirements)
    field_states: dict[str, FieldState] = Field(default_factory=dict)
    project_name: str | None = Field(default=None, max_length=200)


class RequirementsSnapshot(BaseModel):
    """Canonical requirements version captured at the moment of approval."""

    mode: DesignMode = "strict"
    specification: CanonicalRequirements = Field(default_factory=CanonicalRequirements)
    field_states: dict[str, FieldState] = Field(default_factory=dict)


class ApprovalVersionMismatchError(ValueError):
    """The submitted requirements no longer match the approved spec version."""


class RequirementsNotReadyError(ValueError):
    """The approved requirements snapshot is missing required information or invalid."""

    def __init__(self, message: str, issues: list[str] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or []


class LLMFieldUpdate(BaseModel):
    field: FieldKey = Field(description="Canonical requirements field key being updated.")
    action: Literal["set", "clear"] = Field(
        description=(
            "Use 'set' to record or update a value. Use 'clear' only when the user "
            "explicitly asks to remove an existing value."
        )
    )
    value: str = Field(
        max_length=2000,
        description=(
            "Plain text value copied from the user's statement. For numeric fields return "
            "only the number in the required unit (for example '150' for length in mm). "
            "Leave empty only for a clear action."
        ),
    )
    origin: Literal["user_explicit", "ai_proposed", "assumption"] = Field(
        description=(
            "'user_explicit' when the user stated the value, 'ai_proposed' for a labelled "
            "creative-mode suggestion, or 'assumption' for a labelled creative-mode assumption."
        )
    )
    reasoning: str = Field(default="", max_length=1000)
    source_quote: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _require_value_for_set(self) -> "LLMFieldUpdate":
        if self.action == "set" and not self.value.strip():
            raise ValueError("A 'set' field update requires a non-empty value.")
        return self


class LLMClarificationQuestion(BaseModel):
    field: str = Field(default="", max_length=100)
    question: str = Field(min_length=1, max_length=500)
    priority: int = Field(default=3, ge=1, le=5)


class LLMConflict(BaseModel):
    field: str = Field(default="", max_length=100)
    message: str = Field(min_length=1, max_length=500)


class RequirementsAssistantTurn(BaseModel):
    """Schema-constrained response expected from the configured LLM provider."""

    assistant_message: str = Field(
        min_length=1,
        max_length=4000,
        description=(
            "Natural reply to the user. Do not re-ask for information already present "
            "in the current specification. In creative mode clearly label proposals and "
            "assumptions. Never claim a value was recorded unless it is in updates."
        ),
    )
    updates: list[LLMFieldUpdate] = Field(
        max_length=24,
        description="Field updates extracted from the latest user turn.",
    )
    clarification_questions: list[LLMClarificationQuestion] = Field(
        max_length=8,
        description="Prioritised questions for missing information only.",
    )
    conflicts: list[LLMConflict] = Field(
        max_length=8,
        description="Unresolved contradictions or conflicts with existing values.",
    )


class ValidationIssue(BaseModel):
    field: str | None = None
    code: str
    message: str
    severity: Literal["error", "warning"] = "error"


class Conflict(BaseModel):
    field: str | None = None
    message: str
    current_value: str | None = None
    proposed_value: str | None = None
    source: Literal["assistant", "validation", "user"] = "assistant"


class ClarificationQuestion(BaseModel):
    field: str | None = None
    question: str
    priority: int = 3


class AppliedUpdate(BaseModel):
    field: str
    value: Any = None
    provenance: Provenance
    action: Literal["set", "clear"] = "set"


class ApprovalSummary(BaseModel):
    component_type: str | None = None
    design_objective: str | None = None
    dimensions: DimensionsSpecification
    dimensions_text: str
    operating_conditions: str | None = None
    material_preference: str | None = None
    applied_load_kn: float | None = None
    max_allowable_stress_mpa: float | None = None
    max_weight_kg: float | None = None
    performance_requirements: str | None = None
    manufacturing_constraints: str | None = None
    other_constraints: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    ai_proposed_fields: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_issues: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    mode: DesignMode = "strict"
    missing_optional_fields: list[str] = Field(default_factory=list)


class RequirementsStateResponse(BaseModel):
    mode: DesignMode
    specification: CanonicalRequirements
    field_states: dict[str, FieldState]
    spec_hash: str
    changed: bool = False
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    missing_critical_fields: list[str] = Field(default_factory=list)
    missing_optional_fields: list[str] = Field(default_factory=list)
    ready_for_approval: bool = False
    approval_summary: ApprovalSummary
    assistant_message: str | None = None
    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list)
    applied_updates: list[AppliedUpdate] = Field(default_factory=list)
    rejected_updates: list[str] = Field(default_factory=list)
    provider_provenance: dict[str, Any] | None = None


class InvalidAssistantResponseError(ValueError):
    """The configured LLM did not return a usable requirements turn."""


# ---------------------------------------------------------------------------
# Canonical field helpers
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _field_value(specification: CanonicalRequirements, key: str) -> Any:
    if key in _DIM_ATTRS:
        return getattr(specification.dimensions, _DIM_ATTRS[key])
    attr = _SCALAR_ATTRS.get(key)
    return getattr(specification, attr) if attr else None


def _set_field_value(specification: CanonicalRequirements, key: str, value: Any) -> None:
    if key in _DIM_ATTRS:
        setattr(specification.dimensions, _DIM_ATTRS[key], value)
        return
    attr = _SCALAR_ATTRS.get(key)
    if attr:
        setattr(specification, attr, value)


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return format(value, ".12g")


def _display_field_value(value: Any, key: str) -> str | None:
    if _is_missing(value):
        return None
    if key in NUMERIC_FIELDS:
        return f"{_format_number(float(value))} {NUMERIC_FIELDS[key]['unit']}"
    return str(value)


def _same_value(current: Any, candidate: Any, key: str) -> bool:
    if key in NUMERIC_FIELDS:
        try:
            return math.isclose(
                float(current), float(candidate), rel_tol=1e-9, abs_tol=1e-12
            )
        except (TypeError, ValueError):
            return False
    return str(current).strip().casefold() == str(candidate).strip().casefold()


def _canonical_component_type(value: str) -> str | None:
    normalized = re.sub(r"\s+", " ", value.strip()).casefold()
    for supported in SUPPORTED_COMPONENT_TYPES:
        if normalized == supported.casefold():
            return supported
    return None


def _normalize_specification(specification: CanonicalRequirements) -> CanonicalRequirements:
    spec = specification.model_copy(deep=True)
    if spec.component_type:
        canonical = _canonical_component_type(spec.component_type)
        if canonical:
            spec.component_type = canonical
    return spec


def _normalize_states(
    specification: CanonicalRequirements,
    raw_states: dict[str, FieldState],
) -> dict[str, FieldState]:
    states: dict[str, FieldState] = {}
    for key in FIELD_KEYS:
        value = _field_value(specification, key)
        existing = raw_states.get(key)
        if _is_missing(value):
            states[key] = FieldState(provenance="missing", validation="unvalidated")
            continue
        if existing is None or existing.provenance == "missing":
            provenance: Provenance = "user_provided"
        else:
            provenance = existing.provenance
        states[key] = FieldState(
            provenance=provenance,
            validation="unvalidated",
            note=existing.note if existing else None,
        )
    return states


def _state_signature(states: dict[str, FieldState]) -> dict[str, tuple[str, str | None]]:
    return {
        key: (states[key].provenance, states[key].note)
        for key in FIELD_KEYS
        if key in states
    }


def _extract_numbers(text: str) -> set[float]:
    numbers: set[float] = set()
    for token in _NUMBER_TOKEN_RE.findall(text):
        candidates = {token}
        if "," in token:
            candidates.add(token.replace(",", ""))
            candidates.add(token.replace(",", "."))
        for candidate in candidates:
            try:
                value = float(candidate)
            except ValueError:
                continue
            if math.isfinite(value):
                numbers.add(value)
    return numbers


def _number_present(value: float, numbers: set[float]) -> bool:
    return any(
        abs(candidate - value) <= max(1e-9 * max(1.0, abs(value)), 1e-12)
        for candidate in numbers
    )


def _compact_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def _text_grounded(value: str, source: str) -> bool:
    compact_value = _compact_text(value)
    compact_source = _compact_text(source)
    if not compact_value:
        return False
    if compact_value in compact_source:
        return True
    tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", value.casefold())
        if len(token) >= 2
    ]
    return bool(tokens) and all(token in compact_source for token in tokens)


def _parse_numeric_value(
    raw: str,
    key: str,
) -> tuple[float | None, str | None, str | None]:
    """Return (value, error_code, safe_error_message)."""
    meta = NUMERIC_FIELDS[key]
    label = meta["label"]
    unit = meta["unit"]
    text = raw.strip()
    if not text:
        return (
            None,
            "invalid_number",
            f"No numeric value was supplied for {label}; expected a value in {unit}.",
        )
    match = _NUMERIC_VALUE_RE.match(text)
    if not match:
        cleaned = text.replace(",", "")
        match = _NUMERIC_VALUE_RE.match(cleaned)
    if not match:
        return (
            None,
            "invalid_number",
            f"{label} must be a number in {unit}; received '{text}'.",
        )
    number_text, unit_text = match.group(1), match.group(2).strip()
    if unit_text and unit_text.casefold() != unit.casefold():
        return (
            None,
            "invalid_unit",
            f"{label} must use {unit}; received unit '{unit_text}'.",
        )
    try:
        value = float(number_text)
    except ValueError:
        return (
            None,
            "invalid_number",
            f"{label} must be a number in {unit}; received '{text}'.",
        )
    if not math.isfinite(value):
        return (
            None,
            "range_error",
            f"{label} must be a finite number in {unit}.",
        )
    return value, None, None


# ---------------------------------------------------------------------------
# Deterministic validation and summaries
# ---------------------------------------------------------------------------


def _evaluate_specification(
    mode: DesignMode,
    specification: CanonicalRequirements,
    raw_states: dict[str, FieldState],
) -> tuple[
    CanonicalRequirements,
    dict[str, FieldState],
    list[ValidationIssue],
    list[str],
    list[str],
]:
    spec = _normalize_specification(specification)
    states = _normalize_states(spec, raw_states)
    issues: list[ValidationIssue] = []
    invalid_fields: set[str] = set()

    if spec.component_type is not None and spec.component_type not in SUPPORTED_COMPONENT_TYPES:
        issues.append(
            ValidationIssue(
                field="component_type",
                code="unsupported_component_type",
                message=(
                    f"Component type '{spec.component_type}' is not supported. "
                    f"Supported types: {', '.join(SUPPORTED_COMPONENT_TYPES)}."
                ),
            )
        )
        invalid_fields.add("component_type")

    for key, meta in NUMERIC_FIELDS.items():
        value = _field_value(spec, key)
        if value is None:
            continue
        label = meta["label"]
        unit = meta["unit"]
        if not math.isfinite(value) or value <= 0:
            issues.append(
                ValidationIssue(
                    field=key,
                    code="range_error",
                    message=f"{label} must be a positive number in {unit}.",
                )
            )
            invalid_fields.add(key)
        elif value > meta["max"]:
            issues.append(
                ValidationIssue(
                    field=key,
                    code="range_error",
                    message=(
                        f"{label} of {_format_number(value)} {unit} exceeds the "
                        f"supported maximum of {_format_number(meta['max'])} {unit}."
                    ),
                )
            )
            invalid_fields.add(key)

    dims = spec.dimensions
    positive_limit_dims = [
        value
        for value in (dims.length_mm, dims.width_mm)
        if value is not None and math.isfinite(value) and value > 0
    ]
    if (
        dims.thickness_mm is not None
        and math.isfinite(dims.thickness_mm)
        and dims.thickness_mm > 0
        and positive_limit_dims
        and dims.thickness_mm > min(positive_limit_dims)
    ):
        smaller = min(positive_limit_dims)
        issues.append(
            ValidationIssue(
                field="dimensions.thickness",
                code="dimensional_inconsistency",
                message=(
                    f"Envelope thickness ({_format_number(dims.thickness_mm)} mm) cannot "
                    f"exceed the smaller envelope dimension ({_format_number(smaller)} mm)."
                ),
            )
        )
        invalid_fields.add("dimensions.thickness")

    for key in FIELD_KEYS:
        value = _field_value(spec, key)
        if _is_missing(value):
            states[key] = FieldState(provenance="missing", validation="unvalidated", note=None)
        else:
            current_state = states[key]
            states[key] = FieldState(
                provenance=current_state.provenance,
                validation="invalid" if key in invalid_fields else "validated",
                note=current_state.note,
            )

    missing_critical = [
        key for key in CRITICAL_FIELDS if _is_missing(_field_value(spec, key))
    ]
    missing_optional = [
        key for key in OPTIONAL_FIELDS if _is_missing(_field_value(spec, key))
    ]
    return spec, states, issues, missing_critical, missing_optional


def compute_spec_hash(
    mode: DesignMode,
    specification: CanonicalRequirements,
    field_states: dict[str, FieldState],
) -> str:
    payload = {
        "mode": mode,
        "specification": specification.model_dump(mode="json"),
        "field_states": {
            key: field_states[key].model_dump(mode="json")
            for key in FIELD_KEYS
            if key in field_states
        },
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _dimensions_text(dims: DimensionsSpecification) -> str:
    parts: list[str] = []
    for label, value in (
        ("length", dims.length_mm),
        ("width", dims.width_mm),
        ("thickness", dims.thickness_mm),
        ("span", dims.span_mm),
        ("section height", dims.height_mm),
        ("flange width", dims.flange_width_mm),
        ("web thickness", dims.web_thickness_mm),
        ("flange thickness", dims.flange_thickness_mm),
    ):
        if value is not None:
            parts.append(f"{label} {_format_number(value)} mm")
    return ", ".join(parts) if parts else "not specified"


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def build_approval_summary(
    mode: DesignMode,
    specification: CanonicalRequirements,
    states: dict[str, FieldState],
    issues: list[ValidationIssue],
    conflicts: list[Conflict],
    missing_critical: list[str],
    missing_optional: list[str],
) -> ApprovalSummary:
    assumptions: list[str] = []
    ai_proposed_fields: list[dict[str, Any]] = []
    for key in FIELD_KEYS:
        state = states.get(key)
        value = _field_value(specification, key)
        if state is None or _is_missing(value):
            continue
        display = _display_field_value(value, key) or ""
        if state.provenance == "assumed":
            detail = f"{FIELD_LABELS[key]}: {display} (assumed by AI in creative mode)"
            if state.note:
                detail += f" — {state.note}"
            assumptions.append(detail)
        elif state.provenance == "ai_proposed":
            ai_proposed_fields.append(
                {
                    "field": key,
                    "label": FIELD_LABELS[key],
                    "value": display,
                    "reasoning": state.note,
                }
            )
    unresolved: list[str] = []
    for key in missing_critical:
        unresolved.append(f"Missing required information: {FIELD_LABELS[key]}.")
    unresolved.extend(issue.message for issue in issues if issue.severity == "error")
    unresolved.extend(conflict.message for conflict in conflicts)
    unresolved = _dedupe_strings(unresolved)

    limitations = [
        "Requirements validation checks schema, units, ranges, and basic dimensional consistency only; it is not engineering validation.",
    ]
    if mode == "strict":
        limitations.append(
            "Strict mode: missing information is never inferred; values must be supplied explicitly by the user."
        )
    else:
        limitations.append(
            "Creative mode: AI-proposed and assumed values are unverified suggestions and must be reviewed before approval."
        )
    limitations.append(
        "The requirements assistant does not replace the Requirements, Geometry, Structures, Materials, Aerodynamics, Optimization, or Validation agents."
    )

    return ApprovalSummary(
        component_type=specification.component_type,
        design_objective=specification.design_objective,
        dimensions=specification.dimensions.model_copy(deep=True),
        dimensions_text=_dimensions_text(specification.dimensions),
        operating_conditions=specification.operating_conditions,
        material_preference=specification.material_preference,
        applied_load_kn=specification.applied_load_kn,
        max_allowable_stress_mpa=specification.max_allowable_stress_mpa,
        max_weight_kg=specification.max_weight_kg,
        performance_requirements=specification.performance_requirements,
        manufacturing_constraints=specification.manufacturing_constraints,
        other_constraints=specification.other_constraints,
        assumptions=assumptions,
        ai_proposed_fields=ai_proposed_fields,
        unresolved_issues=unresolved,
        limitations=limitations,
        mode=mode,
        missing_optional_fields=list(missing_optional),
    )


def _dedupe_issues(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    seen: set[tuple[Any, ...]] = set()
    result: list[ValidationIssue] = []
    for issue in issues:
        key = (issue.field, issue.code, issue.message, issue.severity)
        if key in seen:
            continue
        seen.add(key)
        result.append(issue)
    return result


def _dedupe_conflicts(conflicts: list[Conflict]) -> list[Conflict]:
    seen: set[tuple[Any, ...]] = set()
    result: list[Conflict] = []
    for conflict in conflicts:
        key = (
            conflict.field,
            conflict.message,
            conflict.current_value,
            conflict.proposed_value,
            conflict.source,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(conflict)
    return result


_QUESTION_MATCH_STOPWORDS = {
    "envelope",
    "maximum",
    "minimum",
    "required",
    "design",
    "component",
    "applied",
    "value",
}


def _question_mentions_field(question: str, field: str) -> bool:
    question_key = question.casefold()
    label_tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", FIELD_LABELS[field].casefold())
        if len(token) >= 5 and token not in _QUESTION_MATCH_STOPWORDS
    ]
    leaf = field.rsplit(".", 1)[-1].replace("_", " ")
    leaf_tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", leaf.casefold())
        if len(token) >= 5 and token not in _QUESTION_MATCH_STOPWORDS
    ]
    return any(token in question_key for token in label_tokens + leaf_tokens)


def _prepare_questions(
    raw_questions: list[LLMClarificationQuestion],
    specification: CanonicalRequirements,
) -> list[ClarificationQuestion]:
    questions: list[ClarificationQuestion] = []
    seen: set[str] = set()
    for raw in sorted(raw_questions, key=lambda item: item.priority):
        field = raw.field if raw.field in FIELD_KEYS else None
        if field and not _is_missing(_field_value(specification, field)):
            continue
        text = raw.question.strip()
        if not text:
            continue
        key = re.sub(r"\W+", " ", text.casefold()).strip()
        if key in seen:
            continue
        seen.add(key)
        questions.append(
            ClarificationQuestion(
                field=field,
                question=text,
                priority=max(1, min(5, raw.priority)),
            )
        )

    missing_critical = [
        key for key in CRITICAL_FIELDS if _is_missing(_field_value(specification, key))
    ]
    # LLM-prioritised questions come first; generated coverage questions for
    # uncovered required fields follow so they never displace explicit ones.
    auto_priority = min(
        5,
        max((question.priority for question in questions), default=0) + 1,
    )
    for index, field in enumerate(missing_critical):
        # Only an explicit question for this field, or a free-form LLM question
        # whose wording names it, counts as coverage. Generated templates for
        # other fields must not suppress this field's own question.
        covered = any(
            question.field == field
            or (
                question.field is None
                and _question_mentions_field(question.question, field)
            )
            for question in questions
        )
        if covered:
            continue
        template = CLARIFICATION_TEMPLATES[field]
        key = re.sub(r"\W+", " ", template.casefold()).strip()
        if key in seen:
            continue
        seen.add(key)
        questions.append(
            ClarificationQuestion(
                field=field,
                question=template,
                priority=min(5, auto_priority + index),
            )
        )

    order = {field: index for index, field in enumerate(CRITICAL_FIELDS)}
    questions.sort(key=lambda item: (item.priority, order.get(item.field or "", 99)))
    return questions[:6]


# ---------------------------------------------------------------------------
# Deterministic turn processing
# ---------------------------------------------------------------------------

_OPERATING_CLAUSE_RE = re.compile(
    r"\b(?:root|tip|fixed|free|clamp(?:ed)?|cantilever|support(?:ed)?|boundary|"
    r"ultimate|limit\s+load|applied\s+load|load\s+case|upward|downward|"
    r"cruise|altitude|temperature|pressure|airspeed|load\s+factor|g[- ]?load)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[;\n]+")
_FLANGE_WIDTH_RE = re.compile(r"\bflange\s+width\b", re.IGNORECASE)


def _derive_operating_conditions(text: str) -> str | None:
    """Extract explicitly stated load/boundary clauses from user messages.

    The local LLM sometimes records individual numeric fields while omitting
    the free-text operating-conditions field. This only copies clauses that
    contain explicit load, support, or environment wording from the user's
    own text; it never invents conditions.
    """
    clauses: list[str] = []
    for raw_clause in _CLAUSE_SPLIT_RE.split(text):
        cleaned = " ".join(raw_clause.split()).strip(" -•\t")
        if not cleaned or not _OPERATING_CLAUSE_RE.search(cleaned):
            continue
        if cleaned not in clauses:
            clauses.append(cleaned)
    if not clauses:
        return None
    return " ".join(clauses)[:4000].rstrip()


def _supplement_grounded_fields(
    specification: CanonicalRequirements,
    states: dict[str, FieldState],
    all_user_text: str,
    source_numbers: set[float],
) -> list[AppliedUpdate]:
    """Fill critical fields that are explicit or directly derivable from user text.

    For an I-beam, the overall envelope width is the flange width. The
    conversion is recorded as a ``derived`` field stating its source rather
    than pretending the user typed a separate envelope width.
    """
    updates: list[AppliedUpdate] = []
    dims = specification.dimensions
    kind = COMPONENT_TYPE_TO_GEOMETRY_KIND.get(
        (specification.component_type or "").strip().casefold()
    )
    if (
        kind == "i_beam"
        and _is_missing(dims.width_mm)
        and not _is_missing(dims.flange_width_mm)
        and _FLANGE_WIDTH_RE.search(all_user_text)
        and _number_present(float(dims.flange_width_mm), source_numbers)
    ):
        dims.width_mm = float(dims.flange_width_mm)
        states["dimensions.width"] = FieldState(
            provenance="derived",
            validation="unvalidated",
            note="I-beam envelope width equals the stated flange width.",
        )
        updates.append(
            AppliedUpdate(
                field="dimensions.width",
                value=dims.width_mm,
                provenance="derived",
                action="set",
            )
        )

    if _is_missing(specification.operating_conditions):
        derived_conditions = _derive_operating_conditions(all_user_text)
        if derived_conditions:
            specification.operating_conditions = derived_conditions
            states["operating_conditions"] = FieldState(
                provenance="derived",
                validation="unvalidated",
                note="Extracted from the user's stated load and boundary-condition clauses.",
            )
            updates.append(
                AppliedUpdate(
                    field="operating_conditions",
                    value=derived_conditions,
                    provenance="derived",
                    action="set",
                )
            )
    return updates


def process_assistant_turn(
    request: RequirementsChatRequest,
    turn: RequirementsAssistantTurn,
) -> RequirementsStateResponse:
    mode = request.mode
    spec = _normalize_specification(request.specification)
    initial_spec = spec.model_copy(deep=True)
    states = _normalize_states(spec, request.field_states)
    initial_signature = _state_signature(states)

    user_texts = [
        item.content.strip()
        for item in request.conversation
        if item.role == "user" and item.content.strip()
    ]
    latest_user = next(
        (
            item.content.strip()
            for item in reversed(request.conversation)
            if item.role == "user" and item.content.strip()
        ),
        "",
    )
    all_user_text = "\n".join(user_texts)
    source_numbers = _extract_numbers(all_user_text)

    conflicts: list[Conflict] = []
    turn_issues: list[ValidationIssue] = []
    applied: list[AppliedUpdate] = []
    rejected: list[str] = []
    note_fragments: list[str] = []

    for raw_conflict in turn.conflicts:
        field = raw_conflict.field if raw_conflict.field in FIELD_KEYS else None
        message = raw_conflict.message.strip()
        if message:
            conflicts.append(Conflict(field=field, message=message, source="assistant"))

    for update in turn.updates:
        key = update.field
        label = FIELD_LABELS[key]
        origin = update.origin
        current = _field_value(spec, key)
        state = states[key]
        reasoning = update.reasoning.strip()[:1000] or None

        if update.action == "clear":
            if origin != "user_explicit":
                rejected.append(f"{label} (only the user can clear a value)")
                continue
            if current is None:
                continue
            if not _CLEAR_HINT_RE.search(latest_user):
                rejected.append(f"{label} (no clear request in the user message)")
                note_fragments.append(
                    f"I did not clear {label} because your message did not clearly ask to remove it."
                )
                continue
            _set_field_value(spec, key, None)
            states[key] = FieldState(provenance="missing", validation="unvalidated")
            applied.append(
                AppliedUpdate(field=key, value=None, provenance="missing", action="clear")
            )
            continue

        raw_value = update.value.strip()

        if key in NUMERIC_FIELDS:
            meta = NUMERIC_FIELDS[key]
            value, error_code, error_message = _parse_numeric_value(raw_value, key)
            if error_code is not None or value is None:
                if origin == "user_explicit":
                    turn_issues.append(
                        ValidationIssue(
                            field=key,
                            code=error_code or "invalid_number",
                            message=error_message or f"{label} is not a valid number.",
                        )
                    )
                    note_fragments.append(
                        f"I could not apply {label}: {error_message or 'invalid numeric value.'}"
                    )
                    rejected.append(f"{label}: {error_message or 'invalid numeric value'}")
                else:
                    rejected.append(f"{label}: {error_message or 'invalid numeric value'}")
                    if mode == "creative":
                        note_fragments.append(
                            f"A proposed value for {label} was not applied because it was not a valid {meta['unit']} number."
                        )
                continue

            raw_display = f"{_format_number(value)} {meta['unit']}"
            if origin == "user_explicit" and not _number_present(value, source_numbers):
                rejected.append(f"{label} (value not stated in user messages)")
                note_fragments.append(
                    f"I did not apply {label} = {raw_display} because that value was not explicitly stated in your messages."
                )
                continue
            stored_value: Any = value

        elif key in {"component_type", "material_preference"}:
            if not raw_value:
                if origin == "user_explicit":
                    turn_issues.append(
                        ValidationIssue(
                            field=key,
                            code="invalid_value",
                            message=f"{label} must not be empty.",
                        )
                    )
                    note_fragments.append(f"I could not apply {label}: the value was empty.")
                continue
            candidate = raw_value
            if origin == "user_explicit" and not _text_grounded(candidate, all_user_text):
                rejected.append(f"{label} (value not stated in user messages)")
                note_fragments.append(
                    f"I did not apply {label} = \"{candidate}\" because it was not stated in your messages."
                )
                continue
            if key == "component_type":
                canonical = _canonical_component_type(candidate)
                if canonical:
                    candidate = canonical
            raw_display = candidate
            stored_value = candidate

        else:
            if not raw_value:
                if origin == "user_explicit":
                    turn_issues.append(
                        ValidationIssue(
                            field=key,
                            code="invalid_value",
                            message=f"{label} must not be empty.",
                        )
                    )
                    note_fragments.append(f"I could not apply {label}: the value was empty.")
                continue
            raw_display = raw_value
            stored_value = raw_value

        if origin == "user_explicit":
            _set_field_value(spec, key, stored_value)
            states[key] = FieldState(provenance="user_provided", validation="unvalidated")
            applied.append(
                AppliedUpdate(
                    field=key,
                    value=stored_value,
                    provenance="user_provided",
                    action="set",
                )
            )
            continue

        proposed_provenance: Provenance = (
            "ai_proposed" if origin == "ai_proposed" else "assumed"
        )
        if mode == "strict":
            if not _is_missing(current) and not _same_value(current, stored_value, key):
                conflicts.append(
                    Conflict(
                        field=key,
                        message=(
                            f"The assistant proposed {label} = {raw_display}, which conflicts "
                            f"with the existing value {_display_field_value(current, key)}. "
                            "Strict mode kept the existing value."
                        ),
                        current_value=_display_field_value(current, key),
                        proposed_value=raw_display,
                        source="assistant",
                    )
                )
            rejected.append(f"{label} (proposed values are not applied in strict mode)")
            note_fragments.append(
                f"Strict mode did not apply a proposed value for {label}."
            )
            continue

        note = reasoning or (
            "Proposed by AI in creative mode."
            if proposed_provenance == "ai_proposed"
            else "Assumed by AI in creative mode."
        )
        if _is_missing(current):
            _set_field_value(spec, key, stored_value)
            states[key] = FieldState(
                provenance=proposed_provenance,
                validation="unvalidated",
                note=note[:1000],
            )
            applied.append(
                AppliedUpdate(
                    field=key,
                    value=stored_value,
                    provenance=proposed_provenance,
                    action="set",
                )
            )
        elif _same_value(current, stored_value, key):
            if state.provenance in {"ai_proposed", "assumed"}:
                new_state = FieldState(
                    provenance=proposed_provenance,
                    validation="unvalidated",
                    note=note[:1000],
                )
                if new_state.provenance != state.provenance or new_state.note != state.note:
                    states[key] = new_state
        elif state.provenance in {"user_provided", "derived"}:
            conflicts.append(
                Conflict(
                    field=key,
                    message=(
                        f"The assistant proposed {label} = {raw_display}, which conflicts with "
                        f"the existing {state.provenance.replace('_', ' ')} value "
                        f"{_display_field_value(current, key)}. The existing value was kept."
                    ),
                    current_value=_display_field_value(current, key),
                    proposed_value=raw_display,
                    source="assistant",
                )
            )
        else:
            # The AI may refine its own earlier proposal/assumption.
            _set_field_value(spec, key, stored_value)
            states[key] = FieldState(
                provenance=proposed_provenance,
                validation="unvalidated",
                note=note[:1000],
            )
            applied.append(
                AppliedUpdate(
                    field=key,
                    value=stored_value,
                    provenance=proposed_provenance,
                    action="set",
                )
            )

    applied.extend(
        _supplement_grounded_fields(spec, states, all_user_text, source_numbers)
    )

    final_spec, final_states, issues, missing_critical, missing_optional = (
        _evaluate_specification(mode, spec, states)
    )
    all_issues = _dedupe_issues(issues + turn_issues)
    conflicts = _dedupe_conflicts(conflicts)

    changed = (
        final_spec.model_dump(mode="json") != initial_spec.model_dump(mode="json")
        or _state_signature(final_states) != initial_signature
    )

    questions = _prepare_questions(turn.clarification_questions, final_spec)
    ready = (
        not any(issue.severity == "error" for issue in all_issues)
        and not conflicts
        and not missing_critical
    )
    summary = build_approval_summary(
        mode,
        final_spec,
        final_states,
        all_issues,
        conflicts,
        missing_critical,
        missing_optional,
    )

    message = turn.assistant_message.strip()
    if note_fragments:
        unique_notes = list(dict.fromkeys(note_fragments))
        message = (message + "\n\n" + " ".join(unique_notes)).strip()
    if len(message) > 6000:
        message = message[:5997].rstrip() + "…"

    return RequirementsStateResponse(
        mode=mode,
        specification=final_spec,
        field_states=final_states,
        spec_hash=compute_spec_hash(mode, final_spec, final_states),
        changed=changed,
        validation_issues=all_issues,
        conflicts=conflicts,
        missing_critical_fields=missing_critical,
        missing_optional_fields=missing_optional,
        ready_for_approval=ready,
        approval_summary=summary,
        assistant_message=message,
        clarification_questions=questions,
        applied_updates=applied,
        rejected_updates=_dedupe_strings(rejected),
        provider_provenance=None,
    )


def validate_requirements_state(
    request: RequirementsValidateRequest,
) -> RequirementsStateResponse:
    spec, states, issues, missing_critical, missing_optional = _evaluate_specification(
        request.mode, request.specification, request.field_states
    )
    conflicts: list[Conflict] = []
    ready = not any(issue.severity == "error" for issue in issues) and not missing_critical
    summary = build_approval_summary(
        request.mode,
        spec,
        states,
        issues,
        conflicts,
        missing_critical,
        missing_optional,
    )
    return RequirementsStateResponse(
        mode=request.mode,
        specification=spec,
        field_states=states,
        spec_hash=compute_spec_hash(request.mode, spec, states),
        changed=False,
        validation_issues=issues,
        conflicts=conflicts,
        missing_critical_fields=missing_critical,
        missing_optional_fields=missing_optional,
        ready_for_approval=ready,
        approval_summary=summary,
        assistant_message=None,
        clarification_questions=_prepare_questions([], spec),
        applied_updates=[],
        rejected_updates=[],
        provider_provenance=None,
    )


def validate_approval_snapshot(
    snapshot: RequirementsSnapshot,
    *,
    approved_spec_hash: str,
    approved_mode: DesignMode,
) -> RequirementsStateResponse:
    """Verify that an execution submission matches the exact approved version."""
    if snapshot.mode != approved_mode:
        raise ApprovalVersionMismatchError(
            "The approved design mode does not match the submitted requirements snapshot."
        )
    response = validate_requirements_state(
        RequirementsValidateRequest(
            mode=snapshot.mode,
            specification=snapshot.specification,
            field_states=snapshot.field_states,
        )
    )
    if response.spec_hash != approved_spec_hash:
        raise ApprovalVersionMismatchError(
            "The requirements changed after approval. Review and approve the exact current "
            "version before launching the workflow."
        )
    if not response.ready_for_approval:
        unresolved = [issue.message for issue in response.validation_issues if issue.severity == "error"]
        unresolved.extend(f"Missing required information: {field}." for field in response.missing_critical_fields)
        raise RequirementsNotReadyError(
            "The approved requirements version is not ready for execution. Resolve the listed issues and approve the updated version.",
            unresolved,
        )
    return response


# Preliminary isotropic handbook properties used only to seed linear-elastic FEA
# when the user names a common alloy and the material agent has not supplied
# properties. Every use is disclosed in the design-specification assumptions.
_PRELIMINARY_MATERIAL_HANDBOOK: tuple[tuple[tuple[str, ...], dict[str, Any]], ...] = (
    (
        ("7075",),
        {
            "designation": "Aluminium 7075-T6",
            "youngs_modulus_pa": 71.7e9,
            "poissons_ratio": 0.33,
            "density_kg_m3": 2810.0,
        },
    ),
    (
        ("2024",),
        {
            "designation": "Aluminium 2024-T3",
            "youngs_modulus_pa": 73.1e9,
            "poissons_ratio": 0.33,
            "density_kg_m3": 2780.0,
        },
    ),
    (
        ("ti-6al-4v", "titanium"),
        {
            "designation": "Titanium Ti-6Al-4V",
            "youngs_modulus_pa": 113.8e9,
            "poissons_ratio": 0.342,
            "density_kg_m3": 4430.0,
        },
    ),
    (
        ("4340", "steel"),
        {
            "designation": "Steel 4340",
            "youngs_modulus_pa": 205.0e9,
            "poissons_ratio": 0.29,
            "density_kg_m3": 7850.0,
        },
    ),
)


def _positive_number(value: float | None) -> float | None:
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def _preliminary_material_properties(preference: str | None) -> dict[str, Any] | None:
    if not preference:
        return None
    key = preference.casefold()
    if "carbon" in key or "composite" in key:
        # Anisotropic composites cannot be represented by isotropic handbook constants.
        return None
    for tokens, properties in _PRELIMINARY_MATERIAL_HANDBOOK:
        if any(token in key for token in tokens):
            return dict(properties)
    return None


def _approved_geometry(
    spec: CanonicalRequirements,
    project_name: str,
) -> tuple[dict[str, Any], str | None, dict[str, float | None]]:
    dims = spec.dimensions
    values: dict[str, float | None] = {
        "length_mm": _positive_number(dims.length_mm),
        "width_mm": _positive_number(dims.width_mm),
        "thickness_mm": _positive_number(dims.thickness_mm),
        "span_mm": _positive_number(dims.span_mm),
        "height_mm": _positive_number(dims.height_mm),
        "flange_width_mm": _positive_number(dims.flange_width_mm),
        "web_thickness_mm": _positive_number(dims.web_thickness_mm),
        "flange_thickness_mm": _positive_number(dims.flange_thickness_mm),
    }
    kind = COMPONENT_TYPE_TO_GEOMETRY_KIND.get((spec.component_type or "").strip().casefold())
    geometry: dict[str, Any] = {}
    if kind:
        geometry["geometry_type"] = kind
    identity = project_name.strip() or (spec.component_type or "").strip() or kind
    if identity:
        geometry["component_identity"] = identity
    for key, value in values.items():
        if value is not None:
            geometry[key] = value

    if kind == "i_beam":
        if values["flange_width_mm"] is None and values["width_mm"] is not None:
            geometry["flange_width_mm"] = values["width_mm"]
        if values["web_thickness_mm"] is None and values["thickness_mm"] is not None:
            geometry["web_thickness_mm"] = values["thickness_mm"]
    elif kind == "wing_rib":
        if values["length_mm"] is not None:
            geometry["chord_mm"] = values["length_mm"]
        if values["height_mm"] is None and values["width_mm"] is not None:
            geometry["height_mm"] = values["width_mm"]
        if values["thickness_mm"] is not None:
            geometry["sheet_thickness_mm"] = values["thickness_mm"]
    elif kind == "box_beam":
        if values["width_mm"] is not None:
            geometry["outer_width_mm"] = values["width_mm"]
        if values["height_mm"] is not None:
            geometry["outer_height_mm"] = values["height_mm"]
        if values["thickness_mm"] is not None:
            geometry["wall_thickness_mm"] = values["thickness_mm"]

    envelope: dict[str, dict[str, Any]] = {}
    for name, value in (
        ("length", values["length_mm"]),
        ("width", values["width_mm"]),
        ("thickness", values["thickness_mm"]),
        ("span", values["span_mm"]),
    ):
        if value is not None:
            envelope[name] = {"value": value, "unit": "mm"}
    if envelope:
        geometry["envelope"] = envelope
    return geometry, kind, values


def _approved_fea_sections(
    spec: CanonicalRequirements,
    kind: str | None,
    values: dict[str, float | None],
    material_properties: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Derive preliminary FEA, criteria and optimization sections deterministically.

    Only constructed when the approved requirements contain a complete I-beam
    section, a known isotropic material, an applied load and an allowable stress.
    The cantilever boundary condition and load-face convention are recorded as
    explicit assumptions.
    """
    if kind != "i_beam" or material_properties is None:
        return None, None, None, []
    required = (
        values.get("length_mm"),
        values.get("height_mm"),
        values.get("flange_width_mm"),
        values.get("web_thickness_mm"),
        values.get("flange_thickness_mm"),
    )
    if any(value is None for value in required):
        return None, None, None, []
    load_kn = _positive_number(spec.applied_load_kn)
    allowable_mpa = _positive_number(spec.max_allowable_stress_mpa)
    if load_kn is None or allowable_mpa is None:
        return None, None, None, []
    length, height, flange_width, web_thickness, flange_thickness = (
        float(value) for value in required  # type: ignore[arg-type]
    )
    load_n = load_kn * 1000.0
    allowable_pa = allowable_mpa * 1_000_000.0
    mesh_min = max(1.0, min(web_thickness, flange_thickness))
    mesh_max = max(mesh_min * 2.0, max(height / 2.0, flange_width / 2.0))
    support_tolerance = min(1.0, max(0.1, length * 0.001))
    load_tolerance = max(0.5, min(flange_thickness / 4.0, height / 20.0))
    max_displacement_m = (length / 1000.0) / 40.0

    fea: dict[str, Any] = {
        "geometry": {
            "length_mm": length,
            "height_mm": height,
            "flange_width_mm": flange_width,
            "web_thickness_mm": web_thickness,
            "flange_thickness_mm": flange_thickness,
        },
        "mesh": {
            "mesh_size_min_mm": mesh_min,
            "mesh_size_max_mm": mesh_max,
            "algorithm_3d": "delaunay",
            "support_surfaces": [
                {"axis": "x", "coordinate_mm": 0.0, "tolerance_mm": support_tolerance}
            ],
            "load_surfaces": [
                {
                    "axis": "y",
                    "coordinate_mm": height / 2.0,
                    "tolerance_mm": load_tolerance,
                }
            ],
        },
        "material": {
            "mesh_length_unit": "mm",
            "youngs_modulus_pa": material_properties["youngs_modulus_pa"],
            "poissons_ratio": material_properties["poissons_ratio"],
            "density_kg_m3": material_properties["density_kg_m3"],
        },
        "constraints": [
            {"group": "support", "dof": 1, "value_m": 0.0},
            {"group": "support", "dof": 2, "value_m": 0.0},
            {"group": "support", "dof": 3, "value_m": 0.0},
        ],
        "loads": [
            {
                "group": "load",
                "force_n": {"x": 0.0, "y": load_n, "z": 0.0},
            }
        ],
    }

    criteria: dict[str, Any] = {
        "evaluation_conditions": (
            f"Preliminary linear-static load case: {_format_number(load_kn)} kN applied as a "
            f"+Y surface force on the upper flange exterior face of the "
            f"{spec.component_type or 'component'}; root face x=0 with translations fixed."
        ),
        "structures": {
            "max_von_mises_stress_pa": {
                "name": "max_von_mises_stress",
                "description": (
                    f"Maximum von Mises stress must not exceed the approved allowable stress "
                    f"of {_format_number(allowable_mpa)} MPa."
                ),
                "discipline": "structures",
                "quantity": "max_von_mises_stress_pa",
                "unit": "Pa",
                "operator": "<=",
                "threshold": allowable_pa,
                "mandatory": True,
            },
            "max_displacement_m": {
                "name": "max_displacement",
                "description": (
                    f"Maximum displacement must not exceed the preliminary stiffness target "
                    f"L/40 = {_format_number(max_displacement_m * 1000.0)} mm."
                ),
                "discipline": "structures",
                "quantity": "max_displacement_m",
                "unit": "m",
                "operator": "<=",
                "threshold": max_displacement_m,
                "mandatory": True,
            },
        },
    }

    optimization_problem: dict[str, Any] | None = None
    objective_text = " ".join(
        text
        for text in (
            spec.design_objective or "",
            spec.performance_requirements or "",
            spec.operating_conditions or "",
        )
    ).casefold()
    wants_mass_optimization = (
        any(term in objective_text for term in ("minimiz", "minimis", "optimiz", "optimis"))
        and any(term in objective_text for term in ("mass", "weight", "lightweight"))
    )
    if wants_mass_optimization:
        max_weight = _positive_number(spec.max_weight_kg)
        optimization_problem = {
            "name": "Lightweight I-beam structural optimization",
            "description": (
                "Minimize structural mass by exploring a bounded discrete grid around the "
                "approved I-beam baseline: section height from 1x to 2x baseline and flange "
                "thickness from 1x to 4x baseline, subject to the structural acceptance criteria."
            ),
            "design_variables": [
                {
                    "name": "height_mm",
                    "variable_type": "discrete",
                    "unit": "mm",
                    "current_value": height,
                    "minimum": height,
                    "maximum": round(height * 2.0, 6),
                    "step": height,
                    "source_reference": (
                        "design_specification.geometry.height_mm; exploratory 1x-2x baseline range"
                    ),
                },
                {
                    "name": "flange_thickness_mm",
                    "variable_type": "discrete",
                    "unit": "mm",
                    "current_value": flange_thickness,
                    "minimum": flange_thickness,
                    "maximum": round(flange_thickness * 4.0, 6),
                    "step": round(flange_thickness * 3.0, 6),
                    "source_reference": (
                        "design_specification.geometry.flange_thickness_mm; exploratory 1x-4x baseline range"
                    ),
                },
            ],
            "objectives": [
                {
                    "name": "minimize_structural_mass",
                    "metric_key": "mass_kg",
                    "direction": "minimize",
                    "unit": "kg",
                    **({"target": max_weight} if max_weight is not None else {}),
                    "weight": 1.0,
                    "source_reference": (
                        "Approved design objective: minimize structural mass while maintaining "
                        "strength and stiffness."
                    ),
                }
            ],
            "constraints": [
                {
                    "name": "allowable_von_mises_stress",
                    "metric_key": "max_von_mises_stress_pa",
                    "operator": "<=",
                    "threshold": allowable_pa,
                    "unit": "Pa",
                    "mandatory": True,
                    "source_reference": (
                        f"Approved maximum allowable stress: {_format_number(allowable_mpa)} MPa"
                    ),
                },
                {
                    "name": "tip_displacement_limit",
                    "metric_key": "max_displacement_m",
                    "operator": "<=",
                    "threshold": max_displacement_m,
                    "unit": "m",
                    "mandatory": True,
                    "source_reference": "Preliminary stiffness target L/40 at the approved load",
                },
            ],
            "evaluation_conditions": criteria["evaluation_conditions"],
            "max_candidates": 4,
            "max_iterations": 1,
        }

    assumptions = [
        (
            f"Preliminary isotropic handbook properties for {material_properties['designation']} "
            f"were used for linear-static FEA: E={_format_number(material_properties['youngs_modulus_pa'])} Pa, "
            f"nu={material_properties['poissons_ratio']}, density="
            f"{_format_number(material_properties['density_kg_m3'])} kg/m^3. These are not certified "
            "material allowables."
        ),
        (
            f"FEA cantilever convention: root face at x=0 has translations fixed (dofs 1-3); the "
            f"approved applied load of {_format_number(load_kn)} kN is applied as a +Y surface force "
            "on the upper flange exterior face (y = height/2)."
        ),
        (
            f"Preliminary stiffness target: maximum displacement <= L/40 = "
            f"{_format_number(max_displacement_m * 1000.0)} mm at the approved applied load "
            "(assumed target, not explicitly stated by the user)."
        ),
    ]
    if optimization_problem is not None:
        assumptions.append(
            "Optimization search space is an exploratory discrete grid around the approved "
            "baseline (section height 1x and 2x; flange thickness 1x and 4x), generated "
            "deterministically because no explicit variable bounds were provided."
        )
    return fea, criteria, optimization_problem, assumptions


def build_approved_design_specification(
    validated: RequirementsStateResponse,
    base_specification: dict[str, Any] | None = None,
    *,
    approved_at: str | None = None,
) -> dict[str, Any]:
    """Build the workflow's design specification from the verified snapshot.

    The frontend submits a rich design_specification alongside the approval,
    but execution must use exactly the validated canonical values the user
    approved. Only non-normative metadata (project name, image references) is
    taken from the submitted body.
    """
    spec = validated.specification
    base = base_specification if isinstance(base_specification, dict) else {}
    project_name = ""
    identity = base.get("component_identity")
    if isinstance(identity, dict):
        raw_name = identity.get("project_name")
        if isinstance(raw_name, str):
            project_name = raw_name.strip()

    numeric_defs: list[tuple[str, float | None, str]] = [
        ("Applied load", spec.applied_load_kn, "kN"),
        ("Maximum allowable stress", spec.max_allowable_stress_mpa, "MPa"),
        ("Maximum weight", spec.max_weight_kg, "kg"),
        ("Envelope length", spec.dimensions.length_mm, "mm"),
        ("Envelope width", spec.dimensions.width_mm, "mm"),
        ("Envelope thickness", spec.dimensions.thickness_mm, "mm"),
        ("Envelope span", spec.dimensions.span_mm, "mm"),
        ("Section height", spec.dimensions.height_mm, "mm"),
        ("Flange width", spec.dimensions.flange_width_mm, "mm"),
        ("Web thickness", spec.dimensions.web_thickness_mm, "mm"),
        ("Flange thickness", spec.dimensions.flange_thickness_mm, "mm"),
    ]
    numerical_parameters: list[dict[str, str]] = []
    for name, value, unit in numeric_defs:
        if value is None or not math.isfinite(value) or value <= 0:
            continue
        formatted = _format_number(value)
        numerical_parameters.append({
            "name": name,
            "value": formatted,
            "unit": unit,
            "source_text": f"{name}: {formatted} {unit}",
        })

    available_specifications: list[str] = []
    if spec.material_preference:
        available_specifications.append(f"Preferred material: {spec.material_preference}")
    dimensions: list[str] = []
    for label, value in (
        ("length", spec.dimensions.length_mm),
        ("width", spec.dimensions.width_mm),
        ("thickness", spec.dimensions.thickness_mm),
        ("span", spec.dimensions.span_mm),
        ("section height", spec.dimensions.height_mm),
        ("flange width", spec.dimensions.flange_width_mm),
        ("web thickness", spec.dimensions.web_thickness_mm),
        ("flange thickness", spec.dimensions.flange_thickness_mm),
    ):
        if value is not None and math.isfinite(value) and value > 0:
            dimensions.append(f"{label} {_format_number(value)} mm")
    if dimensions:
        available_specifications.append(f"Envelope: {', '.join(dimensions)}")
    if spec.operating_conditions:
        available_specifications.append(f"Operating conditions: {spec.operating_conditions}")
    if spec.manufacturing_constraints:
        available_specifications.append(
            f"Manufacturing constraints: {spec.manufacturing_constraints}"
        )

    constraints = [
        text
        for text in (
            spec.other_constraints.strip() if spec.other_constraints else "",
            spec.manufacturing_constraints.strip() if spec.manufacturing_constraints else "",
        )
        if text
    ]
    explicit = (
        [spec.performance_requirements.strip()]
        if spec.performance_requirements and spec.performance_requirements.strip()
        else []
    )

    assumptions: list[str] = []
    for key in FIELD_KEYS:
        state = validated.field_states.get(key)
        if state is None or state.provenance not in {"assumed", "ai_proposed"}:
            continue
        value = _field_value(spec, key)
        if _is_missing(value):
            continue
        display = _display_field_value(value, key) or ""
        kind_label = "assumed" if state.provenance == "assumed" else "AI-proposed"
        text = f"{FIELD_LABELS[key]}: {display} ({kind_label} in creative mode)"
        if state.note:
            text += f" — {state.note}"
        assumptions.append(text)

    design_specification: dict[str, Any] = {
        "component_identity": {
            "component_type": spec.component_type or "",
            "project_name": project_name,
        },
        "design_objective": spec.design_objective or "",
        "design_mode": validated.mode,
        "explicit_requirements": explicit,
        "numerical_parameters": numerical_parameters,
        "constraints_and_limitations": constraints,
        "available_specifications": available_specifications,
        "assumptions": assumptions,
    }
    if spec.operating_conditions:
        design_specification["operating_conditions"] = {
            "description": spec.operating_conditions,
        }

    material_properties = _preliminary_material_properties(spec.material_preference)
    if spec.material_preference:
        design_specification["materials"] = {"preference": spec.material_preference}
        if material_properties is not None:
            design_specification["material"] = {
                "name": spec.material_preference,
                "designation": material_properties["designation"],
                "youngs_modulus_pa": material_properties["youngs_modulus_pa"],
                "poissons_ratio": material_properties["poissons_ratio"],
                "density_kg_m3": material_properties["density_kg_m3"],
                **(
                    {"max_allowable_stress_pa": spec.max_allowable_stress_mpa * 1_000_000.0}
                    if spec.max_allowable_stress_mpa is not None
                    and math.isfinite(spec.max_allowable_stress_mpa)
                    and spec.max_allowable_stress_mpa > 0
                    else {}
                ),
                "specification": "preliminary handbook values (not certified)",
                "source": "design_specification",
            }

    geometry, geometry_kind, geometry_values = _approved_geometry(spec, project_name)
    if geometry:
        design_specification["geometry"] = geometry

    if material_properties is not None:
        # Attach the handbook properties to the geometry material reference too.
        design_specification.setdefault("geometry", {})["material_reference"] = {
            "material_name": spec.material_preference or material_properties["designation"],
            "specification": "preliminary handbook values (not certified)",
            "source": "design_specification",
            "properties": {
                "density_kg_m3": material_properties["density_kg_m3"],
                "youngs_modulus_pa": material_properties["youngs_modulus_pa"],
                "poissons_ratio": material_properties["poissons_ratio"],
            },
        }

    fea, engineering_criteria, optimization_problem, derived_assumptions = _approved_fea_sections(
        spec, geometry_kind, geometry_values, material_properties
    )
    assumptions.extend(derived_assumptions)
    if fea is not None:
        design_specification["fea"] = fea
    if engineering_criteria is not None:
        design_specification["engineering_criteria"] = engineering_criteria
    if optimization_problem is not None:
        design_specification["optimization_problem"] = optimization_problem

    images = base.get("user_images")
    if isinstance(images, list):
        safe_images = [item for item in images if isinstance(item, dict)]
        if safe_images:
            design_specification["user_images"] = safe_images
    design_specification["requirements_approval"] = {
        "spec_hash": validated.spec_hash,
        "mode": validated.mode,
        "approved_at": approved_at,
    }
    return design_specification


# ---------------------------------------------------------------------------
# LLM-backed conversation agent
# ---------------------------------------------------------------------------

_ASSISTANT_REPAIR_NOTE = (
    "\n\nCORRECTION_REQUIRED: The previous response did not match the required schema. "
    "Return one JSON object matching the schema exactly. Use only the allowed field keys "
    "in updates. Do not include commentary outside the JSON object."
)


class RequirementsConversationAgent:
    """Uses the configured LLM only for interpretation; state changes are deterministic."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm
        self._last_provider_provenance: dict[str, Any] | None = None

    @staticmethod
    def _prompt(request: RequirementsChatRequest) -> str:
        spec = request.specification.model_dump(mode="json")
        # Only show fields that already have a value. Sending a long list of
        # "missing" states makes smaller local models try to fill them with
        # invented text, especially in strict mode.
        states = {
            key: request.field_states[key].model_dump(mode="json")
            for key in FIELD_KEYS
            if key in request.field_states
            and not _is_missing(_field_value(request.specification, key))
        }
        numeric_hints = "; ".join(
            f"{key} in {meta['unit']}" for key, meta in NUMERIC_FIELDS.items()
        )
        transcript_lines = []
        for turn in request.conversation:
            speaker = "User" if turn.role == "user" else "Assistant"
            transcript_lines.append(f"{speaker}: {turn.content}")
        transcript = "\n".join(transcript_lines)

        if request.mode == "strict":
            mode_instructions = (
                "MODE: strict.\n"
                "- Extract only values explicitly stated by the user. Never invent, estimate, "
                "default, or infer missing dimensions, loads, stresses, weights, materials, "
                "operating conditions, or constraints.\n"
                "- Do not emit ai_proposed or assumption updates in strict mode.\n"
                "- Use origin 'user_explicit' only when the user's own messages state the value; "
                "set source_quote to the relevant user words.\n"
                "- If the user explicitly changes a value, emit a user_explicit update. If the "
                "request is infeasible, contradictory, or uses an unsupported component type, "
                "explain the issue and list it in conflicts rather than relaxing constraints.\n"
                "- Ask prioritized, specific clarification questions for missing required "
                "information. Never re-ask for information already present in the current "
                "specification.\n"
                "- Never claim that a value was recorded unless it is included in updates. "
                "Keep assistant_message concise and natural."
            )
        else:
            mode_instructions = (
                "MODE: creative.\n"
                "- You may propose engineering-sensible values for missing fields using origin "
                "'ai_proposed' (a proposal) or 'assumption' (an assumption), with reasoning.\n"
                "- Clearly label proposals and assumptions in assistant_message. Never present "
                "unverified proposals as validated facts or claim engineering validation.\n"
                "- Never overwrite or silently replace an existing user_provided value. If an "
                "alternative conflicts with a user value, report it in conflicts and explain it "
                "in assistant_message; do not emit an update that replaces the user value.\n"
                "- Use origin 'user_explicit' only for values actually written by the user.\n"
                "- Ask prioritized clarification questions only where user input is still needed. "
                "Never re-ask for information already present in the current specification."
            )

        return (
            "You are AeroGuard's conversational engineering requirements assistant. "
            "Interpret the conversation and return structured field updates for the canonical "
            "requirements JSON. The backend performs deterministic validation; you do not "
            "perform engineering validation.\n\n"
            + mode_instructions
            + (
                f"\n\nThe user attached {len(request.images)} reference image(s). Inspect them together with the text. "
                "Use only clearly visible labels or dimensions as explicit values; never estimate scale from pixels. "
                "Ask for clarification when a drawing is ambiguous or a value is unreadable. "
                "When the user asks only to describe an image, describe visible content in assistant_message "
                "and do not create requirements updates."
                if request.images else ""
            )
            + "\n\nSupported component types: "
            + ", ".join(SUPPORTED_COMPONENT_TYPES)
            + ".\nAllowed field keys and numeric units: "
            + numeric_hints
            + ".\nField guidance:\n"
            + "- component_type: one of the supported component types, for example 'Wing rib'.\n"
            + "- material_preference: a material name, for example 'Aluminum 7075-T6'.\n"
            + "- dimensions.height, dimensions.flange_width, dimensions.web_thickness, "
            + "dimensions.flange_thickness: I-beam/spar cross-section dimensions in mm. "
            + "Record them separately from the generic envelope whenever the user states them.\n"
            + "- design_objective, operating_conditions, performance_requirements, "
            + "manufacturing_constraints, other_constraints: concise text grounded in the user's wording.\n"
            + "- For numeric fields return only the number in the required unit (for example '150' for length in mm).\n"
            + "Every 'set' update must include a non-empty, user-grounded value. Leave the value empty only for a 'clear' update.\n"
            + "\nCURRENT SPECIFICATION:\n"
            + json.dumps(spec, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n\nCURRENT FIELD STATES:\n"
            + json.dumps(states, indent=2, ensure_ascii=False, sort_keys=True)
            + (
                "\nOnly fields that already have a value are listed. A field that is "
                "absent is missing: do not invent a value for it unless the latest user "
                "message explicitly provides one.\n"
                if states
                else "\nNo fields have been provided yet. Do not invent values; only "
                "record values explicitly stated in the latest user message.\n"
            )
            + "\n\nCONVERSATION (oldest to newest):\n"
            + transcript
            + "\n\nReturn only the structured JSON response.\n\nINPUT_DATA_JSON:\n"
            + json.dumps(
                {
                    "mode": request.mode,
                    "project_name": request.project_name,
                    "conversation": [turn.model_dump(mode="json") for turn in request.conversation],
                    "specification": spec,
                    "field_states": states,
                    "supported_component_types": list(SUPPORTED_COMPONENT_TYPES),
                    "field_keys": list(FIELD_KEYS),
                },
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            )
        )

    def _request_turn(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[RequirementsImage],
    ) -> RequirementsAssistantTurn:
        image_payload = [image.model_dump(mode="json") for image in images]
        raw = (
            self.llm.complete_structured(prompt, schema, images=image_payload)
            if image_payload
            else self.llm.complete_structured(prompt, schema)
        )
        self._last_provider_provenance = getattr(self.llm, "last_provider_info", None)
        return RequirementsAssistantTurn.model_validate(raw)

    def chat(self, request: RequirementsChatRequest) -> RequirementsStateResponse:
        prompt = self._prompt(request)
        schema = RequirementsAssistantTurn.model_json_schema()
        try:
            turn = self._request_turn(prompt, schema, request.images)
        except (ValidationError, ValueError):
            # Schema-invalid model output gets one repair attempt. Provider/transport
            # errors are RuntimeError subclasses and propagate immediately.
            self._last_provider_provenance = getattr(
                self.llm, "last_provider_info", None
            )
            try:
                turn = self._request_turn(prompt + _ASSISTANT_REPAIR_NOTE, schema, request.images)
            except (ValidationError, ValueError) as exc:
                raise InvalidAssistantResponseError(
                    "The language model returned a response that did not match the requirements schema."
                ) from exc
        response = process_assistant_turn(request, turn)
        response.provider_provenance = self._last_provider_provenance
        return response
