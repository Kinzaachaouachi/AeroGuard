"""Engineering evaluation criteria and combined evaluation results.

Defines measurable aerodynamic and structural requirements (ENG-01),
a CFD-to-FEA load transfer mechanism (ENG-02), and a combined
evaluation that compares simulation results against criteria
(ENG-03) with PASS / FAIL / INDETERMINATE statuses.

All models are plain data contracts: they carry no computation logic
beyond validation.  Evaluation logic lives in
:mod:`orchestration.engineering_evaluation`.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Statuses
# ---------------------------------------------------------------------------

CriterionStatus = Literal["PASS", "FAIL", "INDETERMINATE"]
EvaluationStatus = Literal["PASS", "FAIL", "INDETERMINATE", "NOT_ASSESSED"]


# ---------------------------------------------------------------------------
# ENG-01 — Engineering criteria
# ---------------------------------------------------------------------------


class EngineeringCriterion(BaseModel):
    """A single measurable requirement with a threshold and acceptance rule.

    ``operator`` is one of ``"<="``, ``">="``, ``"=="``.  The criterion is
    satisfied when the measured value compares against ``threshold`` using
    ``operator``.  ``mandatory`` distinguishes hard requirements from
    optional performance targets: a FAIL on a mandatory criterion fails the
    overall evaluation, while an optional FAIL only degrades it.
    """

    model_config = ConfigDict(extra="forbid")

    criterion_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="")
    discipline: Literal["aerodynamics", "structures", "materials", "combined"]
    quantity: str = Field(
        min_length=1,
        max_length=64,
        description=(
            "Physical quantity being constrained, e.g. 'drag_coefficient', "
            "'von_mises_stress', 'maximum_displacement', 'safety_factor'."
        ),
    )
    unit: str = Field(
        min_length=1,
        max_length=32,
        description=(
            "Expected SI unit of the measured value, e.g. 'dimensionless', "
            "'Pa', 'm', 'MPa', 'mm'."
        ),
    )
    operator: Literal["<=", ">=", "=="] = Field(
        description=(
            "Comparison operator: '<=' means value must not exceed threshold "
            "(maximum limits), '>=' means value must meet or exceed "
            "threshold (minimum limits), '==' means value must equal "
            "threshold."
        ),
    )
    threshold: float = Field(
        description="Acceptance threshold in the criterion's unit."
    )
    mandatory: bool = Field(
        default=True,
        description=(
            "When True, a FAIL on this criterion causes the overall "
            "evaluation to FAIL.  When False, it only degrades the "
            "overall status."
        ),
    )
    evidence_required: bool = Field(
        default=True,
        description=(
            "When True, the criterion needs a corresponding simulation "
            "result with valid provenance to be assessed; without it the "
            "status is INDETERMINATE rather than PASS."
        ),
    )
    tolerance_percent: float | None = Field(
        default=None,
        ge=0,
        le=100,
        description=(
            "Optional relative tolerance around the threshold.  A measured "
            "value within ``tolerance_percent`` of the threshold is "
            "treated as satisfying the criterion."
        ),
    )

    @field_validator("threshold")
    @classmethod
    def _threshold_finite(cls, value: float) -> float:
        if value != value or value in (float("inf"), float("-inf")):  # noqa: PLR0133
            raise ValueError("Threshold must be a finite number.")
        return value

    def evaluates(self, measured_value: float | None) -> CriterionStatus:
        """Return the criterion status for a measured value.

        ``None`` or non-finite measured values yield INDETERMINATE
        (insufficient evidence is never treated as a pass).
        """
        if measured_value is None:
            return "INDETERMINATE"
        try:
            measured = float(measured_value)
        except (TypeError, ValueError):
            return "INDETERMINATE"
        if measured != measured or measured in (float("inf"), float("-inf")):  # noqa: PLR0133
            return "INDETERMINATE"

        threshold = self.threshold
        if self.tolerance_percent is not None and self.tolerance_percent > 0:
            tolerance = abs(threshold) * self.tolerance_percent / 100.0
            low = threshold - tolerance
            high = threshold + tolerance
            if self.operator == "<=":
                return "PASS" if measured <= high else "FAIL"
            if self.operator == ">=":
                return "PASS" if measured >= low else "FAIL"
            # "=="
            return "PASS" if low <= measured <= high else "FAIL"

        if self.operator == "<=":
            return "PASS" if measured <= threshold else "FAIL"
        if self.operator == ">=":
            return "PASS" if measured >= threshold else "FAIL"
        return "PASS" if measured == threshold else "FAIL"


class AerodynamicCriteria(BaseModel):
    """Aerodynamic performance constraints (ENG-01)."""

    model_config = ConfigDict(extra="forbid")

    max_drag_coefficient: EngineeringCriterion | None = None
    min_lift_coefficient: EngineeringCriterion | None = None
    max_pressure_pa: EngineeringCriterion | None = None
    min_pressure_pa: EngineeringCriterion | None = None
    additional: list[EngineeringCriterion] = Field(default_factory=list)

    def all_criteria(self) -> list[EngineeringCriterion]:
        criteria: list[EngineeringCriterion] = []
        for field in (
            self.max_drag_coefficient,
            self.min_lift_coefficient,
            self.max_pressure_pa,
            self.min_pressure_pa,
        ):
            if field is not None:
                criteria.append(field)
        criteria.extend(self.additional)
        return criteria


class StructuralCriteria(BaseModel):
    """Structural strength and deformation constraints (ENG-01)."""

    model_config = ConfigDict(extra="forbid")

    max_von_mises_stress_pa: EngineeringCriterion | None = None
    max_displacement_m: EngineeringCriterion | None = None
    min_safety_factor: EngineeringCriterion | None = None
    material_yield_strength_pa: EngineeringCriterion | None = None
    material_ultimate_strength_pa: EngineeringCriterion | None = None
    additional: list[EngineeringCriterion] = Field(default_factory=list)

    def all_criteria(self) -> list[EngineeringCriterion]:
        criteria: list[EngineeringCriterion] = []
        for field in (
            self.max_von_mises_stress_pa,
            self.max_displacement_m,
            self.min_safety_factor,
            self.material_yield_strength_pa,
            self.material_ultimate_strength_pa,
        ):
            if field is not None:
                criteria.append(field)
        criteria.extend(self.additional)
        return criteria


class EngineeringCriteria(BaseModel):
    """Complete engineering evaluation requirements (ENG-01).

    Combines aerodynamic and structural criteria plus any cross-discipline
    constraints.  Stored on ``EngineeringExecutionState.engineering_criteria``
    so criteria travel with the execution through the workflow.
    """

    model_config = ConfigDict(extra="forbid")

    criteria_id: str = Field(default_factory=lambda: str(uuid4()))
    aerodynamics: AerodynamicCriteria = Field(default_factory=AerodynamicCriteria)
    structures: StructuralCriteria = Field(default_factory=StructuralCriteria)
    additional: list[EngineeringCriterion] = Field(default_factory=list)
    evaluation_conditions: str = Field(
        default="",
        description=(
            "Free-text description of conditions under which the criteria "
            "apply (e.g. flight Mach number, altitude, load case)."
        ),
    )

    def all_criteria(self) -> list[EngineeringCriterion]:
        criteria: list[EngineeringCriterion] = []
        criteria.extend(self.aerodynamics.all_criteria())
        criteria.extend(self.structures.all_criteria())
        criteria.extend(self.additional)
        return criteria

    def mandatory_criteria(self) -> list[EngineeringCriterion]:
        return [c for c in self.all_criteria() if c.mandatory]

    def optional_criteria(self) -> list[EngineeringCriterion]:
        return [c for c in self.all_criteria() if not c.mandatory]


# ---------------------------------------------------------------------------
# ENG-02 — Load transfer contract
# ---------------------------------------------------------------------------


class PressureDatum(BaseModel):
    """A single pressure measurement on a CFD surface element."""

    model_config = ConfigDict(extra="forbid")

    element_id: int
    face_node_ids: list[int]
    pressure_pa: float | None = None
    pressure_kinematic_m2_s2: float | None = None
    is_kinematic: bool = False
    area_m2: float | None = None
    normal_x: float | None = None
    normal_y: float | None = None
    normal_z: float | None = None
    centroid_x: float | None = None
    centroid_y: float | None = None
    centroid_z: float | None = None


class CfdPressureSurface(BaseModel):
    """Pressures extracted from a CFD surface, ready for transfer to FEA."""

    model_config = ConfigDict(extra="forbid")

    surface_name: str
    fluid_density_kg_m3: float | None = None
    reference_pressure_pa: float | None = None
    pressure_is_kinematic: bool = False
    datums: list[PressureDatum] = Field(default_factory=list)
    total_area_m2: float | None = None
    extraction_source: str | None = None


class FeaPressureLoad(BaseModel):
    """A pressure load expressed for the structural model (ENG-02 output)."""

    model_config = ConfigDict(extra="forbid")

    surface_name: str
    element_id: int
    pressure_pa: float
    force_x_n: float
    force_y_n: float
    force_z_n: float
    centroid_x_m: float
    centroid_y_m: float
    centroid_z_m: float
    normal_x: float
    normal_y: float
    normal_z: float
    area_m2: float
    source_datum_id: int | None = None


class LoadTransferResult(BaseModel):
    """Result of transferring CFD pressures to FEA loads (ENG-02)."""

    model_config = ConfigDict(extra="forbid")

    transfer_id: str = Field(default_factory=lambda: str(uuid4()))
    source_cfd_surface: CfdPressureSurface
    target_fea_surface: str
    loads: list[FeaPressureLoad] = Field(default_factory=list)
    total_force_x_n: float = 0.0
    total_force_y_n: float = 0.0
    total_force_z_n: float = 0.0
    conversion_applied: bool = False
    conversion_density_kg_m3: float | None = None
    surface_coverage_percent: float | None = None
    validation_notes: list[str] = Field(default_factory=list)
    status: CriterionStatus = "INDETERMINATE"


# ---------------------------------------------------------------------------
# ENG-03 — Combined evaluation
# ---------------------------------------------------------------------------


class CriterionEvaluation(BaseModel):
    """Result of evaluating one criterion against measured evidence."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    name: str
    discipline: str
    quantity: str
    unit: str
    operator: str
    threshold: float
    measured_value: float | None = None
    measured_unit: str | None = None
    status: CriterionStatus
    mandatory: bool
    evidence_reference: str | None = None
    notes: str = ""


class EngineeringEvaluation(BaseModel):
    """Unified engineering evaluation report (ENG-03).

    Compares CFD and FEA simulation results against the ENG-01 criteria,
    computes safety factors and margins, and assigns PASS / FAIL /
    INDETERMINATE status to every criterion plus an overall status.
    """

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str = Field(default_factory=lambda: str(uuid4()))
    criteria_id: str | None = None
    overall_status: EvaluationStatus = "NOT_ASSESSED"
    criterion_evaluations: list[CriterionEvaluation] = Field(default_factory=list)
    safety_factors: dict[str, float] = Field(default_factory=dict)
    strength_margins: dict[str, float] = Field(default_factory=dict)
    passed_count: int = 0
    failed_count: int = 0
    indeterminate_count: int = 0
    not_assessed_count: int = 0
    summary: str = ""
    recommendations: list[str] = Field(default_factory=list)
    evidence_summary: str = ""
    load_transfer: LoadTransferResult | None = None

    @model_validator(mode="after")
    def _validate_counts(self) -> "EngineeringEvaluation":
        total = (
            self.passed_count
            + self.failed_count
            + self.indeterminate_count
            + self.not_assessed_count
        )
        if total != len(self.criterion_evaluations):
            raise ValueError(
                "Criterion status counts do not match the number of evaluations."
            )
        return self