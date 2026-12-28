"""Optimization problem definition (OPT-01).

Defines design variables, objectives, and constraints for engineering
design optimization.  All models are plain data contracts: validation
logic lives here, while candidate generation, evaluation, and selection
live in separate modules.

A design optimization problem has the form::

    minimize/maximize  f(x)  (objectives)
    subject to         g(x) <= 0  (constraints)
    x_min <= x <= x_max  (design variable bounds)

where ``x`` is the vector of design variables.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


VariableType = Literal["continuous", "discrete"]
ConstraintOperator = Literal["<=", "<", ">=", ">", "=="]


class DesignVariable(BaseModel):
    """A single design variable with bounds and optional current value.

    ``current_value`` is the baseline from the original design.
    ``minimum`` and ``maximum`` define the feasible exploration range.
    ``step`` is the granularity for discrete variables (optional).
    """

    model_config = ConfigDict(extra="forbid")

    variable_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(min_length=1, max_length=64)
    variable_type: VariableType = "continuous"
    unit: str | None = Field(
        default=None,
        max_length=32,
        description="SI unit of the design variable (e.g. 'm', 'mm', 'kg').",
    )
    current_value: float | None = Field(
        default=None,
        description="Baseline value from the original design.",
    )
    minimum: float | None = Field(
        default=None,
        description="Lower bound (inclusive). Required for bounded optimization.",
    )
    maximum: float | None = Field(
        default=None,
        description="Upper bound (inclusive). Required for bounded optimization.",
    )
    step: float | None = Field(
        default=None,
        gt=0,
        description="Step size for discrete variables (ignored for continuous).",
    )
    source_reference: str = Field(
        min_length=1,
        description="Where this variable was defined (e.g. design_specification.design_variables[0]).",
    )

    @field_validator("minimum", "maximum", "current_value", "step", mode="before")
    @classmethod
    def _reject_boolean(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Design variable values must be finite numbers, not booleans.")
        return value

    @model_validator(mode="after")
    def _validate_bounds(self) -> "DesignVariable":
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError(
                    f"Design variable '{self.name}': minimum ({self.minimum}) "
                    f"exceeds maximum ({self.maximum})."
                )
        if (
            self.current_value is not None
            and self.minimum is not None
            and self.current_value < self.minimum
        ):
            raise ValueError(
                f"Design variable '{self.name}': current_value ({self.current_value}) "
                f"is below minimum ({self.minimum})."
            )
        if (
            self.current_value is not None
            and self.maximum is not None
            and self.current_value > self.maximum
        ):
            raise ValueError(
                f"Design variable '{self.name}': current_value ({self.current_value}) "
                f"is above maximum ({self.maximum})."
            )
        return self

    def is_bounded(self) -> bool:
        """Return True when both minimum and maximum are defined."""
        return self.minimum is not None and self.maximum is not None

    def clamp(self, value: float) -> float:
        """Clamp a value to the variable bounds."""
        if self.minimum is not None:
            value = max(value, self.minimum)
        if self.maximum is not None:
            value = min(value, self.maximum)
        return value


class OptimizationObjective(BaseModel):
    """A single optimization objective with direction and optional target.

    ``direction`` is ``"minimize"`` or ``"maximize"``.
    ``target`` is an aspirational value (not a hard constraint).
    """

    model_config = ConfigDict(extra="forbid")

    objective_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(min_length=1, max_length=64)
    metric_key: str = Field(
        min_length=1,
        description=(
            "Normalized metric key used to match simulation results "
            "(e.g. 'mass', 'vonmisesstress', 'maximaldisplacement')."
        ),
    )
    direction: Literal["minimize", "maximize"]
    unit: str | None = Field(
        default=None,
        max_length=32,
        description="Expected SI unit of the objective value.",
    )
    target: float | None = Field(
        default=None,
        description="Aspirational target value (not a hard constraint).",
    )
    weight: float = Field(
        default=1.0,
        gt=0,
        description="Relative weight when combining multiple objectives.",
    )
    source_reference: str = Field(min_length=1)

    @field_validator("target", mode="before")
    @classmethod
    def _reject_boolean_target(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Objective target must be a finite number, not a boolean.")
        return value

    @model_validator(mode="after")
    def _validate_target(self) -> "OptimizationObjective":
        if self.target is not None and self.target != self.target:  # noqa: PLR0133
            raise ValueError("Objective target must be a finite number.")
        return self


class OptimizationConstraint(BaseModel):
    """A single constraint that a candidate design must satisfy.

    ``operator`` is one of ``"<="``, ``"<"``, ``">="``, ``">"``, ``"=="``.
    The constraint is satisfied when ``metric operator threshold`` is true.
    ``mandatory`` distinguishes hard constraints (failure rejects the
    candidate) from soft targets (failure only degrades the ranking).
    """

    model_config = ConfigDict(extra="forbid")

    constraint_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(min_length=1, max_length=64)
    metric_key: str = Field(
        min_length=1,
        description=(
            "Normalized metric key used to match simulation results "
            "(e.g. 'vonmisesstress', 'maximaldisplacement', 'safetyfactor')."
        ),
    )
    operator: ConstraintOperator
    threshold: float
    unit: str | None = Field(
        default=None,
        max_length=32,
        description="Expected SI unit of the constraint value.",
    )
    mandatory: bool = Field(
        default=True,
        description=(
            "When True, violating this constraint rejects the candidate. "
            "When False, it only degrades the candidate ranking."
        ),
    )
    source_reference: str = Field(min_length=1)

    @field_validator("threshold", mode="before")
    @classmethod
    def _reject_boolean_threshold(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Constraint threshold must be a finite number, not a boolean.")
        return value

    @model_validator(mode="after")
    def _validate_threshold(self) -> "OptimizationConstraint":
        if self.threshold != self.threshold:  # noqa: PLR0133
            raise ValueError("Constraint threshold must be a finite number.")
        return self

    def is_satisfied(self, measured_value: float | None) -> tuple[bool, str | None]:
        """Return (satisfied, reason) for a measured value.

        ``None`` or non-finite measured values yield (False, reason) because
        missing evidence cannot satisfy a constraint.
        """
        if measured_value is None:
            return False, f"No measured value for constraint '{self.name}'."
        try:
            measured = float(measured_value)
        except (TypeError, ValueError):
            return False, f"Invalid measured value for constraint '{self.name}'."
        if measured != measured or measured in (float("inf"), float("-inf")):  # noqa: PLR0133
            return False, f"Non-finite measured value for constraint '{self.name}'."

        passed = {
            "<=": measured <= self.threshold,
            "<": measured < self.threshold,
            ">=": measured >= self.threshold,
            ">": measured > self.threshold,
            "==": abs(measured - self.threshold) < 1e-9,
        }[self.operator]
        reason = (
            f"{measured:g} {self.unit or ''} {self.operator} {self.threshold:g} "
            f"{self.unit or ''}"
        )
        return passed, reason


class OptimizationProblem(BaseModel):
    """Complete optimization problem definition (OPT-01).

    Combines design variables, objectives, and constraints into a single
    problem that travels with the execution through the workflow.
    Stored on ``EngineeringExecutionState.optimization_problem``.
    """

    model_config = ConfigDict(extra="forbid")

    problem_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="")
    design_variables: list[DesignVariable] = Field(default_factory=list)
    objectives: list[OptimizationObjective] = Field(default_factory=list)
    constraints: list[OptimizationConstraint] = Field(default_factory=list)
    evaluation_conditions: str = Field(
        default="",
        description=(
            "Free-text description of evaluation conditions "
            "(e.g. flight Mach number, altitude, load case)."
        ),
    )
    max_candidates: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of candidate designs to generate and evaluate.",
    )
    max_iterations: int = Field(
        default=1,
        ge=1,
        le=50,
        description="Maximum number of optimization iterations (generations).",
    )

    @model_validator(mode="after")
    def _validate_problem(self) -> "OptimizationProblem":
        if not self.design_variables:
            raise ValueError("An optimization problem requires at least one design variable.")
        if not self.objectives:
            raise ValueError("An optimization problem requires at least one objective.")
        # Validate that all bounded variables have both bounds.
        for var in self.design_variables:
            if var.variable_type == "continuous" and not var.is_bounded():
                raise ValueError(
                    f"Continuous design variable '{var.name}' must have both minimum and maximum bounds."
                )
        # Validate that metric keys are unique within objectives and constraints.
        objective_keys = [o.metric_key for o in self.objectives]
        if len(objective_keys) != len(set(objective_keys)):
            raise ValueError("Objective metric keys must be unique.")
        constraint_keys = [c.metric_key for c in self.constraints]
        if len(constraint_keys) != len(set(constraint_keys)):
            raise ValueError("Constraint metric keys must be unique.")
        return self

    def bounded_variables(self) -> list[DesignVariable]:
        """Return design variables that have both bounds defined."""
        return [v for v in self.design_variables if v.is_bounded()]

    def unbounded_variables(self) -> list[DesignVariable]:
        """Return design variables missing bounds."""
        return [v for v in self.design_variables if not v.is_bounded()]

    def mandatory_constraints(self) -> list[OptimizationConstraint]:
        return [c for c in self.constraints if c.mandatory]

    def optional_constraints(self) -> list[OptimizationConstraint]:
        return [c for c in self.constraints if not c.mandatory]
