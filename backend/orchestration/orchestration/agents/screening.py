from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class EngineeringMeasurement(BaseModel):
    """Explicit scalar input with SI unit and source provenance."""

    value: float
    unit: str
    source_reference: str = Field(min_length=1)
    failure_mode: str | None = None

    @field_validator("value")
    @classmethod
    def finite_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Measurement value must be finite.")
        return value


class ScreeningCalculation(BaseModel):
    """A deterministic formula result or an explicit unavailability record."""

    name: str
    formula: str
    status: Literal["calculated", "unavailable"]
    inputs: dict[str, dict[str, Any]]
    value: float | None = None
    unit: str
    failure_mode: str | None = None
    missing_inputs: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("value")
    @classmethod
    def finite_result(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Calculated result must be finite.")
        return value


def input_record(measurement: EngineeringMeasurement | None) -> dict[str, Any] | None:
    if measurement is None:
        return None
    return {
        "value": measurement.value,
        "unit": measurement.unit,
        "source_reference": measurement.source_reference,
        **({"failure_mode": measurement.failure_mode} if measurement.failure_mode else {}),
    }


def unavailable_calculation(
    name: str,
    formula: str,
    unit: str,
    inputs: dict[str, dict[str, Any]],
    missing_inputs: list[str],
    *,
    failure_mode: str | None = None,
) -> ScreeningCalculation:
    return ScreeningCalculation(
        name=name,
        formula=formula,
        status="unavailable",
        inputs=inputs,
        unit=unit,
        failure_mode=failure_mode,
        missing_inputs=missing_inputs,
        limitations=["No value is inferred for missing or invalid inputs."],
    )


def validate_unit(name: str, measurement: EngineeringMeasurement, accepted: set[str]) -> None:
    if measurement.unit.strip().casefold() not in {unit.casefold() for unit in accepted}:
        expected = " or ".join(sorted(accepted))
        raise ValueError(f"{name} unit must be {expected}; got {measurement.unit!r}.")


def validate_positive(
    name: str,
    measurement: EngineeringMeasurement,
    *,
    allow_zero: bool = False,
) -> None:
    if measurement.value < 0 or (measurement.value == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}.")
