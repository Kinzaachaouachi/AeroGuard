"""Geometry modification for design optimization (OPT-02).

Generates controlled modifications to component geometry by varying design
variables (length, width, thickness) and re-running FreeCAD to produce a
new STEP artifact for each candidate design.

The FreeCAD macro reads a JSON request with design variables and emits a
parametric rectangular plate.  Candidate generation is deterministic: each
combination of design variable values produces exactly one STEP file.
"""

from __future__ import annotations

import json
import os
import sys
from itertools import product
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


# ---------------------------------------------------------------------------
# FreeCAD macro (written to disk and executed headlessly)
# ---------------------------------------------------------------------------

FREECAD_PARAMETRIC_PLATE_MACRO = r'''"""Headless FreeCAD macro for a parametric rectangular plate.

Reads a JSON request from stdin with design variables and exports a STEP
file with the modified geometry.
"""

import json
import math
import os
import sys

import FreeCAD as App
import Part


RESULT_PREFIX = "AEROGUARD_FREECAD_PARAM_RESULT:"


def positive_dimension(request, field, default=None):
    value = request.get(field, default)
    if value is None:
        if default is None:
            raise ValueError(f"{field} is required.")
        return float(default)
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite length, not a boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a finite length.")
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be a positive finite length.")
    return number


try:
    request = json.load(sys.stdin)

    length_mm = positive_dimension(request, "length_mm")
    width_mm = positive_dimension(request, "width_mm")
    thickness_mm = positive_dimension(request, "thickness_mm")

    document = App.newDocument("AeroGuardParametricPlate")
    plate = document.addObject("Part::Box", "ParametricPlate")
    plate.Label = "Parametric Plate"
    plate.Length = length_mm
    plate.Width = width_mm
    plate.Height = thickness_mm
    document.recompute()

    shape = plate.Shape
    if shape.isNull() or not shape.isValid():
        raise ValueError("FreeCAD did not produce a valid solid shape.")
    solid_count = len(shape.Solids)
    if solid_count != 1:
        raise ValueError("Expected one solid from the parametric plate feature.")

    bounds = shape.BoundBox
    bounding_box = {
        "length_mm": float(bounds.XLength),
        "width_mm": float(bounds.YLength),
        "thickness_mm": float(bounds.ZLength),
    }
    parameters = {
        "length_mm": length_mm,
        "width_mm": width_mm,
        "thickness_mm": thickness_mm,
    }
    for key in parameters:
        if not math.isclose(parameters[key], bounding_box[key], rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("FreeCAD bounding dimensions differ from the requested dimensions.")

    volume_mm3 = float(shape.Volume)
    expected_volume = length_mm * width_mm * thickness_mm
    if not math.isfinite(volume_mm3) or volume_mm3 <= 0:
        raise ValueError("FreeCAD did not return a finite positive solid volume.")
    if not math.isclose(volume_mm3, expected_volume, rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError("FreeCAD solid volume differs from the rectangular plate volume.")

    native_path = os.path.join(os.getcwd(), "candidate.FCStd")
    step_path = os.path.join(os.getcwd(), "candidate.step")
    document.recompute()
    document.saveAs(native_path)
    Part.export([plate], step_path)
    for output_path in (native_path, step_path):
        if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
            raise RuntimeError("FreeCAD did not produce a non-empty geometry export.")

    version_parts = App.Version()
    freecad_version = ".".join(str(part) for part in version_parts[:3])
    result = {
        "shape_type": "rectangular_plate",
        "parameters_mm": parameters,
        "bounding_box_mm": bounding_box,
        "volume_mm3": volume_mm3,
        "freecad_version": freecad_version,
        "shape_valid": True,
        "solid_count": solid_count,
    }
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True, separators=(",", ":")))
except Exception as error:
    sys.stderr.write("FreeCAD parametric geometry operation failed: {}\n".format(error))
    raise
'''


class GeometryModificationRequest(BaseModel):
    """Request to generate one candidate geometry."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    design_variables: dict[str, float] = Field(
        description="Variable name -> value mapping for this candidate."
    )
    base_geometry: dict[str, float] = Field(
        description="Baseline geometry values (length_mm, width_mm, thickness_mm)."
    )
    output_step_name: str = Field(default="candidate.step")
    output_fcstd_name: str = Field(default="candidate.FCStd")


class GeometryModificationResult(BaseModel):
    """Result of generating one candidate geometry."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    design_variables: dict[str, float]
    step_artifact_path: str | None = None
    fcstd_artifact_path: str | None = None
    bounding_box_mm: dict[str, float] | None = None
    volume_mm3: float | None = None
    freecad_version: str | None = None
    status: str = "pending"
    error: str | None = None


class CandidateGenerator:
    """Generates candidate designs by combining design variable values.

    For continuous variables, a grid of values between minimum and maximum
    is generated.  For discrete variables, each step value is used.
    The total number of candidates is capped by ``max_candidates``.
    """

    def __init__(
        self,
        design_variables: list[dict[str, Any]],
        max_candidates: int = 10,
    ) -> None:
        self.design_variables = design_variables
        self.max_candidates = max_candidates

    def _variable_values(self, variable: dict[str, Any]) -> list[float]:
        """Generate candidate values for one design variable."""
        name = variable["name"]
        var_type = variable.get("variable_type", "continuous")
        current = variable.get("current_value")
        minimum = variable.get("minimum")
        maximum = variable.get("maximum")
        step = variable.get("step")

        if current is None:
            # No baseline: use midpoint of bounds or default grid.
            if minimum is not None and maximum is not None:
                current = (minimum + maximum) / 2.0
            else:
                raise ValueError(
                    f"Design variable '{name}' has no current_value or bounds."
                )

        values: set[float] = {float(current)}

        if minimum is not None and maximum is not None:
            if var_type == "discrete" and step is not None:
                # Discrete: step from minimum to maximum.
                value = minimum
                while value <= maximum + 1e-12:
                    values.add(round(value, 10))
                    value += step
            else:
                # Continuous: current, min, max, and quarter points.
                values.add(float(minimum))
                values.add(float(maximum))
                quarter = (maximum - minimum) / 4.0
                for i in range(1, 4):
                    values.add(round(minimum + i * quarter, 10))
        elif minimum is not None:
            values.add(float(minimum))
        elif maximum is not None:
            values.add(float(maximum))

        # Filter to bounds if defined.
        bounded = sorted(
            v for v in values
            if (minimum is None or v >= minimum - 1e-9)
            and (maximum is None or v <= maximum + 1e-9)
        )
        return bounded if bounded else [float(current)]

    def generate(self) -> list[dict[str, float]]:
        """Generate candidate design variable combinations.

        Returns a list of dicts, each mapping variable name -> value.
        The total is capped at ``max_candidates``.
        """
        variable_names = [v["name"] for v in self.design_variables]
        value_lists = [self._variable_values(v) for v in self.design_variables]

        # Cartesian product, capped at max_candidates.
        candidates: list[dict[str, float]] = []
        for combination in product(*value_lists):
            if len(candidates) >= self.max_candidates:
                break
            candidates.append(dict(zip(variable_names, combination, strict=False)))

        # Always include the baseline (current values) as the first candidate.
        baseline = {}
        for v in self.design_variables:
            cv = v.get("current_value")
            if cv is not None:
                baseline[v["name"]] = float(cv)
        if baseline and baseline not in candidates:
            candidates.insert(0, baseline)

        return candidates[: self.max_candidates]


def write_parametric_macro(path: str | Path) -> Path:
    """Write the FreeCAD parametric plate macro to ``path``."""
    macro_path = Path(path)
    macro_path.write_text(FREECAD_PARAMETRIC_PLATE_MACRO, encoding="utf-8")
    return macro_path


def generate_candidate_geometries(
    design_variables: list[dict[str, Any]],
    max_candidates: int = 10,
) -> list[dict[str, float]]:
    """Convenience: generate candidate design variable combinations."""
    generator = CandidateGenerator(design_variables, max_candidates=max_candidates)
    return generator.generate()
