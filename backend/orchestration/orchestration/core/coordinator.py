from __future__ import annotations

import re
from typing import Any


class Coordinator:
    _AERODYNAMIC_TERMS = (
        "aerodynamic", "aerodynamics", "airflow", "airfoil", "airspeed", "air density",
        "dynamic pressure", "lift", "drag", "reynolds", "aspect ratio",
        "pressure distribution", "flow field",
    )
    _STRUCTURAL_TERMS = (
        "structural", "structure", "stress", "bending", "shear", "factor of safety",
        "load case", "load cases", "buckling", "fatigue", "deformation", "deflection",
        "axial load", "structural integrity",
    )
    _MATERIAL_TERMS = (
        "material", "materials", "alloy", "alloys", "composite", "composites", "young's modulus",
        "youngs modulus", "yield strength", "tensile strength",
        "material property", "material properties", "material selection",
    )
    _OPTIMIZATION_TERMS = (
        "optimize", "optimization", "improve the design", "design improvement",
        "minimize", "minimise", "maximize", "maximise", "reduce mass", "reduce weight",
        "compare design alternatives", "compare candidate designs", "design trade-off",
        "design tradeoff", "compare these design alternatives", "compare the design alternatives",
    )
    _VALIDATION_TERMS = (
        "validate", "validation", "verify", "verifying", "verification", "consistency check",
        "consistency checking", "consistency review", "cross-agent consistency", "check consistency",
        "review engineering results", "review engineering result", "review engineering outputs",
        "review the engineering results", "engineering result review",
        "check engineering results", "audit engineering results",
    )
    _GEOMETRY_TERMS = (
        "geometry", "geometric", "geometry generation", "cad model", "parametrics",
        "parametric model", "3d model", "solid model", "step file", "glb",
        "wing rib", "rib model", "airfoil profile", "component geometry",
    )

    @classmethod
    def has_geometry_definition(cls, design_specification: dict[str, Any]) -> bool:
        if not isinstance(design_specification, dict):
            return False
        geometry = design_specification.get("geometry")
        if isinstance(geometry, dict) and geometry:
            return True
        for section_name in ("cfd", "fea"):
            section = design_specification.get(section_name)
            if isinstance(section, dict):
                nested = section.get("geometry")
                if isinstance(nested, dict) and nested:
                    return True
        problem = design_specification.get("optimization_problem")
        if isinstance(problem, dict):
            baseline = problem.get("base_geometry")
            if isinstance(baseline, dict) and baseline:
                return True
        return False

    @classmethod
    def requires_geometry(cls, user_request: str, design_specification: dict[str, Any]) -> bool:
        """Select canonical geometry generation when geometry is defined or requested."""
        if cls.has_geometry_definition(design_specification):
            return True
        searchable = (user_request + " " + str(design_specification)).casefold()
        return any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", searchable)
            for term in cls._GEOMETRY_TERMS
        )

    @classmethod
    def requires_aerodynamics(cls, user_request: str, design_specification: dict[str, Any]) -> bool:
        """Select aerodynamic work only when the request/specification names that scope."""
        searchable = user_request + " " + str(design_specification)
        normalized = searchable.casefold()
        return any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", normalized)
            for term in cls._AERODYNAMIC_TERMS
        )

    @classmethod
    def requires_structures(cls, user_request: str, design_specification: dict[str, Any]) -> bool:
        """Select structural work only when the request/specification names that scope."""
        searchable = (user_request + " " + str(design_specification)).casefold()
        return any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", searchable)
            for term in cls._STRUCTURAL_TERMS
        )

    @classmethod
    def requires_materials(cls, user_request: str, design_specification: dict[str, Any]) -> bool:
        """Select material assessment only when the request or specification identifies it."""
        searchable = (user_request + " " + str(design_specification)).casefold()
        return any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", searchable)
            for term in cls._MATERIAL_TERMS
        )

    @classmethod
    def requires_optimization(cls, user_request: str, design_specification: dict[str, Any]) -> bool:
        """Select bounded optimization only when improvement/comparison is explicit."""
        searchable = (user_request + " " + str(design_specification)).casefold()
        return any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", searchable)
            for term in cls._OPTIMIZATION_TERMS
        )

    @classmethod
    def requires_validation(cls, user_request: str, design_specification: dict[str, Any]) -> bool:
        """Select independent output validation only when the user requests it."""
        searchable = (user_request + " " + str(design_specification)).casefold()
        return any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", searchable)
            for term in cls._VALIDATION_TERMS
        )

    def create_plan(self, user_request: str, design_specification: dict[str, Any]) -> dict[str, Any]:
        objectives = [
            "Convert the engineering objective into a structured requirements set",
            "Independently validate completeness, constraints and unresolved assumptions",
        ]
        return {
            "workflow": "requirements_completeness",
            "workflow_version": "1",
            "objectives": objectives,
            "agent_sequence": ["requirements", "completeness_review"],
            "parallel": False,
            "approval_required": False,
            "success_criteria": [
                "All agent outputs satisfy their typed contracts",
                "No required engineering result is inferred without evidence",
            ],
            "source_request": user_request,
            "design_specification_provided": bool(design_specification),
        }
