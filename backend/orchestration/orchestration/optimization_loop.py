"""Optimization evaluation loop (OPT-03).

Runs CFD and FEA on candidate designs generated from design variables.
For each candidate, the FreeCAD → Gmsh → CalculiX pipeline is executed
and the resulting numerical results (displacement, stress, etc.) are
collected for comparison and selection.

The loop is deterministic: each candidate design variable combination
produces exactly one evaluation result.  Failures are recorded per
candidate without aborting the entire loop.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .geometry.spec import (
    GEOMETRY_SPEC_VERSION,
    GeometryFeature,
    GeometrySpecificationV1,
    validate_geometry_spec,
)
from .engineering_criteria import EngineeringCriterion
from .optimization_problem import DesignVariable, OptimizationProblem
from .state.models import EngineeringExecutionState
from .tools.calculix import (
    CalculixDisplacementConstraint,
    CalculixParameters,
    CalculixService,
    CalculixSurfaceForce,
    CalculixVector3,
)
from .tools.freecad import FreeCADGeometryService, RectangularPlateParameters
from .tools.gmsh import (
    GmshMeshingService,
    GmshPlaneSurfaceSelector,
    GmshStructuralParameters,
)
from .tools.registry import ToolRegistry
from .tools.runner import ArtifactReference, ToolRunner
from .tools.sculta import SCULTA_TOOL_ID, ScultaGeometryService


class CandidateEvaluation(BaseModel):
    """Result of evaluating one candidate design."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    design_variables: dict[str, float] = Field(
        description="Variable name -> value for this candidate."
    )
    status: str = "pending"  # pending, succeeded, failed, skipped
    freecad_result: dict[str, Any] | None = None
    geometry_result: dict[str, Any] | None = None
    source_step_sha256: str | None = None
    geometry_spec_version: str | None = None
    geometry_provenance: dict[str, Any] | None = None
    gmsh_result: dict[str, Any] | None = None
    calculix_result: dict[str, Any] | None = None
    numerical_results: dict[str, float | None] = Field(
        default_factory=dict,
        description="Extracted metric name -> value (e.g. max displacement m, max stress Pa).",
    )
    constraint_assessments: list[dict[str, Any]] = Field(default_factory=list)
    all_constraints_satisfied: bool = False
    error: str | None = None


class OptimizationLoopResult(BaseModel):
    """Result of evaluating all candidate designs."""

    model_config = ConfigDict(extra="forbid")

    problem_id: str
    total_candidates: int = 0
    evaluated_candidates: int = 0
    succeeded_candidates: int = 0
    failed_candidates: int = 0
    feasible_candidates: int = 0
    candidate_evaluations: list[CandidateEvaluation] = Field(default_factory=list)
    best_candidate_id: str | None = None
    error: str | None = None


def _extract_step_artifact(
    result_artifacts: list[ArtifactReference],
) -> ArtifactReference | None:
    """Find the STEP artifact in a list of artifact references."""
    for artifact in result_artifacts:
        if Path(artifact.relative_path).suffix.lower() == ".step":
            return artifact
    return None


def _extract_msh_artifact(
    result_artifacts: list[ArtifactReference],
) -> ArtifactReference | None:
    """Find the MSH artifact in a list of artifact references."""
    for artifact in result_artifacts:
        if Path(artifact.relative_path).suffix.lower() == ".msh":
            return artifact
    return None


def _sculta_registered(tools: ToolRegistry) -> bool:
    try:
        tools.get_adapter(SCULTA_TOOL_ID)
        return True
    except ValueError:
        return False


def _geometry_mass_metrics(volume_mm3: float | None, material: dict[str, Any]) -> dict[str, float]:
    """Expose candidate volume and (when density is given) structural mass."""

    if volume_mm3 is None:
        return {}
    try:
        volume = float(volume_mm3)
    except (TypeError, ValueError):
        return {}
    if not math.isfinite(volume) or volume <= 0:
        return {}
    metrics: dict[str, float] = {"volume_mm3": volume}
    density = material.get("density_kg_m3")
    if density is not None:
        try:
            rho = float(density)
        except (TypeError, ValueError):
            return metrics
        if math.isfinite(rho) and rho > 0:
            metrics["mass_kg"] = volume * 1e-9 * rho
    return metrics


def _legacy_provenance(step_sha256: str | None) -> dict[str, Any]:
    return {
        "geometry_engine": "freecad_legacy_fallback",
        "geometry_engine_version": None,
        "geometry_spec_version": None,
        "geometry_id": None,
        "geometry_specification_sha256": None,
        "source_step_sha256": step_sha256,
        "source_glb_sha256": None,
    }


def _candidate_geometry_specification(
    base_spec: GeometrySpecificationV1,
    *,
    candidate_id: str,
    design_variables: dict[str, float],
    base_geometry: dict[str, float],
) -> GeometrySpecificationV1:
    """Derive one candidate canonical specification from the shared geometry spec."""

    data = base_spec.model_dump(mode="json")
    dims = dict(base_spec.dimensions.as_dict())
    kind = base_spec.geometry_kind

    def value(name: str, default_key: str | None = None) -> float | None:
        if name in design_variables:
            return float(design_variables[name])
        if default_key and default_key in design_variables:
            return float(design_variables[default_key])
        return None

    if kind == "rectangular_plate":
        for key, fallback in (
            ("length_mm", dims.get("length_mm", base_geometry.get("length_mm", 100.0))),
            ("width_mm", dims.get("width_mm", base_geometry.get("width_mm", 10.0))),
            ("thickness_mm", dims.get("thickness_mm", base_geometry.get("thickness_mm", 5.0))),
        ):
            v = value(key)
            dims[key] = float(v) if v is not None else float(fallback)
    elif kind == "wing_rib":
        for key, aliases, fallback in (
            ("chord_mm", ("chord_mm",), dims.get("chord_mm", base_geometry.get("length_mm"))),
            ("height_mm", ("height_mm", "rib_height_mm", "span_mm"), dims.get("height_mm", base_geometry.get("width_mm"))),
            (
                "sheet_thickness_mm",
                ("sheet_thickness_mm", "thickness_mm"),
                dims.get("sheet_thickness_mm", base_geometry.get("thickness_mm")),
            ),
        ):
            v = next((value(alias) for alias in aliases if value(alias) is not None), None)
            if v is not None:
                dims[key] = float(v)
            elif key not in dims and fallback is not None:
                dims[key] = float(fallback)
    elif kind == "box_beam":
        for key, aliases, fallback in (
            ("length_mm", ("length_mm",), dims.get("length_mm", base_geometry.get("length_mm", 100.0))),
            ("outer_width_mm", ("outer_width_mm", "width_mm"), dims.get("outer_width_mm", base_geometry.get("width_mm"))),
            ("outer_height_mm", ("outer_height_mm", "height_mm"), dims.get("outer_height_mm")),
            ("wall_thickness_mm", ("wall_thickness_mm", "thickness_mm"), dims.get("wall_thickness_mm", base_geometry.get("thickness_mm"))),
        ):
            v = next((value(alias) for alias in aliases if value(alias) is not None), None)
            dims[key] = float(v) if v is not None else float(fallback)
    elif kind == "i_beam":
        for key, aliases, fallback in (
            ("length_mm", ("length_mm",), dims.get("length_mm", base_geometry.get("length_mm", 100.0))),
            ("height_mm", ("height_mm",), dims.get("height_mm")),
            ("flange_width_mm", ("flange_width_mm", "width_mm"), dims.get("flange_width_mm", base_geometry.get("width_mm"))),
            ("web_thickness_mm", ("web_thickness_mm", "thickness_mm"), dims.get("web_thickness_mm")),
            ("flange_thickness_mm", ("flange_thickness_mm",), dims.get("flange_thickness_mm")),
        ):
            v = next((value(alias) for alias in aliases if value(alias) is not None), None)
            dims[key] = float(v) if v is not None else float(fallback)

    data["dimensions"] = {"values": dims}
    data["geometry_id"] = f"{base_spec.geometry_id}-{candidate_id}"[:120]
    candidate = GeometrySpecificationV1.model_validate(data)
    report = validate_geometry_spec(candidate)
    if report.status == "failed":
        details = "; ".join(
            f"{check.check_id}: {check.summary}"
            for check in report.checks
            if check.status == "failed"
        )
        raise ValueError(f"Candidate geometry specification failed validation: {details}")
    return candidate


def _run_fea_for_candidate(
    *,
    runner: ToolRunner,
    tools: ToolRegistry,
    execution_id: str,
    candidate_id: str,
    design_variables: dict[str, float],
    base_geometry: dict[str, float],
    material: dict[str, Any],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    mesh_spec: dict[str, Any],
    cfd_requested: bool = False,
    geometry_specification: GeometrySpecificationV1 | dict[str, Any] | None = None,
) -> CandidateEvaluation:
    """Run the FreeCAD → Gmsh → CalculiX pipeline for one candidate.

    Returns a CandidateEvaluation with per-stage results and extracted
    numerical metrics.
    """
    import asyncio

    evaluation = CandidateEvaluation(
        candidate_id=candidate_id,
        design_variables=design_variables,
    )

    try:
        use_sculta = _sculta_registered(tools)
        step_artifact: ArtifactReference | None = None
        baseline_height: float | None = None
        candidate_height: float | None = None
        if isinstance(design_variables.get("height_mm"), (int, float)):
            candidate_height = float(design_variables["height_mm"])
        if isinstance(base_geometry.get("height_mm"), (int, float)):
            baseline_height = float(base_geometry["height_mm"])
        if use_sculta:
            # ---- Stage 1a: canonical Optimization -> Geometry Agent candidate ----
            if geometry_specification is None:
                evaluation.status = "failed"
                evaluation.error = (
                    "Sculta is registered but no canonical Geometry Agent specification "
                    "was supplied for candidate geometry generation."
                )
                return evaluation
            base_spec = (
                geometry_specification
                if isinstance(geometry_specification, GeometrySpecificationV1)
                else GeometrySpecificationV1.model_validate(geometry_specification)
            )
            base_dims = base_spec.dimensions.as_dict()
            if isinstance(base_dims.get("height_mm"), (int, float)):
                baseline_height = float(base_dims["height_mm"])
            try:
                candidate_spec = _candidate_geometry_specification(
                    base_spec,
                    candidate_id=candidate_id,
                    design_variables=design_variables,
                    base_geometry=base_geometry,
                )
            except ValueError as exc:
                evaluation.status = "failed"
                evaluation.error = str(exc)
                return evaluation

            sculta_result = asyncio.run(ScultaGeometryService(runner).generate_geometry(
                execution_id=execution_id,
                operation_key=f"opt-geometry-{candidate_id}",
                requesting_agent="optimization",
                specification=candidate_spec,
            ))
            if (
                sculta_result.execution.status != "succeeded"
                or sculta_result.metadata is None
                or sculta_result.step_artifact is None
                or sculta_result.glb_artifact is None
            ):
                evaluation.status = "failed"
                evaluation.error = (
                    "Sculta candidate geometry failed: "
                    + (sculta_result.execution.error or "missing validated STEP/GLB artifacts")
                )
                return evaluation

            metadata = sculta_result.metadata
            step_artifact = sculta_result.step_artifact
            candidate_dims = candidate_spec.dimensions.as_dict()
            if isinstance(candidate_dims.get("height_mm"), (int, float)):
                candidate_height = float(candidate_dims["height_mm"])
            if metadata.step_sha256 != step_artifact.sha256:
                evaluation.status = "failed"
                evaluation.error = "Sculta candidate STEP artifact hash does not match provenance."
                return evaluation
            provenance = {
                "geometry_engine": metadata.engine,
                "geometry_engine_version": metadata.engine_version,
                "geometry_spec_version": metadata.schema_version,
                "geometry_id": metadata.geometry_id,
                "geometry_specification_sha256": metadata.specification_sha256,
                "source_step_sha256": metadata.step_sha256,
                "source_glb_sha256": metadata.glb_sha256,
                "tool_execution_ref": sculta_result.execution.operation_id,
            }
            evaluation.geometry_provenance = provenance
            evaluation.source_step_sha256 = metadata.step_sha256
            evaluation.geometry_spec_version = metadata.schema_version
            evaluation.geometry_result = {
                "engine": metadata.engine,
                "engine_version": metadata.engine_version,
                "schema_version": metadata.schema_version,
                "geometry_id": metadata.geometry_id,
                "geometry_kind": metadata.geometry_kind,
                "volume_mm3": metadata.volume_mm3,
                "surface_area_mm2": metadata.surface_area_mm2,
                "step_sha256": metadata.step_sha256,
                "glb_sha256": metadata.glb_sha256,
            }
        else:
            # ---- Stage 1b: explicit legacy FreeCAD fallback ----
            # Reached only when the Sculta adapter is not registered at all.
            length_mm = float(design_variables.get("length_mm", base_geometry.get("length_mm", 100.0)))
            width_mm = float(design_variables.get("width_mm", base_geometry.get("width_mm", 10.0)))
            thickness_mm = float(
                design_variables.get("thickness_mm", base_geometry.get("thickness_mm", 5.0))
            )

            freecad_service = FreeCADGeometryService(runner)
            freecad_result = asyncio.run(freecad_service.create_rectangular_plate(
                execution_id=execution_id,
                operation_key=f"opt-geometry-{candidate_id}",
                requesting_agent="optimization",
                parameters=RectangularPlateParameters(
                    length_mm=length_mm,
                    width_mm=width_mm,
                    thickness_mm=thickness_mm,
                ),
            ))
            if freecad_result.execution.status != "succeeded":
                evaluation.status = "failed"
                evaluation.error = f"FreeCAD geometry failed: {freecad_result.execution.error}"
                return evaluation

            evaluation.freecad_result = {
                "status": freecad_result.execution.status,
                "volume_mm3": freecad_result.geometry.volume_mm3 if freecad_result.geometry else None,
            }

            step_artifact = _extract_step_artifact(freecad_result.artifacts)
            if step_artifact is None:
                evaluation.status = "failed"
                evaluation.error = "FreeCAD did not produce a STEP artifact."
                return evaluation
            provenance = _legacy_provenance(step_artifact.sha256)
            evaluation.geometry_provenance = provenance
            evaluation.source_step_sha256 = step_artifact.sha256
            evaluation.geometry_spec_version = None

        # ---- Stage 2: Gmsh — structural mesh ----
        support_selectors = [
            GmshPlaneSurfaceSelector(
                axis=item["axis"], coordinate_mm=float(item["coordinate_mm"]),
                tolerance_mm=float(item.get("tolerance_mm", 1.0)),
            )
            for item in mesh_spec.get("support_surfaces", [])
        ]
        # A candidate whose section height changes moves the upper-flange load
        # face by (candidate_height - baseline_height) / 2 along Y.
        height_shift = (
            (candidate_height - baseline_height) / 2.0
            if candidate_height is not None and baseline_height is not None
            else 0.0
        )
        load_selectors = []
        for item in mesh_spec.get("load_surfaces", []):
            coordinate = float(item["coordinate_mm"])
            if item["axis"] == "y" and coordinate > 0.0:
                coordinate += height_shift
            load_selectors.append(
                GmshPlaneSurfaceSelector(
                    axis=item["axis"], coordinate_mm=coordinate,
                    tolerance_mm=float(item.get("tolerance_mm", 1.0)),
                )
            )

        gmsh_service = GmshMeshingService(runner)
        gmsh_result = asyncio.run(gmsh_service.mesh_structural_volume(
            execution_id=execution_id,
            operation_key=f"opt-mesh-{candidate_id}",
            requesting_agent="optimization",
            step_artifact=step_artifact,
            parameters=GmshStructuralParameters(
                mesh_size_min_mm=float(mesh_spec["mesh_size_min_mm"]),
                mesh_size_max_mm=float(mesh_spec["mesh_size_max_mm"]),
                algorithm_3d=mesh_spec.get("algorithm_3d", "delaunay"),
                support_surfaces=support_selectors,
                load_surfaces=load_selectors,
            ),
        ))
        if gmsh_result.execution.status != "succeeded":
            evaluation.status = "failed"
            evaluation.error = f"Gmsh meshing failed: {gmsh_result.execution.error}"
            return evaluation
        if (
            gmsh_result.metadata is not None
            and gmsh_result.metadata.source_step_sha256 != step_artifact.sha256
        ):
            evaluation.status = "failed"
            evaluation.error = "Gmsh mesh provenance does not match the candidate source STEP."
            return evaluation

        evaluation.gmsh_result = {
            "status": gmsh_result.execution.status,
            "source_step_sha256": gmsh_result.metadata.source_step_sha256
            if gmsh_result.metadata else None,
            "geometry_spec_version": evaluation.geometry_spec_version,
            "node_count": gmsh_result.metadata.node_count if gmsh_result.metadata else None,
            "element_count": gmsh_result.metadata.element_count if gmsh_result.metadata else None,
            "geometry_provenance": provenance,
        }

        msh_artifact = _extract_msh_artifact(gmsh_result.artifacts)
        if msh_artifact is None:
            evaluation.status = "failed"
            evaluation.error = "Gmsh did not produce a mesh artifact."
            return evaluation

        # ---- Stage 3: CalculiX — linear static analysis ----
        calc_constraints = [
            CalculixDisplacementConstraint(
                group=item["group"], dof=int(item["dof"]), value_m=float(item["value_m"]),
            )
            for item in constraints
        ]
        calc_loads = [
            CalculixSurfaceForce(
                group=item["group"],
                force_n=CalculixVector3(
                    x=float(item["force_n"]["x"]),
                    y=float(item["force_n"]["y"]),
                    z=float(item["force_n"]["z"]),
                ),
            )
            for item in loads
        ]

        calculix_service = CalculixService(runner)
        calculix_result = asyncio.run(calculix_service.run_linear_static(
            execution_id=execution_id,
            operation_key=f"opt-solve-{candidate_id}",
            requesting_agent="optimization",
            mesh_artifact=msh_artifact,
            parameters=CalculixParameters(
                mesh_length_unit=material.get("mesh_length_unit", "mm"),
                youngs_modulus_pa=float(material["youngs_modulus_pa"]),
                poissons_ratio=float(material["poissons_ratio"]),
                constraints=calc_constraints,
                loads=calc_loads,
            ),
        ))
        if calculix_result.execution.status != "succeeded":
            evaluation.status = "failed"
            evaluation.error = f"CalculiX solver failed: {calculix_result.execution.error}"
            return evaluation

        evaluation.calculix_result = {
            "status": calculix_result.execution.status,
            "source_step_sha256": step_artifact.sha256,
            "geometry_spec_version": evaluation.geometry_spec_version,
            "geometry_provenance": provenance,
            "convergence_status": calculix_result.metadata.convergence_status
            if calculix_result.metadata else None,
            "max_displacement_m": calculix_result.metadata.maximum_displacement_m
            if calculix_result.metadata else None,
            "max_von_mises_stress_pa": calculix_result.metadata.maximum_von_mises_stress_pa
            if calculix_result.metadata else None,
            "node_count": calculix_result.metadata.node_count
            if calculix_result.metadata else None,
            "element_count": calculix_result.metadata.element_count
            if calculix_result.metadata else None,
        }

        # ---- Extract numerical results ----
        if calculix_result.metadata:
            meta = calculix_result.metadata
            evaluation.numerical_results = {
                "max_displacement_m": meta.maximum_displacement_m,
                "max_von_mises_stress_pa": meta.maximum_von_mises_stress_pa,
                "node_count": float(meta.node_count),
                "element_count": float(meta.element_count),
            }
            # Representative displacement components
            rep = meta.representative_displacement
            evaluation.numerical_results.update({
                "representative_displacement_x_m": rep.x_m,
                "representative_displacement_y_m": rep.y_m,
                "representative_displacement_z_m": rep.z_m,
            })
            if meta.reaction_force_n:
                rf = meta.reaction_force_n
                evaluation.numerical_results.update({
                    "reaction_force_x_n": rf.x,
                    "reaction_force_y_n": rf.y,
                    "reaction_force_z_n": rf.z,
                })

        volume_mm3 = (
            evaluation.geometry_result.get("volume_mm3")
            if evaluation.geometry_result
            else (evaluation.freecad_result or {}).get("volume_mm3")
        )
        evaluation.numerical_results.update(_geometry_mass_metrics(volume_mm3, material))

        evaluation.status = "succeeded"

    except Exception as exc:  # noqa: BLE001
        evaluation.status = "failed"
        evaluation.error = f"FEA pipeline failed for candidate: {exc}"

    return evaluation


def evaluate_candidates(
    *,
    runner: ToolRunner,
    tools: ToolRegistry,
    execution_id: str,
    problem: OptimizationProblem,
    candidates: list[dict[str, float]],
    base_geometry: dict[str, float],
    material: dict[str, Any],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    mesh_spec: dict[str, Any],
    cfd_requested: bool = False,
    geometry_specification: GeometrySpecificationV1 | dict[str, Any] | None = None,
) -> OptimizationLoopResult:
    """Run the FEA pipeline on all candidate designs (OPT-03).

    Parameters
    ----------
    runner:
        ToolRunner for executing FreeCAD, Gmsh, CalculiX.
    tools:
        ToolRegistry with registered adapters.
    execution_id:
        Current workflow execution ID.
    problem:
        OptimizationProblem with design variables, objectives, constraints.
    candidates:
        List of design variable dicts (one per candidate).
    base_geometry:
        Baseline geometry values (length_mm, width_mm, thickness_mm).
    material:
        Material specification (youngs_modulus_pa, poissons_ratio, mesh_length_unit).
    constraints:
        Displacement constraint dicts for CalculiX.
    loads:
        Surface force dicts for CalculiX.
    mesh_spec:
        Gmsh mesh specification.
    cfd_requested:
        Whether CFD is also requested (not yet implemented for candidates).

    Returns
    -------
    OptimizationLoopResult
        Per-candidate evaluations and summary statistics.
    """
    result = OptimizationLoopResult(
        problem_id=problem.problem_id,
        total_candidates=len(candidates),
    )

    for index, design_variables in enumerate(candidates):
        candidate_id = f"candidate_{index + 1:03d}"
        evaluation = _run_fea_for_candidate(
            runner=runner,
            tools=tools,
            execution_id=execution_id,
            candidate_id=candidate_id,
            design_variables=design_variables,
            base_geometry=base_geometry,
            material=material,
            constraints=constraints,
            loads=loads,
            mesh_spec=mesh_spec,
            cfd_requested=cfd_requested,
            geometry_specification=geometry_specification,
        )
        result.candidate_evaluations.append(evaluation)
        result.evaluated_candidates += 1

        if evaluation.status == "succeeded":
            result.succeeded_candidates += 1
        elif evaluation.status == "failed":
            result.failed_candidates += 1

    return result
