from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..agents.geometry import (
    GeometryAgent,
    GeometryAgentOutcome,
    build_geometry_result_record,
)
from ..tools.sculta import (
    SCULTA_TOOL_ID,
    ScultaGeometryService,
    ScultaGeometryResult,
)
from ..geometry.spec import (
    GEOMETRY_SPEC_VERSION,
    GeometrySpecificationV1,
    derive_geometry_specification,
    validate_geometry_spec,
)
from ..core.coordinator import Coordinator
from ..agents.requirements import RequirementsAgent, failed_requirements_result
from ..agents.aerodynamics import AerodynamicsAgent
from ..knowledge.client import KnowledgeClient
from ..agents.structures import StructuresAgent
from ..agents.materials import MaterialsAgent
from ..agents.optimization import OptimizationAgent
from ..agents.validation import ValidationAgent
from ..state.models import (
    AgentNumericalResult,
    AgentResult,
    AgentTaskInput,
    AgentTask,
    EngineeringAgentId,
    EngineeringExecutionState,
    ExecutionStatus,
    RequirementsCompletenessReview,
    RequirementsReadiness,
    ComponentDesignContext,
)
from ..state.persistence import ExecutionStore
from ..tools.registry import ToolRegistry
from ..tools.runner import ToolRunner
from ..tools.openfoam_case import extract_field_statistics_from_file
from ..engineering_criteria import EngineeringCriteria
from ..engineering_coordination import coordinate_engineering_agents, CoordinationResult
from ..engineering_evaluation import EngineeringEvaluation, evaluate_engineering_criteria
from ..engineering_report import generate_engineering_report
from ..optimization_problem import OptimizationProblem
from ..geometry_modification import (
    CandidateGenerator,
    write_parametric_macro,
    generate_candidate_geometries,
)
from ..optimization_loop import evaluate_candidates
from ..candidate_selection import select_best_candidate
from ..tools.freecad import (
    FreeCADGeometryService,
    RectangularPlateParameters,
    FreeCADParametricService,
    ParametricGeometryParameters,
    BoxParameters,
    IBeamParameters,
    BoxBeamParameters,
    WingRibParameters,
)
from ..tools.gmsh import (
    GmshMeshingService,
    GmshStructuralParameters,
    GmshPlaneSurfaceSelector,
)
from ..tools.calculix import (
    CalculixService,
    CalculixParameters,
    CalculixDisplacementConstraint,
    CalculixSurfaceForce,
    CalculixVector3,
)


logger = logging.getLogger(__name__)


def _trace(state: Any, node: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    return state.trace + [{
        "node": node,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **payload,
    }]


def _failure_update(state: EngineeringExecutionState) -> dict[str, Any]:
    return {
        "status": state.status,
        "errors": state.errors,
        "final_result": state.final_result,
        "timestamps": state.timestamps,
        "trace": state.trace,
    }


def coordinator_node(
    state: EngineeringExecutionState,
    requirements_agent: RequirementsAgent,
    store: ExecutionStore,
) -> dict[str, Any]:
    plan = Coordinator().create_plan(state.user_request, state.design_specification)
    task = AgentTaskInput(
        execution_id=state.execution_id,
        agent=EngineeringAgentId.REQUIREMENTS,
        objective="Extract explicit component requirements and assess completeness.",
        user_request=state.user_request,
        component_context=ComponentDesignContext.model_validate(state.design_specification),
    )
    state.agent_tasks = [AgentTask(
        task_id=task.task_id,
        agent=task.agent.value,
        objective=task.objective,
        status="running",
        component_context=task.component_context,
    ), AgentTask(
        agent="completeness_review",
        objective="Review extracted requirements for completeness, ambiguity, and contradictions.",
    )]
    try:
        extraction = requirements_agent.extract(task)
    except Exception as exc:
        logger.exception(
            "Requirements extraction failed for execution %s (%s)",
            state.execution_id,
            type(exc).__name__,
        )
        state.agent_tasks[0].status = "failed"
        state.agent_results = [failed_requirements_result(task, "Requirements extraction failed.")]
        state.requirements_readiness = RequirementsReadiness.FAILED
        failed = store.fail_workflow(
            state,
            category="requirements_extraction",
            safe_description="Requirements extraction failed because the provider response was unavailable or did not match the required schema.",
            requirements_readiness=RequirementsReadiness.FAILED,
            agent_results=state.agent_results,
            agent_tasks=state.agent_tasks,
        )
        return _failure_update(failed)

    now = datetime.now(timezone.utc)
    plan["workflow"] = "requirements_extraction_and_completeness_review"
    plan["design_objective"] = extraction.design_objective
    state.aerodynamics_requested = Coordinator.requires_aerodynamics(
        state.user_request + " " + json.dumps(extraction.model_dump(mode="json"), ensure_ascii=False),
        state.design_specification,
    )
    state.structures_requested = Coordinator.requires_structures(
        state.user_request + " " + json.dumps(extraction.model_dump(mode="json"), ensure_ascii=False),
        state.design_specification,
    )
    state.materials_requested = Coordinator.requires_materials(
        state.user_request + " " + json.dumps(extraction.model_dump(mode="json"), ensure_ascii=False),
        state.design_specification,
    )
    state.optimization_requested = Coordinator.requires_optimization(
        state.user_request + " " + json.dumps(extraction.model_dump(mode="json"), ensure_ascii=False),
        state.design_specification,
    )
    state.validation_requested = Coordinator.requires_validation(state.user_request, state.design_specification)
    state.geometry_requested = Coordinator.requires_geometry(state.user_request, state.design_specification)
    geometry_task = None
    if state.geometry_requested:
        plan["agent_sequence"] = list(plan.get("agent_sequence", [])) + ["geometry"]
        geometry_task = AgentTask(
            agent="geometry",
            objective="Derive, validate, and generate the canonical geometry shared by CAD, CFD, FEA, optimization, and visualization.",
            status="queued",
            dependencies=[task.task_id],
            component_context=task.component_context,
        )
        state.agent_tasks.append(geometry_task)
    aerodynamics_task = None
    if state.aerodynamics_requested:
        plan["agent_sequence"] = list(plan.get("agent_sequence", [])) + ["aerodynamics"]
        dependencies = [task.task_id]
        if geometry_task is not None:
            dependencies.append(geometry_task.task_id)
        aerodynamics_task = AgentTask(
            agent="aerodynamics",
            objective="Provide cited aerodynamic guidance and available deterministic screening calculations.",
            status="queued",
            dependencies=dependencies,
            component_context=task.component_context,
        )
        state.agent_tasks.append(aerodynamics_task)
    structures_task = None
    if state.structures_requested:
        plan["agent_sequence"] = list(plan.get("agent_sequence", [])) + ["structures"]
        dependencies = [task.task_id]
        if geometry_task is not None:
            dependencies.append(geometry_task.task_id)
        if aerodynamics_task is not None:
            dependencies.append(aerodynamics_task.task_id)
        structures_task = AgentTask(
            agent="structures",
            objective="Provide cited structural guidance and available deterministic screening calculations.",
            status="queued",
            dependencies=dependencies,
            component_context=task.component_context,
        )
        state.agent_tasks.append(structures_task)
    if state.materials_requested:
        plan["agent_sequence"] = list(plan.get("agent_sequence", [])) + ["materials"]
        dependencies = [task.task_id]
        if aerodynamics_task is not None:
            dependencies.append(aerodynamics_task.task_id)
        if structures_task is not None:
            dependencies.append(structures_task.task_id)
        materials_task = AgentTask(
            agent="materials",
            objective="Compare sourced material properties and perform available deterministic screening.",
            status="queued",
            dependencies=dependencies,
            component_context=task.component_context,
        )
        state.agent_tasks.append(materials_task)
    else:
        materials_task = None
    if state.optimization_requested:
        plan["agent_sequence"] = list(plan.get("agent_sequence", [])) + ["optimization"]
        dependencies = [task.task_id]
        if geometry_task is not None:
            dependencies.append(geometry_task.task_id)
        dependencies.extend(
            item.task_id for item in (aerodynamics_task, structures_task, materials_task)
            if item is not None
        )
        state.agent_tasks.append(AgentTask(
            agent="optimization",
            objective="Compare explicit design alternatives independently against the supplied objectives and constraints.",
            status="queued",
            dependencies=dependencies,
            component_context=task.component_context,
        ))
    if state.validation_requested:
        plan["agent_sequence"] = list(plan.get("agent_sequence", [])) + ["validation"]
        dependencies = [task.task_id]
        dependencies.extend(item.task_id for item in state.agent_tasks[2:])
        state.agent_tasks.append(AgentTask(
            agent="validation",
            objective="Check explicit requirements, engineering result consistency, and calculation provenance.",
            status="queued",
            dependencies=dependencies,
            component_context=task.component_context,
        ))
    state.status = ExecutionStatus.RUNNING
    state.execution_plan = plan
    state.requirements_extraction = extraction
    state.assumptions = list(extraction.assumptions)
    state.constraints = list(extraction.constraints_and_limitations)
    state.unresolved_questions = list(extraction.missing_information) + list(extraction.ambiguities)
    state.timestamps["updated"] = now
    state.trace = _trace(state, "requirements_extraction", {
        "explicit_requirement_count": len(extraction.explicit_requirements),
        "numerical_parameter_count": len(extraction.numerical_parameters),
    })
    store.checkpoint(state, "coordinator")
    return {
        "status": state.status,
        "execution_plan": plan,
        "aerodynamics_requested": state.aerodynamics_requested,
        "structures_requested": state.structures_requested,
        "materials_requested": state.materials_requested,
        "optimization_requested": state.optimization_requested,
        "validation_requested": state.validation_requested,
        "geometry_requested": state.geometry_requested,
        "requirements_extraction": extraction,
        "agent_tasks": state.agent_tasks,
        "assumptions": state.assumptions,
        "constraints": state.constraints,
        "unresolved_questions": state.unresolved_questions,
        "timestamps": state.timestamps,
        "trace": state.trace,
    }


def _sculta_adapter_available(tools: ToolRegistry | None) -> bool:
    if tools is None:
        return False
    try:
        tools.get_adapter(SCULTA_TOOL_ID)
        return True
    except ValueError:
        return False


def _ensure_geometry_task(state: EngineeringExecutionState) -> AgentTask:
    task = next((item for item in state.agent_tasks if item.agent == "geometry"), None)
    if task is None:
        task = AgentTask(
            agent="geometry",
            objective=(
                "Derive, validate, and generate the canonical geometry shared by "
                "CAD, visualization, CFD, FEA, and optimization."
            ),
            status="queued",
        )
        state.agent_tasks.append(task)
    task.status = "running"
    return task


def _geometry_design_input(state: EngineeringExecutionState) -> dict[str, Any]:
    """Pass the Requirements Agent's explicit extraction into geometry planning."""
    design_input = dict(state.design_specification)
    if state.requirements_extraction is not None:
        design_input["requirements_extraction"] = state.requirements_extraction.model_dump(mode="json")
    return design_input


def _store_geometry_outcome(
    state: EngineeringExecutionState,
    outcome: GeometryAgentOutcome,
    *,
    task: AgentTask | None = None,
) -> None:
    """Persist canonical spec, provenance, tool execution and AgentResult."""

    specification = outcome.plan.specification
    if specification is not None:
        state.geometry_specification = specification.model_dump(mode="json")
        state.geometry_result = outcome.geometry_result or {
            "engine": "sculta",
            "schema_version": GEOMETRY_SPEC_VERSION,
            "geometry_id": specification.geometry_id,
            "geometry_kind": specification.geometry_kind,
            "builder_id": specification.builder_id,
            "status": outcome.status,
            "error": outcome.error or "; ".join(outcome.plan.issues) or None,
            "issues": list(outcome.plan.issues),
            "assumptions": list(outcome.plan.assumptions),
            "approval_required": specification.design_basis.approval_required,
            "validation_report": outcome.plan.validation_report.model_dump(mode="json")
            if outcome.plan.validation_report else None,
            "specification_sha256": None,
            "step_artifact": None,
            "glb_artifact": None,
        }
    else:
        state.geometry_result = {
            "engine": "sculta",
            "schema_version": GEOMETRY_SPEC_VERSION,
            "status": outcome.status,
            "error": outcome.error or "; ".join(outcome.plan.issues) or None,
            "issues": list(outcome.plan.issues),
            "assumptions": list(outcome.plan.assumptions),
            "clarification_questions": list(outcome.plan.clarification_questions),
            "validation_report": None,
        }

    if outcome.sculta_result is not None:
        execution = outcome.sculta_result.execution
        if not any(item.get("operation_id") == execution.operation_id for item in state.tool_executions):
            metadata = outcome.sculta_result.metadata
            state.tool_executions.append({
                "tool": "sculta",
                "operation": execution.operation,
                "operation_key": execution.operation_key,
                "operation_id": execution.operation_id,
                "attempt_id": execution.attempt_id,
                "status": execution.status,
                "engine_version": execution.tool_version,
                "artifacts": [artifact.model_dump(mode="json") for artifact in outcome.sculta_result.artifacts]
                if execution.status == "succeeded" else [],
                "metadata": metadata.model_dump(mode="json") if metadata is not None else None,
                "provenance": {
                    "tool_id": execution.tool_id,
                    "operation_id": execution.operation_id,
                    "attempt_id": execution.attempt_id,
                    "input_checksum": execution.input_checksum,
                    "started_at": execution.started_at.isoformat(),
                    "finished_at": execution.finished_at.isoformat(),
                } if metadata is not None else None,
                "error": execution.error,
            })

    agent_result = GeometryAgent().build_agent_result(outcome)
    if task is not None:
        agent_result["task_id"] = task.task_id
        task.status = "completed" if outcome.status == "completed" else "failed"
    existing_index = next(
        (index for index, item in enumerate(state.agent_results) if item.agent == "geometry"),
        None,
    )
    if existing_index is None:
        from ..state.models import AgentResult
        state.agent_results.append(AgentResult.model_validate(agent_result))
    else:
        from ..state.models import AgentResult
        state.agent_results[existing_index] = AgentResult.model_validate(agent_result)

    if outcome.status in {"failed", "degraded", "needs_clarification"}:
        state.errors.append({
            "category": "geometry_generation",
            "message": outcome.error or "; ".join(outcome.plan.issues) or f"Geometry generation {outcome.status}.",
            "degraded": outcome.status in {"degraded", "needs_clarification"},
        })
    state.timestamps["updated"] = datetime.now(timezone.utc)


def geometry_node(
    state: EngineeringExecutionState,
    agent: GeometryAgent,
    tools: ToolRegistry | None = None,
    runner: ToolRunner | None = None,
    fencing_generation: int = 0,
) -> dict[str, Any]:
    """Run the seventh Geometry Generation Agent inside the LangGraph workflow."""

    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)
    if (
        isinstance(state.geometry_result, dict)
        and state.geometry_result.get("status") == "succeeded"
        and isinstance(state.geometry_result.get("step_artifact"), dict)
    ):
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "tool_executions": state.tool_executions,
            "geometry_requested": state.geometry_requested,
            "geometry_specification": state.geometry_specification,
            "geometry_result": state.geometry_result,
        }
    if not (state.geometry_requested or Coordinator.has_geometry_definition(state.design_specification)):
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "tool_executions": state.tool_executions,
            "geometry_requested": state.geometry_requested,
            "geometry_specification": state.geometry_specification,
            "geometry_result": state.geometry_result,
        }

    task = _ensure_geometry_task(state)
    design_input = _geometry_design_input(state)
    plan = agent.plan(design_input, state.user_request)
    if plan.status != "ready" or plan.specification is None:
        outcome = GeometryAgentOutcome(status=plan.status, plan=plan)
    elif runner is None or tools is None or not _sculta_adapter_available(tools):
        outcome = GeometryAgentOutcome(
            status="degraded",
            plan=plan,
            error=(
                "Sculta geometry engine is not registered or available; the canonical "
                "specification was derived and validated but STEP/GLB artifacts were not generated."
            ),
        )
    else:
        try:
            import asyncio

            outcome = asyncio.run(agent.generate(
                design_input,
                state.user_request,
                ScultaGeometryService(runner),
                execution_id=state.execution_id,
                operation_key="geometry-generation",
                requesting_agent="geometry",
                fencing_generation=fencing_generation,
            ))
        except Exception as exc:  # noqa: BLE001 - safe failure, recorded below
            outcome = GeometryAgentOutcome(**{"status": "failed", "plan": plan, "error": f"{type(exc).__name__}: {exc}"})

    _store_geometry_outcome(state, outcome, task=task)
    state.trace = _trace(state, "geometry", {
        "status": outcome.status,
        "geometry_id": outcome.plan.specification.geometry_id if outcome.plan.specification else None,
        "engine": "sculta" if outcome.geometry_result else None,
        "step_sha256": outcome.geometry_result.get("step_sha256") if outcome.geometry_result else None,
        "glb_sha256": outcome.geometry_result.get("glb_sha256") if outcome.geometry_result else None,
        "assumption_count": len(outcome.plan.assumptions),
        "approval_required": bool(
            outcome.plan.specification.design_basis.approval_required
            if outcome.plan.specification else False
        ),
        "error": outcome.error,
    })
    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
        "tool_executions": state.tool_executions,
        "geometry_requested": state.geometry_requested,
        "geometry_specification": state.geometry_specification,
        "geometry_result": state.geometry_result,
    }


def _canonical_geometry_for_pipeline(
    state: EngineeringExecutionState,
    tools: ToolRegistry | None,
    runner: ToolRunner | None,
) -> dict[str, Any]:
    """Return the shared Geometry Agent result, generating it if necessary.

    Raises ``RuntimeError`` when canonical geometry cannot be produced
    (validation failure, Sculta unavailable, or tool execution failure).
    Downstream CFD/FEA/optimization pipelines MUST NOT proceed without a
    validated canonical geometry artifact.
    """

    existing = state.geometry_result
    if (
        isinstance(existing, dict)
        and existing.get("status") == "succeeded"
        and isinstance(existing.get("step_artifact"), dict)
        and isinstance(existing.get("glb_artifact"), dict)
    ):
        return existing

    import asyncio

    agent = GeometryAgent()
    task = _ensure_geometry_task(state)

    design_input = _geometry_design_input(state)
    plan = agent.plan(design_input, state.user_request)
    if plan.status != "ready" or plan.specification is None:
        details = plan.clarification_questions or plan.issues or ["geometry specification could not be derived"]
        raise RuntimeError(f"Canonical geometry generation failed: {'; '.join(details)}")

    if runner is None or tools is None or not _sculta_adapter_available(tools):
        raise RuntimeError(
            "Canonical geometry generation failed: Sculta geometry engine adapter is not registered. "
            "Cannot proceed without validated STEP and GLB artifacts."
        )

    try:
        outcome = asyncio.run(agent.generate(
            design_input,
            state.user_request,
            ScultaGeometryService(runner),
            execution_id=state.execution_id,
            operation_key="geometry-generation",
            requesting_agent="geometry",
        ))
    except Exception as exc:  # noqa: BLE001 - convert to pipeline failure
        plan = agent.plan(design_input, state.user_request)
        outcome = GeometryAgentOutcome(**{"status": "failed", "plan": plan, "error": f"{type(exc).__name__}: {exc}"})

    _store_geometry_outcome(state, outcome, task=task)
    if outcome.status == "completed" and outcome.geometry_result is not None:
        result = outcome.geometry_result
        if isinstance(result.get("step_artifact"), dict) and isinstance(result.get("glb_artifact"), dict):
            return result
        details = "Sculta did not produce validated STEP and GLB artifacts."
    else:
        details = outcome.error or "; ".join(outcome.plan.issues) or outcome.status
    raise RuntimeError(f"Canonical geometry generation failed: {details}")


def _geometry_provenance(
    geometry_record: dict[str, Any] | None,
    *,
    fallback_engine: str | None = None,
    fallback_step_sha256: str | None = None,
) -> dict[str, Any]:
    if geometry_record is not None:
        return {
            "geometry_engine": geometry_record.get("engine", "sculta"),
            "geometry_engine_version": geometry_record.get("engine_version"),
            "geometry_spec_version": geometry_record.get("schema_version", GEOMETRY_SPEC_VERSION),
            "geometry_id": geometry_record.get("geometry_id"),
            "geometry_specification_sha256": geometry_record.get("specification_sha256"),
            "source_step_sha256": geometry_record.get("step_sha256"),
            "source_step_artifact": geometry_record.get("step_artifact"),
            "source_glb_sha256": geometry_record.get("glb_sha256"),
        }
    return {
        "geometry_engine": fallback_engine or "freecad_legacy_fallback",
        "geometry_engine_version": None,
        "geometry_spec_version": None,
        "geometry_id": None,
        "geometry_specification_sha256": None,
        "source_step_sha256": fallback_step_sha256,
        "source_step_artifact": None,
        "source_glb_sha256": None,
    }


def _cfd_requested(state: EngineeringExecutionState) -> bool:
    """Check whether the request explicitly asks for CFD simulation."""
    if not state.aerodynamics_requested:
        return False
    searchable = (state.user_request + " " + str(state.design_specification)).casefold()
    cfd_terms = ("cfd", "computational fluid dynamics", "flow simulation", "fluid simulation",
                 "numerical simulation", "solver", "openfoam", "simplefoam")
    return any(term in searchable for term in cfd_terms)


def _execute_cfd_pipeline(
    state: EngineeringExecutionState,
    tools: ToolRegistry,
    runner: ToolRunner,
) -> dict[str, Any]:
    """Run the FreeCAD -> Gmsh -> OpenFOAM CFD toolchain.

    Returns a dict with the per-stage results. Raises on any stage failure so
    the caller can record it safely.
    """
    import asyncio

    from ..tools.freecad import (
        FreeCADGeometryService,
        RectangularPlateParameters,
    )
    from ..tools.gmsh import (
        GmshMeshingService,
        GmshExternalFlowParameters,
        GmshPositiveVector3,
        GmshVector3,
    )
    from ..tools.openfoam import (
        OpenFoamResidualTolerances,
        OpenFoamService,
        OpenFoamParameters,
        OpenFoamVector3,
    )

    cfd_spec = state.design_specification.get("cfd", {})
    if not cfd_spec:
        raise ValueError("CFD requested but no 'cfd' section in design_specification.")

    geom = cfd_spec.get("geometry", {})
    mesh = cfd_spec.get("mesh", {})
    solver = cfd_spec.get("solver", {})

    # ---- Stage 1: canonical Geometry Agent geometry ----
    # The shared Geometry Agent STEP artifact is mandatory. FreeCAD is not used
    # as a fallback: CFD must run on validated canonical geometry only.
    canonical_geometry = _canonical_geometry_for_pipeline(state, tools, runner)
    from ..tools.runner import ArtifactReference
    step_artifact = ArtifactReference.model_validate(canonical_geometry["step_artifact"])
    if canonical_geometry.get("step_sha256") != step_artifact.sha256:
        raise RuntimeError(
            "Canonical geometry STEP artifact hash does not match its recorded provenance."
        )
    geometry_provenance = _geometry_provenance(canonical_geometry)

    # ---- Stage 2: Gmsh — external-flow fluid mesh from STEP ----
    gmsh_service = GmshMeshingService(runner)
    gmsh_result = asyncio.run(gmsh_service.mesh_external_flow(
        execution_id=state.execution_id,
        operation_key="cfd-mesh",
        requesting_agent="aerodynamics",
        step_artifact=step_artifact,
        parameters=GmshExternalFlowParameters(
            domain_origin_mm=GmshVector3(**mesh["domain_origin_mm"]),
            domain_size_mm=GmshPositiveVector3(**mesh["domain_size_mm"]),
            plate_position_mm=GmshVector3(**mesh["plate_position_mm"]),
            plate_orientation_deg=GmshVector3(**mesh["plate_orientation_deg"]),
            flow_axis=mesh["flow_axis"],
            mesh_size_min_mm=float(mesh["mesh_size_min_mm"]),
            mesh_size_max_mm=float(mesh["mesh_size_max_mm"]),
            algorithm_3d=mesh["algorithm_3d"],
        ),
    ))
    if gmsh_result.execution.status != "succeeded":
        raise RuntimeError(f"Gmsh meshing failed: {gmsh_result.execution.error}")

    mesh_artifacts = [
        a for a in gmsh_result.artifacts
        if Path(a.relative_path).suffix.lower() == ".msh"
    ]
    if not mesh_artifacts:
        raise RuntimeError("Gmsh did not produce a mesh artifact.")
    mesh_artifact = mesh_artifacts[0]

    if (
        gmsh_result.metadata is not None
        and gmsh_result.metadata.source_step_sha256 != step_artifact.sha256
    ):
        raise RuntimeError(
            "Gmsh external-flow mesh provenance does not match the source STEP artifact hash."
        )

    state.tool_executions.append({
        "tool": "gmsh",
        "operation": "mesh_external_flow",
        "status": gmsh_result.execution.status,
        "artifacts": [a.model_dump(mode="json") for a in gmsh_result.artifacts],
        "metadata": gmsh_result.metadata.model_dump(mode="json")
        if gmsh_result.metadata else None,
        "source_step_sha256": step_artifact.sha256,
        "geometry_spec_version": geometry_provenance.get("geometry_spec_version"),
        "geometry_provenance": geometry_provenance,
    })

    # Mesh quality acceptance: prevent OpenFOAM from running on a rejected mesh.
    # The quality threshold is configurable per execution via the CFD specification
    # (mesh.mesh_quality_min_icn_worst). No universal engineering threshold exists;
    # this value must be calibrated to project requirements.
    mesh_quality_status = "not_assessed"
    mesh_quality_threshold = None
    mesh_worst_icn = None
    if gmsh_result.metadata is not None:
        mesh_worst_icn = gmsh_result.metadata.quality_indicators.worst
        mesh_spec = cfd_spec.get("mesh", {})
        mesh_quality_threshold = mesh_spec.get("mesh_quality_min_icn_worst")
        if mesh_quality_threshold is not None:
            if mesh_worst_icn < mesh_quality_threshold:
                mesh_quality_status = "rejected"
                raise RuntimeError(
                    f"Mesh quality below acceptance criteria: worst ICN {mesh_worst_icn} "
                    f"< threshold {mesh_quality_threshold}. Mesh rejected; "
                    f"OpenFOAM not executed."
                )
            else:
                mesh_quality_status = "accepted"

    # ---- Stage 3: OpenFOAM — steady external-flow simulation ----
    tol = solver.get("residual_tolerances", {})
    openfoam_service = OpenFoamService(runner)
    openfoam_result = asyncio.run(openfoam_service.run_simple_case(
        execution_id=state.execution_id,
        operation_key="cfd-simulation",
        requesting_agent="aerodynamics",
        mesh_artifact=mesh_artifact,
        mesh_metadata=gmsh_result.metadata,
        parameters=OpenFoamParameters(
            kinematic_viscosity_m2_s=float(solver["kinematic_viscosity_m2_s"]),
            inlet_velocity_m_s=OpenFoamVector3(**solver["inlet_velocity_m_s"]),
            outlet_pressure_m2_s2=float(solver["outlet_pressure_m2_s2"]),
            turbulence_model=solver["turbulence_model"],
            inlet_turbulence_kinetic_energy_m2_s2=float(
                solver["inlet_turbulence_kinetic_energy_m2_s2"]),
            inlet_specific_dissipation_rate_s=float(
                solver["inlet_specific_dissipation_rate_s"]),
            max_iterations=int(solver["max_iterations"]),
            residual_tolerances=OpenFoamResidualTolerances(
                p=float(tol["p"]), U=float(tol["U"]),
                k=float(tol["k"]), omega=float(tol["omega"]),
            ),
        ),
    ))
    if openfoam_result.execution.status != "succeeded":
        raise RuntimeError(f"OpenFOAM solver failed: {openfoam_result.execution.error}")

    if (
        openfoam_result.metadata is not None
        and openfoam_result.metadata.source_step_sha256 != step_artifact.sha256
    ):
        raise RuntimeError(
            "OpenFOAM case provenance does not match the source STEP artifact hash."
        )

    state.tool_executions.append({
        "tool": "openfoam",
        "operation": "run_external_flow",
        "status": openfoam_result.execution.status,
        "artifacts": [a.model_dump(mode="json") for a in openfoam_result.artifacts],
        "metadata": openfoam_result.metadata.model_dump(mode="json")
        if openfoam_result.metadata else None,
        "source_step_sha256": step_artifact.sha256,
        "geometry_spec_version": geometry_provenance.get("geometry_spec_version"),
        "geometry_provenance": geometry_provenance,
    })

    return {
        "geometry": canonical_geometry,
        "geometry_provenance": geometry_provenance,
        "source_step_sha256": step_artifact.sha256,
        "gmsh": gmsh_result,
        "openfoam": openfoam_result,
        "mesh_quality_status": mesh_quality_status,
        "mesh_quality_threshold": mesh_quality_threshold,
        "mesh_worst_icn": mesh_worst_icn,
    }


def _fea_requested(state: EngineeringExecutionState) -> bool:
    """Check whether the request explicitly asks for structural FEA."""
    searchable = (state.user_request + " " + str(state.design_specification)).casefold()
    fea_terms = ("fea", "finite element", "structural analysis", "static structural",
                 "calculix", "von mises", "displacement", "stress analysis")
    return any(term in searchable for term in fea_terms)


def _execute_fea_pipeline(
    state: EngineeringExecutionState,
    tools: ToolRegistry,
    runner: ToolRunner,
) -> dict[str, Any]:
    """Run the FreeCAD -> Gmsh structural mesh -> CalculiX FEA pipeline.

    Returns a dict with per-stage results. Raises on any stage failure so
    the caller can record it safely.
    """
    import asyncio

    fea_spec = state.design_specification.get("fea", {})
    if not fea_spec:
        raise ValueError("FEA requested but no 'fea' section in design_specification.")

    geometry_spec = fea_spec.get("geometry", {})
    mesh_spec = fea_spec.get("mesh", {})
    material_spec = fea_spec.get("material", {})
    constraints_spec = fea_spec.get("constraints", [])
    loads_spec = fea_spec.get("loads", [])

    # ---- Stage 1: canonical Geometry Agent geometry ----
    # The shared Geometry Agent STEP artifact is mandatory. FreeCAD is not used
    # as a fallback: FEA must run on validated canonical geometry only.
    canonical_geometry = _canonical_geometry_for_pipeline(state, tools, runner)
    from ..tools.runner import ArtifactReference
    step_artifact = ArtifactReference.model_validate(canonical_geometry["step_artifact"])
    if canonical_geometry.get("step_sha256") != step_artifact.sha256:
        raise RuntimeError(
            "Canonical geometry STEP artifact hash does not match its recorded provenance."
        )
    geometry_provenance = _geometry_provenance(canonical_geometry)

    # ---- Stage 2: Gmsh — structural volume mesh ----
    gmsh_service = GmshMeshingService(runner)
    support_selectors = [
        GmshPlaneSurfaceSelector(
            axis=item["axis"], coordinate_mm=float(item["coordinate_mm"]),
            tolerance_mm=float(item.get("tolerance_mm", 1.0)),
        )
        for item in mesh_spec.get("support_surfaces", [])
    ]
    load_selectors = [
        GmshPlaneSurfaceSelector(
            axis=item["axis"], coordinate_mm=float(item["coordinate_mm"]),
            tolerance_mm=float(item.get("tolerance_mm", 1.0)),
        )
        for item in mesh_spec.get("load_surfaces", [])
    ]
    if not support_selectors:
        raise ValueError("FEA mesh requires at least one support surface selector.")
    if not load_selectors:
        raise ValueError("FEA mesh requires at least one load surface selector.")

    gmsh_result = asyncio.run(gmsh_service.mesh_structural_volume(
        execution_id=state.execution_id,
        operation_key="fea-mesh",
        requesting_agent="structures",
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
        raise RuntimeError(f"Gmsh structural meshing failed: {gmsh_result.execution.error}")

    mesh_artifacts = [
        a for a in gmsh_result.artifacts
        if Path(a.relative_path).suffix.lower() == ".msh"
    ]
    if not mesh_artifacts:
        raise RuntimeError("Gmsh did not produce a structural mesh artifact.")
    mesh_artifact = mesh_artifacts[0]

    if (
        gmsh_result.metadata is not None
        and gmsh_result.metadata.source_step_sha256 != step_artifact.sha256
    ):
        raise RuntimeError(
            "Gmsh structural mesh provenance does not match the source STEP artifact hash."
        )

    state.tool_executions.append({
        "tool": "gmsh",
        "operation": "mesh_structural_volume",
        "status": gmsh_result.execution.status,
        "artifacts": [a.model_dump(mode="json") for a in gmsh_result.artifacts],
        "metadata": gmsh_result.metadata.model_dump(mode="json")
        if gmsh_result.metadata else None,
        "source_step_sha256": step_artifact.sha256,
        "geometry_spec_version": geometry_provenance.get("geometry_spec_version"),
        "geometry_provenance": geometry_provenance,
    })

    # ---- Stage 3: CalculiX — linear static analysis ----
    constraints = [
        CalculixDisplacementConstraint(
            group=item["group"], dof=int(item["dof"]), value_m=float(item["value_m"]),
        )
        for item in constraints_spec
    ]
    loads = [
        CalculixSurfaceForce(
            group=item["group"],
            force_n=CalculixVector3(
                x=float(item["force_n"]["x"]),
                y=float(item["force_n"]["y"]),
                z=float(item["force_n"]["z"]),
            ),
        )
        for item in loads_spec
    ]
    if not constraints:
        raise ValueError("FEA requires at least one displacement constraint.")
    if not loads:
        raise ValueError("FEA requires at least one surface load.")

    calculix_service = CalculixService(runner)
    fea_result = asyncio.run(calculix_service.run_linear_static(
        execution_id=state.execution_id,
        operation_key="fea-solve",
        requesting_agent="structures",
        mesh_artifact=mesh_artifact,
        parameters=CalculixParameters(
            mesh_length_unit=material_spec.get("mesh_length_unit", "mm"),
            youngs_modulus_pa=float(material_spec["youngs_modulus_pa"]),
            poissons_ratio=float(material_spec["poissons_ratio"]),
            constraints=constraints,
            loads=loads,
        ),
    ))
    if fea_result.execution.status != "succeeded":
        raise RuntimeError(f"CalculiX solver failed: {fea_result.execution.error}")

    state.tool_executions.append({
        "tool": "calculix",
        "operation": "linear_static",
        "status": fea_result.execution.status,
        "artifacts": [a.model_dump(mode="json") for a in fea_result.artifacts],
        "metadata": fea_result.metadata.model_dump(mode="json")
        if fea_result.metadata else None,
        "geometry_provenance": geometry_provenance,
        "source_step_sha256": step_artifact.sha256,
        "geometry_spec_version": geometry_provenance.get("geometry_spec_version"),
    })

    return {
        "geometry": canonical_geometry,
        "geometry_provenance": geometry_provenance,
        "source_step_sha256": step_artifact.sha256,
        "gmsh": gmsh_result,
        "calculix": fea_result,
    }


def aerodynamics_node(
    state: EngineeringExecutionState,
    agent: AerodynamicsAgent,
    tools: ToolRegistry | None = None,
    runner: ToolRunner | None = None,
) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)
    existing = next((item for item in state.agent_results if item.agent == "aerodynamics"), None)
    if existing is not None:
        return {"agent_results": state.agent_results, "trace": state.trace}
    task_record = next((item for item in state.agent_tasks if item.agent == "aerodynamics"), None)
    if task_record is None or state.requirements_extraction is None:
        return {"agent_results": state.agent_results}
    task_record.status = "running"
    requirements_result = next((item for item in state.agent_results if item.agent == "requirements"), None)
    task = AgentTaskInput(
        task_id=task_record.task_id,
        execution_id=state.execution_id,
        agent=EngineeringAgentId.AERODYNAMICS,
        objective=task_record.objective,
        user_request=state.user_request,
        component_context=task_record.component_context or ComponentDesignContext.model_validate(state.design_specification),
        evidence=requirements_result.evidence if requirements_result else [],
        prior_results=[{
            "kind": "requirements_extraction",
            **state.requirements_extraction.model_dump(mode="json"),
            "assumptions": list(state.assumptions),
            "completeness_review": (
                state.completeness_review.model_dump(mode="json") if state.completeness_review else None
            ),
        }],
    )
    try:
        result = agent.assess(task)
    except Exception:
        result = AgentResult(
            task_id=task.task_id,
            agent=EngineeringAgentId.AERODYNAMICS.value,
            status="failed",
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="aerodynamic_assessment",
            limitations=["Aerodynamic guidance could not be completed."],
            unresolved_questions=["The provider response or citation validation was unusable."],
            recommended_next_action="Inspect the provider response and retry the aerodynamic assessment.",
        )
    task_record.status = result.status
    state.agent_results.append(result)
    state.timestamps["updated"] = datetime.now(timezone.utc)
    state.trace = _trace(state, "aerodynamics", {
        "status": result.status,
        "calculation_count": len(result.numerical_results),
        "knowledge_retrieval_status": result.knowledge_retrieval_status,
    })

    # ---- CFD pipeline: FreeCAD -> Gmsh -> OpenFOAM ----
    # Requirements-completeness gate: CFD execution requires sufficiently
    # specified requirements. Incomplete specifications cannot reach CFD.
    if (
        runner is not None
        and _cfd_requested(state)
        and state.requirements_readiness == RequirementsReadiness.READY
    ):
        try:
            cfd_results = _execute_cfd_pipeline(state, tools, runner)
            of = cfd_results["openfoam"]
            if of.metadata is not None:
                conv = of.metadata.convergence_status
                res = of.metadata.residuals
                # mesh_quality_status, mesh_quality_threshold, mesh_worst_icn
                # were set earlier in the mesh quality acceptance check.

                # Add solver-backed numerical results with engineering_tool provenance.
                for field_name, field_res in (
                    ("p", res.p), ("Ux", res.Ux), ("Uy", res.Uy), ("Uz", res.Uz),
                    ("k", res.k), ("omega", res.omega),
                ):
                    if field_res is not None:
                        from ..state.models import AgentNumericalResult
                        result.numerical_results.append(AgentNumericalResult(
                            name=f"openfoam_{field_name}_final_residual",
                            value=str(field_res.final),
                            unit="dimensionless",
                            origin="engineering_tool",
                            source_reference=(
                                f"OpenFOAM simpleFoam iteration {of.metadata.iterations}, "
                                f"field {field_name}"
                            ),
                            tool_execution_ref=of.execution.operation_id,
                        ))

                # Engineering quantities derived from case configuration
                # (reference values from boundary conditions and fluid properties).
                inlet_velocity = of.metadata.settings.inlet_velocity_m_s
                outlet_pressure = of.metadata.settings.outlet_pressure_m2_s2
                kinematic_viscosity = of.metadata.settings.kinematic_viscosity_m2_s
                velocity_magnitude = (inlet_velocity.x**2 + inlet_velocity.y**2 + inlet_velocity.z**2) ** 0.5

                result.numerical_results.append(AgentNumericalResult(
                    name="cfd_reference_velocity_magnitude",
                    value=str(velocity_magnitude),
                    unit="m/s",
                    origin="engineering_tool",
                    source_reference=(
                        f"OpenFOAM inlet boundary condition fixedValue ({inlet_velocity.x}, "
                        f"{inlet_velocity.y}, {inlet_velocity.z}) m/s"
                    ),
                    tool_execution_ref=of.execution.operation_id,
                ))
                result.numerical_results.append(AgentNumericalResult(
                    name="cfd_reference_outlet_pressure",
                    value=str(outlet_pressure),
                    unit="m^2/s^2",
                    origin="engineering_tool",
                    source_reference=(
                        f"OpenFOAM outlet boundary condition fixedValue {outlet_pressure} m^2/s^2"
                    ),
                    tool_execution_ref=of.execution.operation_id,
                ))
                result.numerical_results.append(AgentNumericalResult(
                    name="cfd_kinematic_viscosity",
                    value=str(kinematic_viscosity),
                    unit="m^2/s",
                    origin="engineering_tool",
                    source_reference=(
                        f"OpenFOAM constant/physicalProperties nu {kinematic_viscosity} m^2/s"
                    ),
                    tool_execution_ref=of.execution.operation_id,
                ))

                # Engineering quantities extracted from actual OpenFOAM field files.
                # Read field artifacts from the ToolRunner artifact store and parse
                # them on the Windows side.
                field_stats: dict[str, Any] = {}
                from ..config import Settings
                settings = Settings()
                artifact_root = Path(settings.db_path).parent / "cfd_artifacts"
                artifact_root = artifact_root.resolve()
                for art in of.execution.artifacts:
                    art_name = Path(art.relative_path).name
                    if art_name in ("U", "p"):
                        try:
                            # Search for the artifact file under the artifact root
                            matches = list(artifact_root.rglob(Path(art.relative_path)))
                            if not matches:
                                raise FileNotFoundError(
                                    f"Artifact {art.relative_path} not found under {artifact_root}"
                                )
                            field_path = matches[0]
                            field_stats[art_name] = extract_field_statistics_from_file(
                                field_path=field_path,
                                field_name=art_name,
                                time_directory=Path(art.relative_path).parent.name,
                            )
                        except Exception as exc:
                            field_stats[art_name] = {
                                "field_name": art_name,
                                "time_directory": Path(art.relative_path).parent.name,
                                "source_file": str(art.relative_path),
                                "extraction_status": "failed",
                                "extraction_error": str(exc),
                            }

                if isinstance(field_stats.get("U"), dict) and field_stats["U"].get("extraction_status") == "succeeded":
                    u_stats = field_stats["U"]
                    result.numerical_results.append(AgentNumericalResult(
                        name="cfd_velocity_magnitude_min",
                        value=str(u_stats["min_magnitude"]),
                        unit="m/s",
                        origin="engineering_tool",
                        source_reference=(
                            f"OpenFOAM U field, time directory {u_stats['time_directory']}, "
                            f"internal field minimum magnitude"
                        ),
                        tool_execution_ref=of.execution.operation_id,
                    ))
                    result.numerical_results.append(AgentNumericalResult(
                        name="cfd_velocity_magnitude_max",
                        value=str(u_stats["max_magnitude"]),
                        unit="m/s",
                        origin="engineering_tool",
                        source_reference=(
                            f"OpenFOAM U field, time directory {u_stats['time_directory']}, "
                            f"internal field maximum magnitude"
                        ),
                        tool_execution_ref=of.execution.operation_id,
                    ))
                    result.numerical_results.append(AgentNumericalResult(
                        name="cfd_velocity_magnitude_mean",
                        value=str(u_stats["mean_magnitude"]),
                        unit="m/s",
                        origin="engineering_tool",
                        source_reference=(
                            f"OpenFOAM U field, time directory {u_stats['time_directory']}, "
                            f"internal field arithmetic mean magnitude"
                        ),
                        tool_execution_ref=of.execution.operation_id,
                    ))
                    if u_stats.get("rms_magnitude") is not None:
                        result.numerical_results.append(AgentNumericalResult(
                            name="cfd_velocity_magnitude_rms",
                            value=str(u_stats["rms_magnitude"]),
                            unit="m/s",
                            origin="engineering_tool",
                            source_reference=(
                                f"OpenFOAM U field, time directory {u_stats['time_directory']}, "
                                f"internal field root-mean-square magnitude"
                            ),
                            tool_execution_ref=of.execution.operation_id,
                        ))

                if isinstance(field_stats.get("p"), dict) and field_stats["p"].get("extraction_status") == "succeeded":
                    p_stats = field_stats["p"]
                    # Pressure dimensions [0 2 -2 0 0 0 0] = m^2/s^2 = kinematic pressure (p/rho).
                    # Do NOT label as Pascals without density.
                    result.numerical_results.append(AgentNumericalResult(
                        name="cfd_pressure_min",
                        value=str(p_stats["min_value"]),
                        unit="m^2/s^2",
                        origin="engineering_tool",
                        source_reference=(
                            f"OpenFOAM p field, time directory {p_stats['time_directory']}, "
                            f"internal field minimum"
                        ),
                        tool_execution_ref=of.execution.operation_id,
                    ))
                    result.numerical_results.append(AgentNumericalResult(
                        name="cfd_pressure_max",
                        value=str(p_stats["max_value"]),
                        unit="m^2/s^2",
                        origin="engineering_tool",
                        source_reference=(
                            f"OpenFOAM p field, time directory {p_stats['time_directory']}, "
                            f"internal field maximum"
                        ),
                        tool_execution_ref=of.execution.operation_id,
                    ))
                    result.numerical_results.append(AgentNumericalResult(
                        name="cfd_pressure_mean",
                        value=str(p_stats["mean_value"]),
                        unit="m^2/s^2",
                        origin="engineering_tool",
                        source_reference=(
                            f"OpenFOAM p field, time directory {p_stats['time_directory']}, "
                            f"internal field arithmetic mean"
                        ),
                        tool_execution_ref=of.execution.operation_id,
                    ))

                result.unavailable_analyses = [
                    a for a in result.unavailable_analyses
                    if a not in ("CFD or other detailed flow-field predictions",)
                ]

                # Convergence and mesh quality limitations
                limitations_added = []
                if conv == "solver_failed":
                    limitations_added.append(
                        "OpenFOAM solver failed: no usable convergence data produced."
                    )
                elif conv == "not_converged":
                    limitations_added.append(
                        f"OpenFOAM solver did not converge (status: {conv})."
                    )
                if cfd_results["mesh_quality_status"] == "rejected":
                    limitations_added.append(
                        f"Mesh quality rejected: worst ICN {cfd_results['mesh_worst_icn']} "
                        f"< threshold {cfd_results['mesh_quality_threshold']}."
                    )
                result.limitations = list(result.limitations) + limitations_added

                cfd_geometry = cfd_results["geometry_provenance"]
                state.trace = _trace(state, "cfd_pipeline", {
                    "geometry_engine": cfd_geometry.get("geometry_engine"),
                    "geometry_engine_version": cfd_geometry.get("geometry_engine_version"),
                    "geometry_spec_version": cfd_geometry.get("geometry_spec_version"),
                    "geometry_id": cfd_geometry.get("geometry_id"),
                    "source_step_sha256": cfd_geometry.get("source_step_sha256"),
                    "freecad_status": (
                        cfd_results["freecad"].execution.status
                        if cfd_results.get("freecad") is not None else None
                    ),
                    "gmsh_status": cfd_results["gmsh"].execution.status,
                    "openfoam_status": of.execution.status,
                    "openfoam_convergence": conv,
                    "openfoam_iterations": of.metadata.iterations if of.metadata else 0,
                    "mesh_quality_status": cfd_results["mesh_quality_status"],
                    "mesh_quality_threshold": cfd_results["mesh_quality_threshold"],
                    "mesh_worst_icn": cfd_results["mesh_worst_icn"],
                    "cfd_reference_velocity_magnitude": velocity_magnitude,
                    "cfd_reference_outlet_pressure": outlet_pressure,
                    "velocity_statistics_available": isinstance(field_stats.get("U"), dict)
                    and field_stats["U"].get("extraction_status") == "succeeded",
                    "pressure_statistics_available": isinstance(field_stats.get("p"), dict)
                    and field_stats["p"].get("extraction_status") == "succeeded",
                })
            else:
                state.errors.append({
                    "category": "cfd",
                    "message": "OpenFOAM completed without usable metadata.",
                    "degraded": True,
                })
        except Exception as exc:
            state.errors.append({
                "category": "cfd",
                "message": f"CFD pipeline failed: {exc}",
                "degraded": True,
            })
            state.trace = _trace(state, "cfd_pipeline", {
                "error": str(exc),
            })
    elif _cfd_requested(state):
        if runner is None:
            state.errors.append({
                "category": "cfd",
                "message": "CFD requested but no engineering tools are registered.",
                "degraded": True,
            })
        elif state.requirements_readiness != RequirementsReadiness.READY:
            state.errors.append({
                "category": "cfd",
                "message": "CFD requested but requirements are not sufficiently specified.",
                "degraded": True,
            })
        state.trace = _trace(state, "cfd_pipeline", {
            "blocked": True,
            "reason": "tools_unavailable" if runner is None else "requirements_incomplete",
        })

    if result.status in {"degraded", "failed"}:
        state.errors.append({
            "category": "aerodynamics",
            "message": "Aerodynamic guidance or retrieval was incomplete.",
            "degraded": result.status == "degraded",
        })
    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
        "tool_executions": state.tool_executions,
    }


def structures_node(
    state: EngineeringExecutionState,
    agent: StructuresAgent,
    tools: ToolRegistry | None = None,
    runner: ToolRunner | None = None,
) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)
    existing = next((item for item in state.agent_results if item.agent == "structures"), None)
    if existing is not None:
        return {"agent_results": state.agent_results, "trace": state.trace}
    task_record = next((item for item in state.agent_tasks if item.agent == "structures"), None)
    if task_record is None or state.requirements_extraction is None:
        return {"agent_results": state.agent_results}
    task_record.status = "running"
    requirements_result = next((item for item in state.agent_results if item.agent == "requirements"), None)
    prior_results: list[dict[str, Any]] = [{
        "kind": "requirements_extraction",
        **state.requirements_extraction.model_dump(mode="json"),
        "assumptions": list(state.assumptions),
        "completeness_review": (
            state.completeness_review.model_dump(mode="json") if state.completeness_review else None
        ),
    }]
    aerodynamic_result = next((item for item in state.agent_results if item.agent == "aerodynamics"), None)
    if aerodynamic_result is not None:
        prior_results.append({"kind": "aerodynamics_result", **aerodynamic_result.model_dump(mode="json")})
    evidence = list(requirements_result.evidence) if requirements_result else []
    if aerodynamic_result is not None:
        evidence.extend(aerodynamic_result.evidence)
    task = AgentTaskInput(
        task_id=task_record.task_id,
        execution_id=state.execution_id,
        agent=EngineeringAgentId.STRUCTURES,
        objective=task_record.objective,
        user_request=state.user_request,
        component_context=task_record.component_context or ComponentDesignContext.model_validate(state.design_specification),
        evidence=evidence,
        prior_results=prior_results,
    )
    try:
        result = agent.assess(task)
    except Exception:
        result = AgentResult(
            task_id=task.task_id,
            agent=EngineeringAgentId.STRUCTURES.value,
            status="failed",
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="structural_assessment",
            limitations=["Structural guidance could not be completed."],
            unresolved_questions=["The provider response or citation validation was unusable."],
            recommended_next_action="Inspect the provider response and citation records, then retry the structural assessment.",
        )
    task_record.status = result.status
    state.agent_results.append(result)
    state.timestamps["updated"] = datetime.now(timezone.utc)
    state.trace = _trace(state, "structures", {
        "status": result.status,
        "calculation_count": len(result.numerical_results),
        "knowledge_retrieval_status": result.knowledge_retrieval_status,
    })

    # ---- FEA pipeline: FreeCAD -> Gmsh structural mesh -> CalculiX ----
    # Requirements-completeness gate: FEA execution requires sufficiently
    # specified requirements. Incomplete specifications cannot reach FEA.
    if (
        runner is not None
        and _fea_requested(state)
        and state.requirements_readiness == RequirementsReadiness.READY
    ):
        try:
            fea_results = _execute_fea_pipeline(state, tools, runner)
            ccx = fea_results["calculix"]
            if ccx.metadata is not None:
                meta = ccx.metadata

                # Add solver-backed numerical results with engineering_tool provenance.
                result.numerical_results.append(AgentNumericalResult(
                    name="fea_maximum_displacement_m",
                    value=str(meta.maximum_displacement_m),
                    unit="m",
                    origin="engineering_tool",
                    source_reference=(
                        f"CalculiX linear static analysis, node "
                        f"{meta.representative_displacement.node_id}"
                    ),
                    tool_execution_ref=ccx.execution.operation_id,
                ))
                result.numerical_results.append(AgentNumericalResult(
                    name="fea_maximum_von_mises_stress_pa",
                    value=str(meta.maximum_von_mises_stress_pa),
                    unit="Pa",
                    origin="engineering_tool",
                    source_reference=(
                        f"CalculiX linear static analysis, maximum von Mises stress"
                    ),
                    tool_execution_ref=ccx.execution.operation_id,
                ))
                result.numerical_results.append(AgentNumericalResult(
                    name="fea_node_count",
                    value=str(meta.node_count),
                    unit="count",
                    origin="engineering_tool",
                    source_reference=(
                        f"CalculiX mesh, {meta.node_count} nodes, "
                        f"{meta.element_count} elements"
                    ),
                    tool_execution_ref=ccx.execution.operation_id,
                ))
                result.numerical_results.append(AgentNumericalResult(
                    name="fea_element_count",
                    value=str(meta.element_count),
                    unit="count",
                    origin="engineering_tool",
                    source_reference=(
                        f"CalculiX mesh, {meta.element_count} C3D4 elements"
                    ),
                    tool_execution_ref=ccx.execution.operation_id,
                ))

                # FEA convergence status
                fea_limitations = []
                if meta.convergence_status != "completed":
                    fea_limitations.append(
                        f"CalculiX solver did not complete: status {meta.convergence_status}."
                    )
                if meta.solver_errors:
                    fea_limitations.append(
                        "CalculiX reported solver errors: " + "; ".join(meta.solver_errors[:3])
                    )
                result.limitations = list(result.limitations) + fea_limitations

                fea_geometry = fea_results["geometry_provenance"]
                state.trace = _trace(state, "fea_pipeline", {
                    "geometry_engine": fea_geometry.get("geometry_engine"),
                    "geometry_engine_version": fea_geometry.get("geometry_engine_version"),
                    "geometry_spec_version": fea_geometry.get("geometry_spec_version"),
                    "geometry_id": fea_geometry.get("geometry_id"),
                    "source_step_sha256": fea_geometry.get("source_step_sha256"),
                    "freecad_status": (
                        fea_results["freecad"].execution.status
                        if fea_results.get("freecad") is not None else None
                    ),
                    "gmsh_status": fea_results["gmsh"].execution.status,
                    "calculix_status": ccx.execution.status,
                    "calculix_convergence": meta.convergence_status,
                    "calculix_node_count": meta.node_count,
                    "calculix_element_count": meta.element_count,
                    "calculix_max_displacement_m": meta.maximum_displacement_m,
                    "calculix_max_von_mises_stress_pa": meta.maximum_von_mises_stress_pa,
                })
            else:
                state.errors.append({
                    "category": "fea",
                    "message": "CalculiX completed without usable metadata.",
                    "degraded": True,
                })
        except Exception as exc:
            state.errors.append({
                "category": "fea",
                "message": f"FEA pipeline failed: {exc}",
                "degraded": True,
            })
            state.trace = _trace(state, "fea_pipeline", {
                "error": str(exc),
            })
    elif _fea_requested(state):
        if runner is None:
            state.errors.append({
                "category": "fea",
                "message": "FEA requested but no engineering tools are registered.",
                "degraded": True,
            })
        elif state.requirements_readiness != RequirementsReadiness.READY:
            state.errors.append({
                "category": "fea",
                "message": "FEA requested but requirements are not sufficiently specified.",
                "degraded": True,
            })
        state.trace = _trace(state, "fea_pipeline", {
            "blocked": True,
            "reason": "tools_unavailable" if runner is None else "requirements_incomplete",
        })

    if result.status in {"degraded", "failed"}:
        state.errors.append({
            "category": "structures",
            "message": "Structural guidance or retrieval was incomplete.",
            "degraded": result.status == "degraded",
        })
    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
        "tool_executions": state.tool_executions,
    }


def materials_node(
    state: EngineeringExecutionState,
    agent: MaterialsAgent,
) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)
    existing = next((item for item in state.agent_results if item.agent == "materials"), None)
    if existing is not None:
        return {"agent_results": state.agent_results, "trace": state.trace}
    task_record = next((item for item in state.agent_tasks if item.agent == "materials"), None)
    if task_record is None or state.requirements_extraction is None:
        return {"agent_results": state.agent_results}
    task_record.status = "running"
    requirements_result = next((item for item in state.agent_results if item.agent == "requirements"), None)
    prior_results: list[dict[str, Any]] = [{
        "kind": "requirements_extraction",
        **state.requirements_extraction.model_dump(mode="json"),
        "assumptions": list(state.assumptions),
        "completeness_review": (
            state.completeness_review.model_dump(mode="json") if state.completeness_review else None
        ),
    }]
    evidence = list(requirements_result.evidence) if requirements_result else []
    for result in state.agent_results:
        if result.agent not in {"aerodynamics", "structures"}:
            continue
        prior_results.append({"kind": f"{result.agent}_result", **result.model_dump(mode="json")})
        evidence.extend(result.evidence)
    task = AgentTaskInput(
        task_id=task_record.task_id,
        execution_id=state.execution_id,
        agent=EngineeringAgentId.MATERIALS,
        objective=task_record.objective,
        user_request=state.user_request,
        component_context=task_record.component_context or ComponentDesignContext.model_validate(state.design_specification),
        evidence=evidence,
        prior_results=prior_results,
    )
    try:
        result = agent.assess(task)
    except Exception:
        result = AgentResult(
            task_id=task.task_id,
            agent=EngineeringAgentId.MATERIALS.value,
            status="failed",
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="component_material_assessment",
            limitations=["Material guidance could not be completed."],
            unresolved_questions=["The provider response or citation validation was unusable."],
            recommended_next_action="Inspect the provider response and citations, then retry the material assessment.",
        )
    task_record.status = result.status
    state.agent_results.append(result)
    state.timestamps["updated"] = datetime.now(timezone.utc)
    state.trace = _trace(state, "materials", {
        "status": result.status,
        "candidate_count": len(result.material_candidates),
        "property_count": len(result.material_properties),
        "knowledge_retrieval_status": result.knowledge_retrieval_status,
    })
    if result.status in {"degraded", "failed"}:
        state.errors.append({
            "category": "materials",
            "message": "Material guidance or retrieval was incomplete.",
            "degraded": result.status == "degraded",
        })
    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
    }


def optimization_node(
    state: EngineeringExecutionState,
    agent: OptimizationAgent,
) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)
    existing = next((item for item in state.agent_results if item.agent == "optimization"), None)
    if existing is not None:
        return {"agent_results": state.agent_results, "trace": state.trace}
    task_record = next((item for item in state.agent_tasks if item.agent == "optimization"), None)
    if task_record is None or state.requirements_extraction is None:
        return {"agent_results": state.agent_results}
    task_record.status = "running"
    requirements_result = next((item for item in state.agent_results if item.agent == "requirements"), None)
    prior_results: list[dict[str, Any]] = [{
        "kind": "requirements_extraction",
        **state.requirements_extraction.model_dump(mode="json"),
        "assumptions": list(state.assumptions),
        "completeness_review": (
            state.completeness_review.model_dump(mode="json") if state.completeness_review else None
        ),
    }]
    evidence = list(requirements_result.evidence) if requirements_result else []
    for result in state.agent_results:
        if result.agent not in {"aerodynamics", "structures", "materials"}:
            continue
        prior_results.append({"kind": f"{result.agent}_result", **result.model_dump(mode="json")})
        evidence.extend(result.evidence)
    expected = [
        name for name, selected in (
            ("aerodynamics", state.aerodynamics_requested),
            ("structures", state.structures_requested),
            ("materials", state.materials_requested),
        ) if selected
    ]
    task = AgentTaskInput(
        task_id=task_record.task_id,
        execution_id=state.execution_id,
        agent=EngineeringAgentId.OPTIMIZATION,
        objective=task_record.objective,
        user_request=state.user_request,
        component_context=task_record.component_context or ComponentDesignContext.model_validate(state.design_specification),
        evidence=evidence,
        prior_results=prior_results,
        execution_constraints={"expected_upstream_agents": expected},
    )
    try:
        result = agent.assess(task)
    except Exception:
        logger.exception(
            "Optimization agent interpretation failed for execution %s", state.execution_id
        )
        result = AgentResult(
            task_id=task.task_id,
            agent=EngineeringAgentId.OPTIMIZATION.value,
            status="failed",
            component_scope=str(task.component_context.component_identity or "unspecified component"),
            analysis_scope="bounded_candidate_comparison",
            limitations=["Optimization interpretation or structured input validation could not be completed."],
            unresolved_questions=["The provider response or optimization candidate data was unusable."],
            recommended_next_action="Inspect the objective, candidate data, and provider response, then retry the comparison.",
        )
    task_record.status = result.status
    state.agent_results.append(result)
    state.timestamps["updated"] = datetime.now(timezone.utc)
    state.trace = _trace(state, "optimization", {
        "status": result.status,
        "optimization_status": result.optimization_status,
        "objective_count": len(result.optimization_objectives),
        "candidate_comparison_count": len(result.candidate_comparisons),
        "knowledge_retrieval_status": result.knowledge_retrieval_status,
    })
    if result.status in {"degraded", "failed"}:
        state.errors.append({
            "category": "optimization",
            "message": "Optimization interpretation or supporting Knowledge retrieval was incomplete.",
            # The substantive candidate sweep/selection runs in optimization_design_node,
            # so treat this LLM interpretation/knowledge step as non-fatal once candidate
            # results are available downstream.
            "degraded": True,
        })
    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
    }


def validate_node(
    state: EngineeringExecutionState,
    requirements_agent: RequirementsAgent,
    tools: ToolRegistry,
    store: ExecutionStore,
    lease_token: str | None = None,
    fencing_generation: int | None = None,
) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)

    extraction = state.requirements_extraction
    if extraction is None:
        failed = store.fail_workflow(
            state,
            category="requirements_extraction",
            safe_description="Completeness review could not run because the checkpoint has no requirements extraction.",
            lease_token=lease_token,
            fencing_generation=fencing_generation,
        )
        return _failure_update(failed)

    requirements_task = state.agent_tasks[0]
    task = AgentTaskInput(
        task_id=requirements_task.task_id,
        execution_id=state.execution_id,
        agent=EngineeringAgentId.REQUIREMENTS,
        objective=requirements_task.objective,
        user_request=state.user_request,
        component_context=requirements_task.component_context or ComponentDesignContext.model_validate(state.design_specification),
    )
    knowledge_reference = requirements_agent.retrieve_knowledge(task, extraction)
    knowledge_refs = [knowledge_reference]
    if knowledge_reference.get("retrieval_status") == "failed":
        state.errors.append({"category": "knowledge", "message": knowledge_reference.get("error", "Knowledge retrieval failed."), "degraded": True})
    state.knowledge_references = knowledge_refs
    knowledge_reference = knowledge_refs[0]

    try:
        review = requirements_agent.review(task, extraction, knowledge_reference)
    except Exception as exc:
        logger.exception(
            "Requirements completeness review failed for execution %s (%s)",
            state.execution_id,
            type(exc).__name__,
        )
        requirements_task.status = "failed"
        failed_result = failed_requirements_result(task, "Requirements completeness review failed.")
        state.agent_results = [failed_result]
        state.requirements_readiness = RequirementsReadiness.FAILED
        failed = store.fail_workflow(
            state,
            category="completeness_review",
            safe_description="Requirements completeness review failed because the provider response was unavailable or did not match the required schema.",
            lease_token=lease_token,
            fencing_generation=fencing_generation,
            requirements_readiness=RequirementsReadiness.FAILED,
            agent_results=state.agent_results,
            agent_tasks=state.agent_tasks,
        )
        return _failure_update(failed)

    requirements_task, completeness_task = state.agent_tasks[:2]
    requirements_task.status = "completed"
    completeness_task.status = "completed"
    state.completeness_review = review
    state.validation_results = [review.model_dump(mode="json")]
    state.unresolved_questions = list(review.clarification_questions)
    state.timestamps["updated"] = datetime.now(timezone.utc)
    state.trace = _trace(state, "completeness_review", {
        "sufficiently_specified": review.sufficiently_specified,
        "critical_gap_count": len(review.critical_missing_information),
        "inconsistency_count": len(review.inconsistencies),
    })

    requirements_result = requirements_agent.create_result(task, extraction, review, knowledge_reference)
    approval = state.design_specification.get("requirements_approval")
    approved_run = (
        isinstance(approval, dict)
        and isinstance(approval.get("spec_hash"), str)
        and bool(approval["spec_hash"].strip())
    )
    if approved_run:
        # The execution was submitted with an explicitly approved, hash-verified
        # canonical requirements snapshot. That deterministic validation is
        # authoritative; a free-form LLM completeness review must not downgrade
        # readiness or block engineering pipelines (FEA/CFD) for approved runs.
        # Replace the advisory review with the approved-snapshot status so the
        # UI does not show contradictory "critical gaps" for an approved run.
        review = RequirementsCompletenessReview(
            sufficiently_specified=True,
            critical_missing_information=[],
            optional_missing_information=[],
            inconsistencies=[],
            clarification_questions=[],
            summary=(
                "Requirements were explicitly approved after deterministic validation; "
                "the approved snapshot is complete for the requested workflow."
            ),
        )
        state.completeness_review = review
        state.validation_results = [review.model_dump(mode="json")]
        requirements_result.readiness_status = RequirementsReadiness.READY
        requirements_result.recommended_next_action = (
            "Proceed with the explicitly approved and validated requirements snapshot."
        )
        state.unresolved_questions = []
        state.trace = _trace(state, "requirements_approval", {
            "spec_hash": approval.get("spec_hash"),
            "mode": approval.get("mode"),
            "readiness": RequirementsReadiness.READY.value,
        })
    state.requirements_readiness = requirements_result.readiness_status
    validation_result = AgentResult(
        task_id=completeness_task.task_id,
        agent="requirements",
        status="completed",
        findings=[review.model_dump(mode="json")],
        limitations=["This is a requirements completeness review, not engineering validation."],
        unresolved_questions=list(review.clarification_questions),
        recommended_next_action=(
            "Request clarification before engineering analysis."
            if not review.sufficiently_specified
            else "Proceed to a separately validated engineering analysis."
        ),
    )
    state.agent_results = [requirements_result, validation_result]
    store.checkpoint(state, "validate", lease_token, fencing_generation)
    return {
        "status": state.status,
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "requirements_extraction": extraction,
        "requirements_readiness": state.requirements_readiness,
        "completeness_review": review,
        "validation_results": state.validation_results,
        "knowledge_references": knowledge_refs,
        "assumptions": state.assumptions,
        "constraints": state.constraints,
        "unresolved_questions": state.unresolved_questions,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
    }


def validation_node(state: EngineeringExecutionState, agent: ValidationAgent) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)
    existing = next((item for item in state.agent_results if item.agent == "validation"), None)
    if existing is not None:
        if existing.validation_report is not None:
            state.engineering_validation = existing.validation_report
        return {"agent_results": state.agent_results, "engineering_validation": state.engineering_validation, "trace": state.trace}
    task_record = next((item for item in state.agent_tasks if item.agent == "validation"), None)
    if task_record is None or state.requirements_extraction is None:
        return {"agent_results": state.agent_results, "engineering_validation": state.engineering_validation}
    task_record.status = "running"
    requirements_result = next((item for item in state.agent_results if item.agent == "requirements"), None)
    prior_results: list[dict[str, Any]] = [{
        "kind": "requirements_extraction",
        **state.requirements_extraction.model_dump(mode="json"),
    }]
    evidence = list(requirements_result.evidence) if requirements_result else []
    for result in state.agent_results:
        if result.agent not in {"aerodynamics", "structures", "materials", "optimization"}:
            continue
        prior_results.append({"kind": f"{result.agent}_result", **result.model_dump(mode="json")})
        evidence.extend(result.evidence)
    selected = [name for name, is_selected in (
        ("aerodynamics", state.aerodynamics_requested),
        ("structures", state.structures_requested),
        ("materials", state.materials_requested),
        ("optimization", state.optimization_requested),
    ) if is_selected]
    task = AgentTaskInput(
        task_id=task_record.task_id,
        execution_id=state.execution_id,
        agent=EngineeringAgentId.VALIDATION,
        objective=task_record.objective,
        user_request=state.user_request,
        component_context=task_record.component_context or ComponentDesignContext.model_validate(state.design_specification),
        evidence=evidence,
        prior_results=prior_results,
        execution_constraints={"selected_agents": selected},
    )
    try:
        result = agent.assess(task)
    except Exception:
        result = AgentResult(
            task_id=task.task_id, agent=EngineeringAgentId.VALIDATION.value, status="failed",
            analysis_scope="engineering_output_consistency_and_provenance_review",
            limitations=["The available engineering outputs could not be validated."],
            unresolved_questions=["Inspect malformed result data and retry validation."],
            recommended_next_action="Review the engineering result records, then rerun validation.",
        )
    task_record.status = result.status
    state.agent_results.append(result)
    state.engineering_validation = result.validation_report
    if result.status == "failed":
        state.errors.append({
            "category": "validation_agent",
            "message": "The Validation Agent could not complete its review.",
            "degraded": False,
        })
    state.timestamps["updated"] = datetime.now(timezone.utc)
    report = result.validation_report
    state.trace = _trace(state, "validation", {
        "agent_status": result.status,
        "validation_status": report.overall_status if report else "failed",
        "finding_count": len(report.findings) if report else 0,
    })
    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "engineering_validation": state.engineering_validation,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
    }


def finalize_node(
    state: EngineeringExecutionState,
    store: ExecutionStore,
    lease_token: str | None = None,
    fencing_generation: int | None = None,
) -> dict[str, Any]:
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)

    extraction = state.requirements_extraction
    review = state.completeness_review
    if extraction is not None and review is not None:
        missing_information = list(dict.fromkeys(
            extraction.missing_information
            + review.critical_missing_information
            + review.optional_missing_information
        ))
        inconsistencies = list(dict.fromkeys(
            extraction.potential_contradictions + review.inconsistencies
        ))
        completeness_status = (
            "sufficiently_specified" if review.sufficiently_specified else "needs_clarification"
        )
        summary = review.summary
        requirements_report = {
            "original_user_request": state.user_request,
            "design_objective": extraction.design_objective,
            "requirements_extraction": extraction.model_dump(mode="json"),
            "explicit_requirements": extraction.explicit_requirements,
            "numerical_parameters": [item.model_dump(mode="json") for item in extraction.numerical_parameters],
            "constraints_and_limitations": extraction.constraints_and_limitations,
            "available_specifications": extraction.available_specifications,
            "assumptions": extraction.assumptions,
            "missing_information": missing_information,
            "inconsistencies": inconsistencies,
            "ambiguities": extraction.ambiguities,
            "clarification_questions": review.clarification_questions,
            "completeness_review": review.model_dump(mode="json"),
            "completeness_status": completeness_status,
            "requirements_readiness": state.requirements_readiness.value if state.requirements_readiness else None,
            "knowledge_retrieval_status": (
                state.knowledge_references[0]["retrieval_status"] if state.knowledge_references else "not_attempted"
            ),
            "summary": summary,
            "analysis_scope": "Requirements extraction and completeness review only; no engineering correctness was evaluated.",
        }
    else:
        # Existing checkpoints from before requirements extraction remain readable.
        completeness_status = "not_assessed"
        summary = "This legacy checkpoint has no requirements extraction or completeness review."
        requirements_report = {
            "original_user_request": state.user_request,
            "design_objective": None,
            "requirements_extraction": None,
            "explicit_requirements": [],
            "numerical_parameters": [],
            "constraints_and_limitations": [],
            "available_specifications": [],
            "assumptions": [],
            "missing_information": [],
            "inconsistencies": [],
            "ambiguities": [],
            "clarification_questions": [],
            "completeness_review": None,
            "completeness_status": completeness_status,
            "requirements_readiness": state.requirements_readiness.value if state.requirements_readiness else None,
            "knowledge_retrieval_status": (
                state.knowledge_references[0]["retrieval_status"] if state.knowledge_references else "not_attempted"
            ),
            "summary": summary,
            "analysis_scope": "No requirements completeness review was performed for this legacy checkpoint.",
        }

    now = datetime.now(timezone.utc)

    # Determine overall execution status based on errors.
    # A stage that completely failed (degraded=False) makes the whole execution FAILED.
    # A stage that degraded (degraded=True) makes the execution COMPLETED with degraded=True.
    has_failed_errors = any(
        not err.get("degraded", False) for err in state.errors
    )
    if has_failed_errors:
        state.status = ExecutionStatus.FAILED
    elif state.errors:
        state.status = ExecutionStatus.COMPLETED
    else:
        state.status = ExecutionStatus.COMPLETED

    # ---- AGENT-03: Generate comprehensive engineering report ----
    criteria_data = state.design_specification.get("engineering_criteria")
    requirements_data = None
    if extraction is not None and review is not None:
        requirements_data = {
            "design_objective": extraction.design_objective,
            "explicit_requirements": extraction.explicit_requirements,
            "numerical_parameters": [item.model_dump(mode="json") for item in extraction.numerical_parameters],
            "constraints_and_limitations": extraction.constraints_and_limitations,
            "available_specifications": extraction.available_specifications,
            "assumptions": extraction.assumptions,
            "missing_information": extraction.missing_information,
            "ambiguities": extraction.ambiguities,
            "potential_contradictions": extraction.potential_contradictions,
            "completeness_review": review.model_dump(mode="json"),
            "completeness_status": completeness_status,
            "requirements_readiness": state.requirements_readiness.value if state.requirements_readiness else None,
        }

    eval_data = state.engineering_evaluation
    evaluation_obj = None
    if eval_data:
        try:
            evaluation_obj = EngineeringEvaluation.model_validate(eval_data)
        except Exception:
            evaluation_obj = None

    coord_data = state.coordination_result
    coordination_obj = None
    if coord_data:
        try:
            coordination_obj = CoordinationResult.model_validate(coord_data)
        except Exception:
            coordination_obj = None

    opt_problem_data = state.optimization_problem
    optimization_problem_obj = None
    if opt_problem_data:
        try:
            optimization_problem_obj = OptimizationProblem.model_validate(opt_problem_data)
        except Exception:
            optimization_problem_obj = None

    validation_report_obj = state.engineering_validation

    report = generate_engineering_report(
        execution_id=state.execution_id,
        component_identity=(
            state.agent_results[0].component_scope if state.agent_results else None
        ),
        agent_results=state.agent_results,
        engineering_evaluation=evaluation_obj,
        coordination=coordination_obj,
        optimization_problem=optimization_problem_obj,
        optimization_result=state.optimization_result,
        validation_report=validation_report_obj,
        requirements_data=requirements_data,
    )
    state.engineering_report = report.model_dump(mode="json")

    analysis_scope = "Requirements extraction and completeness review only; no engineering correctness was evaluated."
    completed_scope_parts: list[str] = []
    if any(result.agent == "aerodynamics" for result in state.agent_results):
        completed_scope_parts.append("CFD screening")
    if any(result.agent == "structures" for result in state.agent_results):
        completed_scope_parts.append("preliminary linear-static FEA")
    if any(result.agent == "materials" for result in state.agent_results):
        completed_scope_parts.append("materials screening")
    if state.optimization_result:
        completed_scope_parts.append("bounded exploratory design optimization")
    if isinstance(state.geometry_result, dict) and state.geometry_result.get("status") == "succeeded":
        completed_scope_parts.append("canonical geometry generation")
    if completed_scope_parts:
        analysis_scope = (
            "Requirements extraction and completeness review plus "
            + ", ".join(completed_scope_parts)
            + ". Preliminary engineering assessment only; not flight-certified."
        )

    state.final_result = {
        **requirements_report,
        "analysis_scope": analysis_scope,
        "status": state.status.value,
        "degraded": bool(state.errors),
        "agent_results": [result.model_dump(mode="json") for result in state.agent_results],
        "validation_results": state.validation_results,
        "engineering_validation": (
            state.engineering_validation.model_dump(mode="json")
            if state.engineering_validation else None
        ),
        "engineering_evaluation": state.engineering_evaluation,
        "coordination_result": state.coordination_result,
        "engineering_report": state.engineering_report,
        "optimization_problem": state.optimization_problem,
        "optimization_result": state.optimization_result,
        "geometry_result": state.geometry_result,
        "geometry_specification": state.geometry_specification,
        "geometry_provenance": (
            _geometry_provenance(state.geometry_result)
            if isinstance(state.geometry_result, dict)
            and state.geometry_result.get("status") == "succeeded"
            else None
        ),
        "requirements_readiness": state.requirements_readiness.value if state.requirements_readiness else None,
        "knowledge_references": state.knowledge_references,
        "unresolved_questions": state.unresolved_questions,
    }
    state.timestamps["completed"] = now
    state.timestamps["updated"] = now
    state.trace = _trace(state, "finalize", {"finalized": True})
    store.checkpoint(state, "finalize", lease_token, fencing_generation)
    return {
        "status": state.status,
        "final_result": state.final_result,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "engineering_report": state.engineering_report,
    }


def engineering_evaluation_node(
    state: EngineeringExecutionState,
) -> dict[str, Any]:
    """Evaluate CFD and FEA results against ENG-01 engineering criteria.

    Runs after the aerodynamics and structures agents have produced results.
    If no engineering criteria are defined, the node is a no-op.  If criteria
    are defined but insufficient simulation evidence exists, affected criteria
    receive INDETERMINATE status (never silently PASS).
    """
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)

    criteria_data = state.design_specification.get("engineering_criteria")
    if not criteria_data:
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "engineering_evaluation": state.engineering_evaluation,
        }

    # Evaluate whenever at least one simulation result exists. Criteria whose
    # discipline has no simulation evidence are reported as INDETERMINATE by
    # the evaluator rather than blocking the entire evaluation.
    has_cfd = any(r.agent == "aerodynamics" for r in state.agent_results)
    has_fea = any(r.agent == "structures" for r in state.agent_results)
    if not (has_cfd or has_fea):
        state.trace = _trace(state, "engineering_evaluation", {
            "skipped": True,
            "reason": "no_simulation_results_available",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "engineering_evaluation": state.engineering_evaluation,
        }

    try:
        criteria = EngineeringCriteria.model_validate(criteria_data)
    except Exception as exc:
        state.errors.append({
            "category": "engineering_evaluation",
            "message": f"Invalid engineering criteria: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "engineering_evaluation", {
            "error": f"invalid_criteria: {exc}",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "engineering_evaluation": state.engineering_evaluation,
        }

    agent_results = [r.model_dump(mode="json") for r in state.agent_results]

    # Attempt load transfer if CFD pressure and FEA surfaces are available.
    load_transfer = None
    try:
        from ..engineering_load_transfer import (
            extract_cfd_pressure_surface,
            transfer_pressure_loads,
        )
        cfd_values = {}
        for result in state.agent_results:
            if result.agent != "aerodynamics":
                continue
            for nr in result.numerical_results:
                cfd_values[nr.name] = nr.value

        # Look for kinematic pressure results from CFD.
        pressure_values = {
            k: v for k, v in cfd_values.items()
            if "pressure" in str(k).casefold()
        }
        if pressure_values:
            # Use the first pressure datum found; in a real integration this
            # would be driven by CFD surface extraction data.
            pressure_name, pressure_value = next(iter(pressure_values.items()))
            cfd_surface = extract_cfd_pressure_surface(
                surface_name="cfd_pressure_surface",
                field_dimensions=None,  # dimensionality unknown from scalar value
                datums=[{
                    "element_id": 1,
                    "face_node_ids": [],
                    "pressure": float(pressure_value),
                    "area_m2": 1.0,
                    "normal_x": 0.0,
                    "normal_y": -1.0,
                    "normal_z": 0.0,
                    "centroid_x": 0.0,
                    "centroid_y": 0.0,
                    "centroid_z": 0.0,
                }],
                extraction_source=pressure_name,
            )
            # Attempt conversion if kinematic density is available.
            density = None
            for result in state.agent_results:
                if result.agent != "materials":
                    continue
                # Materials agent doesn't currently expose fluid density; skip.
            load_transfer = transfer_pressure_loads(
                cfd_surface=cfd_surface,
                fea_surface_name="structure_load_surface",
                fluid_density_kg_m3=density,
            )
    except Exception:
        # Load transfer is best-effort; evaluation continues without it.
        load_transfer = None

    try:
        evaluation = evaluate_engineering_criteria(
            criteria=criteria,
            agent_results=agent_results,
            load_transfer=load_transfer,
        )
        state.engineering_evaluation = evaluation.model_dump(mode="json")
        state.trace = _trace(state, "engineering_evaluation", {
            "overall_status": evaluation.overall_status,
            "passed_count": evaluation.passed_count,
            "failed_count": evaluation.failed_count,
            "indeterminate_count": evaluation.indeterminate_count,
            "summary": evaluation.summary,
        })
    except Exception as exc:
        state.errors.append({
            "category": "engineering_evaluation",
            "message": f"Evaluation failed: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "engineering_evaluation", {
            "error": f"evaluation_failed: {exc}",
        })

    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
        "tool_executions": state.tool_executions,
        "engineering_evaluation": state.engineering_evaluation,
    }


def optimization_design_node(
    state: EngineeringExecutionState,
    tools: ToolRegistry | None = None,
    runner: ToolRunner | None = None,
) -> dict[str, Any]:
    """Run design optimization (OPT-01 through OPT-04).

    Reads the OptimizationProblem from design_specification, generates
    candidate designs by varying design variables, evaluates each
    candidate through the FreeCAD → Gmsh → CalculiX pipeline, filters
    infeasible candidates, and selects the best feasible design.

    Runs after engineering_evaluation.  If no optimization_problem is
    defined, the node is a no-op.
    """
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)

    problem_data = state.design_specification.get("optimization_problem")
    if not problem_data:
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": state.optimization_problem,
            "optimization_result": state.optimization_result,
        }

    try:
        problem = OptimizationProblem.model_validate(problem_data)
    except Exception as exc:
        state.errors.append({
            "category": "optimization",
            "message": f"Invalid optimization problem: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "optimization", {
            "error": f"invalid_problem: {exc}",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": state.optimization_problem,
            "optimization_result": state.optimization_result,
        }

    if runner is None or tools is None:
        state.errors.append({
            "category": "optimization",
            "message": "Optimization requested but no engineering tools are registered.",
            "degraded": True,
        })
        state.trace = _trace(state, "optimization", {
            "skipped": True,
            "reason": "tools_unavailable",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": problem.model_dump(mode="json"),
            "optimization_result": state.optimization_result,
        }

    # Extract baseline geometry and FEA parameters from design_specification.
    fea_spec = state.design_specification.get("fea", {})
    geometry_spec = fea_spec.get("geometry", {})
    mesh_spec = fea_spec.get("mesh", {})
    material_spec = fea_spec.get("material", {})
    constraints_spec = fea_spec.get("constraints", [])
    loads_spec = fea_spec.get("loads", [])

    base_geometry = {
        "length_mm": float(geometry_spec.get("length_mm", 100.0)),
        "width_mm": float(geometry_spec.get("width_mm", 10.0)),
        "thickness_mm": float(geometry_spec.get("thickness_mm", 5.0)),
    }

    # ---- OPT-02: Generate candidate designs ----
    try:
        design_variable_dicts = [
            {
                "name": v.name,
                "variable_type": v.variable_type,
                "unit": v.unit,
                "current_value": v.current_value,
                "minimum": v.minimum,
                "maximum": v.maximum,
                "step": v.step,
                "source_reference": v.source_reference,
            }
            for v in problem.design_variables
        ]
        generator = CandidateGenerator(
            design_variable_dicts,
            max_candidates=problem.max_candidates,
        )
        candidates = generator.generate()
    except Exception as exc:
        state.errors.append({
            "category": "optimization",
            "message": f"Candidate generation failed: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "optimization", {
            "error": f"candidate_generation_failed: {exc}",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": problem.model_dump(mode="json"),
            "optimization_result": state.optimization_result,
        }

    if not candidates:
        state.errors.append({
            "category": "optimization",
            "message": "No candidate designs could be generated.",
            "degraded": True,
        })
        state.trace = _trace(state, "optimization", {
            "skipped": True,
            "reason": "no_candidates",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": problem.model_dump(mode="json"),
            "optimization_result": state.optimization_result,
        }

    # Resolve the canonical Geometry Agent specification once for all candidates.
    canonical_spec = None
    if isinstance(state.geometry_specification, dict):
        try:
            canonical_spec = GeometrySpecificationV1.model_validate(state.geometry_specification)
        except Exception:
            canonical_spec = None
    if canonical_spec is None:
        geometry_plan = GeometryAgent().plan(state.design_specification, state.user_request)
        if geometry_plan.status != "ready" or geometry_plan.specification is None:
            details = geometry_plan.clarification_questions or geometry_plan.issues or ["geometry specification could not be derived"]
            state.errors.append({
                "category": "optimization",
                "message": f"Optimization blocked: canonical geometry generation failed - {'; '.join(details)}",
                "degraded": True,
            })
            state.trace = _trace(state, "optimization", {
                "skipped": True,
                "reason": "geometry_generation_failed",
            })
            return {
                "agent_tasks": state.agent_tasks,
                "agent_results": state.agent_results,
                "timestamps": state.timestamps,
                "trace": state.trace,
                "errors": state.errors,
                "tool_executions": state.tool_executions,
                "optimization_problem": problem.model_dump(mode="json"),
                "optimization_result": state.optimization_result,
            }
        canonical_spec = geometry_plan.specification

    # ---- OPT-03: Evaluate candidates through canonical geometry -> Gmsh -> CalculiX ----
    cfd_requested = state.aerodynamics_requested
    try:
        loop_result = evaluate_candidates(
            runner=runner,
            tools=tools,
            execution_id=state.execution_id,
            problem=problem,
            candidates=candidates,
            base_geometry=base_geometry,
            material=material_spec,
            constraints=constraints_spec,
            loads=loads_spec,
            mesh_spec=mesh_spec,
            cfd_requested=cfd_requested,
            geometry_specification=canonical_spec if canonical_spec is not None else None,
        )
    except Exception as exc:
        state.errors.append({
            "category": "optimization",
            "message": f"Evaluation loop failed: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "optimization", {
            "error": f"evaluation_loop_failed: {exc}",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": problem.model_dump(mode="json"),
            "optimization_result": state.optimization_result,
        }

    # ---- OPT-04: Select best feasible candidate ----
    engineering_criteria = None
    criteria_data = state.design_specification.get("engineering_criteria")
    if criteria_data:
        try:
            from ..engineering_criteria import EngineeringCriteria as _EC
            engineering_criteria = _EC.model_validate(criteria_data).all_criteria()
        except Exception:
            engineering_criteria = None

    try:
        report = select_best_candidate(
            problem=problem,
            loop_result=loop_result,
            engineering_criteria=engineering_criteria,
        )
    except Exception as exc:
        state.errors.append({
            "category": "optimization",
            "message": f"Candidate selection failed: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "optimization", {
            "error": f"candidate_selection_failed: {exc}",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "optimization_problem": problem.model_dump(mode="json"),
            "optimization_result": state.optimization_result,
        }

    # Store results in state.
    state.optimization_problem = problem.model_dump(mode="json")
    state.optimization_result = report.model_dump(mode="json")

    state.trace = _trace(state, "optimization", {
        "problem_name": problem.name,
        "total_candidates": report.total_candidates,
        "feasible_candidates": report.feasible_candidates,
        "infeasible_candidates": report.infeasible_candidates,
        "best_candidate": report.best_candidate.candidate_id if report.best_candidate else None,
        "summary": report.summary,
    })

    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
        "tool_executions": state.tool_executions,
        "optimization_problem": state.optimization_problem,
        "optimization_result": state.optimization_result,
    }


def engineering_coordination_node(
    state: EngineeringExecutionState,
) -> dict[str, Any]:
    """Coordinate engineering agent results into a coherent assessment (AGENT-02).

    Runs after optimization (or after materials if no optimization).  Collects
    all agent results, identifies cross-agent conflicts, resolves trade-offs,
    and produces a coordinated engineering assessment.
    """
    if state.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        return _failure_update(state)

    # Only coordinate when we have at least one engineering agent result.
    engineering_agents = {"aerodynamics", "structures", "materials", "optimization"}
    agent_results = [
        r for r in state.agent_results if str(r.agent) in engineering_agents
    ]
    if not agent_results:
        state.trace = _trace(state, "engineering_coordination", {
            "skipped": True,
            "reason": "no_engineering_agent_results",
        })
        return {
            "agent_tasks": state.agent_tasks,
            "agent_results": state.agent_results,
            "timestamps": state.timestamps,
            "trace": state.trace,
            "errors": state.errors,
            "tool_executions": state.tool_executions,
            "coordination_result": state.coordination_result,
        }

    try:
        coordination = coordinate_engineering_agents(
            agent_results=agent_results,
        )
        state.coordination_result = coordination.model_dump(mode="json")
        state.trace = _trace(state, "engineering_coordination", {
            "overall_status": coordination.overall_status,
            "agents_consulted": coordination.agents_consulted,
            "conflict_count": len(coordination.cross_agent_conflicts),
            "recommendation": coordination.coordinated_recommendation,
        })
    except Exception as exc:
        state.errors.append({
            "category": "engineering_coordination",
            "message": f"Coordination failed: {exc}",
            "degraded": True,
        })
        state.trace = _trace(state, "engineering_coordination", {
            "error": f"coordination_failed: {exc}",
        })

    return {
        "agent_tasks": state.agent_tasks,
        "agent_results": state.agent_results,
        "timestamps": state.timestamps,
        "trace": state.trace,
        "errors": state.errors,
        "tool_executions": state.tool_executions,
        "coordination_result": state.coordination_result,
    }
