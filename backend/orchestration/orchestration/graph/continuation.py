from __future__ import annotations

from pathlib import Path

from ..agents.aerodynamics import AerodynamicsAgent
from ..agents.geometry import GeometryAgent
from ..agents.requirements import RequirementsAgent
from ..agents.structures import StructuresAgent
from ..agents.materials import MaterialsAgent
from ..agents.optimization import OptimizationAgent
from ..agents.validation import ValidationAgent
from ..config import Settings
from ..knowledge.client import KnowledgeClient
from ..llm.factory import create_llm_provider_with_fallback
from ..state.models import EngineeringExecutionState
from ..state.persistence import ExecutionStore
from ..tools.registry import ToolRegistry
from ..tools.runner import ToolRunner
from .nodes import (
    aerodynamics_node,
    engineering_coordination_node,
    engineering_evaluation_node,
    finalize_node,
    geometry_node,
    materials_node,
    optimization_design_node,
    optimization_node,
    structures_node,
    validate_node,
    validation_node,
)


def continue_from_checkpoint(
    settings: Settings,
    store: ExecutionStore,
) -> object:
    llm = create_llm_provider_with_fallback(settings)
    knowledge = KnowledgeClient(settings.knowledge_url)
    requirements_agent = RequirementsAgent(llm, knowledge)
    geometry_agent = GeometryAgent()
    aerodynamics_agent = AerodynamicsAgent(llm, knowledge)
    structures_agent = StructuresAgent(llm, knowledge)
    materials_agent = MaterialsAgent(llm, knowledge)
    optimization_agent = OptimizationAgent(llm, knowledge)
    validation_agent = ValidationAgent()
    tools = ToolRegistry()

    # Register engineering tool adapters if their executables are configured
    # and available. Registration is per-adapter best-effort: if one adapter
    # cannot be registered (e.g. OpenFOAM via WSL), the others still register
    # and the runner remains usable for the tools that are available.
    runner = None
    try:
        artifact_root = settings.db_path.parent / "cfd_artifacts"
        runner = ToolRunner(tools, store, artifact_root)
    except (FileNotFoundError, ValueError):
        runner = None

    if runner is not None:
        try:
            from ..tools.sculta import register_sculta_adapter
            register_sculta_adapter(
                tools,
                sculta_executable=settings.sculta_cmd,
                allowed_agents={"geometry", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass
        try:
            from ..tools.freecad import register_freecad_adapter
            register_freecad_adapter(
                tools,
                allowed_agents={"aerodynamics", "structures", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass
        try:
            from ..tools.gmsh import register_gmsh_adapter
            register_gmsh_adapter(
                tools,
                allowed_agents={"aerodynamics", "structures", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass
        try:
            from ..tools.openfoam import register_openfoam_adapter
            register_openfoam_adapter(
                tools,
                wsl_executable=settings.openfoam_wsl_exe,
                wsl_distribution=settings.openfoam_wsl_distro,
                openfoam_bashrc=settings.openfoam_bashrc,
            )
        except (FileNotFoundError, ValueError):
            pass
        try:
            from ..tools.calculix import register_calculix_adapter
            register_calculix_adapter(
                tools,
                allowed_agents={"structures", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass

    def continuation(
        state: EngineeringExecutionState,
        boundary: str,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
    ) -> EngineeringExecutionState:
        if boundary == "coordinator":
            validate_node(state, requirements_agent, tools, store, lease_token, fencing_generation)
            if state.status.value not in {"failed", "cancelled"}:
                geometry_node(state, geometry_agent, tools, runner, fencing_generation or 0)
            if state.aerodynamics_requested and state.status.value not in {"failed", "cancelled"}:
                aerodynamics_node(state, aerodynamics_agent, tools, runner)
            if state.structures_requested and state.status.value not in {"failed", "cancelled"}:
                structures_node(state, structures_agent, tools, runner)
            if state.materials_requested and state.status.value not in {"failed", "cancelled"}:
                materials_node(state, materials_agent)
            engineering_evaluation_node(state)
            optimization_design_node(state, tools, runner)
            engineering_coordination_node(state)
            if state.optimization_requested and state.status.value not in {"failed", "cancelled"}:
                optimization_node(state, optimization_agent)
            if state.validation_requested and state.status.value not in {"failed", "cancelled"}:
                validation_node(state, validation_agent)
            finalize_node(state, store, lease_token, fencing_generation)
        elif boundary == "validate":
            if state.status.value not in {"failed", "cancelled"}:
                geometry_node(state, geometry_agent, tools, runner, fencing_generation or 0)
            if state.aerodynamics_requested and state.status.value not in {"failed", "cancelled"}:
                aerodynamics_node(state, aerodynamics_agent, tools, runner)
            if state.structures_requested and state.status.value not in {"failed", "cancelled"}:
                structures_node(state, structures_agent, tools, runner)
            if state.materials_requested and state.status.value not in {"failed", "cancelled"}:
                materials_node(state, materials_agent)
            engineering_evaluation_node(state)
            optimization_design_node(state, tools, runner)
            engineering_coordination_node(state)
            if state.optimization_requested and state.status.value not in {"failed", "cancelled"}:
                optimization_node(state, optimization_agent)
            if state.validation_requested and state.status.value not in {"failed", "cancelled"}:
                validation_node(state, validation_agent)
            finalize_node(state, store, lease_token, fencing_generation)
        else:
            raise ValueError(f"Unsupported resume boundary: {boundary}")
        return state

    return continuation
