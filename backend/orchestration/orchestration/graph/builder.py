from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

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
    coordinator_node,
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

logger = logging.getLogger(__name__)


def _next_selected(state: EngineeringExecutionState, current: str) -> str:
    order = ("geometry", "aerodynamics", "structures", "materials", "optimization", "validation")
    selected = {
        "geometry": state.geometry_requested,
        "aerodynamics": state.aerodynamics_requested,
        "structures": state.structures_requested,
        "materials": state.materials_requested,
        "optimization": state.optimization_requested,
        "validation": state.validation_requested,
    }
    start = order.index(current) + 1 if current in order else 0
    return next((name for name in order[start:] if selected[name]), "finalize")


def build_workflow(settings: Settings, store: ExecutionStore) -> object:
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
        # Sculta canonical geometry adapter (GEG-01): the Geometry Agent owns
        # the single canonical geometry consumed by CAD, CFD, FEA, optimization
        # and visualization. Fixed operation only; raw scripts are never accepted.
        try:
            from ..tools.sculta import register_sculta_adapter
            register_sculta_adapter(
                tools,
                sculta_executable=settings.sculta_cmd,
                allowed_agents={"geometry", "optimization"},
            )
            logger.info("Sculta adapter registered successfully (engine=%s)", "sculta")
        except (FileNotFoundError, ValueError) as exc:
            logger.warning(
                "Sculta adapter registration failed: %s. Canonical geometry generation "
                "will fail with a clear error instead of silent fallback.",
                exc,
            )

        # FreeCAD geometry adapter (complementary CAD engine / legacy fallback;
        # allow optimization agent to generate candidate geometries).
        try:
            from ..tools.freecad import register_freecad_adapter
            register_freecad_adapter(
                tools,
                allowed_agents={"aerodynamics", "structures", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass

        # Gmsh meshing adapter - allow optimization agent to mesh candidate geometries.
        try:
            from ..tools.gmsh import register_gmsh_adapter
            register_gmsh_adapter(
                tools,
                allowed_agents={"aerodynamics", "structures", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass

        # OpenFOAM CFD adapter (requires WSL)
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

        # CalculiX FEA adapter - allow optimization agent to run candidate simulations.
        try:
            from ..tools.calculix import register_calculix_adapter
            register_calculix_adapter(
                tools,
                allowed_agents={"structures", "optimization"},
            )
        except (FileNotFoundError, ValueError):
            pass

    graph = StateGraph(EngineeringExecutionState)
    graph.add_node(
        "coordinator",
        lambda state: coordinator_node(state, requirements_agent, store),
    )
    graph.add_node(
        "validate",
        lambda state: validate_node(state, requirements_agent, tools, store),
    )
    graph.add_node(
        "geometry",
        lambda state: geometry_node(state, geometry_agent, tools, runner),
    )
    graph.add_node(
        "aerodynamics",
        lambda state: aerodynamics_node(state, aerodynamics_agent, tools, runner),
    )
    graph.add_node(
        "structures",
        lambda state: structures_node(state, structures_agent, tools, runner),
    )
    graph.add_node(
        "materials",
        lambda state: materials_node(state, materials_agent),
    )
    graph.add_node(
        "engineering_evaluation",
        lambda state: engineering_evaluation_node(state),
    )
    graph.add_node(
        "optimization_node",
        lambda state: optimization_design_node(state, tools, runner),
    )
    graph.add_node(
        "optimization",
        lambda state: optimization_node(state, optimization_agent),
    )
    graph.add_node(
        "engineering_coordination",
        lambda state: engineering_coordination_node(state),
    )
    graph.add_node(
        "validation",
        lambda state: validation_node(state, validation_agent),
    )
    graph.add_node(
        "finalize",
        lambda state: finalize_node(state, store),
    )
    graph.add_edge(START, "coordinator")
    graph.add_edge("coordinator", "validate")
    graph.add_conditional_edges(
        "validate",
        lambda state: "geometry" if state.geometry_requested else _next_selected(state, ""),
        {
            "geometry": "geometry",
            "aerodynamics": "aerodynamics",
            "structures": "structures",
            "materials": "materials",
            "optimization": "optimization",
            "validation": "validation",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "geometry",
        lambda state: _next_selected(state, "geometry"),
        {
            "aerodynamics": "aerodynamics",
            "structures": "structures",
            "materials": "materials",
            "optimization": "optimization",
            "validation": "validation",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "aerodynamics",
        lambda state: _next_selected(state, "aerodynamics"),
        {
            "structures": "structures",
            "materials": "materials",
            "optimization": "optimization",
            "validation": "validation",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "structures",
        lambda state: _next_selected(state, "structures"),
        {
            "materials": "materials",
            "optimization": "optimization",
            "validation": "validation",
            "finalize": "finalize",
        },
    )
    graph.add_edge("materials", "engineering_evaluation")
    graph.add_edge("engineering_evaluation", "optimization_node")
    graph.add_edge("optimization_node", "engineering_coordination")
    graph.add_conditional_edges(
        "engineering_coordination",
        lambda state: "optimization" if state.optimization_requested else ("validation" if state.validation_requested else "finalize"),
        {"optimization": "optimization", "validation": "validation", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "optimization",
        lambda state: _next_selected(state, "optimization"),
        {"validation": "validation", "finalize": "finalize"},
    )
    graph.add_edge("validation", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
