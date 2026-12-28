from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..state.models import AgentImplementationStatus, EngineeringAgentId


class EngineeringAgentSpecification(BaseModel):
    """Static design-time description, not a dynamic agent registry."""

    model_config = ConfigDict(frozen=True)

    agent_id: EngineeringAgentId
    responsibility: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    depends_on: tuple[EngineeringAgentId, ...] = ()
    dependencies_description: str = ""
    applicability: str
    implementation_status: AgentImplementationStatus = AgentImplementationStatus.DEFINED


ENGINEERING_AGENT_SPECS = (
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.REQUIREMENTS,
        responsibility="Extract component requirements and assess completeness, gaps, ambiguities, and contradictions.",
        inputs=("user request", "optional component context", "available Knowledge evidence"),
        outputs=("requirements extraction", "completeness review", "readiness", "clarification questions"),
        dependencies_description="First analysis role; it has no engineering-agent prerequisite.",
        applicability="Required for each engineering request.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.GEOMETRY,
        responsibility="Derive, validate, and generate one canonical requirement-driven geometry shared by CAD, visualization, CFD, FEA, and optimization.",
        inputs=("explicit geometry dimensions and feature parameters", "requirements and assumptions", "material reference", "manufacturing constraints"),
        outputs=("versioned canonical geometry specification", "constraint validation report", "validated STEP and GLB artifacts", "geometry provenance and feature inventory"),
        depends_on=(EngineeringAgentId.REQUIREMENTS,),
        dependencies_description="Uses Requirements output and explicit design-specification geometry data; it records assumptions requiring approval and requests clarification instead of inventing unspecified critical dimensions. It does not replace Structures, Materials, Optimization, or Validation responsibilities.",
        applicability="Select when geometry is defined or requested so one canonical geometry is shared by CAD, visualization, CFD, FEA, and optimization.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.AERODYNAMICS,
        responsibility="Provide cited aerodynamic guidance and deterministic wing screening calculations when explicitly requested.",
        inputs=("requirements", "applicable geometry", "operating and flow conditions", "Knowledge evidence"),
        outputs=("cited guidance", "screening calculations", "input provenance", "unavailable solver analyses"),
        depends_on=(EngineeringAgentId.REQUIREMENTS,),
        dependencies_description="Uses Requirements output and shared Knowledge evidence; the three supported screening formulas are deterministic, while detailed predictions require a verified aerodynamic tool.",
        applicability="Select only when the request explicitly asks an aerodynamic question; wing formulas apply only to a wing.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.STRUCTURES,
        responsibility="Provide cited structural guidance and deterministic axial, bending, shear, and factor-of-safety screening when explicitly requested.",
        inputs=("requirements", "geometry", "loads and load cases", "material context", "Knowledge evidence"),
        outputs=("cited guidance", "screening calculations", "structural risks", "unavailable FEA analyses"),
        depends_on=(EngineeringAgentId.REQUIREMENTS,),
        dependencies_description="Uses Requirements output and explicitly supplied loads/material allowables; the Materials Agent is not required to run structural screening.",
        applicability="Select only when structural behavior is explicitly requested; wing screening uses wing load and section inputs.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.MATERIALS,
        responsibility="Compare material suitability, properties, weight, conditions, and manufacturing constraints.",
        inputs=("requirements", "operating conditions", "material options", "Knowledge evidence"),
        outputs=("sourced material findings", "trade-offs", "assumptions", "open questions"),
        depends_on=(EngineeringAgentId.REQUIREMENTS,),
        dependencies_description="Uses component requirements and cited material data; it does not invent property values.",
        applicability="Select when material choice or material-property evidence is relevant.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.OPTIMIZATION,
        responsibility="Compare explicitly supplied component candidates independently against stated objectives and numeric constraints.",
        inputs=("design variables", "objectives and constraints", "explicit candidate metrics", "eligible upstream analysis results", "Knowledge evidence"),
        outputs=("per-objective candidate orderings", "constraint assessments", "missing information", "limitations"),
        depends_on=(
            EngineeringAgentId.REQUIREMENTS,
        ),
        dependencies_description="Runs after selected Aerodynamics, Structures, and Materials results; missing upstream results and failed or unavailable values are reported and never treated as zero. It does not run a solver or select an overall optimum.",
        applicability="Select only when optimization, design improvement, or objective-driven alternative comparison is explicit.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
    EngineeringAgentSpecification(
        agent_id=EngineeringAgentId.VALIDATION,
        responsibility="Check explicit requirements, numerical provenance, and evidence-supported consistency across available engineering agent outputs.",
        inputs=("requirements", "selected Aerodynamics, Structures, Materials, and Optimization results", "evidence citations", "tool provenance"),
        outputs=("structured findings with passed, failed, warning, or not_assessed status", "overall validation summary", "missing evidence"),
        depends_on=(
            EngineeringAgentId.REQUIREMENTS,
            EngineeringAgentId.AERODYNAMICS,
            EngineeringAgentId.STRUCTURES,
            EngineeringAgentId.MATERIALS,
            EngineeringAgentId.OPTIMIZATION,
        ),
        dependencies_description="Runs only when explicitly requested and after selected engineering work. It checks available results without repeating Requirements completeness review or assuming unselected agents ran.",
        applicability="Select only when validation, verification, consistency checking, or engineering-result review is explicit.",
        implementation_status=AgentImplementationStatus.IMPLEMENTED,
    ),
)
