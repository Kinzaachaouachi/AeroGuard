"""Controlled linear-static CalculiX adapter using the shared local ToolRunner."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from .calculix_worker import RESULT_PREFIX
from .registry import ToolRegistry
from .runner import (
    ArtifactReference,
    LocalExecutableAdapter,
    LocalOperationConfig,
    ToolExecutionResult,
    ToolOperationRequest,
    ToolRunner,
)


CALCULIX_TOOL_ID = "calculix"
CALCULIX_OPERATION = "linear_static"
CALCULIX_RESULT_PREFIX = RESULT_PREFIX
CALCULIX_MESH_INPUT_KEY = "mesh"
CALCULIX_MESH_STAGED_NAME = "structural_mesh.msh"
DEFAULT_CALCULIX_AGENTS = frozenset({"structures"})


class CalculixVector3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat

    @field_validator("x", "y", "z", mode="before")
    @classmethod
    def reject_boolean_components(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Vector components must be finite numbers, not booleans.")
        return value


class CalculixDisplacementConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    dof: Literal[1, 2, 3]
    value_m: FiniteFloat

    @field_validator("value_m", mode="before")
    @classmethod
    def reject_boolean_displacement(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Displacement values must be finite lengths in meters.")
        return value


class CalculixSurfaceForce(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    force_n: CalculixVector3

    @model_validator(mode="after")
    def require_nonzero_force(self) -> "CalculixSurfaceForce":
        if self.force_n.x == 0 and self.force_n.y == 0 and self.force_n.z == 0:
            raise ValueError("A surface force vector must have a non-zero magnitude.")
        return self


class CalculixParameters(BaseModel):
    """Explicit SI linear-elastic, static inputs for a first-order TET4 mesh."""

    model_config = ConfigDict(extra="forbid")

    mesh_length_unit: Literal["m", "mm"]
    youngs_modulus_pa: FiniteFloat = Field(gt=0)
    poissons_ratio: FiniteFloat = Field(gt=-1, lt=0.5)
    constraints: list[CalculixDisplacementConstraint] = Field(min_length=1)
    loads: list[CalculixSurfaceForce] = Field(min_length=1)

    @field_validator("youngs_modulus_pa", "poissons_ratio", mode="before")
    @classmethod
    def reject_boolean_material_values(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Material properties must be finite numeric values, not booleans.")
        return value

    @model_validator(mode="after")
    def unique_boundary_references(self) -> "CalculixParameters":
        constraint_refs = [(item.group, item.dof) for item in self.constraints]
        if len(set(constraint_refs)) != len(constraint_refs):
            raise ValueError("A displacement group and degree of freedom may be specified only once.")
        load_groups = [item.group for item in self.loads]
        if len(set(load_groups)) != len(load_groups):
            raise ValueError("Each loaded physical group may be specified only once.")
        return self


class CalculixRepresentativeDisplacement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: int = Field(gt=0)
    x_m: FiniteFloat
    y_m: FiniteFloat
    z_m: FiniteFloat


class CalculixReactionForce(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat


class CalculixResultMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    solver_version: str | None = None
    source_mesh_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_deck_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    node_count: int = Field(gt=0)
    element_count: int = Field(gt=0)
    element_types: dict[Literal["C3D4"], int]
    maximum_displacement_m: FiniteFloat = Field(ge=0)
    representative_displacement: CalculixRepresentativeDisplacement
    maximum_von_mises_stress_pa: FiniteFloat = Field(ge=0)
    reaction_force_n: CalculixReactionForce | None = None
    solver_warnings: list[str] = Field(default_factory=list)
    solver_errors: list[str] = Field(default_factory=list)
    convergence_status: Literal["completed", "incomplete", "indeterminate"]
    completion_evidence: str = Field(min_length=1)
    physical_validity: Literal["not_assessed"]

    @model_validator(mode="after")
    def validate_completion_evidence(self) -> "CalculixResultMetadata":
        if self.convergence_status == "completed" and "job finished" not in self.completion_evidence.lower():
            raise ValueError("Completed CalculiX output must include the solver's Job finished evidence.")
        if sum(self.element_types.values()) != self.element_count:
            raise ValueError("CalculiX element type counts do not equal the reported element count.")
        return self


class CalculixResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    execution_status: Literal[
        "succeeded", "failed", "timed_out", "cancelled", "unknown", "requested", "pending", "running"
    ]
    convergence_status: Literal["completed", "incomplete", "indeterminate"] = "indeterminate"
    physical_validity: Literal["not_assessed"] = "not_assessed"
    metadata: CalculixResultMetadata | None = None
    input_deck_artifact: ArtifactReference | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


def discover_calculix_executable(configured: str | Path | None = None) -> Path:
    configured_value = configured if configured is not None else os.getenv("CCX_CMD")
    if configured_value is not None and str(configured_value).strip():
        executable = Path(configured_value).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"CalculiX executable not found at '{executable}'. Set CCX_CMD to ccx or ccx.exe.")
        return executable
    found = shutil.which("ccx") or shutil.which("ccx.exe")
    if found:
        return Path(found).resolve()
    raise FileNotFoundError("CalculiX was not found on PATH. Set CCX_CMD to the absolute path of ccx or ccx.exe.")


def register_calculix_adapter(
    registry: ToolRegistry,
    executable: str | Path | None = None,
    *,
    allowed_agents: set[str] | frozenset[str] = DEFAULT_CALCULIX_AGENTS,
    timeout_seconds: float = 600.0,
) -> LocalExecutableAdapter:
    ccx = discover_calculix_executable(executable)
    if timeout_seconds <= 0:
        raise ValueError("CalculiX timeout must be positive.")
    project_root = Path(__file__).resolve().parents[2]
    python_path = os.environ.get("PYTHONPATH", "")
    if python_path:
        python_path += os.pathsep + str(project_root)
    else:
        python_path = str(project_root)
    adapter = LocalExecutableAdapter(
        tool_id=CALCULIX_TOOL_ID,
        executable=sys.executable,
        allowed_agents=set(allowed_agents),
        version="calculix-linear-static-v1",
        operations={
            CALCULIX_OPERATION: LocalOperationConfig(
                argv=("-m", "orchestration.tools.calculix_worker"),
                timeout_seconds=timeout_seconds,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=1_000_000_000,
                environment={"CCX_CMD": str(ccx), "PYTHONPATH": python_path},
                result_prefix=CALCULIX_RESULT_PREFIX,
                output_model=CalculixResultMetadata,
                input_artifacts={CALCULIX_MESH_INPUT_KEY: CALCULIX_MESH_STAGED_NAME},
                required_artifacts=("analysis.inp", "analysis.dat", "analysis.frd", "ccx.log"),
            )
        },
    )
    registry.register_adapter(adapter)
    return adapter


class CalculixService:
    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def run_linear_static(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        mesh_artifact: ArtifactReference,
        parameters: CalculixParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> CalculixResult:
        if Path(mesh_artifact.relative_path).suffix.lower() != ".msh":
            raise ValueError("CalculiX requires an explicitly identified Gmsh structural mesh ending in .msh.")
        validated = parameters if isinstance(parameters, CalculixParameters) else CalculixParameters.model_validate(parameters)
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=CALCULIX_TOOL_ID,
                operation=CALCULIX_OPERATION,
                requesting_agent=requesting_agent,
                inputs={"parameters": validated.model_dump(mode="json"), "mesh_sha256": mesh_artifact.sha256},
                input_artifacts={CALCULIX_MESH_INPUT_KEY: mesh_artifact},
                fencing_generation=fencing_generation,
            )
        )
        metadata = CalculixResultMetadata.model_validate(execution.outputs) if execution.status == "succeeded" else None
        deck_artifact = next((item for item in execution.artifacts if Path(item.relative_path).name == "analysis.inp"), None)
        return CalculixResult(
            execution=execution,
            execution_status=execution.status,
            convergence_status=metadata.convergence_status if metadata else "indeterminate",
            physical_validity="not_assessed",
            metadata=metadata,
            input_deck_artifact=deck_artifact,
            artifacts=execution.artifacts,
        )
