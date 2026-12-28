"""OpenFOAM Foundation simpleFoam adapter launched through a configured WSL distribution."""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from .gmsh import GmshExternalFlowMeshMetadata, GmshPhysicalGroupMetadata
from .openfoam_case import parse_solver_log
from .registry import ToolRegistry
from .runner import (
    ArtifactReference,
    LocalExecutableAdapter,
    LocalOperationConfig,
    ToolExecutionResult,
    ToolOperationRequest,
    ToolRunner,
)


OPENFOAM_TOOL_ID = "openfoam"
OPENFOAM_OPERATION = "run_external_flow"
OPENFOAM_RESULT_PREFIX = "AEROGUARD_OPENFOAM_RESULT:"
OPENFOAM_MESH_INPUT_KEY = "mesh"
OPENFOAM_STAGED_MESH_NAME = "input_mesh.msh"
OPENFOAM_RUNNER_NAME = "openfoam_runner.sh"
OPENFOAM_CASE_HELPER_NAME = "openfoam_case.py"
DEFAULT_OPENFOAM_AGENTS = frozenset({"aerodynamics"})


class OpenFoamVector3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat

    @field_validator("x", "y", "z", mode="before")
    @classmethod
    def reject_boolean_components(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Velocity components must be finite numeric values, not booleans.")
        return value


class OpenFoamResidualTolerances(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p: FiniteFloat = Field(gt=0)
    U: FiniteFloat = Field(gt=0)
    k: FiniteFloat = Field(gt=0)
    omega: FiniteFloat = Field(gt=0)

    @field_validator("p", "U", "k", "omega", mode="before")
    @classmethod
    def reject_boolean_tolerances(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Residual tolerances must be positive finite numbers, not booleans.")
        return value


class OpenFoamParameters(BaseModel):
    """One steady incompressible turbulent case with explicit SI operating inputs."""

    model_config = ConfigDict(extra="forbid")

    kinematic_viscosity_m2_s: FiniteFloat = Field(gt=0)
    inlet_velocity_m_s: OpenFoamVector3
    outlet_pressure_m2_s2: FiniteFloat
    turbulence_model: Literal["kOmegaSST"]
    inlet_turbulence_kinetic_energy_m2_s2: FiniteFloat = Field(gt=0)
    inlet_specific_dissipation_rate_s: FiniteFloat = Field(gt=0)
    max_iterations: int = Field(ge=1, le=100_000)
    residual_tolerances: OpenFoamResidualTolerances

    @field_validator(
        "kinematic_viscosity_m2_s", "outlet_pressure_m2_s2",
        "inlet_turbulence_kinetic_energy_m2_s2", "inlet_specific_dissipation_rate_s",
        mode="before",
    )
    @classmethod
    def reject_boolean_physics_values(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Fluid properties and turbulence values must be numeric, not booleans.")
        return value

    @field_validator("max_iterations", mode="before")
    @classmethod
    def reject_boolean_iteration_limit(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Maximum iterations must be a positive integer, not a boolean.")
        return value

    @model_validator(mode="after")
    def require_nonzero_inlet_velocity(self) -> "OpenFoamParameters":
        velocity = self.inlet_velocity_m_s
        if velocity.x == 0 and velocity.y == 0 and velocity.z == 0:
            raise ValueError("The explicit inlet velocity must have a non-zero magnitude.")
        return self


class OpenFoamFieldResidual(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial: FiniteFloat = Field(ge=0)
    final: FiniteFloat = Field(ge=0)


class OpenFoamResiduals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p: OpenFoamFieldResidual | None = None
    Ux: OpenFoamFieldResidual | None = None
    Uy: OpenFoamFieldResidual | None = None
    Uz: OpenFoamFieldResidual | None = None
    k: OpenFoamFieldResidual | None = None
    omega: OpenFoamFieldResidual | None = None


class OpenFoamDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(ge=0)
    residuals: OpenFoamResiduals
    convergence_status: Literal["converged", "not_converged", "indeterminate", "solver_failed"]


class OpenFoamOperationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    openfoam_version: str = Field(min_length=1)
    solver: Literal["simpleFoam"]
    mesh_converter: Literal["gmshToFoam"]
    mesh_scale_m_per_input_unit: Literal[0.001]
    mesh_input_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_step_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    mesh_format: Literal["msh2.2-ascii"]
    mesh_physical_groups: list[GmshPhysicalGroupMetadata] = Field(min_length=5)
    settings: OpenFoamParameters
    mesh_validation_status: Literal["checkMesh_passed"]
    iterations: int = Field(ge=0)
    residuals: OpenFoamResiduals
    residual_tolerances: OpenFoamResidualTolerances
    convergence_status: Literal["converged", "not_converged", "indeterminate", "solver_failed"]
    flow_fields_available: list[Literal["U", "p", "k", "omega"]] = Field(min_length=4)
    physical_validity: Literal["not_assessed"]

    @model_validator(mode="after")
    def validate_fields_and_provenance(self) -> "OpenFoamOperationMetadata":
        if set(self.flow_fields_available) != {"U", "p", "k", "omega"}:
            raise ValueError("OpenFOAM result does not contain the required velocity, pressure, and turbulence fields.")
        groups = {(group.name, group.dimension) for group in self.mesh_physical_groups}
        required = {("inlet", 2), ("outlet", 2), ("farfield", 2), ("plate", 2), ("fluid", 3)}
        if not required.issubset(groups):
            raise ValueError("OpenFOAM input mesh provenance is missing required physical groups.")
        required_residuals = ("p", "Ux", "Uy", "Uz", "k", "omega")
        present = [getattr(self.residuals, name) for name in required_residuals]
        if self.convergence_status == "indeterminate":
            if all(item is not None for item in present):
                raise ValueError("Convergence is indeterminate despite complete residual records.")
        elif self.convergence_status == "solver_failed":
            # solver_failed implies missing or unusable residual data; no
            # tolerance validation is applicable.
            pass
        elif any(item is None for item in present):
            raise ValueError("A determinate convergence result requires every residual record.")
        else:
            limits = {
                "p": self.residual_tolerances.p,
                "Ux": self.residual_tolerances.U,
                "Uy": self.residual_tolerances.U,
                "Uz": self.residual_tolerances.U,
                "k": self.residual_tolerances.k,
                "omega": self.residual_tolerances.omega,
            }
            passed = all(
                getattr(self.residuals, name).final <= limits[name]
                for name in required_residuals
            )
            if passed != (self.convergence_status == "converged"):
                raise ValueError("Reported convergence status does not match the solver's final residuals and tolerances.")
        return self


class OpenFoamResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    convergence_status: Literal["converged", "not_converged", "indeterminate", "solver_failed"] = "indeterminate"
    physical_validity: Literal["not_assessed"] = "not_assessed"
    metadata: OpenFoamOperationMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


def parse_simplefoam_log(
    contents: str,
    tolerances: OpenFoamResidualTolerances | dict[str, Any],
) -> OpenFoamDiagnostics:
    parsed_tolerances = (
        tolerances if isinstance(tolerances, OpenFoamResidualTolerances)
        else OpenFoamResidualTolerances.model_validate(tolerances)
    )
    return OpenFoamDiagnostics.model_validate(parse_solver_log(contents, parsed_tolerances.model_dump(mode="json")))


def build_case_files(case_dir: str | Path, parameters: OpenFoamParameters | dict[str, Any]) -> None:
    from .openfoam_case import build_case_files as write_case_files

    parsed = parameters if isinstance(parameters, OpenFoamParameters) else OpenFoamParameters.model_validate(parameters)
    write_case_files(Path(case_dir), parsed.model_dump(mode="json"))


def _discover_wsl_executable(configured: str | Path | None = None) -> Path:
    configured_value = str(configured) if configured is not None else os.getenv("OPENFOAM_WSL_EXE")
    if configured_value and configured_value.strip():
        executable = Path(configured_value).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"Configured WSL executable was not found at '{executable}'.")
        return executable
    found = shutil.which("wsl.exe") or shutil.which("wsl")
    if found:
        return Path(found).resolve()
    system_root = os.getenv("SystemRoot")
    if system_root:
        candidate = Path(system_root) / "System32" / "wsl.exe"
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("wsl.exe was not found. Set OPENFOAM_WSL_EXE to its absolute path.")


def _configured_distribution(value: str | None) -> str:
    distribution = value if value is not None else os.getenv("OPENFOAM_WSL_DISTRO")
    if not distribution or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", distribution):
        raise ValueError("Set OPENFOAM_WSL_DISTRO to the explicit name of an installed WSL distribution.")
    return distribution


def _configured_bashrc(value: str | None) -> str:
    bashrc = value if value is not None else os.getenv("OPENFOAM_BASHRC")
    if not bashrc or "\0" in bashrc or "\r" in bashrc or "\n" in bashrc:
        raise ValueError("Set OPENFOAM_BASHRC to the OpenFOAM bashrc absolute Linux path inside the selected distribution.")
    path = PurePosixPath(bashrc)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("OPENFOAM_BASHRC must be an absolute normalized Linux path without parent traversal.")
    return path.as_posix()


def _windows_path_to_wsl_mount(path: Path) -> str:
    windows_path = PureWindowsPath(str(path.resolve()))
    if not windows_path.drive or windows_path.drive.startswith("\\"):
        raise ValueError("The adapter runner must be stored on a local Windows drive mounted by WSL.")
    parts = windows_path.parts[1:]
    return "/mnt/" + windows_path.drive[0].lower() + "/" + "/".join(parts)


def register_openfoam_adapter(
    registry: ToolRegistry,
    *,
    wsl_executable: str | Path | None = None,
    wsl_distribution: str | None = None,
    openfoam_bashrc: str | None = None,
    allowed_agents: set[str] | frozenset[str] = DEFAULT_OPENFOAM_AGENTS,
    timeout_seconds: float = 3600.0,
) -> LocalExecutableAdapter:
    wsl = _discover_wsl_executable(wsl_executable)
    distribution = _configured_distribution(wsl_distribution)
    bashrc = _configured_bashrc(openfoam_bashrc)
    if timeout_seconds <= 0:
        raise ValueError("OpenFOAM timeout must be positive.")
    runner_path = Path(__file__).with_name(OPENFOAM_RUNNER_NAME)
    helper_path = Path(__file__).with_name(OPENFOAM_CASE_HELPER_NAME)
    if not runner_path.is_file() or not helper_path.is_file():
        raise FileNotFoundError("The packaged, adapter-owned OpenFOAM WSL runner is missing.")
    adapter = LocalExecutableAdapter(
        tool_id=OPENFOAM_TOOL_ID,
        executable=str(wsl),
        allowed_agents=set(allowed_agents),
        version="openfoam-foundation-simplefoam-v1",
        operations={
            OPENFOAM_OPERATION: LocalOperationConfig(
                argv=(
                    "--distribution", distribution,
                    "--exec", "/bin/bash",
                    _windows_path_to_wsl_mount(runner_path),
                    bashrc,
                ),
                timeout_seconds=timeout_seconds,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=2_000_000_000,
                result_prefix=OPENFOAM_RESULT_PREFIX,
                output_model=OpenFoamOperationMetadata,
                input_artifacts={OPENFOAM_MESH_INPUT_KEY: OPENFOAM_STAGED_MESH_NAME},
                required_artifacts=("simpleFoam.log",),
                append_operation_workspace_arg=True,
            )
        },
    )
    registry.register_adapter(adapter)
    return adapter


class OpenFoamService:
    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def run_simple_case(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        mesh_artifact: ArtifactReference,
        mesh_metadata: GmshExternalFlowMeshMetadata,
        parameters: OpenFoamParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> OpenFoamResult:
        if Path(mesh_artifact.relative_path).suffix.lower() != ".msh":
            raise ValueError("OpenFOAM accepts a Gmsh .msh artifact from the external-flow meshing operation.")
        if mesh_metadata.mesh_format != "msh2.2-ascii":
            raise ValueError("OpenFOAM conversion requires the external-flow adapter's ASCII MSH 2.2 artifact.")
        parsed_parameters = (
            parameters if isinstance(parameters, OpenFoamParameters)
            else OpenFoamParameters.model_validate(parameters)
        )
        required_groups = {("inlet", 2), ("outlet", 2), ("farfield", 2), ("plate", 2), ("fluid", 3)}
        actual_groups = {(group.name, group.dimension) for group in mesh_metadata.physical_groups}
        if not required_groups.issubset(actual_groups):
            raise ValueError("The input mesh metadata does not contain all required external-flow physical groups.")
        request_inputs = {
            "case_parameters": parsed_parameters.model_dump(mode="json"),
            "mesh_provenance": {
                "mesh_input_sha256": mesh_artifact.sha256,
                "source_step_sha256": mesh_metadata.source_step_sha256,
                "mesh_format": mesh_metadata.mesh_format,
                "physical_groups": [group.model_dump(mode="json") for group in mesh_metadata.physical_groups],
            },
        }
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=OPENFOAM_TOOL_ID,
                operation=OPENFOAM_OPERATION,
                requesting_agent=requesting_agent,
                inputs=request_inputs,
                input_artifacts={OPENFOAM_MESH_INPUT_KEY: mesh_artifact},
                fencing_generation=fencing_generation,
            )
        )
        metadata = OpenFoamOperationMetadata.model_validate(execution.outputs) if execution.status == "succeeded" else None
        return OpenFoamResult(
            execution=execution,
            convergence_status=metadata.convergence_status if metadata is not None else "indeterminate",
            physical_validity="not_assessed",
            metadata=metadata,
            artifacts=execution.artifacts,
        )
