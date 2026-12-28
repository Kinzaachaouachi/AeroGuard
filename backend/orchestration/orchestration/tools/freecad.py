from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from .registry import ToolRegistry
from .runner import (
    ArtifactReference,
    LocalExecutableAdapter,
    LocalOperationConfig,
    ToolExecutionResult,
    ToolOperationRequest,
    ToolRunner,
)


FREECAD_TOOL_ID = "freecad"
FREECAD_OPERATION = "create_rectangular_plate"
FREECAD_PARAMETRIC_OPERATION = "create_parametric_geometry"
FREECAD_RESULT_PREFIX = "AEROGUARD_FREECAD_RESULT:"
FREECAD_PARAMETRIC_RESULT_PREFIX = "AEROGUARD_FREECAD_PARAM_RESULT:"
DEFAULT_FREECAD_AGENTS = frozenset({"aerodynamics", "structures", "optimization"})


class RectangularPlateParameters(BaseModel):
    """Explicit rectangular solid dimensions in millimeters."""

    model_config = ConfigDict(extra="forbid")

    length_mm: FiniteFloat = Field(gt=0)
    width_mm: FiniteFloat = Field(gt=0)
    thickness_mm: FiniteFloat = Field(gt=0)

    @field_validator("length_mm", "width_mm", "thickness_mm", mode="before")
    @classmethod
    def reject_boolean_dimensions(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Geometry dimensions must be numeric lengths, not booleans.")
        return value


# BoxParameters is an alias for RectangularPlateParameters for use in the
# parametric geometry API where geometry_type="box".
BoxParameters = RectangularPlateParameters


class PlateDimensions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    length_mm: FiniteFloat = Field(gt=0)
    width_mm: FiniteFloat = Field(gt=0)
    thickness_mm: FiniteFloat = Field(gt=0)


class IBeamParameters(BaseModel):
    """I-shaped structural beam dimensions in millimeters."""

    model_config = ConfigDict(extra="forbid")

    length_mm: FiniteFloat = Field(gt=0)
    height_mm: FiniteFloat = Field(gt=0)
    flange_width_mm: FiniteFloat = Field(gt=0)
    web_thickness_mm: FiniteFloat = Field(gt=0)
    flange_thickness_mm: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def _validate_i_beam_proportions(self) -> "IBeamParameters":
        if self.web_thickness_mm >= self.flange_width_mm:
            raise ValueError("web_thickness_mm must be smaller than flange_width_mm.")
        if self.flange_thickness_mm >= self.height_mm / 2:
            raise ValueError("flange_thickness_mm must be less than half the height_mm.")
        return self


class BoxBeamParameters(BaseModel):
    """Hollow rectangular beam (box beam / rectangular tube) dimensions in mm."""

    model_config = ConfigDict(extra="forbid")

    length_mm: FiniteFloat = Field(gt=0)
    outer_width_mm: FiniteFloat = Field(gt=0)
    outer_height_mm: FiniteFloat = Field(gt=0)
    wall_thickness_mm: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def _validate_box_beam_proportions(self) -> "BoxBeamParameters":
        inner_width = self.outer_width_mm - 2 * self.wall_thickness_mm
        inner_height = self.outer_height_mm - 2 * self.wall_thickness_mm
        if inner_width <= 0 or inner_height <= 0:
            raise ValueError("wall_thickness_mm is too large for the given outer dimensions.")
        return self


class WingRibParameters(BaseModel):
    """NACA 4-digit airfoil wing rib dimensions in millimeters."""

    model_config = ConfigDict(extra="forbid")

    chord_mm: FiniteFloat = Field(gt=0)
    rib_height_mm: FiniteFloat = Field(gt=0)
    thickness_percent: FiniteFloat = Field(gt=0, le=30)
    camber_percent: FiniteFloat = Field(ge=0, le=10)
    camber_position: FiniteFloat = Field(ge=0, le=100)
    n_points: int = Field(gt=4, le=201)


GeometryType = Literal["box", "i_beam", "box_beam", "wing_rib"]


class ParametricGeometryParameters(BaseModel):
    """Parametric geometry request supporting multiple geometry types."""

    model_config = ConfigDict(extra="forbid")

    geometry_type: GeometryType
    box: RectangularPlateParameters | None = None
    i_beam: IBeamParameters | None = None
    box_beam: BoxBeamParameters | None = None
    wing_rib: WingRibParameters | None = None

    @model_validator(mode="after")
    def _validate_geometry_type_match(self) -> "ParametricGeometryParameters":
        type_to_field = {
            "box": "box",
            "i_beam": "i_beam",
            "box_beam": "box_beam",
            "wing_rib": "wing_rib",
        }
        field = type_to_field[self.geometry_type]
        params = getattr(self, field)
        if params is None:
            raise ValueError(f"geometry_type '{self.geometry_type}' requires '{field}' parameters.")
        # Ensure no other geometry type has parameters set.
        for other_field in type_to_field.values():
            if other_field != field and getattr(self, other_field) is not None:
                raise ValueError(
                    f"Only '{field}' parameters should be set when geometry_type is '{self.geometry_type}'."
                )
        return self


class FreeCADPlateMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shape_type: Literal["rectangular_plate"]
    parameters_mm: PlateDimensions
    bounding_box_mm: PlateDimensions
    volume_mm3: FiniteFloat = Field(gt=0)
    freecad_version: str = Field(min_length=1)
    shape_valid: Literal[True]
    solid_count: Literal[1]

    @model_validator(mode="after")
    def validate_reported_geometry(self) -> "FreeCADPlateMetadata":
        parameters = self.parameters_mm
        bounds = self.bounding_box_mm
        for name in ("length_mm", "width_mm", "thickness_mm"):
            if not math.isclose(getattr(parameters, name), getattr(bounds, name), rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("FreeCAD bounding dimensions do not match the requested plate parameters.")
        expected_volume = parameters.length_mm * parameters.width_mm * parameters.thickness_mm
        if not math.isclose(self.volume_mm3, expected_volume, rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError("FreeCAD volume does not match the rectangular plate geometry.")
        return self


class FreeCADGeometryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    geometry: FreeCADPlateMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


class ParametricGeometryMetadata(BaseModel):
    """Metadata for a parametric geometry result."""

    model_config = ConfigDict(extra="forbid")

    shape_type: GeometryType
    parameters_mm: dict[str, Any]
    bounding_box_mm: dict[str, FiniteFloat]
    volume_mm3: FiniteFloat = Field(gt=0)
    freecad_version: str = Field(min_length=1)
    shape_valid: Literal[True]
    solid_count: int = Field(gt=0)


class ParametricGeometryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    geometry: ParametricGeometryMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


def freecad_parametric_macro_path() -> Path:
    return (Path(__file__).with_name("freecad_parametric.FCMacro")).resolve()


def register_freecad_parametric_adapter(
    registry: ToolRegistry,
    executable: str | Path | None = None,
    *,
    allowed_agents: set[str] | frozenset[str] = DEFAULT_FREECAD_AGENTS,
    timeout_seconds: float = 120.0,
) -> LocalExecutableAdapter:
    """Register the parametric FreeCAD geometry adapter.

    Supports box, i_beam, box_beam, and wing_rib geometry types via the
    freecad_parametric.FCMacro headless macro.
    """
    resolved_executable = discover_freecad_executable(executable)
    macro = freecad_parametric_macro_path()
    if not macro.is_file():
        raise FileNotFoundError(f"Packaged parametric FreeCAD macro is missing: {macro}")
    adapter = LocalExecutableAdapter(
        tool_id=FREECAD_TOOL_ID,
        executable=str(resolved_executable),
        allowed_agents=set(allowed_agents),
        version="freecad-parametric-geometry-adapter-v1",
        operations={
            FREECAD_PARAMETRIC_OPERATION: LocalOperationConfig(
                argv=(str(macro),),
                timeout_seconds=timeout_seconds,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=100_000_000,
                result_prefix=FREECAD_PARAMETRIC_RESULT_PREFIX,
                output_model=ParametricGeometryMetadata,
            )
        },
    )
    registry.register_adapter(adapter)
    return adapter


class FreeCADParametricService:
    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def create_parametric_geometry(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        parameters: ParametricGeometryParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> ParametricGeometryResult:
        geometry_request = (
            parameters
            if isinstance(parameters, ParametricGeometryParameters)
            else ParametricGeometryParameters.model_validate(parameters)
        )
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=FREECAD_TOOL_ID,
                operation=FREECAD_PARAMETRIC_OPERATION,
                requesting_agent=requesting_agent,
                inputs=geometry_request.model_dump(mode="json"),
                fencing_generation=fencing_generation,
            )
        )
        metadata = (
            ParametricGeometryMetadata.model_validate(execution.outputs)
            if execution.status == "succeeded"
            else None
        )
        return ParametricGeometryResult(
            execution=execution,
            geometry=metadata,
            artifacts=execution.artifacts,
        )


def freecad_macro_path() -> Path:
    return (Path(__file__).with_name("freecad_plate.FCMacro")).resolve()


def discover_freecad_executable(configured: str | Path | None = None) -> Path:
    """Resolve an explicitly configured or discoverable headless FreeCAD command."""
    configured_value = configured if configured is not None else os.getenv("FREECAD_CMD")
    if configured_value is not None and str(configured_value).strip():
        executable = Path(configured_value).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(
                f"FreeCAD command was not found at '{executable}'. Set FREECAD_CMD to the FreeCADCmd executable."
            )
        return executable

    for command_name in ("FreeCADCmd.exe", "FreeCADCmd", "freecadcmd"):
        found = shutil.which(command_name)
        if found:
            return Path(found).resolve()

    candidate_roots = {
        os.getenv("ProgramFiles"),
        os.getenv("ProgramW6432"),
        os.getenv("ProgramFiles(x86)"),
    }
    for root in filter(None, candidate_roots):
        root_path = Path(root)
        candidates = [root_path / "FreeCAD" / "bin" / "FreeCADCmd.exe"]
        candidates.extend(root_path.glob("FreeCAD*/bin/FreeCADCmd.exe"))
        candidates.extend(root_path.glob("FreeCAD*/FreeCADCmd.exe"))
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

    raise FileNotFoundError(
        "FreeCADCmd was not found on PATH or in standard Windows install locations. "
        "Install FreeCAD separately and set FREECAD_CMD to its headless executable."
    )


def register_freecad_adapter(
    registry: ToolRegistry,
    executable: str | Path | None = None,
    *,
    allowed_agents: set[str] | frozenset[str] = DEFAULT_FREECAD_AGENTS,
) -> LocalExecutableAdapter:
    """Register FreeCAD geometry adapters.

    Registers both the rectangular plate operation and the parametric geometry
    operation (box, i_beam, box_beam, wing_rib) under a single tool adapter.
    """
    resolved_executable = discover_freecad_executable(executable)
    macro = freecad_macro_path()
    if not macro.is_file():
        raise FileNotFoundError(f"Packaged FreeCAD geometry macro is missing: {macro}")
    parametric_macro = freecad_parametric_macro_path()
    if not parametric_macro.is_file():
        raise FileNotFoundError(f"Packaged parametric FreeCAD macro is missing: {parametric_macro}")
    adapter = LocalExecutableAdapter(
        tool_id=FREECAD_TOOL_ID,
        executable=str(resolved_executable),
        allowed_agents=set(allowed_agents),
        version="freecad-geometry-adapter-v1",
        operations={
            FREECAD_OPERATION: LocalOperationConfig(
                argv=(str(macro),),
                timeout_seconds=120.0,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=100_000_000,
                result_prefix=FREECAD_RESULT_PREFIX,
                output_model=FreeCADPlateMetadata,
            ),
            FREECAD_PARAMETRIC_OPERATION: LocalOperationConfig(
                argv=(str(parametric_macro),),
                timeout_seconds=120.0,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=100_000_000,
                result_prefix=FREECAD_PARAMETRIC_RESULT_PREFIX,
                output_model=ParametricGeometryMetadata,
            ),
        },
    )
    registry.register_adapter(adapter)
    return adapter


class FreeCADGeometryService:
    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def create_rectangular_plate(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        parameters: RectangularPlateParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> FreeCADGeometryResult:
        geometry_request = (
            parameters
            if isinstance(parameters, RectangularPlateParameters)
            else RectangularPlateParameters.model_validate(parameters)
        )
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=FREECAD_TOOL_ID,
                operation=FREECAD_OPERATION,
                requesting_agent=requesting_agent,
                inputs=geometry_request.model_dump(mode="json"),
                fencing_generation=fencing_generation,
            )
        )
        metadata = (
            FreeCADPlateMetadata.model_validate(execution.outputs)
            if execution.status == "succeeded"
            else None
        )
        return FreeCADGeometryResult(
            execution=execution,
            geometry=metadata,
            artifacts=execution.artifacts,
        )
