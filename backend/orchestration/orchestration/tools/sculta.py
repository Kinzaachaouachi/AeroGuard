"""Sculta canonical geometry engine adapter (GEG-01).

Sculta is integrated as an arm's-length, fixed-operation subprocess behind the
ToolRunner.  LLM agents cannot provide raw Sculta scripts: the worker only
accepts a validated ``GeometrySpecificationV1`` and derives the script
deterministically from canonical dimensions and feature parameters.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ..geometry.spec import (
    GEOMETRY_SPEC_VERSION,
    GeometrySpecificationV1,
    validate_geometry_spec,
)
from .registry import ToolRegistry
from .runner import (
    ArtifactReference,
    LocalExecutableAdapter,
    LocalOperationConfig,
    ToolExecutionResult,
    ToolOperationRequest,
    ToolRunner,
)


SCULTA_TOOL_ID = "sculta"
SCULTA_OPERATION = "generate_canonical_geometry"
SCULTA_RESULT_PREFIX = "AEROGUARD_SCULTA_RESULT:"
SCULTA_WORKER_MODULE = "orchestration.tools.sculta_worker"
SCULTA_STEP_ARTIFACT_NAME = "geometry.step"
SCULTA_GLB_ARTIFACT_NAME = "geometry.glb"
SCULTA_SCRIPT_ARTIFACT_NAME = "geometry.sculta"
DEFAULT_SCULTA_AGENTS = frozenset({"geometry", "optimization"})
SCULTA_ENGINE_VERSION = "sculta-canonical-geometry-v1"


class ScultaTopologySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verts: int = Field(ge=0)
    edges: int = Field(ge=0)
    faces: int = Field(ge=0)
    tris: int = Field(ge=0)
    euler: int
    genus: int = Field(ge=0)
    components: int = Field(ge=1)
    watertight: bool
    consistent_winding: bool
    non_manifold_edges: int = Field(ge=0)
    non_manifold_verts: int = Field(ge=0)
    boundary_edges: int = Field(ge=0)
    degenerate_faces: int = Field(ge=0)
    nan_verts: int = Field(ge=0)


class ScultaFeatureRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_id: str
    feature_type: str
    quantity: int = Field(ge=1)
    description: str = ""
    position: Any = None
    realized: Literal["cut", "pocket_rim", "stiffener_ligament", "profile", "sheet", "not_applicable"] = "not_applicable"


class ScultaGeometryMetadata(BaseModel):
    """Engine output plus provenance for one canonical geometry execution."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["sculta"] = "sculta"
    engine_version: str
    adapter_version: str = SCULTA_ENGINE_VERSION
    schema_version: str = GEOMETRY_SPEC_VERSION
    geometry_id: str
    geometry_kind: str
    builder_id: str
    component_identity: str
    material: str
    units: Literal["mm"] = "mm"
    specification_sha256: str
    script_sha256: str
    step_sha256: str
    glb_sha256: str
    step_filename: str = SCULTA_STEP_ARTIFACT_NAME
    glb_filename: str = SCULTA_GLB_ARTIFACT_NAME
    script_filename: str = SCULTA_SCRIPT_ARTIFACT_NAME
    volume_mm3: FiniteFloat = Field(gt=0)
    surface_area_mm2: FiniteFloat = Field(gt=0)
    bbox_min_mm: list[float]
    bbox_max_mm: list[float]
    size_mm: list[float]
    topology: ScultaTopologySummary
    features: list[ScultaFeatureRecord]
    dimensions: dict[str, float]
    assumptions: list[str] = Field(default_factory=list)
    approval_required: bool = False
    specification_validation: dict[str, Any]
    sculta_elapsed_ms: int = Field(ge=0)
    engineering_suitability: Literal["not_assessed"] = "not_assessed"


class ScultaGeometryResult(BaseModel):
    execution: ToolExecutionResult
    metadata: ScultaGeometryMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)
    step_artifact: ArtifactReference | None = None
    glb_artifact: ArtifactReference | None = None
    script_artifact: ArtifactReference | None = None


def _vendor_sculta_executable() -> Path | None:
    root = Path(__file__).resolve().parents[3]
    executable_name = "sculta.exe" if os.name == "nt" else "sculta"
    candidate = root / "vendor" / "sculta" / "target" / "release" / executable_name
    return candidate.resolve() if candidate.is_file() else None


def discover_sculta_executable(configured: str | Path | None = None) -> Path:
    configured_value = configured if configured is not None else os.getenv("SCULTA_CMD")
    if configured_value is not None and str(configured_value).strip():
        executable = Path(configured_value).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(
                f"Sculta executable was not found at '{executable}'. Set SCULTA_CMD to sculta.exe."
            )
        return executable

    for command_name in ("sculta.exe", "sculta"):
        found = shutil.which(command_name)
        if found:
            return Path(found).resolve()

    vendored = _vendor_sculta_executable()
    if vendored is not None:
        return vendored

    raise FileNotFoundError(
        "Sculta was not found on PATH or in vendor/sculta/target/release. "
        "Build the local Sculta CLI or set SCULTA_CMD to sculta.exe."
    )


def register_sculta_adapter(
    registry: ToolRegistry,
    sculta_executable: str | Path | None = None,
    *,
    python_executable: str | Path = sys.executable,
    allowed_agents: set[str] | frozenset[str] = DEFAULT_SCULTA_AGENTS,
    timeout_seconds: float = 180.0,
) -> LocalExecutableAdapter:
    sculta = discover_sculta_executable(sculta_executable)
    python = Path(python_executable).expanduser().resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Python executable was not found at '{python}'.")
    package_root = Path(__file__).resolve().parents[2]
    configured_python_path = os.getenv("PYTHONPATH")
    python_path = str(package_root)
    if configured_python_path:
        python_path = python_path + os.pathsep + configured_python_path
    worker_env = {
        "AEROGUARD_SCULTA_CMD": str(sculta),
        "PYTHONPATH": python_path,
    }
    adapter = LocalExecutableAdapter(
        tool_id=SCULTA_TOOL_ID,
        executable=str(python),
        allowed_agents=set(allowed_agents),
        version=SCULTA_ENGINE_VERSION,
        operations={
            SCULTA_OPERATION: LocalOperationConfig(
                argv=("-m", SCULTA_WORKER_MODULE, SCULTA_OPERATION),
                timeout_seconds=timeout_seconds,
                max_input_bytes=500_000,
                max_output_bytes=5_000_000,
                max_artifact_bytes=500_000_000,
                environment=worker_env,
                result_prefix=SCULTA_RESULT_PREFIX,
                output_model=ScultaGeometryMetadata,
                required_artifacts=(
                    SCULTA_STEP_ARTIFACT_NAME,
                    SCULTA_GLB_ARTIFACT_NAME,
                    SCULTA_SCRIPT_ARTIFACT_NAME,
                ),
            ),
        },
    )
    registry.register_adapter(adapter)
    return adapter


class ScultaGeometryService:
    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def generate_geometry(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        specification: GeometrySpecificationV1 | dict[str, Any],
        fencing_generation: int = 0,
    ) -> ScultaGeometryResult:
        spec = (
            specification
            if isinstance(specification, GeometrySpecificationV1)
            else GeometrySpecificationV1.model_validate(specification)
        )
        report = validate_geometry_spec(spec)
        if report.status == "needs_clarification":
            raise ValueError(
                "Canonical geometry specification requires clarification before generation: "
                + "; ".join(spec.design_basis.clarification_questions)
            )
        if report.status == "failed":
            failed = [check for check in report.checks if check.status == "failed"]
            details = "; ".join(f"{check.check_id}: {check.summary}" for check in failed)
            raise ValueError(f"Canonical geometry specification failed validation: {details}")

        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=SCULTA_TOOL_ID,
                operation=SCULTA_OPERATION,
                requesting_agent=requesting_agent,
                inputs=spec.model_dump(mode="json"),
                fencing_generation=fencing_generation,
            )
        )
        metadata = (
            ScultaGeometryMetadata.model_validate(execution.outputs)
            if execution.status == "succeeded"
            else None
        )
        artifacts = execution.artifacts if execution.status == "succeeded" else []
        by_name = {Path(artifact.relative_path).name: artifact for artifact in artifacts}
        step_artifact = by_name.get(SCULTA_STEP_ARTIFACT_NAME)
        glb_artifact = by_name.get(SCULTA_GLB_ARTIFACT_NAME)
        script_artifact = by_name.get(SCULTA_SCRIPT_ARTIFACT_NAME)
        if execution.status == "succeeded" and (
            metadata is None or step_artifact is None or glb_artifact is None
        ):
            metadata = None
        return ScultaGeometryResult(
            execution=execution,
            metadata=metadata,
            artifacts=artifacts,
            step_artifact=step_artifact,
            glb_artifact=glb_artifact,
            script_artifact=script_artifact,
        )


__all__ = [
    "DEFAULT_SCULTA_AGENTS",
    "SCULTA_ENGINE_VERSION",
    "SCULTA_GLB_ARTIFACT_NAME",
    "SCULTA_OPERATION",
    "SCULTA_RESULT_PREFIX",
    "SCULTA_SCRIPT_ARTIFACT_NAME",
    "SCULTA_STEP_ARTIFACT_NAME",
    "SCULTA_TOOL_ID",
    "ScultaFeatureRecord",
    "ScultaGeometryMetadata",
    "ScultaGeometryResult",
    "ScultaGeometryService",
    "ScultaTopologySummary",
    "discover_sculta_executable",
    "register_sculta_adapter",
]
