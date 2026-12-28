from __future__ import annotations

import math
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, field_validator, model_validator

from .registry import ToolRegistry
from .runner import (
    ArtifactReference,
    LocalExecutableAdapter,
    LocalOperationConfig,
    ToolExecutionResult,
    ToolOperationRequest,
    ToolRunner,
)


GMSH_TOOL_ID = "gmsh"
GMSH_OPERATION = "mesh_step"
GMSH_EXTERNAL_FLOW_OPERATION = "mesh_external_flow"
GMSH_STRUCTURAL_OPERATION = "mesh_structural_volume"
GMSH_RESULT_PREFIX = "AEROGUARD_GMSH_RESULT:"
GMSH_STEP_INPUT_KEY = "step"
GMSH_STEP_STAGED_NAME = "input.step"
GMSH_MESH_ARTIFACT_NAME = "mesh.msh"
GMSH_EXTERNAL_FLOW_MESH_ARTIFACT_NAME = "fluid_mesh.msh"
GMSH_STRUCTURAL_MESH_ARTIFACT_NAME = "structural_mesh.msh"
GMSH_WORKER_MODULE = "orchestration.tools.gmsh_worker"
DEFAULT_GMSH_AGENTS = frozenset({"aerodynamics", "structures"})


class GmshMeshParameters(BaseModel):
    """Explicit first-order 3D mesh settings; sizes use the STEP model's units (mm for FreeCAD output)."""

    model_config = ConfigDict(extra="forbid")

    mesh_size_min_mm: FiniteFloat = Field(gt=0)
    mesh_size_max_mm: FiniteFloat = Field(gt=0)
    algorithm_3d: Literal["delaunay", "frontal"]

    @field_validator("mesh_size_min_mm", "mesh_size_max_mm", mode="before")
    @classmethod
    def reject_boolean_sizes(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Mesh sizes must be positive finite lengths, not booleans.")
        return value

    @model_validator(mode="after")
    def validate_size_interval(self) -> "GmshMeshParameters":
        if self.mesh_size_min_mm > self.mesh_size_max_mm:
            raise ValueError("Minimum mesh size cannot exceed maximum mesh size.")
        return self


class GmshVector3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat

    @field_validator("x", "y", "z", mode="before")
    @classmethod
    def reject_boolean_coordinates(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Coordinates and angles must be finite numbers, not booleans.")
        return value


class GmshPositiveVector3(GmshVector3):
    x: FiniteFloat = Field(gt=0)
    y: FiniteFloat = Field(gt=0)
    z: FiniteFloat = Field(gt=0)


class GmshExternalFlowParameters(BaseModel):
    """Axis-aligned domain, plate bounding-box center, and global XYZ Euler rotations.

    Lengths and positions are millimeters. Rotations are applied X, then Y, then Z
    in degrees around the requested plate center. The inlet is the minimum and
    outlet the maximum face along ``flow_axis``.
    """

    model_config = ConfigDict(extra="forbid")

    domain_origin_mm: GmshVector3
    domain_size_mm: GmshPositiveVector3
    plate_position_mm: GmshVector3
    plate_orientation_deg: GmshVector3
    flow_axis: Literal["x", "y", "z"]
    mesh_size_min_mm: FiniteFloat = Field(gt=0)
    mesh_size_max_mm: FiniteFloat = Field(gt=0)
    algorithm_3d: Literal["delaunay", "frontal"]

    @field_validator("mesh_size_min_mm", "mesh_size_max_mm", mode="before")
    @classmethod
    def reject_boolean_mesh_sizes(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Mesh sizes must be positive finite lengths, not booleans.")
        return value

    @model_validator(mode="after")
    def validate_size_interval(self) -> "GmshExternalFlowParameters":
        if self.mesh_size_min_mm > self.mesh_size_max_mm:
            raise ValueError("Minimum mesh size cannot exceed maximum mesh size.")
        return self


class GmshPlaneSurfaceSelector(BaseModel):
    """Select axis-aligned planar CAD faces by their coordinate in model mm."""

    model_config = ConfigDict(extra="forbid")

    axis: Literal["x", "y", "z"]
    coordinate_mm: FiniteFloat
    tolerance_mm: FiniteFloat = Field(gt=0)

    @field_validator("coordinate_mm", "tolerance_mm", mode="before")
    @classmethod
    def reject_boolean_selector_values(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Surface selector coordinates and tolerances must be numbers, not booleans.")
        return value


class GmshStructuralParameters(GmshMeshParameters):
    """Solid mesh settings and explicit planar support/load face selectors."""

    support_surfaces: list[GmshPlaneSurfaceSelector] = Field(min_length=1)
    load_surfaces: list[GmshPlaneSurfaceSelector] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_surface_selectors(self) -> "GmshStructuralParameters":
        def intervals(items: list[GmshPlaneSurfaceSelector]) -> list[tuple[str, float, float]]:
            return [(item.axis, item.coordinate_mm - item.tolerance_mm,
                     item.coordinate_mm + item.tolerance_mm) for item in items]

        support = intervals(self.support_surfaces)
        load = intervals(self.load_surfaces)
        for group in (support, load):
            for index, (axis, lower, upper) in enumerate(group):
                if any(axis == other_axis and max(lower, other_lower) <= min(upper, other_upper)
                       for other_axis, other_lower, other_upper in group[index + 1:]):
                    raise ValueError("Surface selectors in one group cannot overlap on the same axis.")
        for axis, lower, upper in support:
            if any(axis == other_axis and max(lower, other_lower) <= min(upper, other_upper)
                   for other_axis, other_lower, other_upper in load):
                raise ValueError("Support and load surface selectors cannot overlap on the same axis.")
        return self


class GmshElementTypeCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type_id: int = Field(ge=1)
    name: str = Field(min_length=1)
    count: int = Field(gt=0)


class GmshQualityIndicators(BaseModel):
    """Gmsh ICN statistics; values are descriptive and have no suitability threshold."""

    model_config = ConfigDict(extra="forbid")

    metric: Literal["ICN"] = "ICN"
    worst: FiniteFloat
    average: FiniteFloat
    best: FiniteFloat

    @model_validator(mode="after")
    def validate_order(self) -> "GmshQualityIndicators":
        if not self.worst <= self.average <= self.best:
            raise ValueError("Gmsh ICN statistics must be ordered worst <= average <= best.")
        return self


class GmshMeshMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mesh_format: Literal["msh4.1-ascii"]
    gmsh_version: str = Field(min_length=1)
    source_step_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    settings: GmshMeshParameters
    node_count: int = Field(gt=0)
    element_count: int = Field(gt=0)
    element_types: list[GmshElementTypeCount] = Field(min_length=1)
    quality_indicators: GmshQualityIndicators

    @model_validator(mode="after")
    def validate_counts(self) -> "GmshMeshMetadata":
        if sum(item.count for item in self.element_types) != self.element_count:
            raise ValueError("Element type counts do not sum to the reported element count.")
        if not any(item.name.startswith("tetrahedron_") for item in self.element_types):
            raise ValueError("A STEP solid mesh must include tetrahedral volume elements.")
        return self


class GmshPhysicalGroupMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: Literal[2, 3]
    tag: int = Field(gt=0)
    name: str = Field(min_length=1)
    element_count: int = Field(gt=0)


class GmshExternalFlowMeshMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mesh_format: Literal["msh2.2-ascii"]
    gmsh_version: str = Field(min_length=1)
    source_step_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    settings: GmshExternalFlowParameters
    node_count: int = Field(gt=0)
    element_count: int = Field(gt=0)
    element_types: list[GmshElementTypeCount] = Field(min_length=1)
    quality_indicators: GmshQualityIndicators
    physical_groups: list[GmshPhysicalGroupMetadata] = Field(min_length=5)
    engineering_suitability: Literal["not_assessed"] = "not_assessed"

    @model_validator(mode="after")
    def validate_fluid_boundary_groups(self) -> "GmshExternalFlowMeshMetadata":
        names = [(item.name, item.dimension) for item in self.physical_groups]
        tags = [(item.tag, item.dimension) for item in self.physical_groups]
        if len(set(names)) != len(names) or len(set(tags)) != len(tags):
            raise ValueError("External-flow physical group names and tags must be unique per dimension.")
        groups = {(item.name, item.dimension): item.element_count for item in self.physical_groups}
        required = {
            ("inlet", 2), ("outlet", 2), ("farfield", 2), ("plate", 2), ("fluid", 3),
        }
        if not required.issubset(groups) or any(groups.get(key, 0) <= 0 for key in required):
            raise ValueError("External-flow mesh is missing non-empty physical boundary or fluid-volume groups.")
        if sum(item.count for item in self.element_types) != self.element_count:
            raise ValueError("Element type counts do not sum to the reported element count.")
        if not any(item.name.startswith("tetrahedron_") for item in self.element_types):
            raise ValueError("External-flow mesh must include tetrahedral fluid-volume elements.")
        return self


class GmshStructuralMeshMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mesh_format: Literal["msh2.2-ascii"]
    gmsh_version: str = Field(min_length=1)
    source_step_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    settings: GmshStructuralParameters
    node_count: int = Field(gt=0)
    element_count: int = Field(gt=0)
    node_id_min: int = Field(gt=0)
    node_id_max: int = Field(gt=0)
    element_id_min: int = Field(gt=0)
    element_id_max: int = Field(gt=0)
    element_types: list[GmshElementTypeCount] = Field(min_length=2)
    quality_indicators: GmshQualityIndicators
    physical_groups: list[GmshPhysicalGroupMetadata] = Field(min_length=3)
    engineering_suitability: Literal["not_assessed"] = "not_assessed"

    @model_validator(mode="after")
    def validate_structural_contract(self) -> "GmshStructuralMeshMetadata":
        expected = {("support", 2), ("load", 2), ("structure", 3)}
        groups = {(item.name, item.dimension): item for item in self.physical_groups}
        if len(groups) != len(self.physical_groups) or not expected.issubset(groups):
            raise ValueError("Structural metadata requires unique support, load, and structure physical groups.")
        if any(groups[key].element_count <= 0 for key in expected):
            raise ValueError("Structural physical groups must contain elements.")
        if len({(item.dimension, item.tag) for item in self.physical_groups}) != len(self.physical_groups):
            raise ValueError("Structural physical group tags must be unique per dimension.")
        type_counts = {item.type_id: item.count for item in self.element_types}
        if sum(type_counts.values()) != self.element_count or set(type_counts) != {2, 4}:
            raise ValueError("Structural mesh must contain only triangle_3 and tetrahedron_4 elements.")
        if self.node_id_min > self.node_id_max or self.element_id_min > self.element_id_max:
            raise ValueError("Structural mesh ID ranges are invalid.")
        return self


class GmshMeshResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    metadata: GmshMeshMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


class GmshExternalFlowMeshResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    metadata: GmshExternalFlowMeshMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


class GmshStructuralMeshResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution: ToolExecutionResult
    metadata: GmshStructuralMeshMetadata | None = None
    artifacts: list[ArtifactReference] = Field(default_factory=list)


class ParsedMshMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_count: int = Field(gt=0)
    element_count: int = Field(gt=0)
    element_types: list[GmshElementTypeCount] = Field(min_length=1)


class ParsedExternalMshMetadata(ParsedMshMetadata):
    physical_groups: list[GmshPhysicalGroupMetadata] = Field(min_length=5)


_ELEMENT_NAMES = {
    1: "line_2",
    2: "triangle_3",
    3: "quadrilateral_4",
    4: "tetrahedron_4",
    5: "hexahedron_8",
    6: "prism_6",
    7: "pyramid_5",
    8: "line_3",
    9: "triangle_6",
    10: "quadrilateral_9",
    11: "tetrahedron_10",
    12: "hexahedron_27",
    13: "prism_18",
    14: "pyramid_14",
    15: "point_1",
    16: "quadrilateral_8",
    17: "hexahedron_20",
    18: "prism_15",
    19: "pyramid_13",
    20: "triangle_9",
    21: "triangle_10",
    22: "triangle_12",
    23: "triangle_15",
    24: "triangle_15_incomplete",
    25: "triangle_21",
    26: "line_4",
    27: "line_5",
    28: "line_6",
    29: "tetrahedron_20",
    30: "tetrahedron_35",
    31: "tetrahedron_56",
    32: "tetrahedron_22_incomplete",
    33: "tetrahedron_28_incomplete",
    34: "tetrahedron_36_incomplete",
    35: "tetrahedron_45_incomplete",
}
_ELEMENT_NODE_COUNTS = {
    1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 6: 6, 7: 5, 8: 3, 9: 6, 10: 9,
    11: 10, 12: 27, 13: 18, 14: 14, 15: 1, 16: 8, 17: 20, 18: 15,
    19: 13, 20: 9, 21: 10, 22: 12, 23: 15, 24: 15, 25: 21, 26: 4,
    27: 5, 28: 6, 29: 20, 30: 35, 31: 56, 32: 22, 33: 28, 34: 36, 35: 45,
}
_ELEMENT_DIMENSIONS = {
    **{element_type: 1 for element_type in (1, 8, 26, 27, 28)},
    **{element_type: 2 for element_type in (2, 3, 9, 10, 16, 20, 21, 22, 23, 24, 25)},
    **{element_type: 3 for element_type in (4, 5, 6, 7, 11, 12, 13, 14, 17, 18, 19, 29, 30, 31, 32, 33, 34, 35)},
    15: 0,
}


def build_gmsh_script(parameters: GmshMeshParameters | dict[str, Any]) -> str:
    request = parameters if isinstance(parameters, GmshMeshParameters) else GmshMeshParameters.model_validate(parameters)
    algorithm = {"delaunay": 1, "frontal": 4}[request.algorithm_3d]
    min_size = format(request.mesh_size_min_mm, ".17g")
    max_size = format(request.mesh_size_max_mm, ".17g")
    return f'''SetFactory("OpenCASCADE");
Merge "{GMSH_STEP_STAGED_NAME}";
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFactor = 1;
Mesh.MeshSizeMin = {min_size};
Mesh.MeshSizeMax = {max_size};
Mesh.Algorithm3D = {algorithm};
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;
Mesh 3;
Plugin(AnalyseMeshQuality).DimensionOfElements = 3;
Plugin(AnalyseMeshQuality).ICNMeasure = 1;
Plugin(AnalyseMeshQuality).Run;
Save "{GMSH_MESH_ARTIFACT_NAME}";
'''


def build_external_flow_gmsh_script(parameters: GmshExternalFlowParameters | dict[str, Any]) -> str:
    request = (
        parameters if isinstance(parameters, GmshExternalFlowParameters)
        else GmshExternalFlowParameters.model_validate(parameters)
    )
    axis_index = {"x": 0, "y": 1, "z": 2}[request.flow_axis]
    axis_names = ("x", "y", "z")
    origin = [getattr(request.domain_origin_mm, axis) for axis in axis_names]
    size = [getattr(request.domain_size_mm, axis) for axis in axis_names]
    position = [getattr(request.plate_position_mm, axis) for axis in axis_names]
    angles = [getattr(request.plate_orientation_deg, axis) for axis in axis_names]
    origin_values = [format(value, ".17g") for value in origin]
    size_values = [format(value, ".17g") for value in size]
    position_values = [format(value, ".17g") for value in position]
    angle_values = [format(value, ".17g") for value in angles]
    minimum = format(request.mesh_size_min_mm, ".17g")
    maximum = format(request.mesh_size_max_mm, ".17g")
    algorithm = {"delaunay": 1, "frontal": 4}[request.algorithm_3d]
    domain_bounds = [
        f"d{axis}min = {origin_values[i]}; d{axis}max = {format(origin[i] + size[i], '.17g')};"
        for i, axis in enumerate(axis_names)
    ]
    flow_min_expr = f"bb({axis_index})"
    flow_max_expr = f"bb({axis_index + 3})"
    dmin = f"d{request.flow_axis}min"
    dmax = f"d{request.flow_axis}max"
    other_faces = []
    for i, axis in enumerate(axis_names):
        if i == axis_index:
            continue
        other_faces.extend([
            f"(Abs(bb({i}) - d{axis}min) < tol && Abs(bb({i + 3}) - d{axis}min) < tol)",
            f"(Abs(bb({i}) - d{axis}max) < tol && Abs(bb({i + 3}) - d{axis}max) < tol)",
        ])
    farfield_expr = " || ".join(other_faces)
    return f'''SetFactory("OpenCASCADE");
plate() = ShapeFromFile("{GMSH_STEP_STAGED_NAME}");
If (#plate() != 1)
  Error("STEP input must contain exactly one solid plate volume");
EndIf
sourceBounds() = BoundingBox Volume{{plate(0)}};
sourceCx = (sourceBounds(0) + sourceBounds(3)) / 2;
sourceCy = (sourceBounds(1) + sourceBounds(4)) / 2;
sourceCz = (sourceBounds(2) + sourceBounds(5)) / 2;
plateX = {position_values[0]};
plateY = {position_values[1]};
plateZ = {position_values[2]};
Translate{{plateX - sourceCx, plateY - sourceCy, plateZ - sourceCz}} {{ Volume{{plate(0)}}; }}
Rotate{{ {{1, 0, 0}}, {{plateX, plateY, plateZ}}, {angle_values[0]} * Pi / 180 }} {{ Volume{{plate(0)}}; }}
Rotate{{ {{0, 1, 0}}, {{plateX, plateY, plateZ}}, {angle_values[1]} * Pi / 180 }} {{ Volume{{plate(0)}}; }}
Rotate{{ {{0, 0, 1}}, {{plateX, plateY, plateZ}}, {angle_values[2]} * Pi / 180 }} {{ Volume{{plate(0)}}; }}
plateBounds() = BoundingBox Volume{{plate(0)}};
{chr(10).join(domain_bounds)}
tol = 1.e-6;
If (plateBounds(0) <= dxmin + tol || plateBounds(1) <= dymin + tol || plateBounds(2) <= dzmin + tol ||
    plateBounds(3) >= dxmax - tol || plateBounds(4) >= dymax - tol || plateBounds(5) >= dzmax - tol)
  Error("Transformed plate must be strictly inside the configured flow domain");
EndIf
domainVolume = {size_values[0]} * {size_values[1]} * {size_values[2]};
domain() = {{newv}};
Box(domain(0)) = {{dxmin, dymin, dzmin, {size_values[0]}, {size_values[1]}, {size_values[2]}}};
fluid() = BooleanDifference{{ Volume{{domain(0)}}; Delete; }}{{ Volume{{plate(0)}}; Delete; }};
If (#fluid() != 1)
  Error("Plate subtraction must produce exactly one connected fluid volume");
EndIf
fluidVolume = Mass Volume{{fluid(0)}};
If (fluidVolume <= 0 || fluidVolume >= domainVolume)
  Error("Plate subtraction did not produce a valid positive fluid volume");
EndIf
boundary() = Boundary{{ Volume{{fluid(0)}}; }};
inlet() = {{}};
outlet() = {{}};
farfield() = {{}};
plateWall() = {{}};
For i In {{0:#boundary()-1}}
  s = Abs(boundary(i));
  bb() = BoundingBox Surface{{s}};
  isInlet = (Abs({flow_min_expr} - {dmin}) < tol && Abs({flow_max_expr} - {dmin}) < tol);
  isOutlet = (Abs({flow_min_expr} - {dmax}) < tol && Abs({flow_max_expr} - {dmax}) < tol);
  isDomainBoundary = ({farfield_expr});
  If (isInlet)
    inlet() += {{s}};
  ElseIf (isOutlet)
    outlet() += {{s}};
  ElseIf (isDomainBoundary)
    farfield() += {{s}};
  Else
    plateWall() += {{s}};
  EndIf
EndFor
If (#inlet() == 0 || #outlet() == 0 || #farfield() == 0 || #plateWall() == 0)
  Error("Boolean result is missing one or more required physical boundary groups");
EndIf
Physical Surface("inlet", 1) = {{inlet()}};
Physical Surface("outlet", 2) = {{outlet()}};
Physical Surface("farfield", 3) = {{farfield()}};
Physical Surface("plate", 4) = {{plateWall()}};
Physical Volume("fluid", 5) = {{fluid(0)}};
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFactor = 1;
Mesh.MeshSizeMin = {minimum};
Mesh.MeshSizeMax = {maximum};
Mesh.Algorithm3D = {algorithm};
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
Mesh.SaveAll = 0;
Mesh 3;
Plugin(AnalyseMeshQuality).DimensionOfElements = 3;
Plugin(AnalyseMeshQuality).ICNMeasure = 1;
Plugin(AnalyseMeshQuality).Run;
Save "{GMSH_EXTERNAL_FLOW_MESH_ARTIFACT_NAME}";
'''


def build_structural_gmsh_script(parameters: GmshStructuralParameters | dict[str, Any]) -> str:
    request = (parameters if isinstance(parameters, GmshStructuralParameters)
               else GmshStructuralParameters.model_validate(parameters))
    algorithm = {"delaunay": 1, "frontal": 4}[request.algorithm_3d]
    minimum = format(request.mesh_size_min_mm, ".17g")
    maximum = format(request.mesh_size_max_mm, ".17g")

    def expression(selectors: list[GmshPlaneSurfaceSelector]) -> str:
        terms = []
        for selector in selectors:
            axis_index = {"x": 0, "y": 1, "z": 2}[selector.axis]
            coordinate = format(selector.coordinate_mm, ".17g")
            tolerance = format(selector.tolerance_mm, ".17g")
            terms.append(
                f"(Abs(sbb({axis_index}) - ({coordinate})) <= ({tolerance}) && "
                f"Abs(sbb({axis_index + 3}) - ({coordinate})) <= ({tolerance}))"
            )
        return " || ".join(terms)

    support_expression = expression(request.support_surfaces)
    load_expression = expression(request.load_surfaces)
    return f'''SetFactory("OpenCASCADE");
part() = ShapeFromFile("{GMSH_STEP_STAGED_NAME}");
If (#part() != 1)
  Error("Structural STEP input must contain exactly one solid volume");
EndIf
partVolume = Mass Volume{{part(0)}};
If (partVolume <= 0)
  Error("Structural STEP input has no positive solid volume");
EndIf
boundary() = Boundary{{ Volume{{part(0)}}; }};
support() = {{}};
load() = {{}};
For i In {{0:#boundary()-1}}
  s = Abs(boundary(i));
  sbb() = BoundingBox Surface{{s}};
  isSupport = ({support_expression});
  isLoad = ({load_expression});
  If (isSupport && isLoad)
    Error("A CAD surface matched both support and load selectors");
  ElseIf (isSupport)
    support() += {{s}};
  ElseIf (isLoad)
    load() += {{s}};
  EndIf
EndFor
If (#support() == 0 || #load() == 0)
  Error("Structural selectors must identify non-empty support and load surfaces");
EndIf
Physical Surface("support", 1) = {{support()}};
Physical Surface("load", 2) = {{load()}};
Physical Volume("structure", 3) = {{part(0)}};
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFactor = 1;
Mesh.MeshSizeMin = {minimum};
Mesh.MeshSizeMax = {maximum};
Mesh.Algorithm3D = {algorithm};
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
Mesh.SaveAll = 0;
Mesh 3;
Plugin(AnalyseMeshQuality).DimensionOfElements = 3;
Plugin(AnalyseMeshQuality).ICNMeasure = 1;
Plugin(AnalyseMeshQuality).Run;
Save "{GMSH_STRUCTURAL_MESH_ARTIFACT_NAME}";
'''


def parse_msh_v4_ascii(contents: str) -> ParsedMshMetadata:
    lines = contents.splitlines()
    try:
        fmt_start = lines.index("$MeshFormat")
        version, file_type, _ = lines[fmt_start + 1].split()
        fmt_end = lines.index("$EndMeshFormat", fmt_start + 1)
    except (ValueError, IndexError) as exc:
        raise ValueError("Gmsh output is not a supported ASCII MSH 4.1 file.") from exc
    if not version.startswith("4.1") or file_type != "0" or fmt_end != fmt_start + 2:
        raise ValueError("Gmsh output is not a supported ASCII MSH 4.1 file.")

    try:
        nodes_start = lines.index("$Nodes")
        nodes_header = [int(value) for value in lines[nodes_start + 1].split()]
        if len(nodes_header) != 4:
            raise ValueError
        node_blocks, node_count, min_node_tag, max_node_tag = nodes_header
        nodes_end = lines.index("$EndNodes", nodes_start + 1)
        cursor = nodes_start + 2
        node_tags: set[int] = set()
        for _ in range(node_blocks):
            entity_dim, _entity_tag, parametric, count = [int(value) for value in lines[cursor].split()]
            cursor += 1
            if entity_dim not in {0, 1, 2, 3} or parametric not in {0, 1} or count <= 0:
                raise ValueError
            for _node in range(count):
                node_tag_row = [int(value) for value in lines[cursor].split()]
                if len(node_tag_row) != 1 or node_tag_row[0] <= 0 or node_tag_row[0] in node_tags:
                    raise ValueError
                node_tags.add(node_tag_row[0])
                cursor += 1
            coordinate_count = 3 + (entity_dim if parametric else 0)
            for _node in range(count):
                coordinates = [float(value) for value in lines[cursor].split()]
                if len(coordinates) != coordinate_count or not all(math.isfinite(value) for value in coordinates):
                    raise ValueError
                cursor += 1
        if (
            node_blocks <= 0
            or node_count <= 0
            or len(node_tags) != node_count
            or not node_tags
            or min(node_tags) != min_node_tag
            or max(node_tags) != max_node_tag
            or cursor != nodes_end
        ):
            raise ValueError
    except (ValueError, IndexError) as exc:
        raise ValueError("Gmsh MSH output has an invalid node section or declared node count.") from exc

    try:
        elements_start = lines.index("$Elements")
        elements_header = [int(value) for value in lines[elements_start + 1].split()]
        if len(elements_header) != 4:
            raise ValueError
        block_count, declared_element_count, _, _ = elements_header
        cursor = elements_start + 2
        type_counts: dict[int, int] = {}
        element_tags: set[int] = set()
        for _ in range(block_count):
            dimension, _entity_tag, element_type, count = [int(value) for value in lines[cursor].split()]
            cursor += 1
            if dimension not in {0, 1, 2, 3} or count <= 0 or _ELEMENT_DIMENSIONS.get(element_type, dimension) != dimension:
                raise ValueError
            for _element in range(count):
                row = [int(value) for value in lines[cursor].split()]
                expected_node_count = _ELEMENT_NODE_COUNTS.get(element_type)
                if (
                    len(row) < 2
                    or (expected_node_count is not None and len(row) != expected_node_count + 1)
                    or row[0] <= 0
                    or row[0] in element_tags
                    or any(node_tag <= 0 or node_tag not in node_tags for node_tag in row[1:])
                ):
                    raise ValueError
                element_tags.add(row[0])
                cursor += 1
            type_counts[element_type] = type_counts.get(element_type, 0) + count
        elements_end = lines.index("$EndElements", cursor)
        actual_element_count = sum(type_counts.values())
        if (
            block_count <= 0
            or actual_element_count != declared_element_count
            or len(element_tags) != actual_element_count
            or elements_end != cursor
            or not any(_ELEMENT_NAMES.get(key, f"gmsh_type_{key}").startswith("tetrahedron_") for key in type_counts)
        ):
            raise ValueError
    except (ValueError, IndexError) as exc:
        raise ValueError("Gmsh MSH output has an invalid element section or no tetrahedral volume elements.") from exc

    element_types = [
        GmshElementTypeCount(
            type_id=type_id,
            name=_ELEMENT_NAMES.get(type_id, f"gmsh_type_{type_id}"),
            count=count,
        )
        for type_id, count in sorted(type_counts.items())
    ]
    return ParsedMshMetadata(
        node_count=node_count,
        element_count=actual_element_count,
        element_types=element_types,
    )


_MSH2_ELEMENT_NAMES = {
    1: ("line_2", 1, 2),
    2: ("triangle_3", 2, 3),
    3: ("quadrilateral_4", 2, 4),
    4: ("tetrahedron_4", 3, 4),
    5: ("hexahedron_8", 3, 8),
    6: ("prism_6", 3, 6),
    7: ("pyramid_5", 3, 5),
}
_EXTERNAL_FLOW_GROUPS = {
    ("inlet", 2), ("outlet", 2), ("farfield", 2), ("plate", 2), ("fluid", 3),
}


def parse_external_msh_v2_ascii(contents: str) -> ParsedExternalMshMetadata:
    """Parse the MSH 2.2 ASCII subset used for an OpenFOAM-convertible fluid mesh."""
    lines = contents.splitlines()
    try:
        mesh_format = lines.index("$MeshFormat")
        version, file_type, _ = lines[mesh_format + 1].split()
        if not version.startswith("2.2") or file_type != "0" or lines[mesh_format + 2] != "$EndMeshFormat":
            raise ValueError
        names_start = lines.index("$PhysicalNames")
        name_count = int(lines[names_start + 1])
        physical_names: dict[tuple[int, int], str] = {}
        for line in lines[names_start + 2:names_start + 2 + name_count]:
            dimension_text, tag_text, raw_name = line.split(maxsplit=2)
            name = json.loads(raw_name)
            key = (int(dimension_text), int(tag_text))
            if key in physical_names or not name:
                raise ValueError
            physical_names[key] = name
        if lines[names_start + 2 + name_count] != "$EndPhysicalNames":
            raise ValueError

        nodes_start = lines.index("$Nodes")
        node_count = int(lines[nodes_start + 1])
        node_tags: set[int] = set()
        for line in lines[nodes_start + 2:nodes_start + 2 + node_count]:
            fields = line.split()
            if len(fields) != 4 or int(fields[0]) <= 0 or int(fields[0]) in node_tags:
                raise ValueError
            if not all(math.isfinite(float(value)) for value in fields[1:]):
                raise ValueError
            node_tags.add(int(fields[0]))
        if len(node_tags) != node_count or lines[nodes_start + 2 + node_count] != "$EndNodes":
            raise ValueError

        elements_start = lines.index("$Elements")
        element_count = int(lines[elements_start + 1])
        group_counts: dict[tuple[str, int], int] = {}
        type_counts: dict[int, int] = {}
        element_tags: set[int] = set()
        for line in lines[elements_start + 2:elements_start + 2 + element_count]:
            fields = [int(value) for value in line.split()]
            if len(fields) < 4:
                raise ValueError
            element_tag, type_id, tag_count = fields[:3]
            element_spec = _MSH2_ELEMENT_NAMES.get(type_id)
            if element_spec is None or tag_count < 2 or len(fields) != 3 + tag_count + element_spec[2]:
                raise ValueError
            if element_tag <= 0 or element_tag in element_tags:
                raise ValueError
            physical_tag = fields[3]
            name = physical_names.get((element_spec[1], physical_tag))
            if name is None:
                raise ValueError
            node_refs = fields[3 + tag_count:]
            if any(tag not in node_tags for tag in node_refs):
                raise ValueError
            element_tags.add(element_tag)
            group_counts[(name, element_spec[1])] = group_counts.get((name, element_spec[1]), 0) + 1
            type_counts[type_id] = type_counts.get(type_id, 0) + 1
        if len(element_tags) != element_count or lines[elements_start + 2 + element_count] != "$EndElements":
            raise ValueError
        if not _EXTERNAL_FLOW_GROUPS.issubset(group_counts) or any(
            group_counts.get(group, 0) <= 0 for group in _EXTERNAL_FLOW_GROUPS
        ):
            raise ValueError("missing required physical group elements")
    except ValueError as exc:
        if str(exc) == "missing required physical group elements":
            raise ValueError("External-flow MSH is missing required physical group elements.") from exc
        raise ValueError("Gmsh output is not a valid MSH 2.2 ASCII fluid mesh with named physical groups.") from exc
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Gmsh output is not a valid MSH 2.2 ASCII fluid mesh with named physical groups.") from exc

    physical_groups = [
        GmshPhysicalGroupMetadata(
            dimension=dimension,
            tag=tag,
            name=name,
            element_count=group_counts.get((name, dimension), 0),
        )
        for (dimension, tag), name in sorted(physical_names.items())
    ]
    if any(group.element_count <= 0 for group in physical_groups):
        raise ValueError("External-flow MSH contains an empty named physical group.")
    element_types = [
        GmshElementTypeCount(type_id=type_id, name=_MSH2_ELEMENT_NAMES[type_id][0], count=count)
        for type_id, count in sorted(type_counts.items())
    ]
    return ParsedExternalMshMetadata(
        node_count=node_count,
        element_count=element_count,
        element_types=element_types,
        physical_groups=physical_groups,
    )


def parse_quality_statistics(output: str) -> GmshQualityIndicators:
    match = re.search(
        r"\bICN\s*=\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)",
        output,
    )
    if match is None:
        raise ValueError("Gmsh did not report ICN quality statistics for the generated volume mesh.")
    try:
        worst, average, best = (float(value) for value in match.groups())
        if not all(math.isfinite(value) for value in (worst, average, best)):
            raise ValueError
        return GmshQualityIndicators(worst=worst, average=average, best=best)
    except (ValueError, ValidationError) as exc:
        raise ValueError("Gmsh reported invalid ICN quality statistics.") from exc


def discover_gmsh_executable(configured: str | Path | None = None) -> Path:
    configured_value = configured if configured is not None else os.getenv("GMSH_CMD")
    if configured_value is not None and str(configured_value).strip():
        executable = Path(configured_value).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"Gmsh executable was not found at '{executable}'. Set GMSH_CMD to gmsh.exe.")
        return executable

    for command_name in ("gmsh.exe", "gmsh"):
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
        candidates = [root_path / "Gmsh" / "gmsh.exe"]
        candidates.extend(root_path.glob("Gmsh*/gmsh.exe"))
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

    raise FileNotFoundError(
        "Gmsh was not found on PATH or in standard Windows install locations. "
        "Install Gmsh separately and set GMSH_CMD to gmsh.exe."
    )


def register_gmsh_adapter(
    registry: ToolRegistry,
    gmsh_executable: str | Path | None = None,
    *,
    python_executable: str | Path = sys.executable,
    allowed_agents: set[str] | frozenset[str] = DEFAULT_GMSH_AGENTS,
    timeout_seconds: float = 300.0,
) -> LocalExecutableAdapter:
    gmsh = discover_gmsh_executable(gmsh_executable)
    python = Path(python_executable).expanduser().resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Python executable was not found at '{python}'.")
    package_root = Path(__file__).resolve().parents[2]
    configured_python_path = os.getenv("PYTHONPATH")
    python_path = str(package_root)
    if configured_python_path:
        python_path = python_path + os.pathsep + configured_python_path
    worker_env = {
        "AEROGUARD_GMSH_CMD": str(gmsh),
        "PYTHONPATH": python_path,
    }
    adapter = LocalExecutableAdapter(
        tool_id=GMSH_TOOL_ID,
        executable=str(python),
        allowed_agents=set(allowed_agents),
        version="gmsh-step-tet-mesh-v1",
        operations={
            GMSH_OPERATION: LocalOperationConfig(
                argv=("-m", GMSH_WORKER_MODULE, GMSH_OPERATION),
                timeout_seconds=timeout_seconds,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=500_000_000,
                environment=worker_env,
                result_prefix=GMSH_RESULT_PREFIX,
                output_model=GmshMeshMetadata,
                input_artifacts={GMSH_STEP_INPUT_KEY: GMSH_STEP_STAGED_NAME},
                required_artifacts=(GMSH_MESH_ARTIFACT_NAME,),
            ),
            GMSH_EXTERNAL_FLOW_OPERATION: LocalOperationConfig(
                argv=("-m", GMSH_WORKER_MODULE, GMSH_EXTERNAL_FLOW_OPERATION),
                timeout_seconds=timeout_seconds,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=500_000_000,
                environment=worker_env,
                result_prefix=GMSH_RESULT_PREFIX,
                output_model=GmshExternalFlowMeshMetadata,
                input_artifacts={GMSH_STEP_INPUT_KEY: GMSH_STEP_STAGED_NAME},
                required_artifacts=(GMSH_EXTERNAL_FLOW_MESH_ARTIFACT_NAME,),
            ),
            GMSH_STRUCTURAL_OPERATION: LocalOperationConfig(
                argv=("-m", GMSH_WORKER_MODULE, GMSH_STRUCTURAL_OPERATION),
                timeout_seconds=timeout_seconds,
                max_input_bytes=100_000,
                max_output_bytes=1_000_000,
                max_artifact_bytes=500_000_000,
                environment=worker_env,
                result_prefix=GMSH_RESULT_PREFIX,
                output_model=GmshStructuralMeshMetadata,
                input_artifacts={GMSH_STEP_INPUT_KEY: GMSH_STEP_STAGED_NAME},
                required_artifacts=(GMSH_STRUCTURAL_MESH_ARTIFACT_NAME,),
            ),
        },
    )
    registry.register_adapter(adapter)
    return adapter


class GmshMeshingService:
    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def mesh_step(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        step_artifact: ArtifactReference,
        parameters: GmshMeshParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> GmshMeshResult:
        if Path(step_artifact.relative_path).suffix.lower() not in {".step", ".stp"}:
            raise ValueError("Gmsh accepts a STEP geometry artifact ending in .step or .stp.")
        mesh_parameters = (
            parameters if isinstance(parameters, GmshMeshParameters)
            else GmshMeshParameters.model_validate(parameters)
        )
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=GMSH_TOOL_ID,
                operation=GMSH_OPERATION,
                requesting_agent=requesting_agent,
                inputs=mesh_parameters.model_dump(mode="json"),
                input_artifacts={GMSH_STEP_INPUT_KEY: step_artifact},
                fencing_generation=fencing_generation,
            )
        )
        metadata = GmshMeshMetadata.model_validate(execution.outputs) if execution.status == "succeeded" else None
        mesh_artifacts = (
            [artifact for artifact in execution.artifacts if Path(artifact.relative_path).name == GMSH_MESH_ARTIFACT_NAME]
            if execution.status == "succeeded" else []
        )
        if execution.status == "succeeded" and not mesh_artifacts:
            metadata = None
        return GmshMeshResult(execution=execution, metadata=metadata, artifacts=mesh_artifacts)

    async def mesh_external_flow(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        step_artifact: ArtifactReference,
        parameters: GmshExternalFlowParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> GmshExternalFlowMeshResult:
        if Path(step_artifact.relative_path).suffix.lower() not in {".step", ".stp"}:
            raise ValueError("External-flow Gmsh meshing accepts a STEP artifact ending in .step or .stp.")
        mesh_parameters = (
            parameters if isinstance(parameters, GmshExternalFlowParameters)
            else GmshExternalFlowParameters.model_validate(parameters)
        )
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=GMSH_TOOL_ID,
                operation=GMSH_EXTERNAL_FLOW_OPERATION,
                requesting_agent=requesting_agent,
                inputs=mesh_parameters.model_dump(mode="json"),
                input_artifacts={GMSH_STEP_INPUT_KEY: step_artifact},
                fencing_generation=fencing_generation,
            )
        )
        metadata = (
            GmshExternalFlowMeshMetadata.model_validate(execution.outputs)
            if execution.status == "succeeded" else None
        )
        mesh_artifacts = (
            [artifact for artifact in execution.artifacts
             if Path(artifact.relative_path).name == GMSH_EXTERNAL_FLOW_MESH_ARTIFACT_NAME]
            if execution.status == "succeeded" else []
        )
        if execution.status == "succeeded" and not mesh_artifacts:
            metadata = None
        return GmshExternalFlowMeshResult(execution=execution, metadata=metadata, artifacts=mesh_artifacts)

    async def mesh_structural_volume(
        self,
        *,
        execution_id: str,
        operation_key: str,
        requesting_agent: str,
        step_artifact: ArtifactReference,
        parameters: GmshStructuralParameters | dict[str, Any],
        fencing_generation: int = 0,
    ) -> GmshStructuralMeshResult:
        if Path(step_artifact.relative_path).suffix.lower() not in {".step", ".stp"}:
            raise ValueError("Structural Gmsh meshing accepts a STEP artifact ending in .step or .stp.")
        mesh_parameters = (parameters if isinstance(parameters, GmshStructuralParameters)
                           else GmshStructuralParameters.model_validate(parameters))
        execution = await self.runner.execute(
            ToolOperationRequest(
                execution_id=execution_id,
                operation_key=operation_key,
                tool_id=GMSH_TOOL_ID,
                operation=GMSH_STRUCTURAL_OPERATION,
                requesting_agent=requesting_agent,
                inputs=mesh_parameters.model_dump(mode="json"),
                input_artifacts={GMSH_STEP_INPUT_KEY: step_artifact},
                fencing_generation=fencing_generation,
            )
        )
        metadata = (GmshStructuralMeshMetadata.model_validate(execution.outputs)
                    if execution.status == "succeeded" else None)
        artifacts = ([artifact for artifact in execution.artifacts
                      if Path(artifact.relative_path).name == GMSH_STRUCTURAL_MESH_ARTIFACT_NAME]
                     if execution.status == "succeeded" else [])
        if execution.status == "succeeded" and not artifacts:
            metadata = None
        return GmshStructuralMeshResult(execution=execution, metadata=metadata, artifacts=artifacts)
