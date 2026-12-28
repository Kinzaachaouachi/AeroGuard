"""OpenFOAM field file parsing and engineering quantity extraction.

Parses ASCII OpenFOAM volVectorField and volScalarField files from solver
time directories, computes field statistics, and prepares aerodynamic
quantities for integration into the orchestration result state.

All parsing is read-only: original solver output files are never modified.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator


class FoamFieldHeader(BaseModel):
    """Parsed FoamFile header from an OpenFOAM field file."""

    model_config = ConfigDict(extra="forbid")

    version: str
    format: str
    class_name: str
    location: str
    object: str


class FoamFieldDimensions(BaseModel):
    """OpenFOAM dimension tuple [mass length time temperature current amount light]."""

    model_config = ConfigDict(extra="forbid")

    mass: int
    length: int
    time: int
    temperature: int
    current: int
    amount: int
    light: int

    def is_dimensionless(self) -> bool:
        return all(
            getattr(self, name) == 0
            for name in (
                "mass", "length", "time", "temperature", "current", "amount", "light",
            )
        )

    def is_kinematic_pressure(self) -> bool:
        """Dimensions [0 2 -2 0 0 0 0] = m^2/s^2 = kinematic pressure (p/rho)."""
        return (
            self.mass == 0
            and self.length == 2
            and self.time == -2
            and self.temperature == 0
            and self.current == 0
            and self.amount == 0
            and self.light == 0
        )

    def is_velocity(self) -> bool:
        """Dimensions [0 1 -1 0 0 0 0] = m/s."""
        return (
            self.mass == 0
            and self.length == 1
            and self.time == -1
            and self.temperature == 0
            and self.current == 0
            and self.amount == 0
            and self.light == 0
        )


class FoamVectorFieldStatistics(BaseModel):
    """Statistics for a vector field (e.g., velocity U)."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    dimensions: FoamFieldDimensions
    time_directory: str
    source_file: str
    num_values: int
    min_magnitude: FiniteFloat
    max_magnitude: FiniteFloat
    mean_magnitude: FiniteFloat
    rms_magnitude: FiniteFloat | None = None
    extraction_status: str = "succeeded"
    extraction_error: str | None = None


class FoamScalarFieldStatistics(BaseModel):
    """Statistics for a scalar field (e.g., pressure p)."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    dimensions: FoamFieldDimensions
    time_directory: str
    source_file: str
    num_values: int
    min_value: FiniteFloat
    max_value: FiniteFloat
    mean_value: FiniteFloat
    extraction_status: str = "succeeded"
    extraction_error: str | None = None


class FoamBoundaryFieldPatch(BaseModel):
    """Boundary field values for one patch."""

    model_config = ConfigDict(extra="forbid")

    patch_name: str
    type: str
    num_faces: int
    values: list[float] | None = None  # None if no explicit values (e.g., zeroGradient)


class OpenFoamFieldExtractionResult(BaseModel):
    """Complete field extraction result from one OpenFOAM time directory."""

    model_config = ConfigDict(extra="forbid")

    time_directory: str
    case_directory: str
    velocity_statistics: FoamVectorFieldStatistics | None = None
    pressure_statistics: FoamScalarFieldStatistics | None = None
    boundary_fields: dict[str, FoamBoundaryFieldPatch] = Field(default_factory=dict)
    extraction_status: str = "succeeded"
    extraction_error: str | None = None


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


FOAM_FILE_HEADER_PATTERN = re.compile(
    r"FoamFile\s*\{\s*"
    r"version\s+([^\s;]+);\s*"
    r"format\s+([^\s;]+);\s*"
    r"class\s+([^\s;]+);\s*"
    r"location\s+([^\s;]+);\s*"
    r"object\s+([^\s;]+);\s*"
    r"\}",
    re.DOTALL,
)

DIMENSIONS_PATTERN = re.compile(
    r"dimensions\s+\[([^\]]+)\];"
)

INTERNAL_FIELD_PATTERN = re.compile(
    r"internalField\s+(?:nonuniform\s+)?(?:List<(?P<type>[^>]+)>|\w+)\s+"
    r"(?P<count>\d+)\s*\((?P<values>.*?)\)\s*;",
    re.DOTALL,
)

BOUNDARY_FIELD_PATCH_PATTERN = re.compile(
    r"(?P<patch_name>[^\s{]+)\s*\{"
    r"(?P<patch_body>.*?)"
    r"\}",
    re.DOTALL,
)

BOUNDARY_VALUE_UNIFORM_PATTERN = re.compile(
    r"value\s+(?:uniform\s+)?\((?P<values>[^)]+)\);"
)

BOUNDARY_VALUE_SCALAR_PATTERN = re.compile(
    r"value\s+(?:uniform\s+)?(?P<value>[-+0-9.eE]+);"
)


def _parse_dimensions(text: str) -> FoamFieldDimensions:
    """Parse an OpenFOAM dimension tuple like [0 1 -1 0 0 0 0]."""
    parts = text.strip().split()
    if len(parts) != 7:
        raise ValueError(f"Expected 7 dimension values, got {len(parts)}: {parts}")
    return FoamFieldDimensions(
        mass=int(parts[0]),
        length=int(parts[1]),
        time=int(parts[2]),
        temperature=int(parts[3]),
        current=int(parts[4]),
        amount=int(parts[5]),
        light=int(parts[6]),
    )


def _parse_vector_values(text: str) -> list[tuple[float, float, float]]:
    """Parse a list of OpenFOAM vector values like (x y z)."""
    vectors: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("*"):
            continue
        # Remove surrounding parentheses
        line = line.strip("()").strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"Expected 3 vector components, got {len(parts)}: {line}")
        vectors.append((float(parts[0]), float(parts[1]), float(parts[2])))
    return vectors


def _parse_scalar_values(text: str) -> list[float]:
    """Parse a list of OpenFOAM scalar values."""
    values: list[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("*"):
            continue
        values.append(float(line))
    return values


def parse_foam_file_header(contents: str) -> FoamFieldHeader:
    """Parse the FoamFile header from an OpenFOAM field file."""
    match = FOAM_FILE_HEADER_PATTERN.search(contents)
    if match is None:
        raise ValueError("OpenFOAM field file is missing a valid FoamFile header.")
    return FoamFieldHeader(
        version=match.group(1),
        format=match.group(2),
        class_name=match.group(3),
        location=match.group(4),
        object=match.group(5),
    )


def parse_foam_dimensions(contents: str) -> FoamFieldDimensions:
    """Parse the dimensions line from an OpenFOAM field file."""
    match = DIMENSIONS_PATTERN.search(contents)
    if match is None:
        raise ValueError("OpenFOAM field file is missing a dimensions line.")
    return _parse_dimensions(match.group(1))


def parse_foam_internal_field(
    contents: str, field_class: str
) -> tuple[int, list[Any]]:
    """Parse the internalField section of an OpenFOAM field file.

    Returns (num_values, values) where values is a list of tuples (for vector
    fields) or floats (for scalar fields).
    """
    match = INTERNAL_FIELD_PATTERN.search(contents)
    if match is None:
        raise ValueError("OpenFOAM field file is missing an internalField section.")
    count = int(match.group("count"))
    values_text = match.group("values")

    is_vector = field_class == "volVectorField"
    if is_vector:
        vectors = _parse_vector_values(values_text)
        if len(vectors) != count:
            raise ValueError(
                f"Declared {count} vector values but parsed {len(vectors)}."
            )
        return count, vectors
    else:
        scalars = _parse_scalar_values(values_text)
        if len(scalars) != count:
            raise ValueError(
                f"Declared {count} scalar values but parsed {len(scalars)}."
            )
        return count, scalars


def parse_foam_boundary_fields(contents: str) -> dict[str, FoamBoundaryFieldPatch]:
    """Parse the boundaryField section of an OpenFOAM field file."""
    # Find the boundaryField block
    bf_start = contents.find("boundaryField")
    if bf_start < 0:
        return {}
    brace_start = contents.find("{", bf_start)
    if brace_start < 0:
        return {}

    # Find matching closing brace
    depth = 0
    brace_end = -1
    for i in range(brace_start, len(contents)):
        if contents[i] == "{":
            depth += 1
        elif contents[i] == "}":
            depth -= 1
            if depth == 0:
                brace_end = i
                break
    if brace_end < 0:
        return {}

    boundary_text = contents[brace_start + 1 : brace_end]
    patches: dict[str, FoamBoundaryFieldPatch] = {}

    for match in BOUNDARY_FIELD_PATCH_PATTERN.finditer(boundary_text):
        patch_name = match.group("patch_name")
        patch_body = match.group("patch_body")

        # Extract type
        type_match = re.search(r"type\s+([^\s;]+);", patch_body)
        patch_type = type_match.group(1) if type_match else "unknown"

        # Extract number of faces (from nFaces if present)
        nfaces_match = re.search(r"nFaces\s+(\d+);", patch_body)
        num_faces = int(nfaces_match.group(1)) if nfaces_match else 0

        # Extract values
        values: list[float] | None = None
        uniform_match = BOUNDARY_VALUE_UNIFORM_PATTERN.search(patch_body)
        if uniform_match:
            values_text = uniform_match.group("values")
            if is_vector := patch_type in {
                "fixedValue",
                "noSlip",
                "movingWallVelocity",
            }:
                # Could be vector or scalar uniform
                if "(" in values_text:
                    vectors = _parse_vector_values(values_text)
                    if vectors:
                        values = [vectors[0][0]]  # Take magnitude as representative
                else:
                    values = [float(values_text)]
        else:
            scalar_match = BOUNDARY_VALUE_SCALAR_PATTERN.search(patch_body)
            if scalar_match:
                values = [float(scalar_match.group("value"))]

        patches[patch_name] = FoamBoundaryFieldPatch(
            patch_name=patch_name,
            type=patch_type,
            num_faces=num_faces,
            values=values,
        )

    return patches


def compute_vector_statistics(
    values: list[tuple[float, float, float]],
) -> tuple[float, float, float, float | None]:
    """Compute magnitude statistics for a vector field.

    Returns (min_magnitude, max_magnitude, mean_magnitude, rms_magnitude).
    """
    if not values:
        raise ValueError("Cannot compute statistics for an empty vector field.")
    magnitudes = [
        math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) for v in values
    ]
    min_mag = min(magnitudes)
    max_mag = max(magnitudes)
    mean_mag = sum(magnitudes) / len(magnitudes)
    rms_mag = math.sqrt(sum(m ** 2 for m in magnitudes) / len(magnitudes))
    return min_mag, max_mag, mean_mag, rms_mag


def compute_scalar_statistics(values: list[float]) -> tuple[float, float, float]:
    """Compute statistics for a scalar field.

    Returns (min_value, max_value, mean_value).
    """
    if not values:
        raise ValueError("Cannot compute statistics for an empty scalar field.")
    return min(values), max(values), sum(values) / len(values)


def extract_field_statistics(
    field_contents: str,
    field_name: str,
    time_directory: str,
    source_file: str,
) -> FoamVectorFieldStatistics | FoamScalarFieldStatistics:
    """Parse an OpenFOAM field file and compute statistics."""
    header = parse_foam_file_header(field_contents)
    dimensions = parse_foam_dimensions(field_contents)

    if header.class_name == "volVectorField":
        count, values = parse_foam_internal_field(
            field_contents, header.class_name
        )
        vectors = values  # type: ignore[assignment]
        min_mag, max_mag, mean_mag, rms_mag = compute_vector_statistics(vectors)
        return FoamVectorFieldStatistics(
            field_name=field_name,
            dimensions=dimensions,
            time_directory=time_directory,
            source_file=source_file,
            num_values=count,
            min_magnitude=min_mag,
            max_magnitude=max_mag,
            mean_magnitude=mean_mag,
            rms_magnitude=rms_mag,
        )
    elif header.class_name == "volScalarField":
        count, values = parse_foam_internal_field(
            field_contents, header.class_name
        )
        scalars = values  # type: ignore[assignment]
        min_val, max_val, mean_val = compute_scalar_statistics(scalars)
        return FoamScalarFieldStatistics(
            field_name=field_name,
            dimensions=dimensions,
            time_directory=time_directory,
            source_file=source_file,
            num_values=count,
            min_value=min_val,
            max_value=max_val,
            mean_value=mean_val,
        )
    else:
        raise ValueError(
            f"Unsupported OpenFOAM field class: {header.class_name}. "
            f"Only volVectorField and volScalarField are supported."
        )


def read_artifact_file(
    artifact_root: Path, relative_path: str
) -> str:
    """Read an artifact file from the ToolRunner artifact root.

    The artifact root contains subdirectories named by operation_id and
    attempt_id, matching the relative_path stored in ArtifactReference.
    """
    file_path = artifact_root / relative_path
    if not file_path.is_file():
        raise FileNotFoundError(f"Artifact file not found: {file_path}")
    return file_path.read_text(encoding="utf-8", errors="replace")
