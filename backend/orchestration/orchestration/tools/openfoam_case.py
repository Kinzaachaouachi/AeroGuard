"""Standard-library case writer and result parser used inside the WSL distribution."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any


RESULT_PREFIX = "AEROGUARD_OPENFOAM_RESULT:"
EXPECTED_PATCHES = ("inlet", "outlet", "farfield", "plate")
RESIDUAL_PATTERN = re.compile(
    r"Solving for (p|Ux|Uy|Uz|k|omega),\s*Initial residual\s*=\s*([-+0-9.eE]+),"
    r"\s*Final residual\s*=\s*([-+0-9.eE]+)"
)
ITERATION_PATTERN = re.compile(r"^\s*Time\s*=\s*([0-9]+)\s*$", re.MULTILINE)

# OpenFOAM ASCII field file patterns
FOAM_FILE_HEADER_PATTERN = re.compile(
    r"FoamFile\s*\{",
    re.DOTALL,
)
DIMENSIONS_PATTERN = re.compile(r"dimensions\s+\[([^\]]+)\];")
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


def _number(value: float) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("OpenFOAM case settings must be finite numbers.")
    return format(value, ".15g")


def _vector(value: dict[str, float]) -> str:
    return f"({_number(value['x'])} {_number(value['y'])} {_number(value['z'])})"


def _foam_file(foam_class: str, object_name: str) -> str:
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       {foam_class};
    object      {object_name};
}}

"""


def _write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="ascii", newline="\n")


def build_case_files(case_dir: Path, parameters: dict[str, Any]) -> None:
    """Write a fixed simpleFoam/kOmegaSST case deck from validated explicit values."""
    nu = _number(parameters["kinematic_viscosity_m2_s"])
    velocity = _vector(parameters["inlet_velocity_m_s"])
    pressure = _number(parameters["outlet_pressure_m2_s2"])
    kinetic_energy = _number(parameters["inlet_turbulence_kinetic_energy_m2_s2"])
    specific_dissipation = _number(parameters["inlet_specific_dissipation_rate_s"])
    iterations = int(parameters["max_iterations"])
    tolerances = parameters["residual_tolerances"]
    tolerance_values = {name: _number(tolerances[name]) for name in ("p", "U", "k", "omega")}

    _write(case_dir / "constant" / "physicalProperties", _foam_file("dictionary", "physicalProperties") + f"""viscosityModel  constant;
nu              [0 2 -1 0 0 0 0] {nu};
""")
    _write(case_dir / "constant" / "momentumTransport", _foam_file("dictionary", "momentumTransport") + """simulationType  RAS;

RAS
{
    model           kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
""")

    _write(case_dir / "0" / "U", _foam_file("volVectorField", "U") + f"""dimensions      [0 1 -1 0 0 0 0];
internalField   uniform {velocity};
boundaryField
{{
    inlet {{ type fixedValue; value uniform {velocity}; }}
    outlet {{ type zeroGradient; }}
    farfield {{ type slip; }}
    plate {{ type noSlip; }}
}}
""")
    _write(case_dir / "0" / "p", _foam_file("volScalarField", "p") + f"""dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {pressure};
boundaryField
{{
    inlet {{ type zeroGradient; }}
    outlet {{ type fixedValue; value uniform {pressure}; }}
    farfield {{ type zeroGradient; }}
    plate {{ type zeroGradient; }}
}}
""")
    _write(case_dir / "0" / "k", _foam_file("volScalarField", "k") + f"""dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {kinetic_energy};
boundaryField
{{
    inlet {{ type fixedValue; value uniform {kinetic_energy}; }}
    outlet {{ type zeroGradient; }}
    farfield {{ type zeroGradient; }}
    plate {{ type kqRWallFunction; value uniform {kinetic_energy}; }}
}}
""")
    _write(case_dir / "0" / "omega", _foam_file("volScalarField", "omega") + f"""dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {specific_dissipation};
boundaryField
{{
    inlet {{ type fixedValue; value uniform {specific_dissipation}; }}
    outlet {{ type zeroGradient; }}
    farfield {{ type zeroGradient; }}
    plate {{ type omegaWallFunction; value uniform {specific_dissipation}; }}
}}
""")
    _write(case_dir / "0" / "nut", _foam_file("volScalarField", "nut") + """dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet { type calculated; value uniform 0; }
    outlet { type calculated; value uniform 0; }
    farfield { type calculated; value uniform 0; }
    plate { type nutkWallFunction; value uniform 0; }
}
""")

    _write(case_dir / "system" / "controlDict", _foam_file("dictionary", "controlDict") + f"""application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   1;
purgeWrite      2;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   10;
runTimeModifiable false;
""")
    _write(case_dir / "system" / "fvSchemes", _foam_file("dictionary", "fvSchemes") + """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss upwind;
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist
{
    method meshWave;
}
""")
    _write(case_dir / "system" / "fvSolution", _foam_file("dictionary", "fvSolution") + f"""solvers
{{
    p {{ solver GAMG; tolerance 1e-8; relTol 0.05; smoother GaussSeidel; }}
    U {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }}
    k {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }}
    omega {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 0;
    residualControl
    {{
        p {tolerance_values['p']};
        U {tolerance_values['U']};
        k {tolerance_values['k']};
        omega {tolerance_values['omega']};
    }}
}}
relaxationFactors
{{
    fields {{ p 0.3; }}
    equations {{ U 0.7; k 0.7; omega 0.7; }}
}}
""")


def check_patch_names(boundary_path: Path) -> None:
    contents = boundary_path.read_text(encoding="utf-8", errors="replace")
    missing = [name for name in EXPECTED_PATCHES if not re.search(rf"(?m)^\s*{name}\s*$", contents)]
    if missing:
        raise ValueError(f"Converted OpenFOAM mesh is missing patch names: {', '.join(missing)}")


def parse_solver_log(log_contents: str, tolerances: dict[str, float]) -> dict[str, Any]:
    residuals: dict[str, dict[str, float] | None] = {
        "p": None, "Ux": None, "Uy": None, "Uz": None, "k": None, "omega": None,
    }
    for field, initial_text, final_text in RESIDUAL_PATTERN.findall(log_contents):
        initial = float(initial_text)
        final = float(final_text)
        if math.isfinite(initial) and initial >= 0 and math.isfinite(final) and final >= 0:
            residuals[field] = {"initial": initial, "final": final}
        else:
            residuals[field] = None
    iteration_matches = ITERATION_PATTERN.findall(log_contents)
    iterations = max((int(value) for value in iteration_matches), default=0)
    required = {"p", "Ux", "Uy", "Uz", "k", "omega"}
    if any(residuals[field] is None for field in required):
        # No usable residual data: the solver ran but produced no parseable
        # convergence information. This is a solver failure, not merely
        # non-convergence.
        status = "solver_failed"
    else:
        limits = {
            "p": float(tolerances["p"]),
            "Ux": float(tolerances["U"]),
            "Uy": float(tolerances["U"]),
            "Uz": float(tolerances["U"]),
            "k": float(tolerances["k"]),
            "omega": float(tolerances["omega"]),
        }
        status = (
            "converged"
            if all(residuals[field]["final"] <= limits[field] for field in required)
            else "not_converged"
        )
    return {"iterations": iterations, "residuals": residuals, "convergence_status": status}


def _parse_dimensions(text: str) -> dict[str, int]:
    """Parse an OpenFOAM dimension tuple like [0 1 -1 0 0 0 0]."""
    parts = text.strip().split()
    if len(parts) != 7:
        raise ValueError(f"Expected 7 dimension values, got {len(parts)}: {parts}")
    return {
        "mass": int(parts[0]),
        "length": int(parts[1]),
        "time": int(parts[2]),
        "temperature": int(parts[3]),
        "current": int(parts[4]),
        "amount": int(parts[5]),
        "light": int(parts[6]),
    }


def _parse_vector_values(text: str) -> list[tuple[float, float, float]]:
    """Parse a list of OpenFOAM vector values like (x y z)."""
    vectors: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("*"):
            continue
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


def parse_foam_file_header(contents: str) -> dict[str, str]:
    """Parse the FoamFile header from an OpenFOAM field file."""
    match = FOAM_FILE_HEADER_PATTERN.search(contents)
    if match is None:
        raise ValueError("OpenFOAM field file is missing a valid FoamFile header.")
    version_match = re.search(r"version\s+([^\s;]+);", contents)
    format_match = re.search(r"format\s+([^\s;]+);", contents)
    class_match = re.search(r"class\s+([^\s;]+);", contents)
    location_match = re.search(r"location\s+([^\s;]+);", contents)
    object_match = re.search(r"object\s+([^\s;]+);", contents)

    def _strip_quotes(s: str | None) -> str | None:
        if s is None:
            return None
        s = s.strip()
        if s.startswith('"') and s.endswith('"'):
            s = s[1:-1]
        return s

    return {
        "version": _strip_quotes(version_match.group(1)) if version_match else "unknown",
        "format": _strip_quotes(format_match.group(1)) if format_match else "unknown",
        "class": _strip_quotes(class_match.group(1)) if class_match else "unknown",
        "location": _strip_quotes(location_match.group(1)) if location_match else "unknown",
        "object": _strip_quotes(object_match.group(1)) if object_match else "unknown",
    }


def parse_foam_dimensions(contents: str) -> dict[str, int]:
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


def parse_foam_boundary_fields(contents: str) -> dict[str, dict[str, Any]]:
    """Parse the boundaryField section of an OpenFOAM field file."""
    bf_start = contents.find("boundaryField")
    if bf_start < 0:
        return {}
    brace_start = contents.find("{", bf_start)
    if brace_start < 0:
        return {}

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
    patches: dict[str, dict[str, Any]] = {}

    for match in BOUNDARY_FIELD_PATCH_PATTERN.finditer(boundary_text):
        patch_name = match.group("patch_name")
        patch_body = match.group("patch_body")

        type_match = re.search(r"type\s+([^\s;]+);", patch_body)
        patch_type = type_match.group(1) if type_match else "unknown"

        nfaces_match = re.search(r"nFaces\s+(\d+);", patch_body)
        num_faces = int(nfaces_match.group(1)) if nfaces_match else 0

        values: list[float] | None = None
        uniform_match = BOUNDARY_VALUE_UNIFORM_PATTERN.search(patch_body)
        if uniform_match:
            values_text = uniform_match.group("values").strip()
            # Multiple space-separated components indicate a vector value
            if len(values_text.split()) > 1:
                vectors = _parse_vector_values(values_text)
                if vectors:
                    values = [
                        math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
                        for v in vectors
                    ]
            else:
                values = [float(values_text)]
        else:
            scalar_match = BOUNDARY_VALUE_SCALAR_PATTERN.search(patch_body)
            if scalar_match:
                values = [float(scalar_match.group("value"))]

        patches[patch_name] = {
            "patch_name": patch_name,
            "type": patch_type,
            "num_faces": num_faces,
            "values": values,
        }

    return patches


def compute_vector_statistics(
    values: list[tuple[float, float, float]],
) -> dict[str, float]:
    """Compute magnitude statistics for a vector field.

    Returns dict with min_magnitude, max_magnitude, mean_magnitude, rms_magnitude.
    """
    if not values:
        raise ValueError("Cannot compute statistics for an empty vector field.")
    magnitudes = [math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) for v in values]
    return {
        "min_magnitude": min(magnitudes),
        "max_magnitude": max(magnitudes),
        "mean_magnitude": sum(magnitudes) / len(magnitudes),
        "rms_magnitude": math.sqrt(sum(m ** 2 for m in magnitudes) / len(magnitudes)),
    }


def compute_scalar_statistics(values: list[float]) -> dict[str, float]:
    """Compute statistics for a scalar field.

    Returns dict with min_value, max_value, mean_value.
    """
    if not values:
        raise ValueError("Cannot compute statistics for an empty scalar field.")
    return {
        "min_value": min(values),
        "max_value": max(values),
        "mean_value": sum(values) / len(values),
    }


def extract_field_statistics_from_contents(
    field_contents: str,
    field_name: str,
    time_directory: str,
    source_file: str,
) -> dict[str, Any]:
    """Parse an OpenFOAM field file and compute statistics."""
    header = parse_foam_file_header(field_contents)
    dimensions = parse_foam_dimensions(field_contents)

    if header["class"] == "volVectorField":
        count, values = parse_foam_internal_field(
            field_contents, header["class"]
        )
        vectors = values  # type: ignore[assignment]
        stats = compute_vector_statistics(vectors)
        return {
            "field_name": field_name,
            "dimensions": dimensions,
            "time_directory": time_directory,
            "source_file": source_file,
            "num_values": count,
            "min_magnitude": stats["min_magnitude"],
            "max_magnitude": stats["max_magnitude"],
            "mean_magnitude": stats["mean_magnitude"],
            "rms_magnitude": stats["rms_magnitude"],
            "extraction_status": "succeeded",
            "extraction_error": None,
        }
    elif header["class"] == "volScalarField":
        count, values = parse_foam_internal_field(
            field_contents, header["class"]
        )
        scalars = values  # type: ignore[assignment]
        stats = compute_scalar_statistics(scalars)
        return {
            "field_name": field_name,
            "dimensions": dimensions,
            "time_directory": time_directory,
            "source_file": source_file,
            "num_values": count,
            "min_value": stats["min_value"],
            "max_value": stats["max_value"],
            "mean_value": stats["mean_value"],
            "extraction_status": "succeeded",
            "extraction_error": None,
        }
    else:
        return {
            "field_name": field_name,
            "dimensions": dimensions,
            "time_directory": time_directory,
            "source_file": source_file,
            "num_values": 0,
            "extraction_status": "unsupported_field_class",
            "extraction_error": f"Unsupported field class: {header['class']}",
        }


def extract_field_statistics_from_file(
    field_path: Path,
    field_name: str,
    time_directory: str,
) -> dict[str, Any]:
    """Read an OpenFOAM field file from disk and compute statistics."""
    contents = field_path.read_text(encoding="utf-8", errors="replace")
    return extract_field_statistics_from_contents(
        field_contents=contents,
        field_name=field_name,
        time_directory=time_directory,
        source_file=str(field_path),
    )


def finalize_result(case_dir: Path, request_path: Path, foam_version: str) -> dict[str, Any]:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    parameters = request["case_parameters"]
    log_contents = (case_dir / "simpleFoam.log").read_text(encoding="utf-8", errors="replace")
    diagnostics = parse_solver_log(log_contents, parameters["residual_tolerances"])
    time_directories = [
        path for path in case_dir.iterdir()
        if path.is_dir() and path.name.replace(".", "", 1).isdigit() and float(path.name) > 0
    ]
    if not time_directories:
        raise ValueError("simpleFoam completed without writing a result time directory.")
    latest = max(time_directories, key=lambda path: float(path.name))
    required_fields = ("U", "p", "k", "omega")
    available_fields = [name for name in required_fields if (latest / name).is_file()]
    if set(available_fields) != set(required_fields):
        raise ValueError("simpleFoam result time is missing one or more required flow fields.")
    groups = request["mesh_provenance"]["physical_groups"]
    return {
        "openfoam_version": foam_version,
        "solver": "simpleFoam",
        "mesh_converter": "gmshToFoam",
        "mesh_scale_m_per_input_unit": 0.001,
        "mesh_input_sha256": request["mesh_provenance"]["mesh_input_sha256"],
        "source_step_sha256": request["mesh_provenance"]["source_step_sha256"],
        "mesh_format": request["mesh_provenance"]["mesh_format"],
        "mesh_physical_groups": groups,
        "settings": parameters,
        "mesh_validation_status": "checkMesh_passed",
        "iterations": diagnostics["iterations"],
        "residuals": diagnostics["residuals"],
        "residual_tolerances": parameters["residual_tolerances"],
        "convergence_status": diagnostics["convergence_status"],
        "flow_fields_available": available_fields,
        "physical_validity": "not_assessed",
    }


def main() -> int:
    try:
        command = sys.argv[1]
        if command == "build":
            case_dir = Path(sys.argv[2]).resolve()
            request_path = Path(sys.argv[3]).resolve()
            request = json.loads(request_path.read_text(encoding="utf-8"))
            build_case_files(case_dir, request["case_parameters"])
        elif command == "check-patches":
            check_patch_names(Path(sys.argv[2]))
        elif command == "finalize":
            result = finalize_result(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
            print(RESULT_PREFIX + json.dumps(result, separators=(",", ":")))
        else:
            raise ValueError(f"Unsupported case helper command {command!r}.")
        return 0
    except Exception as exc:
        print(f"OpenFOAM case preparation or result validation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
