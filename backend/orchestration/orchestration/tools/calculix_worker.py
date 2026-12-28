"""Fixed CalculiX worker: validates a structural MSH 2.2 mesh and runs CCX."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RESULT_PREFIX = "AEROGUARD_CALCULIX_RESULT:"
SUPPORTED_TYPES = {2: 3, 4: 4}  # Gmsh triangle_3 and tetrahedron_4; structural C3D4 only.


@dataclass(frozen=True)
class PhysicalGroup:
    dimension: int
    tag: int
    name: str
    element_ids: frozenset[int]
    node_ids: frozenset[int]


@dataclass(frozen=True)
class StructuralMesh:
    nodes: dict[int, tuple[float, float, float]]
    surface_elements: dict[int, tuple[int, ...]]
    volume_elements: dict[int, tuple[int, ...]]
    physical_groups: dict[str, PhysicalGroup]


def _section(lines: list[str], name: str) -> list[str]:
    start_marker, end_marker = f"${name}", f"$End{name}"
    try:
        start = lines.index(start_marker)
        end = lines.index(end_marker, start + 1)
    except ValueError as exc:
        raise ValueError(f"Structural mesh is missing the {name} section.") from exc
    if end <= start + 1:
        raise ValueError(f"Structural mesh has an empty {name} section.")
    return lines[start + 1:end]


def parse_structural_msh22(contents: str) -> StructuralMesh:
    """Parse strict ASCII MSH 2.2, preserving node and element labels."""
    lines = contents.splitlines()
    fmt = _section(lines, "MeshFormat")
    try:
        version, binary, data_size = fmt[0].split()
        if not version.startswith("2.2") or binary != "0" or data_size != "8" or len(fmt) != 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Structural input must be Gmsh MSH 2.2 ASCII with 8-byte floating point values.") from exc

    physical_names: dict[tuple[int, int], str] = {}
    try:
        physical_rows = _section(lines, "PhysicalNames")
        count = int(physical_rows[0])
        if count <= 0 or len(physical_rows) != count + 1:
            raise ValueError
        for row in physical_rows[1:]:
            values = shlex.split(row)
            if len(values) != 3:
                raise ValueError
            dim, tag = int(values[0]), int(values[1])
            name = values[2]
            if dim not in {2, 3} or tag <= 0 or not name or (dim, tag) in physical_names:
                raise ValueError
            physical_names[(dim, tag)] = name
    except (ValueError, IndexError) as exc:
        raise ValueError("Structural mesh has invalid or duplicate physical group names.") from exc
    if len(set(physical_names.values())) != len(physical_names):
        raise ValueError("Structural mesh physical group names must be unique.")
    required = {"support": 2, "load": 2, "structure": 3}
    if any(not any(group_dim == dim and name == group_name
                   for (group_dim, _tag), name in physical_names.items())
           for group_name, dim in required.items()):
        raise ValueError("Structural mesh requires named physical groups support, load, and structure.")

    nodes: dict[int, tuple[float, float, float]] = {}
    try:
        node_rows = _section(lines, "Nodes")
        count = int(node_rows[0])
        if count <= 0 or len(node_rows) != count + 1:
            raise ValueError
        for row in node_rows[1:]:
            values = row.split()
            if len(values) != 4:
                raise ValueError
            node_id = int(values[0])
            coordinates = tuple(float(value.replace("D", "E").replace("d", "e")) for value in values[1:])
            if node_id <= 0 or node_id in nodes or not all(math.isfinite(value) for value in coordinates):
                raise ValueError
            nodes[node_id] = coordinates  # type: ignore[assignment]
    except (ValueError, IndexError) as exc:
        raise ValueError("Structural mesh node section is malformed or contains duplicate/non-finite nodes.") from exc

    raw_elements: list[tuple[int, int, int, tuple[int, ...]]] = []
    try:
        element_rows = _section(lines, "Elements")
        count = int(element_rows[0])
        if count <= 0 or len(element_rows) != count + 1:
            raise ValueError
        seen_ids: set[int] = set()
        for row in element_rows[1:]:
            values = [int(value) for value in row.split()]
            if len(values) < 3:
                raise ValueError
            element_id, element_type, tag_count = values[:3]
            if element_id <= 0 or element_id in seen_ids or tag_count < 1 or len(values) < 3 + tag_count:
                raise ValueError
            if element_type not in SUPPORTED_TYPES:
                raise ValueError(f"Unsupported Gmsh element type {element_type}; this adapter supports only linear triangles and tetrahedra.")
            node_ids = tuple(values[3 + tag_count:])
            if (len(node_ids) != SUPPORTED_TYPES[element_type] or len(set(node_ids)) != len(node_ids)
                    or any(node_id not in nodes for node_id in node_ids)):
                raise ValueError("Structural mesh element has an invalid node count or references an unknown node.")
            physical_tag = values[3]
            dimension = 2 if element_type == 2 else 3
            if (dimension, physical_tag) not in physical_names:
                raise ValueError("Structural mesh element references an unnamed or dimension-mismatched physical group.")
            seen_ids.add(element_id)
            raw_elements.append((element_id, element_type, physical_tag, node_ids))
    except (ValueError, IndexError) as exc:
        if str(exc).startswith("Unsupported Gmsh") or "unknown node" in str(exc):
            raise
        raise ValueError("Structural mesh element section is malformed or has invalid node/group references.") from exc

    group_elements: dict[tuple[int, int], set[int]] = {key: set() for key in physical_names}
    group_nodes: dict[tuple[int, int], set[int]] = {key: set() for key in physical_names}
    surfaces: dict[int, tuple[int, ...]] = {}
    volumes: dict[int, tuple[int, ...]] = {}
    for element_id, element_type, physical_tag, node_ids in raw_elements:
        dimension = 2 if element_type == 2 else 3
        key = (dimension, physical_tag)
        group_elements[key].add(element_id)
        group_nodes[key].update(node_ids)
        (surfaces if dimension == 2 else volumes)[element_id] = node_ids

    groups = {
        name: PhysicalGroup(dim, tag, name, frozenset(group_elements[(dim, tag)]), frozenset(group_nodes[(dim, tag)]))
        for (dim, tag), name in physical_names.items()
    }
    for name in required:
        if not groups[name].element_ids:
            raise ValueError(f"Structural mesh physical group '{name}' is empty.")
    if not volumes:
        raise ValueError("Structural mesh contains no supported 3D tetrahedral elements.")
    if set(groups["structure"].element_ids) != set(volumes):
        raise ValueError("The named structure physical group must contain every structural volume element.")

    volume_connectivities: set[tuple[int, ...]] = set()
    for element_nodes in volumes.values():
        canonical = tuple(sorted(element_nodes))
        if canonical in volume_connectivities:
            raise ValueError("Structural volume mesh contains duplicate tetrahedral elements.")
        volume_connectivities.add(canonical)
        p1, p2, p3, p4 = (nodes[node_id] for node_id in element_nodes)
        a = tuple(p2[index] - p1[index] for index in range(3))
        b = tuple(p3[index] - p1[index] for index in range(3))
        c = tuple(p4[index] - p1[index] for index in range(3))
        determinant = (a[0] * (b[1] * c[2] - b[2] * c[1])
                       - a[1] * (b[0] * c[2] - b[2] * c[0])
                       + a[2] * (b[0] * c[1] - b[1] * c[0]))
        if not math.isfinite(determinant) or determinant == 0:
            raise ValueError("Structural volume mesh contains a degenerate tetrahedral element.")
        if determinant < 0:
            raise ValueError("Structural volume mesh contains an inverted tetrahedron with invalid node orientation.")

    for name in ("support", "load"):
        facet_keys = [tuple(sorted(surfaces[element_id])) for element_id in groups[name].element_ids]
        if len(set(facet_keys)) != len(facet_keys):
            raise ValueError(f"Structural surface group '{name}' contains duplicate facets.")

    volume_face_counts: dict[tuple[int, ...], int] = {}
    for nodes_in_element in volumes.values():
        for face in itertools.combinations(nodes_in_element, 3):
            key = tuple(sorted(face))
            volume_face_counts[key] = volume_face_counts.get(key, 0) + 1
            if volume_face_counts[key] > 2:
                raise ValueError("Structural mesh has a non-manifold tetrahedron face shared by more than two elements.")
    for name in ("support", "load"):
        for face_nodes in (surfaces[element_id] for element_id in groups[name].element_ids):
            adjacent_volume_count = volume_face_counts.get(tuple(sorted(face_nodes)), 0)
            if adjacent_volume_count == 0:
                raise ValueError(f"Surface group '{name}' contains a triangle that is not a face of the structural volume mesh.")
            if adjacent_volume_count != 1:
                raise ValueError(f"Surface group '{name}' contains an interior face; support and load groups must be exterior boundary faces.")

    return StructuralMesh(nodes, surfaces, volumes, groups)


def _number(value: float) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("CalculiX deck values must be finite numbers.")
    return format(value, ".12g")


def build_input_deck(mesh_contents: str, parameters: Any) -> str:
    mesh = parse_structural_msh22(mesh_contents)
    values = parameters.model_dump(mode="json") if hasattr(parameters, "model_dump") else parameters
    for boundary in values["constraints"]:
        group = mesh.physical_groups.get(boundary["group"])
        if group is None or group.dimension != 2 or not group.node_ids:
            raise ValueError(f"Displacement constraint references missing or non-surface physical group '{boundary['group']}'.")
    for load in values["loads"]:
        group = mesh.physical_groups.get(load["group"])
        if group is None or group.dimension != 2 or not group.element_ids:
            raise ValueError(f"Load references missing or non-surface physical group '{load['group']}'.")
    coordinate_scale = 0.001 if values["mesh_length_unit"] == "mm" else 1.0
    lines = ["*HEADING", "AeroGuard linear static structural analysis", "*NODE"]
    for node_id, coordinates in sorted(mesh.nodes.items()):
        coords_m = [_number(component * coordinate_scale) for component in coordinates]
        lines.append(f"{node_id}, {coords_m[0]}, {coords_m[1]}, {coords_m[2]}")
    lines.extend(("*ELEMENT, TYPE=C3D4, ELSET=EALL",))
    for element_id, node_ids in sorted(mesh.volume_elements.items()):
        lines.append(f"{element_id}, " + ", ".join(str(node_id) for node_id in node_ids))
    lines.extend(("*NSET, NSET=NALL",))
    node_ids = sorted(mesh.nodes)
    lines.extend(", ".join(str(value) for value in node_ids[index:index + 16]) for index in range(0, len(node_ids), 16))
    support_ids = sorted(mesh.physical_groups["support"].node_ids)
    lines.extend(("*NSET, NSET=SUPPORT",))
    lines.extend(", ".join(str(value) for value in support_ids[index:index + 16])
                 for index in range(0, len(support_ids), 16))
    lines.extend(("*MATERIAL, NAME=MAT1", "*ELASTIC", f"{_number(values['youngs_modulus_pa'])}, {_number(values['poissons_ratio'])}",
                  "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1", ",", "*STEP", "*STATIC", "1., 1.", "*BOUNDARY"))

    constraints: dict[tuple[int, int], float] = {}
    for boundary in values["constraints"]:
        for node_id in mesh.physical_groups[boundary["group"]].node_ids:
            key = (node_id, boundary["dof"])
            value = boundary["value_m"]
            if key in constraints and not math.isclose(constraints[key], value, rel_tol=0, abs_tol=1e-15):
                raise ValueError("Conflicting displacement boundary conditions target the same node and degree of freedom.")
            constraints[key] = value
    lines.extend(f"{node_id}, {dof}, {dof}, {_number(value)}" for (node_id, dof), value in sorted(constraints.items()))

    nodal_forces: dict[tuple[int, int], float] = {}
    for load in values["loads"]:
        group = mesh.physical_groups[load["group"]]
        weights = {node_id: 0.0 for node_id in group.node_ids}
        for element_id in group.element_ids:
            n1, n2, n3 = mesh.surface_elements[element_id]
            p1, p2, p3 = (mesh.nodes[node] for node in (n1, n2, n3))
            a = tuple(p2[i] - p1[i] for i in range(3))
            b = tuple(p3[i] - p1[i] for i in range(3))
            cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            area = 0.5 * math.sqrt(sum(component * component for component in cross))
            if not math.isfinite(area) or area <= 0:
                raise ValueError("Loaded surface contains a degenerate triangle.")
            for node_id in (n1, n2, n3):
                weights[node_id] += area / 3.0
        total_weight = sum(weights.values())
        if total_weight <= 0:
            raise ValueError("Loaded surface has no positive area.")
        for node_id, weight in weights.items():
            for dof, axis in enumerate(("x", "y", "z"), start=1):
                key = (node_id, dof)
                nodal_forces[key] = nodal_forces.get(key, 0.0) + load["force_n"][axis] * weight / total_weight
    lines.append("*CLOAD")
    lines.extend(f"{node_id}, {dof}, {_number(value)}" for (node_id, dof), value in sorted(nodal_forces.items()) if value != 0)
    lines.extend(("*NODE PRINT, NSET=NALL", "U", "*NODE PRINT, NSET=SUPPORT", "RF",
                  "*EL PRINT, ELSET=EALL", "S", "*NODE FILE, NSET=NALL", "U", "*EL FILE, ELSET=EALL", "S", "*END STEP", ""))
    return "\n".join(lines)


def _numeric_values(line: str) -> list[float] | None:
    fields = line.split()
    try:
        values = [float(field.replace("D", "E").replace("d", "e")) for field in fields]
    except ValueError:
        return None
    return values if all(math.isfinite(value) for value in values) else None


@dataclass(frozen=True)
class ParsedResults:
    solver_version: str | None
    node_count: int
    element_count: int
    element_types: dict[str, int]
    maximum_displacement_m: float
    representative_displacement: dict[str, float | int]
    maximum_von_mises_stress_pa: float | None
    reaction_force_n: dict[str, float] | None
    solver_warnings: list[str]
    solver_errors: list[str]


def parse_calculix_results(
    dat_contents: str,
    log_contents: str,
    *,
    node_ids: set[int],
    element_ids: set[int],
) -> ParsedResults:
    if "job finished" not in log_contents.lower():
        raise ValueError("CalculiX output lacks the 'Job finished' completion marker.")
    mode: str | None = None
    displacements: dict[int, tuple[float, float, float]] = {}
    reactions: dict[int, tuple[float, float, float]] = {}
    mises_values: list[float] = []
    stress_element_ids: set[int] = set()
    for line in dat_contents.splitlines():
        lower = line.lower()
        if "displacements (vx,vy,vz)" in lower:
            mode = "displacements"
            continue
        if "forces (fx,fy,fz)" in lower:
            mode = "reactions"
            continue
        if "stresses (elem, integ.pnt." in lower:
            mode = "stresses"
            continue
        if not line.strip():
            continue
        values = _numeric_values(line)
        if values is None:
            continue
        if mode in {"displacements", "reactions"} and len(values) == 4 and values[0].is_integer() and values[0] > 0:
            target = displacements if mode == "displacements" else reactions
            identifier = int(values[0])
            if identifier in target:
                raise ValueError(f"CalculiX output repeats {mode} record {identifier}.")
            target[identifier] = (values[1], values[2], values[3])
        elif mode == "stresses" and len(values) == 8 and values[0].is_integer() and values[1].is_integer():
            element_id = int(values[0])
            if element_id not in element_ids:
                raise ValueError(f"CalculiX stress output references unknown element ID {element_id}.")
            stress_element_ids.add(element_id)
            sxx, syy, szz, sxy, sxz, syz = values[2:]
            mises = math.sqrt(max(0.0, 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                                      + 3.0 * (sxy * sxy + sxz * sxz + syz * syz)))
            if math.isfinite(mises):
                mises_values.append(mises)
    if set(displacements) != node_ids:
        missing = sorted(node_ids - set(displacements))[:5]
        unexpected = sorted(set(displacements) - node_ids)[:5]
        raise ValueError(f"CalculiX displacement output node IDs do not match the mesh; missing={missing}, unexpected={unexpected}.")
    if not set(reactions).issubset(node_ids):
        raise ValueError("CalculiX reaction output references a node ID that is not present in the mesh.")
    if not mises_values:
        raise ValueError("CalculiX stress output is missing or malformed.")
    if stress_element_ids != element_ids:
        missing = sorted(element_ids - stress_element_ids)[:5]
        raise ValueError(f"CalculiX stress output is incomplete for mesh element IDs; missing={missing}.")
    representative_node, vector = max(displacements.items(), key=lambda item: math.sqrt(sum(value * value for value in item[1])))
    magnitude = math.sqrt(sum(value * value for value in vector))
    reaction = ({axis: sum(vector[index] for vector in reactions.values()) for index, axis in enumerate(("x", "y", "z"))}
                if reactions else None)
    version_match = re.search(r"\bversion\s+([0-9]+(?:\.[0-9A-Za-z-]+)*)", log_contents, re.IGNORECASE)
    warnings = [line.strip() for line in log_contents.splitlines() if re.search(r"\bwarning\b", line, re.IGNORECASE)]
    errors = [line.strip() for line in log_contents.splitlines() if re.search(r"\*ERROR", line)]
    return ParsedResults(
        version_match.group(1) if version_match else None, len(node_ids), len(element_ids), {"C3D4": len(element_ids)},
        magnitude, {"node_id": representative_node, "x_m": vector[0], "y_m": vector[1], "z_m": vector[2]},
        max(mises_values), reaction, warnings, errors,
    )


def run_calculix(request: dict[str, Any], *, workdir: Path | None = None, executable: str | None = None) -> dict[str, Any]:
    root = (workdir or Path.cwd()).resolve()
    mesh_path = root / "structural_mesh.msh"
    deck_path = root / "analysis.inp"
    log_path = root / "ccx.log"
    dat_path = root / "analysis.dat"
    frd_path = root / "analysis.frd"
    if not mesh_path.is_file():
        raise FileNotFoundError("The staged structural_mesh.msh artifact is missing.")
    configured = executable or os.environ.get("CCX_CMD")
    if not configured or not Path(configured).is_file():
        raise FileNotFoundError("Configured CalculiX executable is missing; set CCX_CMD to ccx or ccx.exe.")
    mesh_bytes = mesh_path.read_bytes()
    mesh_hash = hashlib.sha256(mesh_bytes).hexdigest()
    if mesh_hash != request["mesh_sha256"]:
        raise ValueError("The staged structural mesh does not match its source artifact SHA-256.")
    mesh_contents = mesh_bytes.decode("ascii")
    deck = build_input_deck(mesh_contents, request["parameters"])
    deck_bytes = deck.encode("ascii")
    deck_path.write_bytes(deck_bytes)
    log_contents = ""
    completed = None
    for attempt in range(2):
        with log_path.open("wb") as log_file:
            completed = subprocess.run([configured, "analysis"], cwd=root, stdout=log_file,
                                       stderr=subprocess.STDOUT, check=False, shell=False)
        log_contents = log_path.read_text(encoding="utf-8", errors="replace")
        if completed.returncode == 0:
            break
        # CalculiX reports a fast, transient u_calloc failure when host commit
        # memory is momentarily exhausted (for example while a local LLM is
        # generating). Retry once after a short pause before failing the run.
        transient_memory = "error allocating memory" in log_contents.casefold()
        if attempt == 0 and transient_memory:
            time.sleep(2.0)
            continue
        break
    if completed is None or completed.returncode != 0:
        code = completed.returncode if completed is not None else "unknown"
        raise RuntimeError(f"CalculiX exited with code {code}: {log_contents[-4000:]}")
    if not dat_path.is_file() or not frd_path.is_file() or dat_path.stat().st_size == 0 or frd_path.stat().st_size == 0:
        raise RuntimeError("CalculiX exited successfully without non-empty analysis.dat and analysis.frd results.")
    mesh = parse_structural_msh22(mesh_contents)
    parsed = parse_calculix_results(dat_path.read_text(encoding="utf-8", errors="replace"), log_contents,
                                    node_ids=set(mesh.nodes), element_ids=set(mesh.volume_elements))
    return {
        **parsed.__dict__,
        "source_mesh_sha256": mesh_hash,
        "input_deck_sha256": hashlib.sha256(deck_bytes).hexdigest(),
        "convergence_status": "completed",
        "completion_evidence": "Job finished",
        "physical_validity": "not_assessed",
    }


def main() -> int:
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("CalculiX operation request must be a JSON object.")
        result = run_calculix(request)
        print(RESULT_PREFIX + json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        message = re.sub("[\\r\\n]+", " ", str(exc))
        print(f"CalculiX structural analysis failed: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
