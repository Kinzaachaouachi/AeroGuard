"""Run one Gmsh STEP-to-MSH operation under ToolRunner's process boundary."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .gmsh import (
    GMSH_MESH_ARTIFACT_NAME,
    GMSH_EXTERNAL_FLOW_MESH_ARTIFACT_NAME,
    GMSH_STRUCTURAL_MESH_ARTIFACT_NAME,
    GMSH_EXTERNAL_FLOW_OPERATION,
    GMSH_STRUCTURAL_OPERATION,
    GMSH_RESULT_PREFIX,
    GMSH_STEP_STAGED_NAME,
    GmshMeshParameters,
    GmshExternalFlowParameters,
    GmshStructuralParameters,
    build_gmsh_script,
    build_external_flow_gmsh_script,
    build_structural_gmsh_script,
    parse_external_msh_v2_ascii,
    parse_msh_v4_ascii,
    parse_quality_statistics,
)


MAX_LOG_TAIL_BYTES = 2_000_000


def _gmsh_version(executable: str) -> str:
    completed = subprocess.run(
        [executable, "-version"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Gmsh version check exited with code {completed.returncode}.")
    version = completed.stdout.strip().splitlines()
    if not version:
        raise RuntimeError("Gmsh did not report its version.")
    return version[-1].strip()


def _read_log_tail(path: Path) -> str:
    size = path.stat().st_size
    with path.open("rb") as log_file:
        if size > MAX_LOG_TAIL_BYTES:
            log_file.seek(-MAX_LOG_TAIL_BYTES, os.SEEK_END)
        return log_file.read(MAX_LOG_TAIL_BYTES).decode("utf-8", errors="replace")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_step(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("Staged STEP geometry is missing or empty.")
    with path.open("rb") as step_file:
        header = step_file.read(256).lstrip(b"\xef\xbb\xbf\x00\t\r\n ")
    if not header.startswith(b"ISO-10303-21;"):
        raise ValueError("Staged geometry does not have a valid ISO-10303-21 STEP header.")


def run_worker(request: dict[str, Any], *, workdir: Path | None = None) -> dict[str, Any]:
    root = (workdir or Path.cwd()).resolve()
    step_path = root / GMSH_STEP_STAGED_NAME
    script_path = root / "mesh.geo"
    log_path = root / "gmsh.log"
    mesh_path = root / GMSH_MESH_ARTIFACT_NAME
    try:
        parameters = GmshMeshParameters.model_validate(request)
        _validate_step(step_path)
        source_digest = _sha256(step_path)
        gmsh_executable = os.environ.get("AEROGUARD_GMSH_CMD")
        if not gmsh_executable or not Path(gmsh_executable).is_file():
            raise FileNotFoundError("Configured Gmsh executable is missing; set GMSH_CMD to gmsh.exe.")
        script_path.write_text(build_gmsh_script(parameters), encoding="ascii", newline="\n")
        version = _gmsh_version(gmsh_executable)
        with log_path.open("wb") as log_file:
            completed = subprocess.run(
                [gmsh_executable, script_path.name, "-parse_and_exit", "-v", "5"],
                cwd=root,
                check=False,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        log_text = _read_log_tail(log_path)
        if completed.returncode != 0:
            raise RuntimeError(f"Gmsh exited with code {completed.returncode}: {log_text[-4000:]}")
        if not mesh_path.is_file() or mesh_path.stat().st_size <= 0:
            raise RuntimeError("Gmsh completed without writing a non-empty mesh.msh file.")
        mesh_metadata = parse_msh_v4_ascii(mesh_path.read_text(encoding="ascii"))
        quality = parse_quality_statistics(log_text)
        if _sha256(step_path) != source_digest:
            raise RuntimeError("The staged input STEP artifact changed during meshing.")
        return {
            "mesh_format": "msh4.1-ascii",
            "gmsh_version": version,
            "source_step_sha256": source_digest,
            "settings": parameters.model_dump(mode="json"),
            "node_count": mesh_metadata.node_count,
            "element_count": mesh_metadata.element_count,
            "element_types": [item.model_dump(mode="json") for item in mesh_metadata.element_types],
            "quality_indicators": quality.model_dump(mode="json"),
        }
    except Exception:
        try:
            mesh_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        for temporary_path in (step_path, script_path, log_path):
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def run_external_flow_worker(request: dict[str, Any], *, workdir: Path | None = None) -> dict[str, Any]:
    root = (workdir or Path.cwd()).resolve()
    step_path = root / GMSH_STEP_STAGED_NAME
    script_path = root / "mesh_external_flow.geo"
    log_path = root / "gmsh_external_flow.log"
    mesh_path = root / GMSH_EXTERNAL_FLOW_MESH_ARTIFACT_NAME
    try:
        parameters = GmshExternalFlowParameters.model_validate(request)
        _validate_step(step_path)
        source_digest = _sha256(step_path)
        gmsh_executable = os.environ.get("AEROGUARD_GMSH_CMD")
        if not gmsh_executable or not Path(gmsh_executable).is_file():
            raise FileNotFoundError("Configured Gmsh executable is missing; set GMSH_CMD to gmsh.exe.")
        script_path.write_text(build_external_flow_gmsh_script(parameters), encoding="ascii", newline="\n")
        version = _gmsh_version(gmsh_executable)
        with log_path.open("wb") as log_file:
            completed = subprocess.run(
                [gmsh_executable, script_path.name, "-parse_and_exit", "-v", "5"],
                cwd=root,
                check=False,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        log_text = _read_log_tail(log_path)
        if completed.returncode != 0:
            raise RuntimeError(f"Gmsh exited with code {completed.returncode}: {log_text[-4000:]}")
        if not mesh_path.is_file() or mesh_path.stat().st_size <= 0:
            raise RuntimeError("Gmsh completed without writing a non-empty fluid_mesh.msh file.")
        parsed = parse_external_msh_v2_ascii(mesh_path.read_text(encoding="ascii"))
        quality = parse_quality_statistics(log_text)
        if _sha256(step_path) != source_digest:
            raise RuntimeError("The staged input STEP artifact changed during external-flow meshing.")
        return {
            "mesh_format": "msh2.2-ascii",
            "gmsh_version": version,
            "source_step_sha256": source_digest,
            "settings": parameters.model_dump(mode="json"),
            "node_count": parsed.node_count,
            "element_count": parsed.element_count,
            "element_types": [item.model_dump(mode="json") for item in parsed.element_types],
            "quality_indicators": quality.model_dump(mode="json"),
            "physical_groups": [item.model_dump(mode="json") for item in parsed.physical_groups],
            "engineering_suitability": "not_assessed",
        }
    except Exception:
        try:
            mesh_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        for temporary_path in (step_path, script_path, log_path):
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def run_structural_worker(request: dict[str, Any], *, workdir: Path | None = None) -> dict[str, Any]:
    """Mesh one STEP solid and verify the result with the CalculiX input parser."""
    from .calculix_worker import parse_structural_msh22

    root = (workdir or Path.cwd()).resolve()
    step_path = root / GMSH_STEP_STAGED_NAME
    script_path = root / "mesh_structural.geo"
    log_path = root / "gmsh_structural.log"
    mesh_path = root / GMSH_STRUCTURAL_MESH_ARTIFACT_NAME
    try:
        parameters = GmshStructuralParameters.model_validate(request)
        _validate_step(step_path)
        source_digest = _sha256(step_path)
        gmsh_executable = os.environ.get("AEROGUARD_GMSH_CMD")
        if not gmsh_executable or not Path(gmsh_executable).is_file():
            raise FileNotFoundError("Configured Gmsh executable is missing; set GMSH_CMD to gmsh.exe.")
        script_path.write_text(build_structural_gmsh_script(parameters), encoding="ascii", newline="\n")
        version = _gmsh_version(gmsh_executable)
        with log_path.open("wb") as log_file:
            completed = subprocess.run(
                [gmsh_executable, script_path.name, "-parse_and_exit", "-v", "5"],
                cwd=root,
                check=False,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        log_text = _read_log_tail(log_path)
        if completed.returncode != 0:
            raise RuntimeError(f"Gmsh exited with code {completed.returncode}: {log_text[-4000:]}")
        if not mesh_path.is_file() or mesh_path.stat().st_size <= 0:
            raise RuntimeError("Gmsh completed without writing a non-empty structural_mesh.msh file.")
        mesh = parse_structural_msh22(mesh_path.read_text(encoding="ascii"))
        quality = parse_quality_statistics(log_text)
        if _sha256(step_path) != source_digest:
            raise RuntimeError("The staged input STEP artifact changed during structural meshing.")
        type_counts = [
            {"type_id": 2, "name": "triangle_3", "count": len(mesh.surface_elements)},
            {"type_id": 4, "name": "tetrahedron_4", "count": len(mesh.volume_elements)},
        ]
        physical_groups = [
            {"dimension": group.dimension, "tag": group.tag, "name": name,
             "element_count": len(group.element_ids)}
            for name, group in sorted(mesh.physical_groups.items(), key=lambda item: (item[1].dimension, item[1].tag))
        ]
        return {
            "mesh_format": "msh2.2-ascii",
            "gmsh_version": version,
            "source_step_sha256": source_digest,
            "settings": parameters.model_dump(mode="json"),
            "node_count": len(mesh.nodes),
            "element_count": len(mesh.surface_elements) + len(mesh.volume_elements),
            "node_id_min": min(mesh.nodes),
            "node_id_max": max(mesh.nodes),
            "element_id_min": min((*mesh.surface_elements, *mesh.volume_elements)),
            "element_id_max": max((*mesh.surface_elements, *mesh.volume_elements)),
            "element_types": type_counts,
            "quality_indicators": quality.model_dump(mode="json"),
            "physical_groups": physical_groups,
            "engineering_suitability": "not_assessed",
        }
    except Exception:
        try:
            mesh_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        for temporary_path in (step_path, script_path, log_path):
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def main() -> int:
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("Gmsh operation input must be a JSON object.")
        operation = sys.argv[1] if len(sys.argv) > 1 else "mesh_step"
        if operation == GMSH_EXTERNAL_FLOW_OPERATION:
            result = run_external_flow_worker(request)
        elif operation == GMSH_STRUCTURAL_OPERATION:
            result = run_structural_worker(request)
        elif operation == "mesh_step":
            result = run_worker(request)
        else:
            raise ValueError(f"Unsupported Gmsh worker operation '{operation}'.")
        print(GMSH_RESULT_PREFIX + json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        message = re.sub(r"[\r\n]+", " ", str(exc))
        print(f"Gmsh meshing failed: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
