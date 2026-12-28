"""Run one canonical geometry generation operation in Sculta.

This worker is launched only through the fixed ToolRunner operation.  It
accepts a canonical ``GeometrySpecificationV1`` JSON document on stdin, builds
the deterministic Sculta script from it, validates Sculta's strict JSON and
output artifacts, checks the realized envelope against the specification and
prints a single ``AEROGUARD_SCULTA_RESULT:`` JSON line.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..geometry.sculta_script import build_sculta_script
from ..geometry.spec import (
    GeometryFeature,
    GeometrySpecificationV1,
    expected_geometry_bbox,
    validate_geometry_spec,
)
from .sculta import (
    SCULTA_GLB_ARTIFACT_NAME,
    SCULTA_OPERATION,
    SCULTA_RESULT_PREFIX,
    SCULTA_SCRIPT_ARTIFACT_NAME,
    SCULTA_STEP_ARTIFACT_NAME,
    ScultaGeometryMetadata,
    ScultaTopologySummary,
)


MAX_PROCESS_OUTPUT_BYTES = 4_000_000
SCULTA_EVAL_TIMEOUT_SECONDS = 150.0
BBOX_TOLERANCE_MM = 0.02


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _spec_sha256(spec: GeometrySpecificationV1) -> str:
    payload = json.dumps(
        spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sculta_version(executable: str) -> str:
    completed = subprocess.run(
        [executable, "--version"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Sculta version check exited with code {completed.returncode}.")
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Sculta did not report its version.")
    return lines[0][:120]


def _validate_step(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("Sculta did not write a non-empty STEP artifact.")
    text = path.read_text(encoding="latin-1", errors="ignore")
    if not text.lstrip().startswith("ISO-10303-21;"):
        raise ValueError("Sculta STEP artifact does not have an ISO-10303-21 header.")
    if "MANIFOLD_SOLID_BREP" not in text:
        raise ValueError("Sculta STEP artifact does not contain a manifold solid B-rep.")
    if "END-ISO-10303-21;" not in text:
        raise ValueError("Sculta STEP artifact is truncated (missing END-ISO-10303-21).")


def _validate_glb(path: Path) -> None:
    if not path.is_file() or path.stat().st_size < 20:
        raise ValueError("Sculta did not write a non-empty GLB artifact.")
    with path.open("rb") as handle:
        header = handle.read(12)
    if header[:4] != b"glTF":
        raise ValueError("Sculta GLB artifact does not start with the glTF binary magic.")


def _as_int(part: dict[str, Any], key: str) -> int:
    value = part.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Sculta topology field '{key}' is missing or not finite.")
    return int(value)


def _as_float(part: dict[str, Any], key: str) -> float:
    value = part.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Sculta metric field '{key}' is missing or not finite.")
    return float(value)


def _feature_realization(spec: GeometrySpecificationV1, feature: GeometryFeature) -> str:
    if spec.geometry_kind == "wing_rib":
        if feature.feature_type in {"spar_opening", "lightening_hole", "fastener_pattern", "hole", "cutout", "slot"}:
            return "cut"
        if feature.feature_type == "flange":
            return "pocket_rim"
        if feature.feature_type == "stiffener":
            return "stiffener_ligament"
        if feature.feature_type == "base_section":
            return "profile"
        if feature.feature_type in {"thickness", "extrusion"}:
            return "sheet"
        return "not_applicable"
    if feature.feature_type == "base_section":
        return "profile"
    if feature.feature_type in {"thickness", "extrusion"}:
        return "sheet"
    return "not_applicable"


def _validate_part_geometry(part: dict[str, Any], spec: GeometrySpecificationV1) -> tuple[ScultaTopologySummary, dict[str, float]]:
    topology = ScultaTopologySummary(
        verts=_as_int(part, "verts"),
        edges=_as_int(part, "edges"),
        faces=_as_int(part, "faces"),
        tris=_as_int(part, "tris"),
        euler=_as_int(part, "euler"),
        genus=_as_int(part, "genus"),
        components=_as_int(part, "components"),
        watertight=part.get("watertight") is True,
        consistent_winding=part.get("consistent_winding") is True,
        non_manifold_edges=_as_int(part, "non_manifold_edges"),
        non_manifold_verts=_as_int(part, "non_manifold_verts"),
        boundary_edges=_as_int(part, "boundary_edges"),
        degenerate_faces=_as_int(part, "degenerate_faces"),
        nan_verts=_as_int(part, "nan_verts"),
    )
    failures: list[str] = []
    if not topology.watertight:
        failures.append("mesh is not watertight")
    if topology.components != 1:
        failures.append(f"expected 1 connected component, got {topology.components}")
    if topology.non_manifold_edges or topology.non_manifold_verts:
        failures.append("non-manifold edges or vertices detected")
    if topology.boundary_edges:
        failures.append("open boundary edges detected")
    if topology.degenerate_faces:
        failures.append("degenerate faces detected")
    if topology.nan_verts:
        failures.append("NaN vertices detected")
    if not topology.consistent_winding:
        failures.append("inconsistent face winding")
    if topology.faces <= 0 or topology.verts <= 0:
        failures.append("empty B-rep topology")
    if failures:
        raise ValueError("Sculta produced an invalid solid: " + "; ".join(failures))

    volume = _as_float(part, "volume")
    surface_area = _as_float(part, "surface_area")
    if volume <= 0:
        raise ValueError("Sculta reported non-positive volume.")
    if surface_area <= 0:
        raise ValueError("Sculta reported non-positive surface area.")

    bbox_min = part.get("bbox_min")
    bbox_max = part.get("bbox_max")
    if not (isinstance(bbox_min, list) and len(bbox_min) == 3 and isinstance(bbox_max, list) and len(bbox_max) == 3):
        raise ValueError("Sculta did not report a 3D bounding box.")
    realized_min = [float(value) for value in bbox_min]
    realized_max = [float(value) for value in bbox_max]
    if any(not math.isfinite(value) for value in realized_min + realized_max):
        raise ValueError("Sculta reported a non-finite bounding box.")
    expected_min, expected_max = expected_geometry_bbox(spec)
    for axis, (actual, expected) in enumerate(zip(realized_min, expected_min)):
        if abs(actual - expected) > BBOX_TOLERANCE_MM:
            raise ValueError(
                f"Realized geometry envelope exceeds canonical specification on min axis {axis}: "
                f"{actual:.4f} mm vs expected {expected:.4f} mm."
            )
    for axis, (actual, expected) in enumerate(zip(realized_max, expected_max)):
        if abs(actual - expected) > BBOX_TOLERANCE_MM:
            raise ValueError(
                f"Realized geometry envelope exceeds canonical specification on max axis {axis}: "
                f"{actual:.4f} mm vs expected {expected:.4f} mm."
            )
    size = [realized_max[axis] - realized_min[axis] for axis in range(3)]
    for axis, reported in enumerate(part.get("size", [])):
        if axis < 3 and abs(float(reported) - size[axis]) > 1e-3:
            raise ValueError("Sculta reported an inconsistent bounding-box size.")

    return topology, {
        "volume_mm3": volume,
        "surface_area_mm2": surface_area,
        "bbox_min_mm": realized_min,
        "bbox_max_mm": realized_max,
        "size_mm": size,
    }


def _cleanup_outputs(root: Path) -> None:
    for name in (SCULTA_STEP_ARTIFACT_NAME, SCULTA_GLB_ARTIFACT_NAME, SCULTA_SCRIPT_ARTIFACT_NAME):
        try:
            (root / name).unlink(missing_ok=True)
        except OSError:
            pass


def run_worker(request: dict[str, Any], *, workdir: Path | None = None) -> dict[str, Any]:
    root = (workdir or Path.cwd()).resolve()
    try:
        spec = GeometrySpecificationV1.model_validate(request)
        report = validate_geometry_spec(spec)
        if report.status == "needs_clarification":
            raise ValueError(
                "Canonical geometry specification has unresolved clarification questions: "
                + "; ".join(spec.design_basis.clarification_questions)
            )
        if report.status == "failed":
            failed = [check for check in report.checks if check.status == "failed"]
            raise ValueError(
                "Canonical geometry specification failed validation: "
                + "; ".join(f"{check.check_id}: {check.summary}" for check in failed)
            )

        executable = os.environ.get("AEROGUARD_SCULTA_CMD")
        if not executable or not Path(executable).is_file():
            raise FileNotFoundError("Configured Sculta executable is missing; set SCULTA_CMD to sculta.exe.")

        script = build_sculta_script(spec)
        if "subprocess" in script or "os.system" in script or "import " in script:
            # Defensive invariant: the deterministic builder only emits geometry
            # expressions; it must never be able to emit script escapes.
            raise RuntimeError("Refusing to execute a canonical script containing disallowed statements.")
        script_path = root / SCULTA_SCRIPT_ARTIFACT_NAME
        script_path.write_text(script, encoding="utf-8", newline="\n")
        script_digest = _sha256(script_path)

        engine_version = _sculta_version(executable)
        completed = subprocess.run(
            [
                executable,
                "eval",
                "--strict",
                "--json",
                "--no-fs",
                "--out",
                SCULTA_GLB_ARTIFACT_NAME,
                "--out",
                SCULTA_STEP_ARTIFACT_NAME,
                SCULTA_SCRIPT_ARTIFACT_NAME,
            ],
            cwd=root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SCULTA_EVAL_TIMEOUT_SECONDS,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()[-1500:]
            raise RuntimeError(f"Sculta exited with code {completed.returncode}: {detail}")
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Sculta strict JSON output was not parseable: {exc.msg}") from exc
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise RuntimeError(
                "Sculta reported a failed evaluation: "
                + str(payload.get("error") if isinstance(payload, dict) else payload)[:1000]
            )
        parts = payload.get("parts")
        if not isinstance(parts, dict) or "geometry" not in parts:
            raise RuntimeError("Sculta output did not include the final 'geometry' part.")
        part = parts["geometry"]
        if not isinstance(part, dict):
            raise RuntimeError("Sculta final geometry part is malformed.")
        topology, metrics = _validate_part_geometry(part, spec)

        step_path = root / SCULTA_STEP_ARTIFACT_NAME
        glb_path = root / SCULTA_GLB_ARTIFACT_NAME
        _validate_step(step_path)
        _validate_glb(glb_path)

        elapsed_ms = payload.get("elapsed_ms")
        elapsed_ms = int(elapsed_ms) if isinstance(elapsed_ms, (int, float)) and math.isfinite(float(elapsed_ms)) else 0
        features = [
            {
                "feature_id": feature.feature_id,
                "feature_type": feature.feature_type,
                "quantity": feature.quantity,
                "description": feature.description,
                "position": feature.position,
                "realized": _feature_realization(spec, feature),
            }
            for feature in spec.features
        ]
        metadata = ScultaGeometryMetadata(
            engine_version=engine_version,
            geometry_id=spec.geometry_id,
            geometry_kind=spec.geometry_kind,
            builder_id=spec.builder_id,
            component_identity=spec.component_identity,
            material=spec.material_reference.material_name,
            specification_sha256=_spec_sha256(spec),
            script_sha256=script_digest,
            step_sha256=_sha256(step_path),
            glb_sha256=_sha256(glb_path),
            volume_mm3=metrics["volume_mm3"],
            surface_area_mm2=metrics["surface_area_mm2"],
            bbox_min_mm=metrics["bbox_min_mm"],
            bbox_max_mm=metrics["bbox_max_mm"],
            size_mm=metrics["size_mm"],
            topology=topology,
            features=features,
            dimensions=spec.dimensions.as_dict(),
            assumptions=list(spec.design_basis.assumptions),
            approval_required=spec.design_basis.approval_required,
            specification_validation=report.model_dump(mode="json"),
            sculta_elapsed_ms=max(0, elapsed_ms),
        )
        return metadata.model_dump(mode="json")
    except Exception:
        _cleanup_outputs(root)
        raise


def main() -> int:
    try:
        raw = sys.stdin.read()
        if len(raw.encode("utf-8")) > 500_000:
            raise ValueError("Sculta operation input exceeds the configured size limit.")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("Sculta operation input must be a JSON object.")
        operation = sys.argv[1] if len(sys.argv) > 1 else SCULTA_OPERATION
        if operation != SCULTA_OPERATION:
            raise ValueError(f"Unsupported Sculta worker operation '{operation}'.")
        result = run_worker(request)
        print(SCULTA_RESULT_PREFIX + json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        message = re.sub(r"[\r\n]+", " ", str(exc))
        print(f"Sculta geometry generation failed: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
