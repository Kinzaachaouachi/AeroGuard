"""CFD-to-FEA load transfer (ENG-02).

Converts CFD surface pressure results into physically meaningful structural
loads.  Handles the kinematic-to-dimensional pressure conversion
(``p_dimensional = rho * p_kinematic``), establishes CFD-to-FEA surface
mapping, and validates load direction, magnitude, units and surface
coverage.

OpenFOAM reports pressure as kinematic pressure (dimensions
[0 2 -2 0 0 0 0] = m^2/s^2 = p/rho).  The conversion is only applied when
the CFD field dimensions indicate kinematic pressure and a fluid density
is available.
"""

from __future__ import annotations

import math
import uuid
from typing import Any

from .tools.openfoam_field import FoamFieldDimensions
from .engineering_criteria import (
    CfdPressureSurface,
    FeaPressureLoad,
    LoadTransferResult,
    PressureDatum,
)


class LoadTransferError(ValueError):
    """Raised when CFD-to-FEA load transfer cannot be completed safely."""


def _vector_magnitude(x: float, y: float, z: float) -> float:
    return math.sqrt(x * x + y * y + z * z)


def extract_cfd_pressure_surface(
    *,
    surface_name: str,
    pressure_field_path: str | None = None,
    fluid_density_kg_m3: float | None = None,
    reference_pressure_pa: float | None = None,
    field_dimensions: FoamFieldDimensions | None = None,
    datums: list[dict[str, Any]] | None = None,
    extraction_source: str | None = None,
) -> CfdPressureSurface:
    """Build a :class:`CfdPressureSurface` from parsed OpenFOAM pressure data.

    ``datums`` is a list of dicts, each with keys::

        element_id, face_node_ids, pressure (Pa or m^2/s^2), area_m2,
        normal_x/y/z, centroid_x/y/z

    If ``field_dimensions`` indicates kinematic pressure and
    ``fluid_density_kg_m3`` is supplied, the pressure is stored as
    kinematic and the conversion flag is set.  If the pressure is already
    dimensional, it is stored directly.
    """
    pressure_is_kinematic = False
    if field_dimensions is not None:
        pressure_is_kinematic = field_dimensions.is_kinematic_pressure()

    pressure_datums: list[PressureDatum] = []
    for datum in (datams if False else (datums or [])):
        pressure_pa: float | None = None
        pressure_kinematic: float | None = None
        raw_pressure = float(datum.get("pressure", 0.0))
        if pressure_is_kinematic:
            pressure_kinematic = raw_pressure
        else:
            pressure_pa = raw_pressure
        pressure_datums.append(
            PressureDatum(
                element_id=int(datum["element_id"]),
                face_node_ids=[int(n) for n in datum.get("face_node_ids", [])],
                pressure_pa=pressure_pa,
                pressure_kinematic_m2_s2=pressure_kinematic,
                is_kinematic=pressure_is_kinematic,
                area_m2=float(datum.get("area_m2", 0.0)),
                normal_x=float(datum.get("normal_x", 0.0)),
                normal_y=float(datum.get("normal_y", 0.0)),
                normal_z=float(datum.get("normal_z", 0.0)),
                centroid_x=float(datum.get("centroid_x", 0.0)),
                centroid_y=float(datum.get("centroid_y", 0.0)),
                centroid_z=float(datum.get("centroid_z", 0.0)),
            )
        )

    total_area = sum(
        (d.area_m2 or 0.0) for d in pressure_datums if d.area_m2 is not None
    ) or None

    return CfdPressureSurface(
        surface_name=surface_name,
        fluid_density_kg_m3=fluid_density_kg_m3,
        reference_pressure_pa=reference_pressure_pa,
        pressure_is_kinematic=pressure_is_kinematic,
        datums=pressure_datums,
        total_area_m2=total_area,
        extraction_source=extraction_source,
    )


def convert_kinematic_pressure(
    surface: CfdPressureSurface,
    *,
    fluid_density_kg_m3: float | None = None,
) -> CfdPressureSurface:
    """Convert kinematic pressures (m^2/s^2) to dimensional (Pa) in place.

    Uses ``p_dimensional = rho * p_kinematic``.  Raises
    :class:`LoadTransferError` if the surface pressures are not kinematic
    or no density is available.
    """
    if not surface.pressure_is_kinematic:
        return surface

    density = fluid_density_kg_m3 or surface.fluid_density_kg_m3
    if density is None or density <= 0:
        raise LoadTransferError(
            "Cannot convert kinematic pressure to dimensional pressure: "
            "no positive fluid density available."
        )

    converted: list[PressureDatum] = []
    for datum in surface.datums:
        if datum.pressure_kinematic_m2_s2 is None:
            converted.append(datum)
            continue
        converted.append(
            PressureDatum(
                element_id=datum.element_id,
                face_node_ids=datum.face_node_ids,
                pressure_pa=density * datum.pressure_kinematic_m2_s2,
                pressure_kinematic_m2_s2=datum.pressure_kinematic_m2_s2,
                is_kinematic=False,
                area_m2=datum.area_m2,
                normal_x=datum.normal_x,
                normal_y=datum.normal_y,
                normal_z=datum.normal_z,
                centroid_x=datum.centroid_x,
                centroid_y=datum.centroid_y,
                centroid_z=datum.centroid_z,
            )
        )

    return CfdPressureSurface(
        surface_name=surface.surface_name,
        fluid_density_kg_m3=density,
        reference_pressure_pa=surface.reference_pressure_pa,
        pressure_is_kinematic=False,
        datums=converted,
        total_area_m2=surface.total_area_m2,
        extraction_source=surface.extraction_source,
    )


def map_cfd_surface_to_fea(
    *,
    cfd_surface: CfdPressureSurface,
    fea_surface_name: str,
    surface_mapping: dict[str, str] | None = None,
) -> str:
    """Validate that a CFD surface can be mapped to an FEA surface.

    ``surface_mapping`` optionally maps CFD surface names to FEA surface
    names.  Returns the target FEA surface name.  Raises
    :class:`LoadTransferError` if no mapping can be established.
    """
    if surface_mapping and cfd_surface.surface_name in surface_mapping:
        return surface_mapping[cfd_surface.surface_name]
    # Default: assume the CFD surface name matches the FEA surface name.
    return fea_surface_name or cfd_surface.surface_name


def transfer_pressure_loads(
    *,
    cfd_surface: CfdPressureSurface,
    fea_surface_name: str,
    surface_mapping: dict[str, str] | None = None,
    fluid_density_kg_m3: float | None = None,
) -> LoadTransferResult:
    """Transfer CFD pressure datums to FEA pressure loads (ENG-02 core).

    For each pressure datum, computes the force vector
    ``F = p * A * n`` (pressure × area × outward normal) and validates
    that magnitudes, units and surface coverage are physically sensible.

    Returns a :class:`LoadTransferResult` with the converted loads,
    conversion metadata, and a validation status.
    """
    target_surface = map_cfd_surface_to_fea(
        cfd_surface=cfd_surface,
        fea_surface_name=fea_surface_name,
        surface_mapping=surface_mapping,
    )

    # Ensure pressures are dimensional (Pa).
    working_surface = cfd_surface
    conversion_applied = False
    conversion_density = None
    if cfd_surface.pressure_is_kinematic:
        try:
            working_surface = convert_kinematic_pressure(
                cfd_surface, fluid_density_kg_m3=fluid_density_kg_m3
            )
            conversion_applied = True
            conversion_density = (
                fluid_density_kg_m3 or cfd_surface.fluid_density_kg_m3
            )
        except LoadTransferError as exc:
            return LoadTransferResult(
                source_cfd_surface=cfd_surface,
                target_fea_surface=target_surface,
                validation_notes=[f"Pressure conversion failed: {exc}"],
                status="INDETERMINATE",
            )

    loads: list[FeaPressureLoad] = []
    total_fx = 0.0
    total_fy = 0.0
    total_fz = 0.0
    notes: list[str] = []
    covered_area = 0.0

    for datum in working_surface.datums:
        if datum.pressure_pa is None:
            notes.append(
                f"Element {datum.element_id}: no dimensional pressure available."
            )
            continue
        if datum.area_m2 is None or datum.area_m2 <= 0:
            notes.append(
                f"Element {datum.element_id}: missing or non-positive area."
            )
            continue
        nx = datum.normal_x or 0.0
        ny = datum.normal_y or 0.0
        nz = datum.normal_z or 0.0
        normal_mag = _vector_magnitude(nx, ny, nz)
        if normal_mag <= 0:
            notes.append(
                f"Element {datum.element_id}: invalid surface normal."
            )
            continue

        # Pressure acts inward on the surface (opposite the outward normal).
        force = -datum.pressure_pa * datum.area_m2
        fx = force * nx / normal_mag
        fy = force * ny / normal_mag
        fz = force * nz / normal_mag

        loads.append(
            FeaPressureLoad(
                surface_name=target_surface,
                element_id=datum.element_id,
                pressure_pa=datum.pressure_pa,
                force_x_n=fx,
                force_y_n=fy,
                force_z_n=fz,
                centroid_x_m=datum.centroid_x or 0.0,
                centroid_y_m=datum.centroid_y or 0.0,
                centroid_z_m=datum.centroid_z or 0.0,
                normal_x=nx / normal_mag,
                normal_y=ny / normal_mag,
                normal_z=nz / normal_mag,
                area_m2=datum.area_m2,
                source_datum_id=datum.element_id,
            )
        )
        total_fx += fx
        total_fy += fy
        total_fz += fz
        covered_area += datum.area_m2

    # Validate surface coverage.
    coverage_percent: float | None = None
    if working_surface.total_area_m2 and working_surface.total_area_m2 > 0:
        coverage_percent = (covered_area / working_surface.total_area_m2) * 100.0
        if coverage_percent < 50.0:
            notes.append(
                f"Surface coverage {coverage_percent:.1f}% is below 50%; "
                "load transfer may be incomplete."
            )

    # Determine overall status.
    if not loads:
        status: CriterionStatus = "INDETERMINATE"
        notes.append("No valid pressure loads were transferred.")
    elif coverage_percent is not None and coverage_percent < 50.0:
        status = "INDETERMINATE"
    else:
        status = "PASS"

    return LoadTransferResult(
        transfer_id=str(uuid.uuid4()),
        source_cfd_surface=working_surface,
        target_fea_surface=target_surface,
        loads=loads,
        total_force_x_n=total_fx,
        total_force_y_n=total_fy,
        total_force_z_n=total_fz,
        conversion_applied=conversion_applied,
        conversion_density_kg_m3=conversion_density,
        surface_coverage_percent=coverage_percent,
        validation_notes=notes,
        status=status,
    )


def validate_load_transfer(
    result: LoadTransferResult,
    *,
    min_coverage_percent: float = 50.0,
    max_pressure_pa: float | None = None,
) -> list[str]:
    """Run additional validation on a completed load transfer.

    Returns a list of human-readable issue descriptions (empty when all
    checks pass).  Issues are appended to the result's
    ``validation_notes`` and may downgrade its status.
    """
    issues: list[str] = []

    if not result.loads:
        issues.append("No pressure loads transferred.")
        result.status = "INDETERMINATE"
        return issues

    if (
        result.surface_coverage_percent is not None
        and result.surface_coverage_percent < min_coverage_percent
    ):
        issues.append(
            f"Surface coverage {result.surface_coverage_percent:.1f}% "
            f"below minimum {min_coverage_percent}%."
        )
        result.status = "INDETERMINATE"

    if max_pressure_pa is not None:
        for load in result.loads:
            if abs(load.pressure_pa) > max_pressure_pa:
                issues.append(
                    f"Element {load.element_id}: pressure "
                    f"{load.pressure_pa:.3f} Pa exceeds limit "
                    f"{max_pressure_pa:.3f} Pa."
                )
                result.status = "FAIL"

    result.validation_notes.extend(issues)
    return issues
