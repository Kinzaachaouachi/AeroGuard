"""Versioned canonical geometry specification for AeroGuard (GEG-01)."""

from __future__ import annotations

import math
import re
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from .profile import AirfoilProfile, generate_naca4_scaled_profile, profile_from_dimensions


GEOMETRY_SPEC_VERSION = "geg-01.geometry-spec.v1"
GEOMETRY_SPEC_SCHEMA_VERSION = GEOMETRY_SPEC_VERSION

GeometryKind = Literal["wing_rib", "rectangular_plate", "i_beam", "box_beam"]
BuilderId = Literal["naca_wing_rib_v1", "box_v1", "i_beam_v1", "box_beam_v1"]

FeatureType = Literal[
    # General canonical vocabulary required for the shared geometry contract.
    "base_section",
    "cross_section",
    "extrusion",
    "loft",
    "thickness",
    "curved_surface",
    "boolean",
    "cutout",
    "hole",
    "slot",
    "repeated_feature",
    "reinforcement",
    # Component-level feature vocabulary used by the wing-rib builder and inventory.
    "spar_opening",
    "lightening_hole",
    "flange",
    "stiffener",
    "fastener_pattern",
    "rib_support",
]

SYMMETRY_MODES = ("not_required", "about_x_axis", "about_y_axis", "about_origin")
MATERIAL_SOURCES = (
    "user_information",
    "design_specification",
    "requirements_agent",
    "materials_agent",
    "canonical_input",
    "not_specified",
)
CUT_FEATURE_TYPES = frozenset({"spar_opening", "lightening_hole", "fastener_pattern", "hole", "slot", "cutout"})


def _reject_bool_number(value: Any, label: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not a boolean.")
    return value


def _finite_positive(value: Any, label: str) -> float:
    value = _reject_bool_number(value, label)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite positive number.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a finite positive number.")
    return number


def _check_finite_parameters(value: Any, path: str = "parameters") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{path} contains a non-finite number.")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings.")
            _check_finite_parameters(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_finite_parameters(item, f"{path}[{index}]")
        return
    raise ValueError(f"{path} contains an unsupported value type.")


class GeometryUnits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    system: Literal["mm-kg-s"] = "mm-kg-s"
    length: Literal["mm"] = "mm"
    angle: Literal["deg"] = "deg"


class CoordinateSystem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = "component_global_right_handed"
    handedness: Literal["right"] = "right"
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    x_axis: str = "+X"
    y_axis: str = "+Y"
    z_axis: str = "+Z"
    description: str = "Right-handed Cartesian coordinate system in millimetres."

    @field_validator("origin_mm", mode="before")
    @classmethod
    def _validate_origin(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            for item in value:
                _reject_bool_number(item, "origin_mm")
                try:
                    if not math.isfinite(float(item)):
                        raise ValueError("origin_mm components must be finite.")
                except (TypeError, ValueError) as exc:
                    raise ValueError("origin_mm components must be finite numbers.") from exc
        return value


class MaterialReference(BaseModel):
    """Reference to a material choice owned by design input or the Materials Agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    material_name: str = Field(min_length=1, max_length=200)
    specification: str | None = Field(default=None, max_length=300)
    source: Literal[
        "user_information",
        "design_specification",
        "requirements_agent",
        "materials_agent",
        "canonical_input",
        "not_specified",
    ] = "design_specification"
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("properties")
    @classmethod
    def _validate_properties(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_finite_parameters(value, "material_reference.properties")
        return value


class Dimensions(BaseModel):
    """Named positive dimensions in canonical millimetres.

    Different builders use different keys (for example chord_mm/height_mm/
    sheet_thickness_mm for a wing rib); requiring explicit values prevents a
    geometry provider from inventing missing critical dimensions.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    values: dict[str, float] = Field(min_length=1)

    @field_validator("values", mode="before")
    @classmethod
    def _validate_values(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Dimensions):
            return value.values
        if not isinstance(value, dict) or not value:
            raise ValueError("dimensions must be a non-empty mapping of named millimetre values.")
        normalized: dict[str, float] = {}
        for key, raw in value.items():
            if not isinstance(key, str) or not key or not key[0].isalpha():
                raise ValueError("Dimension names must start with a letter.")
            normalized[key] = _finite_positive(raw, f"dimensions.{key}")
        return normalized

    def get(self, key: str) -> float | None:
        return self.values.get(key)

    def __getitem__(self, key: str) -> float:
        return self.values[key]

    def __contains__(self, key: str) -> bool:
        return key in self.values

    def as_dict(self) -> dict[str, float]:
        return dict(self.values)


class ManufacturingConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manufacturing_process: str = Field(min_length=1, max_length=200)
    minimum_wall_thickness_mm: FiniteFloat = Field(gt=0)
    minimum_feature_spacing_mm: FiniteFloat = Field(ge=0)
    minimum_edge_distance_mm: FiniteFloat = Field(ge=0)
    clearance_mm: FiniteFloat = Field(ge=0)
    minimum_hole_diameter_mm: FiniteFloat = Field(gt=0)
    symmetry: Literal["not_required", "about_x_axis", "about_y_axis", "about_origin"] = "not_required"
    limits: list[str] = Field(default_factory=list)

    @field_validator(
        "manufacturing_process", "minimum_wall_thickness_mm", "minimum_feature_spacing_mm",
        "minimum_edge_distance_mm", "clearance_mm", "minimum_hole_diameter_mm", mode="before",
    )
    @classmethod
    def _reject_booleans_in_constraints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Manufacturing constraint values must not be booleans.")
        return value


class GeometryFeature(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    feature_type: FeatureType
    quantity: int = Field(default=1, ge=1, le=1000)
    description: str = Field(default="", max_length=1000)
    parameters: dict[str, Any] = Field(default_factory=dict)
    position: dict[str, Any] | list[Any] | None = None
    constraint_refs: list[str] = Field(default_factory=list)
    source_requirement: str | None = Field(default=None, max_length=1000)
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("parameters")
    @classmethod
    def _validate_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_finite_parameters(value)
        return value


class GeometryDesignBasis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["canonical_input", "design_specification", "requirements_agent", "user_request"]
    requirement_references: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    approval_required: bool = False


class GeometrySpecificationV1(BaseModel):
    """The single canonical geometry specification consumed by every consumer."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["geg-01.geometry-spec.v1"] = GEOMETRY_SPEC_VERSION
    geometry_id: str = Field(min_length=1, max_length=120)
    component_identity: str = Field(min_length=1, max_length=200)
    geometry_kind: GeometryKind
    builder_id: BuilderId
    units: GeometryUnits = Field(default_factory=GeometryUnits)
    coordinate_system: CoordinateSystem = Field(default_factory=CoordinateSystem)
    dimensions: Dimensions
    material_reference: MaterialReference
    features: list[GeometryFeature] = Field(min_length=1)
    manufacturing_constraints: ManufacturingConstraints
    design_basis: GeometryDesignBasis

    @model_validator(mode="after")
    def _validate_feature_identity_and_builder(self) -> "GeometrySpecificationV1":
        ids = [feature.feature_id for feature in self.features]
        if len(set(ids)) != len(ids):
            raise ValueError("Feature ids must be unique within a geometry specification.")
        expected_builder = {
            "wing_rib": "naca_wing_rib_v1",
            "rectangular_plate": "box_v1",
            "i_beam": "i_beam_v1",
            "box_beam": "box_beam_v1",
        }[self.geometry_kind]
        if self.builder_id != expected_builder:
            raise ValueError(
                f"geometry_kind '{self.geometry_kind}' requires builder_id '{expected_builder}'."
            )
        return self


class GeometryConstraintCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_id: str
    status: Literal["passed", "failed", "warning", "not_assessed"]
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class GeometrySpecValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["geg-01.geometry-spec.v1"] = GEOMETRY_SPEC_VERSION
    geometry_id: str
    status: Literal["passed", "failed", "needs_clarification"]
    checks: list[GeometryConstraintCheck]
    summary: str


# ---------------------------------------------------------------------------
# Deterministic feature geometry helpers
# ---------------------------------------------------------------------------


def _point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


def _distance_point_segment(
    point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _distance_to_polygon_boundary(point: tuple[float, float], polygon: list[tuple[float, float]]) -> float:
    return min(
        _distance_point_segment(point, polygon[index], polygon[(index + 1) % len(polygon)])
        for index in range(len(polygon))
    )


def _circle_points(center: tuple[float, float], radius: float, count: int = 24) -> list[tuple[float, float]]:
    return [
        (center[0] + radius * math.cos(2 * math.pi * i / count),
         center[1] + radius * math.sin(2 * math.pi * i / count))
        for i in range(count)
    ]


def _rounded_rect_points(
    center: tuple[float, float], width: float, height: float, radius: float, per_corner: int = 6
) -> list[tuple[float, float]]:
    cx, cy = center
    hw, hh = width / 2.0, height / 2.0
    r = max(0.0, min(radius, hw, hh))
    if r <= 1e-9:
        return [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)]
    points: list[tuple[float, float]] = []
    corners = [
        (cx + hw - r, cy - hh + r, -math.pi / 2.0),
        (cx + hw - r, cy + hh - r, 0.0),
        (cx - hw + r, cy + hh - r, math.pi / 2.0),
        (cx - hw + r, cy - hh + r, math.pi),
    ]
    for corner_x, corner_y, start in corners:
        for step in range(per_corner + 1):
            angle = start + (math.pi / 2.0) * step / per_corner
            points.append((corner_x + r * math.cos(angle), corner_y + r * math.sin(angle)))
    return points


def _feature_containers(feature: GeometryFeature) -> list[dict[str, Any]]:
    """Return concrete cut/void shapes represented by a canonical feature."""
    p = feature.parameters
    ftype = feature.feature_type
    shapes: list[dict[str, Any]] = []
    if ftype == "spar_opening":
        center = p.get("center_mm")
        if not center or len(center) != 2:
            return []
        shapes.append({
            "feature_id": feature.feature_id,
            "shape": "rounded_rectangle",
            "center_mm": (float(center[0]), float(center[1])),
            "width_mm": float(p.get("width_mm", 0)),
            "height_mm": float(p.get("height_mm", 0)),
            "corner_radius_mm": float(p.get("corner_radius_mm", 0)),
            "diameter_min_mm": min(float(p.get("width_mm", 0)), float(p.get("height_mm", 0))),
        })
    elif ftype == "lightening_hole":
        center = p.get("center_mm")
        if not center or len(center) != 2:
            return []
        diameter = float(p.get("diameter_mm", 0))
        shapes.append({
            "feature_id": feature.feature_id,
            "shape": "circle",
            "center_mm": (float(center[0]), float(center[1])),
            "diameter_mm": diameter,
            "diameter_min_mm": diameter,
        })
    elif ftype == "fastener_pattern":
        diameter = float(p.get("hole_diameter_mm", 0))
        for index, point in enumerate(p.get("points_mm", [])):
            if isinstance(point, (list, tuple)) and len(point) == 2:
                shapes.append({
                    "feature_id": f"{feature.feature_id}[{index}]",
                    "shape": "circle",
                    "center_mm": (float(point[0]), float(point[1])),
                    "diameter_mm": diameter,
                    "diameter_min_mm": diameter,
                })
    elif ftype in {"hole", "cutout", "slot"}:
        center = p.get("center_mm")
        if center and len(center) == 2:
            if p.get("shape") == "circle" or "diameter_mm" in p:
                diameter = float(p.get("diameter_mm", 0))
                shapes.append({
                    "feature_id": feature.feature_id,
                    "shape": "circle",
                    "center_mm": (float(center[0]), float(center[1])),
                    "diameter_mm": diameter,
                    "diameter_min_mm": diameter,
                })
            elif "width_mm" in p and "height_mm" in p:
                shapes.append({
                    "feature_id": feature.feature_id,
                    "shape": "rounded_rectangle",
                    "center_mm": (float(center[0]), float(center[1])),
                    "width_mm": float(p.get("width_mm", 0)),
                    "height_mm": float(p.get("height_mm", 0)),
                    "corner_radius_mm": float(p.get("corner_radius_mm", 0)),
                    "diameter_min_mm": min(float(p.get("width_mm", 0)), float(p.get("height_mm", 0))),
                })
    return shapes


def _shape_points(shape: dict[str, Any]) -> list[tuple[float, float]]:
    if shape["shape"] == "circle":
        return _circle_points(shape["center_mm"], shape["diameter_mm"] / 2.0)
    return _rounded_rect_points(
        shape["center_mm"], shape["width_mm"], shape["height_mm"], shape["corner_radius_mm"]
    )


def _shapes_intersect_or_distance(
    shape_a: dict[str, Any], shape_b: dict[str, Any]
) -> float:
    points_a = _shape_points(shape_a)
    points_b = _shape_points(shape_b)
    # Nested features: any vertex of one inside the other means zero spacing.
    if any(_point_in_polygon(point, points_b) for point in points_a):
        return 0.0
    if any(_point_in_polygon(point, points_a) for point in points_b):
        return 0.0
    return min(math.hypot(ax - bx, ay - by) for ax, ay in points_a for bx, by in points_b)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _check(check_id: str, status: str, summary: str, details: dict[str, Any] | None = None) -> GeometryConstraintCheck:
    return GeometryConstraintCheck(
        check_id=check_id,
        status=status,  # type: ignore[arg-type]
        summary=summary,
        details=details or {},
    )


def _validate_wing_rib(spec: GeometrySpecificationV1) -> list[GeometryConstraintCheck]:
    checks: list[GeometryConstraintCheck] = []
    dims = spec.dimensions
    constraints = spec.manufacturing_constraints
    required_dimensions = (
        "chord_mm", "height_mm", "sheet_thickness_mm",
        "airfoil_thickness_percent", "airfoil_camber_percent",
        "airfoil_camber_position_percent", "airfoil_sample_points",
    )
    missing = [name for name in required_dimensions if name not in dims]
    checks.append(_check(
        "canonical_dimensions",
        "failed" if missing else "passed",
        "Missing wing-rib dimensions: " + ", ".join(missing) if missing else
        "All required wing-rib envelope and airfoil dimensions are explicit.",
        {"required": list(required_dimensions), "missing": missing},
    ))
    if missing:
        return checks

    try:
        profile = profile_from_dimensions(dims.as_dict())
    except Exception as exc:
        checks.append(_check("airfoil_profile", "failed", f"NACA profile could not be generated: {exc}"))
        return checks

    xmin, ymin, xmax, ymax = profile.bounds
    bbox_ok = (
        math.isclose(xmin, 0.0, abs_tol=1e-6)
        and math.isclose(ymin, -dims["height_mm"] / 2.0, abs_tol=1e-6)
        and math.isclose(xmax, dims["chord_mm"], abs_tol=1e-6)
        and math.isclose(ymax, dims["height_mm"] / 2.0, abs_tol=1e-6)
    )
    checks.append(_check(
        "airfoil_profile",
        "passed" if profile.thickness_percent > 0 and bbox_ok else "failed",
        "NACA 4-digit profile is closed and fills the declared chord/height envelope.",
        {
            "chord_mm": dims["chord_mm"],
            "height_mm": dims["height_mm"],
            "airfoil_thickness_percent": profile.thickness_percent,
            "airfoil_camber_percent": profile.camber_percent,
            "bounds_mm": [xmin, ymin, xmax, ymax],
        },
    ))

    thickness_ok = dims["sheet_thickness_mm"] >= constraints.minimum_wall_thickness_mm
    checks.append(_check(
        "minimum_wall_thickness",
        "passed" if thickness_ok else "failed",
        "Sheet thickness meets the minimum wall thickness." if thickness_ok else
        f"Sheet thickness {dims['sheet_thickness_mm']} mm is below minimum wall "
        f"{constraints.minimum_wall_thickness_mm} mm.",
        {
            "sheet_thickness_mm": dims["sheet_thickness_mm"],
            "minimum_wall_thickness_mm": constraints.minimum_wall_thickness_mm,
        },
    ))

    # Realized void features (through-holes / openings / fastener holes).
    all_shapes: list[dict[str, Any]] = []
    for feature in spec.features:
        all_shapes.extend(_feature_containers(feature))
    expected_rib_features = {"spar_opening", "lightening_hole", "flange", "stiffener", "fastener_pattern"}
    present_types = {feature.feature_type for feature in spec.features}
    missing_types = sorted(expected_rib_features - present_types)
    checks.append(_check(
        "feature_inventory_completeness",
        "warning" if missing_types else "passed",
        "Wing-rib feature inventory is incomplete: missing " + ", ".join(missing_types) if missing_types else
        "Wing-rib feature inventory includes spar, lightening, flange, stiffener and fastener features.",
        {"present_types": sorted(present_types), "missing_types": missing_types},
    ))

    if not all_shapes:
        checks.append(_check(
            "feature_cut_geometry",
            "not_assessed",
            "No cut/opening/hole features were specified; the builder generated a plain airfoil web.",
            {"shape_count": 0},
        ))
    else:
        invalid_shapes: list[str] = []
        for shape in all_shapes:
            if shape["shape"] == "circle":
                if not (math.isfinite(shape["diameter_mm"]) and shape["diameter_mm"] > 0):
                    invalid_shapes.append(shape["feature_id"])
            else:
                ok = (
                    shape["width_mm"] > 0 and shape["height_mm"] > 0
                    and 0 <= shape["corner_radius_mm"] <= min(shape["width_mm"], shape["height_mm"]) / 2.0
                )
                if not ok:
                    invalid_shapes.append(shape["feature_id"])
        checks.append(_check(
            "feature_dimensions",
            "failed" if invalid_shapes else "passed",
            "All realized feature shapes have valid positive dimensions." if not invalid_shapes else
            "Invalid feature dimensions for: " + ", ".join(invalid_shapes),
            {"invalid_features": invalid_shapes, "shape_count": len(all_shapes)},
        ))

    hole_issues: list[dict[str, Any]] = []
    for shape in all_shapes:
        minimum_diameter = shape.get("diameter_min_mm", 0.0)
        if minimum_diameter < constraints.minimum_hole_diameter_mm:
            hole_issues.append({
                "feature_id": shape["feature_id"],
                "minimum_feature_size_mm": minimum_diameter,
                "minimum_hole_diameter_mm": constraints.minimum_hole_diameter_mm,
            })
    checks.append(_check(
        "minimum_hole_diameter",
        "failed" if hole_issues else "passed",
        "All hole/opening feature sizes meet the minimum diameter limit." if not hole_issues else
        "One or more hole/opening features are below the minimum hole diameter.",
        {"violations": hole_issues},
    ))

    outer = profile.outer_loop
    edge_violations: list[dict[str, Any]] = []
    for shape in all_shapes:
        points = _shape_points(shape)
        outside = [point for point in points if not _point_in_polygon(point, outer)]
        if outside:
            edge_violations.append({
                "feature_id": shape["feature_id"], "reason": "outside_outer_profile", "sample_mm": outside[0],
            })
            continue
        min_distance = min(_distance_to_polygon_boundary(point, outer) for point in points)
        if min_distance < constraints.minimum_edge_distance_mm - 1e-6:
            edge_violations.append({
                "feature_id": shape["feature_id"],
                "reason": "below_minimum_edge_distance",
                "minimum_edge_distance_mm": min_distance,
                "required_mm": constraints.minimum_edge_distance_mm,
            })
    checks.append(_check(
        "feature_edge_distance",
        "failed" if edge_violations else "passed",
        "All openings and holes stay inside the profile with the required edge distance."
        if not edge_violations else "One or more features violate the outer-profile edge distance.",
        {"violations": edge_violations, "required_edge_distance_mm": constraints.minimum_edge_distance_mm},
    ))

    required_spacing = max(constraints.minimum_feature_spacing_mm, constraints.clearance_mm)
    spacing_violations: list[dict[str, Any]] = []
    for i in range(len(all_shapes)):
        for j in range(i + 1, len(all_shapes)):
            distance = _shapes_intersect_or_distance(all_shapes[i], all_shapes[j])
            if distance < required_spacing - 1e-6:
                spacing_violations.append({
                    "feature_a": all_shapes[i]["feature_id"],
                    "feature_b": all_shapes[j]["feature_id"],
                    "distance_mm": round(distance, 4),
                    "required_mm": required_spacing,
                })
    checks.append(_check(
        "feature_spacing_and_clearance",
        "failed" if spacing_violations else "passed",
        "All realized features maintain the required spacing and clearance." if not spacing_violations else
        "One or more feature pairs violate minimum spacing or clearance.",
        {
            "required_spacing_mm": required_spacing,
            "minimum_feature_spacing_mm": constraints.minimum_feature_spacing_mm,
            "clearance_mm": constraints.clearance_mm,
            "violations": spacing_violations,
        },
    ))

    # Flange/stiffener pocket feasibility (realized as shallow machined pockets).
    pocket_issues: list[str] = []
    flange_features = [f for f in spec.features if f.feature_type == "flange"]
    stiffener_features = [f for f in spec.features if f.feature_type == "stiffener"]
    for feature in flange_features:
        width = float(feature.parameters.get("width_mm", 0))
        pocket_depth = float(feature.parameters.get("pocket_depth_mm", 0))
        if width < constraints.minimum_wall_thickness_mm:
            pocket_issues.append(f"{feature.feature_id}: flange width {width} mm below minimum wall.")
        if pocket_depth < 0 or pocket_depth >= dims["sheet_thickness_mm"] / 2.0:
            pocket_issues.append(
                f"{feature.feature_id}: pocket depth {pocket_depth} mm must be >= 0 and less than half sheet thickness."
            )
        remaining_core = dims["sheet_thickness_mm"] - 2.0 * pocket_depth
        if remaining_core < constraints.minimum_wall_thickness_mm - 1e-9:
            pocket_issues.append(
                f"{feature.feature_id}: remaining core {remaining_core:.3f} mm below minimum wall."
            )
    for feature in stiffener_features:
        width = float(feature.parameters.get("width_mm", 0))
        if width < constraints.minimum_wall_thickness_mm:
            pocket_issues.append(f"{feature.feature_id}: stiffener width {width} mm below minimum wall.")
    checks.append(_check(
        "flange_stiffener_wall_thickness",
        "failed" if pocket_issues else "passed",
        "Flange and stiffener widths and pocket depth satisfy minimum wall thickness."
        if not pocket_issues else "; ".join(pocket_issues),
        {
            "violations": pocket_issues,
            "minimum_wall_thickness_mm": constraints.minimum_wall_thickness_mm,
        },
    ))

    symmetry_ok = True
    symmetry_details: dict[str, Any] = {"mode": constraints.symmetry}
    if constraints.symmetry == "about_x_axis":
        # NACA 2412 is cambered, so mirror symmetry about the chord line does not hold.
        symmetry_ok = abs(profile.camber_percent) < 1e-9
        symmetry_details["reason"] = "Cambered airfoil is not symmetric about the X axis."
    elif constraints.symmetry in {"about_y_axis", "about_origin"}:
        symmetry_ok = False
        symmetry_details["reason"] = "Airfoil chordwise geometry is not symmetric about the Y axis or origin."
    checks.append(_check(
        "symmetry",
        "passed" if symmetry_ok else "failed",
        "Symmetry requirement evaluated." if symmetry_ok else str(symmetry_details.get("reason")),
        symmetry_details,
    ))
    return checks


def _validate_prismatic(spec: GeometrySpecificationV1) -> list[GeometryConstraintCheck]:
    dims = spec.dimensions
    constraints = spec.manufacturing_constraints
    required_by_kind = {
        "rectangular_plate": ("length_mm", "width_mm", "thickness_mm"),
        "i_beam": ("length_mm", "height_mm", "flange_width_mm", "web_thickness_mm", "flange_thickness_mm"),
        "box_beam": ("length_mm", "outer_width_mm", "outer_height_mm", "wall_thickness_mm"),
    }
    required = required_by_kind[spec.geometry_kind]
    missing = [name for name in required if name not in dims]
    checks = [_check(
        "canonical_dimensions",
        "failed" if missing else "passed",
        "Missing dimensions: " + ", ".join(missing) if missing else
        "All required dimensions are explicit in the canonical specification.",
        {"required": list(required), "missing": missing},
    )]
    if missing:
        return checks
    if spec.geometry_kind == "rectangular_plate":
        min_feature = dims["thickness_mm"]
        detail = {"thickness_mm": dims["thickness_mm"]}
    elif spec.geometry_kind == "i_beam":
        if dims["web_thickness_mm"] >= dims["flange_width_mm"]:
            checks.append(_check("section_proportions", "failed", "web_thickness_mm must be smaller than flange_width_mm."))
        if dims["flange_thickness_mm"] >= dims["height_mm"] / 2.0:
            checks.append(_check("section_proportions", "failed", "flange_thickness_mm must be less than half height_mm."))
        min_feature = min(dims["web_thickness_mm"], dims["flange_thickness_mm"])
        detail = {
            "web_thickness_mm": dims["web_thickness_mm"],
            "flange_thickness_mm": dims["flange_thickness_mm"],
        }
    else:
        inner_width = dims["outer_width_mm"] - 2.0 * dims["wall_thickness_mm"]
        inner_height = dims["outer_height_mm"] - 2.0 * dims["wall_thickness_mm"]
        if inner_width <= 0 or inner_height <= 0:
            checks.append(_check("section_proportions", "failed", "wall_thickness_mm is too large for the outer section."))
        min_feature = dims["wall_thickness_mm"]
        detail = {"wall_thickness_mm": dims["wall_thickness_mm"], "inner_width_mm": inner_width, "inner_height_mm": inner_height}
    if not any(check.check_id == "section_proportions" and check.status == "failed" for check in checks):
        checks.append(_check("section_proportions", "passed", "Section proportions are geometrically valid."))
    checks.append(_check(
        "minimum_wall_thickness",
        "passed" if min_feature >= constraints.minimum_wall_thickness_mm else "failed",
        "Minimum section wall meets the manufacturing limit." if min_feature >= constraints.minimum_wall_thickness_mm else
        f"Minimum section wall {min_feature} mm is below minimum {constraints.minimum_wall_thickness_mm} mm.",
        {**detail, "minimum_wall_thickness_mm": constraints.minimum_wall_thickness_mm},
    ))
    checks.append(_check(
        "feature_spacing_and_clearance",
        "not_assessed",
        "No discrete feature cut spacing is defined for this prismatic builder.",
    ))
    checks.append(_check(
        "symmetry",
        "passed" if constraints.symmetry == "not_required" else "warning",
        "Symmetry is not required for this prismatic specification."
        if constraints.symmetry == "not_required" else
        "Explicit symmetry constraint was not evaluated by this prismatic validator.",
        {"mode": constraints.symmetry},
    ))
    return checks


def validate_geometry_spec(
    spec: GeometrySpecificationV1 | dict[str, Any],
) -> GeometrySpecValidationReport:
    model = spec if isinstance(spec, GeometrySpecificationV1) else GeometrySpecificationV1.model_validate(spec)
    if model.design_basis.clarification_questions:
        return GeometrySpecValidationReport(
            geometry_id=model.geometry_id,
            status="needs_clarification",
            checks=[],
            summary="Geometry specification has unresolved clarification questions.",
        )
    checks = _validate_wing_rib(model) if model.geometry_kind == "wing_rib" else _validate_prismatic(model)
    failed = [check for check in checks if check.status == "failed"]
    warnings = [check for check in checks if check.status == "warning"]
    if failed:
        summary = f"{len(failed)} geometry constraint check(s) failed: " + ", ".join(c.check_id for c in failed)
    elif warnings:
        summary = f"Geometry specification passed with {len(warnings)} warning(s): " + ", ".join(c.check_id for c in warnings)
    else:
        summary = "All canonical geometry constraints passed."
    return GeometrySpecValidationReport(
        geometry_id=model.geometry_id,
        status="failed" if failed else "passed",
        checks=checks,
        summary=summary,
    )


def expected_geometry_bbox(
    spec: GeometrySpecificationV1 | dict[str, Any],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return the declared (min_corner, max_corner) envelope in millimetres.

    The coordinate conventions are shared by the Sculta script builder, the
    worker's independent envelope check and downstream consumers:

    * wing_rib: X chord [0, chord], Y height centred [-h/2, h/2], Z sheet [0, t]
    * rectangular_plate: X length, Y width, Z thickness (all from 0)
    * i_beam: X length, Y height centred, Z flange width centred
    * box_beam: X length, Y outer width centred, Z outer height centred
    """

    model = spec if isinstance(spec, GeometrySpecificationV1) else GeometrySpecificationV1.model_validate(spec)
    dims = model.dimensions
    if model.geometry_kind == "wing_rib":
        return (
            (0.0, -dims["height_mm"] / 2.0, 0.0),
            (dims["chord_mm"], dims["height_mm"] / 2.0, dims["sheet_thickness_mm"]),
        )
    if model.geometry_kind == "rectangular_plate":
        return (
            (0.0, 0.0, 0.0),
            (dims["length_mm"], dims["width_mm"], dims["thickness_mm"]),
        )
    if model.geometry_kind == "i_beam":
        return (
            (0.0, -dims["height_mm"] / 2.0, -dims["flange_width_mm"] / 2.0),
            (dims["length_mm"], dims["height_mm"] / 2.0, dims["flange_width_mm"] / 2.0),
        )
    return (
        (0.0, -dims["outer_width_mm"] / 2.0, -dims["outer_height_mm"] / 2.0),
        (dims["length_mm"], dims["outer_width_mm"] / 2.0, dims["outer_height_mm"] / 2.0),
    )


# ---------------------------------------------------------------------------
# Derivation of the canonical specification from requirements/design data
# ---------------------------------------------------------------------------


# Maps component_type values from the requirements/conversation agent to geometry kinds.
COMPONENT_TYPE_TO_GEOMETRY_KIND: dict[str, str] = {
    "wing rib": "wing_rib",
    "wing_rib": "wing_rib",
    "rib": "wing_rib",
    "spar beam": "i_beam",
    "spar_beam": "i_beam",
    "i beam": "i_beam",
    "i_beam": "i_beam",
    "ibeam": "i_beam",
    "beam": "i_beam",
    "box beam": "box_beam",
    "box_beam": "box_beam",
    "tube": "box_beam",
    "rectangular plate": "rectangular_plate",
    "rectangular_plate": "rectangular_plate",
    "box": "rectangular_plate",
    "plate": "rectangular_plate",
}

def _clean_geometry_kind(raw: Any) -> str | None:
    if raw is None:
        return None
    value = str(raw).strip().casefold().replace("-", "_").replace(" ", "_")
    mapping = {
        "wing_rib": "wing_rib",
        "rib": "wing_rib",
        "box": "rectangular_plate",
        "plate": "rectangular_plate",
        "rectangular_plate": "rectangular_plate",
        "i_beam": "i_beam",
        "ibeam": "i_beam",
        "box_beam": "box_beam",
    }
    return mapping.get(value)


def _extract_geometry_source(design_specification: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    top = design_specification.get("geometry")
    if isinstance(top, dict) and top:
        return top, "top_level_geometry"
    for section_name in ("cfd", "fea"):
        section = design_specification.get(section_name)
        if isinstance(section, dict):
            geometry = section.get("geometry")
            if isinstance(geometry, dict) and geometry:
                return geometry, f"{section_name}.geometry"
    optimization = design_specification.get("optimization_problem")
    if isinstance(optimization, dict):
        baseline = optimization.get("base_geometry")
        if isinstance(baseline, dict) and baseline:
            return baseline, "optimization_problem.base_geometry"
    return None, "none"


def _normal_material(raw: Any, default_source: str) -> MaterialReference:
    if isinstance(raw, MaterialReference):
        return raw
    if isinstance(raw, str) and raw.strip():
        return MaterialReference(material_name=raw.strip(), source=default_source)  # type: ignore[arg-type]
    if isinstance(raw, dict):
        name = raw.get("material_name") or raw.get("name") or raw.get("material")
        if isinstance(name, str) and name.strip():
            source = raw.get("source") or default_source
            if source not in MATERIAL_SOURCES:
                source = default_source
            specification = raw.get("specification") or raw.get("standard") or raw.get("ams")
            properties = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}
            return MaterialReference(
                material_name=name.strip(),
                specification=str(specification) if specification else None,
                source=source,  # type: ignore[arg-type]
                properties=properties,
            )
    return MaterialReference(material_name="unspecified", source="not_specified")


def _material_from_context(
    design_specification: dict[str, Any], geometry: dict[str, Any], source_label: str
) -> MaterialReference:
    default_source = "canonical_input" if source_label == "top_level_geometry" and "schema_version" in geometry else "design_specification"
    for candidate in (
        geometry.get("material_reference"),
        geometry.get("material"),
        design_specification.get("material_reference"),
        design_specification.get("material"),
        design_specification.get("material_name"),
    ):
        if candidate is not None:
            material = _normal_material(candidate, default_source)
            if material.material_name != "unspecified":
                return material
    materials_section = design_specification.get("materials")
    if isinstance(materials_section, dict):
        preference = materials_section.get("preference") or materials_section.get("material_preference")
        if isinstance(preference, str) and preference.strip():
            return MaterialReference(material_name=preference.strip(), source="design_specification")
    fea_material = (design_specification.get("fea") or {}).get("material") if isinstance(design_specification.get("fea"), dict) else None
    if isinstance(fea_material, dict):
        name = fea_material.get("material_name") or fea_material.get("name")
        if isinstance(name, str) and name.strip():
            return MaterialReference(material_name=name.strip(), source="design_specification")
    return MaterialReference(material_name="unspecified", source="not_specified")


def _normal_constraints(raw: Any) -> tuple[ManufacturingConstraints, list[str], bool]:
    raw = raw if isinstance(raw, dict) else {}
    defaults = {
        "manufacturing_process": "unspecified",
        "minimum_wall_thickness_mm": 1.0,
        "minimum_feature_spacing_mm": 1.0,
        "minimum_edge_distance_mm": 1.0,
        "clearance_mm": 0.5,
        "minimum_hole_diameter_mm": 0.5,
        "symmetry": "not_required",
    }
    assumptions: list[str] = []
    values: dict[str, Any] = {}
    for key, default in defaults.items():
        if key in raw and raw[key] is not None:
            values[key] = raw[key]
        else:
            values[key] = default
            assumptions.append(
                f"Manufacturing constraint '{key}' was not explicitly specified; default {default!r} was used and requires approval."
            )
    limits = raw.get("limits") if isinstance(raw.get("limits"), list) else []
    try:
        model = ManufacturingConstraints(**values, limits=[str(item) for item in limits])
    except Exception as exc:
        raise ValueError(f"Invalid manufacturing_constraints: {exc}") from exc
    return model, assumptions, bool(assumptions)


def _raw_feature_params(raw: dict[str, Any]) -> dict[str, Any]:
    params = raw.get("parameters")
    merged: dict[str, Any] = {}
    if isinstance(params, dict):
        merged.update(params)
    excluded = {"feature_type", "type", "feature_id", "id", "description", "parameters",
                "source_requirement", "constraint_refs", "assumptions", "quantity"}
    for key, value in raw.items():
        if key not in excluded:
            merged[key] = value
    return merged


def _require_positive(params: dict[str, Any], key: str, issues: list[str], feature_label: str) -> float | None:
    if key not in params or params[key] is None:
        issues.append(f"{feature_label}: missing required dimension '{key}' (in mm).")
        return None
    try:
        return _finite_positive(params[key], f"{feature_label}.{key}")
    except ValueError as exc:
        issues.append(str(exc))
        return None


def _resolve_center(
    params: dict[str, Any], profile: AirfoilProfile, issues: list[str], feature_label: str
) -> tuple[float, float] | None:
    chord = profile.chord_mm
    center = params.get("center_mm")
    if isinstance(center, (list, tuple)) and len(center) == 2:
        x, y = center
    else:
        if params.get("center_x_mm") is not None:
            x = params["center_x_mm"]
        elif params.get("chord_fraction") is not None:
            try:
                fraction = float(params["chord_fraction"])
            except (TypeError, ValueError):
                issues.append(f"{feature_label}: chord_fraction must be numeric.")
                return None
            if not (0.0 < fraction < 1.0):
                issues.append(f"{feature_label}: chord_fraction must be between 0 and 1.")
                return None
            x = fraction * chord
        else:
            issues.append(f"{feature_label}: missing center_x_mm or chord_fraction.")
            return None
        y = params.get("center_y_mm")
    try:
        _reject_bool_number(x, f"{feature_label}.center_x_mm")
        xf = float(x)
        if not math.isfinite(xf) or not (0.0 < xf < chord):
            issues.append(f"{feature_label}: center x must lie inside (0, chord).")
            return None
    except (TypeError, ValueError) as exc:
        issues.append(f"{feature_label}: invalid center_x_mm ({exc}).")
        return None
    if y is None or (isinstance(y, str) and y.casefold() in {"midline", "profile_midline", "camber"}):
        yf = profile.midline_y(xf)
    else:
        try:
            _reject_bool_number(y, f"{feature_label}.center_y_mm")
            yf = float(y)
            if not math.isfinite(yf):
                raise ValueError("not finite")
        except (TypeError, ValueError) as exc:
            issues.append(f"{feature_label}: invalid center_y_mm ({exc}).")
            return None
    return xf, yf


def _derive_wing_rib_features(
    raw_features: Any,
    profile: AirfoilProfile,
    issues: list[str],
) -> list[GeometryFeature]:
    # An explicitly empty/omitted feature list is a plain airfoil web. It is
    # accepted as an explicit assumption requiring approval rather than being
    # silently enriched with invented cut-outs.
    if raw_features is None or raw_features == []:
        return []
    if not isinstance(raw_features, list):
        issues.append("Wing-rib features must be a list when provided.")
        return []
    result: list[GeometryFeature] = []
    for index, raw in enumerate(raw_features):
        if not isinstance(raw, dict):
            issues.append(f"features[{index}] must be an object.")
            continue
        ftype_raw = raw.get("feature_type") or raw.get("type")
        if not isinstance(ftype_raw, str):
            issues.append(f"features[{index}] is missing feature_type/type.")
            continue
        ftype_alias = {
            "spar": "spar_opening", "lightening": "lightening_hole", "lightening-hole": "lightening_hole",
            "lightening_hole": "lightening_hole", "cap_flange": "flange", "cap-flange": "flange",
            "stiffeners": "stiffener", "fasteners": "fastener_pattern", "fastener-pattern": "fastener_pattern",
        }
        ftype = ftype_alias.get(ftype_raw.strip().casefold(), ftype_raw.strip().casefold())
        from typing import get_args
        valid_types = set(get_args(FeatureType))
        if ftype not in valid_types:
            issues.append(f"features[{index}]: unsupported feature_type '{ftype_raw}'.")
            continue
        fid = raw.get("feature_id") or raw.get("id") or f"{ftype}-{index + 1}"
        fid = str(fid).strip()
        if not fid or not fid[0].isalnum():
            issues.append(f"features[{index}]: invalid feature id '{fid}'.")
            continue
        label = f"feature '{fid}'"
        params = _raw_feature_params(raw)
        description = str(raw.get("description") or "")
        assumptions = [str(item) for item in raw.get("assumptions", [])] if isinstance(raw.get("assumptions"), list) else []
        source_requirement = raw.get("source_requirement")
        quantity = int(raw.get("quantity", 1)) if isinstance(raw.get("quantity", 1), int) else 1

        canonical_params: dict[str, Any]
        position: dict[str, Any] | None = None
        if ftype == "spar_opening":
            center = _resolve_center(params, profile, issues, label)
            width = _require_positive(params, "width_mm", issues, label)
            height = _require_positive(params, "height_mm", issues, label)
            radius = params.get("corner_radius_mm", 0.0)
            try:
                radius_f = float(radius) if radius is not None else 0.0
                if radius_f < 0:
                    raise ValueError("negative")
            except (TypeError, ValueError):
                issues.append(f"{label}: corner_radius_mm must be non-negative.")
                radius_f = 0.0
            if center and width and height:
                if radius_f > min(width, height) / 2.0:
                    issues.append(f"{label}: corner_radius_mm cannot exceed half the smaller opening dimension.")
                canonical_params = {
                    "shape": "rounded_rectangle", "center_mm": [center[0], center[1]],
                    "width_mm": width, "height_mm": height, "corner_radius_mm": radius_f, "through": True,
                }
                position = {"center_mm": [center[0], center[1]]}
            else:
                continue
        elif ftype == "lightening_hole":
            center = _resolve_center(params, profile, issues, label)
            diameter = params.get("diameter_mm")
            if diameter is None and params.get("radius_mm") is not None:
                radius = _require_positive(params, "radius_mm", issues, label)
                diameter = radius * 2.0 if radius is not None else None
            if diameter is None:
                diameter = _require_positive(params, "diameter_mm", issues, label)
            else:
                try:
                    diameter = _finite_positive(diameter, f"{label}.diameter_mm")
                except ValueError as exc:
                    issues.append(str(exc))
                    diameter = None
            if center and diameter:
                canonical_params = {"shape": "circle", "center_mm": [center[0], center[1]],
                                    "diameter_mm": diameter, "through": True}
                position = {"center_mm": [center[0], center[1]]}
            else:
                continue
        elif ftype == "flange":
            width = _require_positive(params, "width_mm", issues, label)
            pocket_depth = params.get("pocket_depth_mm")
            if pocket_depth is None:
                issues.append(f"{label}: missing required dimension 'pocket_depth_mm'.")
                pocket_depth_f = None
            else:
                try:
                    _reject_bool_number(pocket_depth, "pocket_depth_mm")
                    pocket_depth_f = float(pocket_depth)
                    if not math.isfinite(pocket_depth_f) or pocket_depth_f < 0:
                        raise ValueError("must be non-negative")
                except (TypeError, ValueError) as exc:
                    issues.append(f"{label}: invalid pocket_depth_mm ({exc}).")
                    pocket_depth_f = None
            if width is None or pocket_depth_f is None:
                continue
            canonical_params = {"width_mm": width, "pocket_depth_mm": pocket_depth_f, "realization": "perimeter_rim"}
            quantity = 1
        elif ftype == "stiffener":
            width = _require_positive(params, "width_mm", issues, label)
            positions_x = params.get("positions_x_mm")
            if positions_x is None and isinstance(params.get("chord_fractions"), list):
                positions_x = []
                for value in params["chord_fractions"]:
                    try:
                        frac = float(value)
                    except (TypeError, ValueError):
                        issues.append(f"{label}: chord_fractions entries must be numeric.")
                        positions_x = None
                        break
                    if not (0.0 < frac < 1.0):
                        issues.append(f"{label}: chord_fractions entries must be between 0 and 1.")
                        positions_x = None
                        break
                    positions_x.append(frac * profile.chord_mm)
            if not isinstance(positions_x, list) or not positions_x:
                issues.append(f"{label}: missing explicit positions_x_mm (or chord_fractions).")
                continue
            try:
                xs = [float(value) for value in positions_x]
                if any(not math.isfinite(x) or not (0.0 < x < profile.chord_mm) for x in xs):
                    raise ValueError("positions must lie inside the chord")
            except (TypeError, ValueError) as exc:
                issues.append(f"{label}: invalid positions_x_mm ({exc}).")
                continue
            if width is None:
                continue
            canonical_params = {"width_mm": width, "positions_x_mm": xs, "orientation": "transverse"}
            quantity = len(xs)
            position = {"positions_x_mm": xs}
        elif ftype == "fastener_pattern":
            diameter = _require_positive(params, "hole_diameter_mm", issues, label)
            points = params.get("points_mm")
            points = points if points is not None else params.get("positions_mm")
            if not isinstance(points, list) or not points:
                issues.append(f"{label}: missing explicit points_mm for fastener pattern.")
                continue
            parsed_points: list[list[float]] = []
            bad_point = False
            for point in points:
                if isinstance(point, dict):
                    px, py = point.get("x_mm"), point.get("y_mm")
                elif isinstance(point, (list, tuple)) and len(point) == 2:
                    px, py = point
                else:
                    issues.append(f"{label}: fastener points must be [x_mm, y_mm] pairs.")
                    bad_point = True
                    break
                try:
                    _reject_bool_number(px, "point.x")
                    _reject_bool_number(py, "point.y")
                    pxf, pyf = float(px), float(py)
                    if not (math.isfinite(pxf) and math.isfinite(pyf)):
                        raise ValueError("not finite")
                except (TypeError, ValueError) as exc:
                    issues.append(f"{label}: invalid fastener point ({exc}).")
                    bad_point = True
                    break
                parsed_points.append([pxf, pyf])
            if bad_point or diameter is None:
                continue
            canonical_params = {
                "pattern": params.get("pattern", "explicit_points"),
                "hole_diameter_mm": diameter, "points_mm": parsed_points, "through": True,
            }
            quantity = len(parsed_points)
            position = {"points_mm": parsed_points}
        else:
            canonical_params = params
            if "quantity" in raw and isinstance(raw["quantity"], int):
                quantity = max(1, int(raw["quantity"]))

        try:
            result.append(GeometryFeature(
                feature_id=fid,
                feature_type=ftype,  # type: ignore[arg-type]
                quantity=quantity,
                description=description,
                parameters=canonical_params,
                position=position,
                constraint_refs=[str(item) for item in raw.get("constraint_refs", [])]
                if isinstance(raw.get("constraint_refs"), list) else [],
                source_requirement=str(source_requirement) if source_requirement is not None else None,
                assumptions=assumptions,
            ))
        except Exception as exc:
            issues.append(f"{label}: invalid canonical feature ({exc}).")
    return result


def _naca_parameters(geometry: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    issues: list[str] = []
    airfoil = geometry.get("airfoil")
    if isinstance(airfoil, str):
        raw_designation = airfoil
        airfoil = {}
    elif isinstance(airfoil, dict):
        raw_designation = airfoil.get("designation") or airfoil.get("series") or geometry.get("airfoil_designation")
    else:
        raw_designation = geometry.get("airfoil_designation") or geometry.get("airfoil_series")
        airfoil = {}
    designation = None
    if isinstance(raw_designation, str):
        digits = "".join(ch for ch in raw_designation if ch.isdigit())
        if len(digits) == 4:
            designation = digits
    thickness = airfoil.get("thickness_percent", geometry.get("thickness_percent", geometry.get("airfoil_thickness_percent")))
    camber = airfoil.get("camber_percent", geometry.get("camber_percent", geometry.get("airfoil_camber_percent")))
    camber_position = airfoil.get(
        "camber_position_percent",
        airfoil.get("camber_position", geometry.get("camber_position", geometry.get("airfoil_camber_position_percent"))),
    )
    n_points = airfoil.get("n_points", geometry.get("n_points", geometry.get("airfoil_sample_points")))
    # Legacy design inputs used `camber_position` in tenths (4 -> 40%) and
    # occasionally as a fraction (0.4 -> 40%). Normalize those conveniences to
    # percent without touching already-explicit percentages (>= 10).
    if "camber_position_percent" not in airfoil and "airfoil_camber_position_percent" not in geometry:
        legacy_position = airfoil.get("camber_position", geometry.get("camber_position"))
        if isinstance(legacy_position, (int, float)) and not isinstance(legacy_position, bool):
            if 0 < float(legacy_position) <= 1.0:
                camber_position = float(legacy_position) * 100.0
            elif 1.0 < float(legacy_position) <= 9.0:
                camber_position = float(legacy_position) * 10.0
    if designation:
        thickness = thickness if thickness is not None else float(digits[2:])
        camber = camber if camber is not None else float(digits[0])
        camber_position = camber_position if camber_position is not None else float(digits[1]) * 10.0
    missing = []
    if thickness is None:
        missing.append("airfoil thickness_percent/designation")
    if camber is None:
        missing.append("airfoil camber_percent/designation")
    if camber_position is None:
        missing.append("airfoil camber_position_percent/designation")
    if missing:
        issues.append("Wing-rib airfoil definition is incomplete: missing " + ", ".join(missing) + ".")
        return None, issues
    try:
        _reject_bool_number(thickness, "thickness_percent")
        _reject_bool_number(camber, "camber_percent")
        _reject_bool_number(camber_position, "camber_position_percent")
        thickness_f = float(thickness)
        camber_f = float(camber)
        camber_position_f = float(camber_position)
    except (TypeError, ValueError) as exc:
        issues.append(f"Airfoil parameters must be numeric: {exc}")
        return None, issues
    if n_points is None:
        n_points = 81
    else:
        try:
            n_points = int(n_points)
        except (TypeError, ValueError):
            issues.append("airfoil n_points must be an integer.")
            return None, issues
    return {
        "airfoil_thickness_percent": thickness_f,
        "airfoil_camber_percent": camber_f,
        "airfoil_camber_position_percent": camber_position_f,
        "airfoil_sample_points": n_points,
    }, issues


def _geometry_number(raw: Any) -> Any:
    """Normalize a dimension that may be a bare number or a {value, unit} mapping."""
    if not isinstance(raw, dict):
        return raw
    value = raw.get("value")
    if value is None:
        value = raw.get("amount", raw.get("number"))
    if value is None:
        return None
    unit = str(raw.get("unit") or "mm").strip().casefold()
    factor = {
        "mm": 1.0,
        "millimeter": 1.0,
        "millimetre": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "meter": 1000.0,
        "metre": 1000.0,
        "in": 25.4,
        "inch": 25.4,
    }.get(unit)
    if factor is None:
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return number * factor


def _geometry_get(geometry: dict[str, Any], key: str) -> Any:
    """Look up a value in geometry, checking both top-level and envelope sub-dict."""
    if geometry.get(key) is not None:
        return _geometry_number(geometry.get(key))
    envelope = geometry.get("envelope")
    if isinstance(envelope, dict):
        if envelope.get(key) is not None:
            return _geometry_number(envelope.get(key))
        # Approved conversational requirements store generic envelope names
        # ("length", "width", "thickness", "span") as {value, unit} mappings.
        base_key = key[:-3] if key.endswith("_mm") else key
        if envelope.get(base_key) is not None:
            return _geometry_number(envelope.get(base_key))
    return None


def _enrich_geometry_from_explicit_requirements(
    geometry: dict[str, Any],
    design_specification: dict[str, Any],
    user_request: str,
    kind: str,
) -> dict[str, Any]:
    """Carry explicitly extracted geometry values into the canonical spec.

    The Requirements Agent stores clarifications in ``requirements_extraction``
    while the original form fields remain in ``geometry``. Geometry planning
    used to read only the latter, so user supplied dimensions and an airfoil in
    a clarification could be visible in the requirements report but invisible
    to the Geometry Agent.
    """
    enriched = dict(geometry)
    envelope = geometry.get("envelope")
    if isinstance(envelope, dict):
        enriched["envelope"] = dict(envelope)

    extraction = design_specification.get("requirements_extraction")
    parameter_sources = [design_specification.get("numerical_parameters")]
    if isinstance(extraction, dict):
        parameter_sources.append(extraction.get("numerical_parameters"))
    parameters = [
        item
        for source in parameter_sources
        if isinstance(source, list)
        for item in source
        if isinstance(item, dict)
    ]

    aliases: dict[str, tuple[str, ...]]
    if kind == "wing_rib":
        aliases = {
            "chord_mm": ("chord", "chord mm", "envelope length", "length", "length mm"),
            "height_mm": ("rib height", "section height", "envelope width", "height", "width", "width mm"),
            "sheet_thickness_mm": (
                "sheet thickness", "skin thickness", "rib thickness", "envelope thickness",
                "sheet thickness mm", "thickness", "thickness mm",
            ),
        }
    elif kind == "i_beam":
        aliases = {
            "length_mm": ("length", "length mm", "envelope length"),
            "height_mm": ("section height", "height", "height mm"),
            "flange_width_mm": ("flange width", "flange width mm", "width", "envelope width"),
            "web_thickness_mm": ("web thickness", "web thickness mm", "thickness", "envelope thickness"),
            "flange_thickness_mm": ("flange thickness", "flange thickness mm"),
        }
    elif kind == "box_beam":
        aliases = {
            "length_mm": ("length", "length mm", "envelope length"),
            "outer_width_mm": ("outer width", "outer width mm", "width", "envelope width"),
            "outer_height_mm": ("outer height", "outer height mm", "height", "section height"),
            "wall_thickness_mm": ("wall thickness", "wall thickness mm", "thickness", "envelope thickness"),
        }
    else:
        aliases = {
            "length_mm": ("length", "length mm", "envelope length"),
            "width_mm": ("width", "width mm", "envelope width"),
            "thickness_mm": ("thickness", "thickness mm", "envelope thickness"),
        }

    def normalized_name(value: Any) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))

    def text_dimension(names: tuple[str, ...]) -> dict[str, str] | None:
        """Read an explicitly labeled dimension from a refinement sentence.

        Requirements extraction can omit a value even though the user supplied
        it in the latest refinement. Keep this fallback narrow: it only accepts
        a number immediately after a known dimension label, and leaves the
        canonical dimension validation to the normal derivation path.
        """
        number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        unit = r"(mm|millimeters?|millimetres?|cm|m|in|inches?)?"
        for name in sorted(names, key=len, reverse=True):
            label = r"\s+".join(re.escape(part) for part in name.split())
            pattern = re.compile(
                rf"\b{label}\b\s*(?::|=|\bis\b)?\s*{number}\s*{unit}(?=\b|$|[.,;])",
                re.IGNORECASE,
            )
            match = pattern.search(user_request)
            if match:
                return {"value": match.group(1), "unit": match.group(2) or "mm"}
        return None

    for target, names in aliases.items():
        if _geometry_get(enriched, target) is not None:
            continue
        normalized_aliases = {normalized_name(name) for name in names}
        match = next(
            (
                item
                for item in parameters
                if any(
                    normalized_name(item.get("name", "")) == alias
                    or normalized_name(item.get("name", "")).endswith(f" {alias}")
                    for alias in normalized_aliases
                )
            ),
            None,
        )
        if match is not None and match.get("value") is not None:
            enriched[target] = {"value": match["value"], "unit": match.get("unit") or "mm"}
        else:
            textual_value = text_dimension(names)
            if textual_value is not None:
                enriched[target] = textual_value

    if kind == "wing_rib":
        profile_parameter_aliases = {
            "airfoil_thickness_percent": ("airfoil thickness percent", "airfoil thickness"),
            "airfoil_camber_percent": ("airfoil camber percent", "airfoil camber"),
            "airfoil_camber_position_percent": (
                "airfoil camber position percent", "airfoil camber position"
            ),
        }
        for target, names in profile_parameter_aliases.items():
            if enriched.get(target) is not None:
                continue
            normalized_aliases = {normalized_name(name) for name in names}
            match = next(
                (
                    item
                    for item in parameters
                    if any(
                        normalized_name(item.get("name", "")) == alias
                        or normalized_name(item.get("name", "")).endswith(f" {alias}")
                        for alias in normalized_aliases
                    )
                ),
                None,
            )
            if match is not None and match.get("value") is not None:
                try:
                    enriched[target] = float(match["value"])
                except (TypeError, ValueError):
                    pass

    textual_sources = [user_request]
    textual_sources.extend(
        f"{item.get('name', '')}: {item.get('value', '')} {item.get('unit') or ''}"
        for item in parameters
    )
    if isinstance(extraction, dict):
        for key in ("explicit_requirements", "available_specifications"):
            value = extraction.get(key)
            if isinstance(value, list):
                textual_sources.extend(str(item) for item in value)
    for key in ("explicit_requirements", "available_specifications"):
        value = design_specification.get(key)
        if isinstance(value, list):
            textual_sources.extend(str(item) for item in value)
    if kind == "wing_rib" and not enriched.get("airfoil_designation") and not enriched.get("airfoil"):
        profile_match = re.search(r"\bNACA\s*[- ]?\s*(\d{4})\b", " ".join(textual_sources), re.IGNORECASE)
        if profile_match:
            enriched["airfoil_designation"] = profile_match.group(1)

    return enriched


def _derive_wing_rib(
    geometry: dict[str, Any],
    *,
    component_identity: str,
    material: MaterialReference,
    source_label: str,
    requirement_references: list[str],
) -> tuple[GeometrySpecificationV1 | None, list[str], list[str]]:
    issues: list[str] = []
    chord_raw = _geometry_get(geometry, "chord_mm")
    if chord_raw is None and isinstance(geometry.get("airfoil"), dict):
        chord_raw = geometry["airfoil"].get("chord_mm")
    height_raw = None
    for key in ("height_mm", "span_mm", "envelope_height_mm", "rib_height_mm"):
        if _geometry_get(geometry, key) is not None:
            height_raw = _geometry_get(geometry, key)
            break
    thickness_raw = None
    for key in ("sheet_thickness_mm", "thickness_mm"):
        if _geometry_get(geometry, key) is not None:
            thickness_raw = _geometry_get(geometry, key)
            break
    dim_values: dict[str, float] = {}
    for key, raw, label in (
        ("chord_mm", chord_raw, "chord_mm"),
        ("height_mm", height_raw, "height_mm (or span_mm)"),
        ("sheet_thickness_mm", thickness_raw, "sheet_thickness_mm (or thickness_mm)"),
    ):
        if raw is None:
            issues.append(f"Wing-rib geometry is missing the critical dimension '{label}'.")
        else:
            try:
                dim_values[key] = _finite_positive(raw, label)
            except ValueError as exc:
                issues.append(str(exc))
    airfoil_params, airfoil_issues = _naca_parameters(geometry)
    issues.extend(airfoil_issues)
    if issues or airfoil_params is None:
        return None, issues, []
    dim_values.update(airfoil_params)
    try:
        profile = profile_from_dimensions(dim_values)
    except Exception as exc:
        issues.append(f"Wing-rib profile generation failed: {exc}")
        return None, issues, []
    explicit_features = _derive_wing_rib_features(geometry.get("features"), profile, issues)
    if issues:
        return None, issues, []
    base_features = [
        GeometryFeature(
            feature_id="outer-profile",
            feature_type="base_section",
            description=f"NACA 4-digit outer profile (chord {dim_values['chord_mm']} mm, height {dim_values['height_mm']} mm).",
            parameters={
                "shape": "naca4",
                "chord_mm": dim_values["chord_mm"],
                "height_mm": dim_values["height_mm"],
                "airfoil_thickness_percent": dim_values["airfoil_thickness_percent"],
                "airfoil_camber_percent": dim_values["airfoil_camber_percent"],
                "airfoil_camber_position_percent": dim_values["airfoil_camber_position_percent"],
                "airfoil_sample_points": dim_values["airfoil_sample_points"],
            },
        ),
        GeometryFeature(
            feature_id="sheet-thickness",
            feature_type="thickness",
            description="Constant-thickness sheet extrusion along Z.",
            parameters={"sheet_thickness_mm": dim_values["sheet_thickness_mm"]},
        ),
    ]
    features = base_features + explicit_features
    if not explicit_features:
        assumptions_note = (
            "No discrete rib features (spar openings, lightening holes, flanges, stiffeners or "
            "fastener pattern) were specified; a plain airfoil web was generated for the declared envelope."
        )
    else:
        assumptions_note = None
    try:
        constraints, constraint_assumptions, constraints_approval = _normal_constraints(
            geometry.get("manufacturing_constraints", geometry.get("constraints"))
        )
    except ValueError as exc:
        return None, [str(exc)], []
    assumptions: list[str] = []
    if assumptions_note:
        assumptions.append(assumptions_note)
    if material.source == "not_specified":
        assumptions.append("Material reference was not specified; material selection remains with the Materials Agent.")
        constraints_approval = True
    assumptions.extend(constraint_assumptions)
    raw_assumptions = geometry.get("assumptions")
    if isinstance(raw_assumptions, list):
        assumptions.extend(str(item) for item in raw_assumptions)
    approval_required = bool(assumptions) and (
        constraints_approval or bool(raw_assumptions) or assumptions_note is not None
    )
    try:
        spec = GeometrySpecificationV1(
            geometry_id=str(geometry.get("geometry_id") or f"wing-rib-{uuid4().hex[:12]}"),
            component_identity=component_identity,
            geometry_kind="wing_rib",
            builder_id="naca_wing_rib_v1",
            coordinate_system=CoordinateSystem(
                name="wing_rib_xy_profile_z_thickness",
                origin_mm=(0.0, 0.0, 0.0),
                description=(
                    "X: chord from leading edge (0) to trailing edge (chord_mm); Y: rib height centred on "
                    "the declared envelope (-height_mm/2 to +height_mm/2); Z: sheet thickness from 0 to sheet_thickness_mm."
                ),
            ),
            dimensions=Dimensions(values=dim_values),
            material_reference=material,
            features=features,
            manufacturing_constraints=constraints,
            design_basis=GeometryDesignBasis(
                source="canonical_input" if source_label == "top_level_geometry" else "design_specification",
                requirement_references=requirement_references,
                assumptions=assumptions,
                clarification_questions=[],
                approval_required=approval_required,
            ),
        )
    except Exception as exc:
        return None, [f"Canonical geometry specification could not be formed: {exc}"], []
    return spec, [], assumptions


def _derive_prismatic(
    geometry: dict[str, Any],
    *,
    kind: str,
    component_identity: str,
    material: MaterialReference,
    requirement_references: list[str],
) -> tuple[GeometrySpecificationV1 | None, list[str], list[str]]:
    issues: list[str] = []
    required = {
        "rectangular_plate": ("length_mm", "width_mm", "thickness_mm"),
        "i_beam": ("length_mm", "height_mm", "flange_width_mm", "web_thickness_mm", "flange_thickness_mm"),
        "box_beam": ("length_mm", "outer_width_mm", "outer_height_mm", "wall_thickness_mm"),
    }[kind]
    dim_values: dict[str, float] = {}
    for key in required:
        raw = _geometry_get(geometry, key)
        if raw is None:
            issues.append(f"Geometry is missing the critical dimension '{key}'.")
        else:
            try:
                dim_values[key] = _finite_positive(raw, key)
            except ValueError as exc:
                issues.append(str(exc))
    if issues:
        return None, issues, []
    builder = {"rectangular_plate": "box_v1", "i_beam": "i_beam_v1", "box_beam": "box_beam_v1"}[kind]
    features: list[GeometryFeature] = []
    if kind == "rectangular_plate":
        features = [
            GeometryFeature(
                feature_id="base-section", feature_type="base_section",
                description="Rectangular base section.",
                parameters={"shape": "rectangle", "length_mm": dim_values["length_mm"],
                            "width_mm": dim_values["width_mm"]},
            ),
            GeometryFeature(
                feature_id="extrusion", feature_type="extrusion",
                description="Prismatic extrusion through the declared thickness.",
                parameters={"axis": "Z", "depth_mm": dim_values["thickness_mm"]},
            ),
        ]
    elif kind == "i_beam":
        features = [
            GeometryFeature(
                feature_id="web", feature_type="cross_section",
                description="Centered vertical web.",
                parameters={"shape": "rectangle", "length_mm": dim_values["length_mm"],
                            "height_mm": dim_values["height_mm"], "thickness_mm": dim_values["web_thickness_mm"]},
            ),
            GeometryFeature(
                feature_id="flange-pair", feature_type="flange", quantity=2,
                description="Top and bottom flanges.",
                parameters={"shape": "rectangle", "length_mm": dim_values["length_mm"],
                            "width_mm": dim_values["flange_width_mm"],
                            "thickness_mm": dim_values["flange_thickness_mm"]},
            ),
            GeometryFeature(
                feature_id="extrusion", feature_type="extrusion",
                parameters={"axis": "Z", "depth_mm": dim_values["length_mm"]},
            ),
        ]
    else:
        features = [
            GeometryFeature(
                feature_id="outer-section", feature_type="base_section",
                description="Outer rectangular tube section.",
                parameters={"shape": "rectangle", "outer_width_mm": dim_values["outer_width_mm"],
                            "outer_height_mm": dim_values["outer_height_mm"]},
            ),
            GeometryFeature(
                feature_id="inner-cutout", feature_type="cutout",
                description="Inner rectangular void leaving the declared wall thickness.",
                parameters={"shape": "rectangle", "wall_thickness_mm": dim_values["wall_thickness_mm"]},
            ),
            GeometryFeature(
                feature_id="extrusion", feature_type="extrusion",
                parameters={"axis": "Z", "depth_mm": dim_values["length_mm"]},
            ),
        ]
    try:
        constraints, constraint_assumptions, constraints_approval = _normal_constraints(
            geometry.get("manufacturing_constraints", geometry.get("constraints"))
        )
    except ValueError as exc:
        return None, [str(exc)], []
    assumptions: list[str] = []
    if material.source == "not_specified":
        assumptions.append("Material reference was not specified; material selection remains with the Materials Agent.")
        constraints_approval = True
    assumptions.extend(constraint_assumptions)
    try:
        spec = GeometrySpecificationV1(
            geometry_id=str(geometry.get("geometry_id") or f"{kind}-{uuid4().hex[:12]}"),
            component_identity=component_identity,
            geometry_kind=kind,  # type: ignore[arg-type]
            builder_id=builder,  # type: ignore[arg-type]
            dimensions=Dimensions(values=dim_values),
            material_reference=material,
            features=features,
            manufacturing_constraints=constraints,
            design_basis=GeometryDesignBasis(
                source="design_specification",
                requirement_references=requirement_references,
                assumptions=assumptions,
                clarification_questions=[],
                approval_required=bool(assumptions) and constraints_approval,
            ),
        )
    except Exception as exc:
        return None, [f"Canonical geometry specification could not be formed: {exc}"], []
    return spec, [], assumptions


def derive_geometry_specification(
    design_specification: dict[str, Any],
    *,
    user_request: str = "",
) -> tuple[GeometrySpecificationV1 | None, list[str], list[str]]:
    """Build the single canonical geometry spec, or return clarification issues.

    Returns ``(spec, issues, assumptions)``. Only supplied values are treated
    as critical dimensions. Missing critical values produce explicit issues;
    missing non-critical manufacturing limits are recorded as assumptions and
    mark the specification for approval.
    """

    if not isinstance(design_specification, dict):
        return None, ["design_specification must be an object."], []
    geometry, source_label = _extract_geometry_source(design_specification)
    if geometry is None:
        return None, [
            "No geometry definition was supplied. Provide an explicit geometry section with "
            "component dimensions and feature parameters before generating CAD artifacts."
        ], []

    if "schema_version" in geometry:
        try:
            spec = GeometrySpecificationV1.model_validate(geometry)
        except Exception as exc:
            errors = getattr(exc, "errors", None)
            if callable(errors):
                details = "; ".join(
                    f"{'.'.join(str(part) for part in item.get('loc', []))}: {item.get('msg')}"
                    for item in errors(include_url=False)
                )
                return None, [f"Canonical geometry specification is invalid: {details}"], []
            return None, [f"Canonical geometry specification is invalid: {exc}"], []
        return spec, [], list(spec.design_basis.assumptions)

    raw_kind = geometry.get("geometry_type") or geometry.get("kind") or geometry.get("component_identity")
    kind = _clean_geometry_kind(raw_kind)
    if kind is None:
        # Try component_type from requirements/design_specification as a fallback.
        component_identity = design_specification.get("component_identity", {})
        if isinstance(component_identity, dict):
            component_type = component_identity.get("component_type")
        elif isinstance(component_identity, str):
            component_type = component_identity
        else:
            component_type = None
        if component_type:
            kind = COMPONENT_TYPE_TO_GEOMETRY_KIND.get(
                str(component_type).strip().casefold().replace("-", "_").replace(" ", "_")
            )
    if kind is None:
        if any(key in geometry for key in ("chord_mm", "airfoil", "airfoil_designation")):
            kind = "wing_rib"
        elif all(key in geometry for key in ("length_mm", "width_mm", "thickness_mm")):
            kind = "rectangular_plate"
        elif all(key in geometry for key in ("length_mm", "outer_width_mm", "outer_height_mm")):
            kind = "box_beam"
        elif all(key in geometry for key in ("length_mm", "flange_width_mm", "web_thickness_mm")):
            kind = "i_beam"
    if kind is None:
        return None, [
            "Geometry definition does not identify a supported geometry kind "
            "(wing_rib, box/rectangular_plate, i_beam or box_beam). "
            "Specify geometry_type or a component_type such as 'Wing rib', 'I-beam', "
            "'Box beam', or 'Rectangular plate'."
        ], []

    geometry = _enrich_geometry_from_explicit_requirements(
        geometry, design_specification, user_request, kind
    )

    # Map conversation dimension names (length_mm, width_mm, thickness_mm, span_mm)
    # to geometry derivation parameter names based on geometry kind.
    dimension_map = {
        "wing_rib": {
            "length_mm": "chord_mm",
            "width_mm": "height_mm",
            "height_mm": "height_mm",
            "thickness_mm": "sheet_thickness_mm",
            "span_mm": "span_mm",
        },
        "i_beam": {
            "length_mm": "length_mm",
            "width_mm": "flange_width_mm",
            "thickness_mm": "web_thickness_mm",
            "height_mm": "height_mm",
            "flange_width_mm": "flange_width_mm",
            "web_thickness_mm": "web_thickness_mm",
            "flange_thickness_mm": "flange_thickness_mm",
            "span_mm": "span_mm",
        },
        "box_beam": {
            "length_mm": "length_mm",
            "width_mm": "outer_width_mm",
            "thickness_mm": "wall_thickness_mm",
            "span_mm": "span_mm",
        },
        "rectangular_plate": {
            "length_mm": "length_mm",
            "width_mm": "width_mm",
            "thickness_mm": "thickness_mm",
            "span_mm": "span_mm",
        },
    }
    dim_map = dimension_map.get(kind, {})

    # Build normalized geometry dict with mapped dimension names.
    # The conversation agent puts dimensions under geometry.envelope with
    # generic names (length_mm, width_mm, thickness_mm, span_mm). Map them
    # to the kind-specific names expected by _derive_wing_rib/_derive_prismatic.
    envelope = geometry.get("envelope", {}) if isinstance(geometry.get("envelope"), dict) else {}
    normalized_geometry = {}
    # Copy non-dimension fields from geometry as-is.
    for key in geometry:
        if key != "envelope":
            normalized_geometry[key] = geometry[key]
    # Map dimension names from the envelope (and generic top-level names) to
    # geometry derivation names. Explicit kind-specific top-level values win.
    for src_key, dst_key in dim_map.items():
        if normalized_geometry.get(dst_key) is not None:
            continue
        mapped = _geometry_number(normalized_geometry.get(src_key))
        if mapped is None:
            mapped = _geometry_number(envelope.get(src_key))
        if mapped is None:
            base_key = src_key[:-3] if src_key.endswith("_mm") else src_key
            mapped = _geometry_number(envelope.get(base_key))
        if mapped is not None:
            normalized_geometry[dst_key] = mapped
    # Unwrap any dict-wrapped top-level dimension values as well.
    for key in list(normalized_geometry):
        if key.endswith("_mm"):
            normalized_geometry[key] = _geometry_number(normalized_geometry[key])

    component_identity = str(
        geometry.get("component_identity") or design_specification.get("component_identity")
        or geometry.get("component_name") or ("wing_rib" if kind == "wing_rib" else kind.replace("_", " "))
    )
    material = _material_from_context(design_specification, normalized_geometry, source_label)
    refs_raw = geometry.get("requirement_references") or design_specification.get("explicit_requirements") or []
    refs = [str(item) for item in refs_raw] if isinstance(refs_raw, list) else []
    if not refs and user_request:
        refs = [f"user_request: {user_request[:500]}"]
    if kind == "wing_rib":
        return _derive_wing_rib(
            normalized_geometry,
            component_identity=component_identity,
            material=material,
            source_label=source_label,
            requirement_references=refs,
        )
    return _derive_prismatic(
        normalized_geometry,
        kind=kind,
        component_identity=component_identity,
        material=material,
        requirement_references=refs,
    )
