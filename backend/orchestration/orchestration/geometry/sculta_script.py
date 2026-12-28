"""Deterministic conversion of a canonical geometry spec into Sculta script.

The Sculta worker only accepts a validated ``GeometrySpecificationV1`` from the
Geometry Agent.  LLM agents never supply raw Sculta scripts or arbitrary
operation arguments; every geometric instruction is derived here from the
canonical dimensions and feature parameters.
"""

from __future__ import annotations

import math
from typing import Any

from .profile import AirfoilProfile, profile_from_dimensions
from .spec import GeometryFeature, GeometrySpecificationV1


def _fmt(value: float) -> str:
    rounded = round(float(value), 4)
    if rounded == 0:
        rounded = 0.0
    return repr(rounded)


def _fmt_point(point: tuple[float, float] | list[float]) -> str:
    return f"[{_fmt(point[0])},{_fmt(point[1])}]"


def _fmt_loop(points: list[tuple[float, float]]) -> str:
    return "[" + ",".join(_fmt_point(point) for point in points) + "]"


def _interp(points: list[tuple[float, float]], x: float) -> float:
    ordered = sorted(points, key=lambda item: item[0])
    if x <= ordered[0][0]:
        return ordered[0][1]
    if x >= ordered[-1][0]:
        return ordered[-1][1]
    for (x0, y0), (x1, y1) in zip(ordered, ordered[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ordered[-1][1]


def _circle_points(center: tuple[float, float], radius: float, count: int = 24) -> list[tuple[float, float]]:
    return [
        (
            center[0] + radius * math.cos(2.0 * math.pi * index / count),
            center[1] + radius * math.sin(2.0 * math.pi * index / count),
        )
        for index in range(count)
    ]


def _rounded_rect_points(
    center: tuple[float, float],
    width: float,
    height: float,
    radius: float,
    per_corner: int = 5,
) -> list[tuple[float, float]]:
    cx, cy = center
    half_w, half_h = width / 2.0, height / 2.0
    r = max(0.0, min(radius, half_w, half_h))
    if r <= 1e-9:
        return [
            (cx - half_w, cy - half_h),
            (cx + half_w, cy - half_h),
            (cx + half_w, cy + half_h),
            (cx - half_w, cy + half_h),
        ]
    corners = (
        (cx + half_w - r, cy - half_h + r, -math.pi / 2.0),
        (cx + half_w - r, cy + half_h - r, 0.0),
        (cx - half_w + r, cy + half_h - r, math.pi / 2.0),
        (cx - half_w + r, cy - half_h + r, math.pi),
    )
    points: list[tuple[float, float]] = []
    for corner_x, corner_y, start in corners:
        for step in range(per_corner + 1):
            angle = start + (math.pi / 2.0) * step / per_corner
            points.append((corner_x + r * math.cos(angle), corner_y + r * math.sin(angle)))
    return points


def _feature_holes(features: list[GeometryFeature]) -> list[tuple[str, list[tuple[float, float]]]]:
    """Return (label, closed_loop) for every realized through cut feature."""

    holes: list[tuple[str, list[tuple[float, float]]]] = []
    for feature in features:
        params = feature.parameters
        ftype = feature.feature_type
        if ftype == "spar_opening":
            center = params.get("center_mm")
            if not center or len(center) != 2:
                continue
            holes.append((
                feature.feature_id,
                _rounded_rect_points(
                    (float(center[0]), float(center[1])),
                    float(params.get("width_mm", 0.0)),
                    float(params.get("height_mm", 0.0)),
                    float(params.get("corner_radius_mm", 0.0)),
                ),
            ))
        elif ftype == "lightening_hole":
            center = params.get("center_mm")
            diameter = float(params.get("diameter_mm", 0.0))
            if not center or len(center) != 2 or diameter <= 0:
                continue
            holes.append((
                feature.feature_id,
                _circle_points((float(center[0]), float(center[1])), diameter / 2.0),
            ))
        elif ftype == "fastener_pattern":
            diameter = float(params.get("hole_diameter_mm", 0.0))
            if diameter <= 0:
                continue
            for index, point in enumerate(params.get("points_mm", [])):
                if isinstance(point, (list, tuple)) and len(point) == 2:
                    holes.append((
                        f"{feature.feature_id}[{index}]",
                        _circle_points((float(point[0]), float(point[1])), diameter / 2.0),
                    ))
        elif ftype in {"hole", "cutout", "slot"}:
            center = params.get("center_mm")
            if not center or len(center) != 2:
                continue
            if params.get("shape") == "circle" or "diameter_mm" in params:
                diameter = float(params.get("diameter_mm", 0.0))
                if diameter > 0:
                    holes.append((
                        feature.feature_id,
                        _circle_points((float(center[0]), float(center[1])), diameter / 2.0),
                    ))
            elif "width_mm" in params and "height_mm" in params:
                holes.append((
                    feature.feature_id,
                    _rounded_rect_points(
                        (float(center[0]), float(center[1])),
                        float(params["width_mm"]),
                        float(params["height_mm"]),
                        float(params.get("corner_radius_mm", 0.0)),
                    ),
                ))
    return holes


def _wing_rib_script(spec: GeometrySpecificationV1) -> list[str]:
    dims = spec.dimensions
    chord = dims["chord_mm"]
    height = dims["height_mm"]
    thickness = dims["sheet_thickness_mm"]
    profile: AirfoilProfile = profile_from_dimensions(dims.as_dict())
    outer = [tuple(point) for point in profile.outer_loop]
    holes = _feature_holes(spec.features)

    lines = [
        'units("mm")',
        f"_outer = {_fmt_loop(outer)}",
    ]
    if holes:
        hole_lists = "[" + ",".join(_fmt_loop(points) for _, points in holes) + "]"
        lines.append(f"_holes = {hole_lists}")
        lines.append(f"geometry = extrude2d(_outer, 0.0, {_fmt(thickness)}, holes=_holes)")
    else:
        lines.append(f"geometry = extrude2d(_outer, 0.0, {_fmt(thickness)})")

    # Flanges and stiffeners are realized as shallow machined pockets on both
    # faces of the sheet.  The perimeter rim (full sheet thickness) is the cap
    # flange; transverse full-thickness ligaments between pockets are the
    # stiffeners.  Cutting inside the declared envelope keeps the overall
    # bounding box exactly equal to the canonical dimensions.
    flange = next(
        (feature for feature in spec.features if feature.feature_type == "flange"),
        None,
    )
    if flange is not None:
        rim = float(flange.parameters.get("width_mm", 0.0))
        raw_depth = float(flange.parameters.get("pocket_depth_mm", 0.0))
        pocket_depth = min(raw_depth, max(0.0, thickness / 2.0 - 0.01))
        if rim > 0 and pocket_depth > 1e-6:
            step = 0.25
            candidate_x = [step * index for index in range(1, int(chord / step))]
            inner_x = [
                x for x in candidate_x
                if _interp(profile.upper, x) - rim > _interp(profile.lower, x) + rim + 0.2
            ]
            if inner_x:
                x_lo, x_hi = inner_x[0], inner_x[-1]
                stiffener_xs: list[float] = []
                stiffener_half = 0.0
                stiffener = next(
                    (feature for feature in spec.features if feature.feature_type == "stiffener"),
                    None,
                )
                if stiffener is not None:
                    stiffener_half = max(0.0, float(stiffener.parameters.get("width_mm", 0.0)) / 2.0)
                    for raw_x in stiffener.parameters.get("positions_x_mm", []) or []:
                        value = float(raw_x)
                        if x_lo + 1.0 < value < x_hi - 1.0:
                            stiffener_xs.append(value)
                stiffener_xs.sort()
                edges = [x_lo]
                for sx in stiffener_xs:
                    left, right = sx - stiffener_half, sx + stiffener_half
                    if left > edges[-1] + 0.5:
                        edges.extend([left, right])
                edges.append(x_hi)
                bay_index = 0
                for left, right in zip(edges[0::2], edges[1::2]):
                    if right - left < 0.75:
                        continue
                    samples = max(4, min(48, int(math.ceil((right - left) / 1.5))))
                    xs = [left + (right - left) * index / (samples - 1) for index in range(samples)]
                    top = [(x, _interp(profile.upper, x) - rim) for x in xs]
                    bottom = [(x, _interp(profile.lower, x) + rim) for x in xs]
                    if any(top[i][1] <= bottom[i][1] for i in range(len(xs))):
                        continue
                    loop = top + list(reversed(bottom))
                    lines.append(f"_bay{bay_index} = {_fmt_loop(loop)}")
                    lines.append(
                        f"_pocket{bay_index}_top = extrude2d(_bay{bay_index}, "
                        f"{_fmt(thickness - pocket_depth)}, {_fmt(thickness + pocket_depth)})"
                    )
                    lines.append(f"geometry = cut(geometry, _pocket{bay_index}_top)")
                    lines.append(
                        f"_pocket{bay_index}_bottom = extrude2d(_bay{bay_index}, "
                        f"{_fmt(-pocket_depth)}, {_fmt(pocket_depth)})"
                    )
                    lines.append(f"geometry = cut(geometry, _pocket{bay_index}_bottom)")
                    bay_index += 1
    return lines


def _prismatic_script(spec: GeometrySpecificationV1) -> list[str]:
    dims = spec.dimensions
    lines = ['units("mm")']
    if spec.geometry_kind == "rectangular_plate":
        length, width, thickness = dims["length_mm"], dims["width_mm"], dims["thickness_mm"]
        lines.append(
            f"geometry = box({_fmt(length)}, {_fmt(width)}, {_fmt(thickness)}, "
            f"at=[{_fmt(length / 2.0)},{_fmt(width / 2.0)},{_fmt(thickness / 2.0)}])"
        )
    elif spec.geometry_kind == "i_beam":
        length, height = dims["length_mm"], dims["height_mm"]
        flange_width, web_t, flange_t = (
            dims["flange_width_mm"], dims["web_thickness_mm"], dims["flange_thickness_mm"],
        )
        lines.append(
            f"_web = box({_fmt(length)}, {_fmt(height)}, {_fmt(web_t)}, "
            f"at=[{_fmt(length / 2.0)},0.0,0.0])"
        )
        offset = (height - flange_t) / 2.0
        lines.append(
            f"_flange_top = box({_fmt(length)}, {_fmt(flange_t)}, {_fmt(flange_width)}, "
            f"at=[{_fmt(length / 2.0)},{_fmt(offset)},0.0])"
        )
        lines.append(
            f"_flange_bottom = box({_fmt(length)}, {_fmt(flange_t)}, {_fmt(flange_width)}, "
            f"at=[{_fmt(length / 2.0)},{_fmt(-offset)},0.0])"
        )
        lines.append("geometry = add(add(_web, _flange_top), _flange_bottom)")
    else:  # box_beam
        length, outer_width, outer_height = dims["length_mm"], dims["outer_width_mm"], dims["outer_height_mm"]
        wall = dims["wall_thickness_mm"]
        inner_width, inner_height = outer_width - 2.0 * wall, outer_height - 2.0 * wall
        lines.append(
            f"_outer = box({_fmt(length)}, {_fmt(outer_width)}, {_fmt(outer_height)}, "
            f"at=[{_fmt(length / 2.0)},0.0,0.0])"
        )
        lines.append(
            f"_inner = box({_fmt(length + 2.0)}, {_fmt(inner_width)}, {_fmt(inner_height)}, "
            f"at=[{_fmt(length / 2.0)},0.0,0.0])"
        )
        lines.append("geometry = cut(_outer, _inner)")
    return lines


def build_sculta_script(spec: GeometrySpecificationV1 | dict[str, Any]) -> str:
    """Build the deterministic Sculta script for a validated canonical spec."""

    model = spec if isinstance(spec, GeometrySpecificationV1) else GeometrySpecificationV1.model_validate(spec)
    lines = _wing_rib_script(model) if model.geometry_kind == "wing_rib" else _prismatic_script(model)
    return "\n".join(lines) + "\n"


__all__ = ["build_sculta_script"]
