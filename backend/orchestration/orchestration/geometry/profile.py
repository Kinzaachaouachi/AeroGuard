"""Deterministic NACA 4-digit profile generation shared by validation and CAD."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AirfoilProfile:
    upper: list[tuple[float, float]]
    lower: list[tuple[float, float]]
    camber: list[tuple[float, float]]
    chord_mm: float
    height_mm: float
    thickness_percent: float
    camber_percent: float
    camber_position_percent: float

    @property
    def outer_loop(self) -> list[tuple[float, float]]:
        # Upper trailing edge to leading edge, then lower leading edge to trailing edge.
        return list(self.upper) + list(reversed(self.lower[1:-1]))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        points = self.upper + self.lower
        return (
            min(x for x, _ in points),
            min(y for _, y in points),
            max(x for x, _ in points),
            max(y for _, y in points),
        )

    def midline_y(self, x_mm: float) -> float:
        return _interp(self.camber, x_mm)

    def half_height_at(self, x_mm: float) -> tuple[float, float]:
        """Return (lower_y, upper_y) of the scaled profile at chord x."""
        return _interp(self.lower, x_mm), _interp(self.upper, x_mm)


def _interp(points: list[tuple[float, float]], x: float) -> float:
    if not points:
        raise ValueError("Profile has no points.")
    ordered = sorted(points, key=lambda item: item[0])
    if x <= ordered[0][0]:
        return ordered[0][1]
    if x >= ordered[-1][0]:
        return ordered[-1][1]
    lo, hi = 0, len(ordered) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ordered[mid][0] <= x:
            lo = mid
        else:
            hi = mid
    x0, y0 = ordered[lo]
    x1, y1 = ordered[hi]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def generate_naca4_scaled_profile(
    *,
    chord_mm: float,
    height_mm: float,
    thickness_percent: float,
    camber_percent: float,
    camber_position_percent: float,
    n_points: int = 81,
    cosine_spacing: bool = True,
) -> AirfoilProfile:
    """Generate a closed NACA 4-digit shape mapped into the declared envelope.

    The upper/lower surface offsets are generated with the NACA 4-digit
    thickness/camber equations for the requested chord and then uniformly
    scaled in the chord-normal direction so that the outer profile exactly
    fills ``height_mm``.  This keeps the feature envelope explicit in the
    canonical specification instead of silently changing the declared height.
    """

    if not (math.isfinite(chord_mm) and chord_mm > 0):
        raise ValueError("chord_mm must be positive and finite.")
    if not (math.isfinite(height_mm) and height_mm > 0):
        raise ValueError("height_mm must be positive and finite.")
    if not (0 < thickness_percent <= 40):
        raise ValueError("thickness_percent must be in (0, 40].")
    if not (0 <= camber_percent <= 10):
        raise ValueError("camber_percent must be in [0, 10].")
    if not (0 < camber_position_percent < 100):
        raise ValueError("camber_position_percent must be in (0, 100).")
    if not (9 <= n_points <= 201):
        raise ValueError("n_points must be between 9 and 201.")

    m = camber_percent / 100.0
    p = camber_position_percent / 100.0
    t = thickness_percent / 100.0

    raw_upper: list[tuple[float, float]] = []
    raw_lower: list[tuple[float, float]] = []
    for index in range(n_points):
        if cosine_spacing:
            xc = 0.5 * (1.0 - math.cos(math.pi * index / (n_points - 1)))
        else:
            xc = index / (n_points - 1)
        x = xc * chord_mm
        closed = 0.1036 if index == n_points - 1 else 0.1015
        yt = 5.0 * t * chord_mm * (
            0.2969 * math.sqrt(max(xc, 0.0))
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - closed * xc**4
        )
        if m > 0 and p > 0:
            if xc < p:
                yc = m / p**2 * (2.0 * p * xc - xc**2)
                dy = 2.0 * m / p**2 * (p - xc)
            else:
                yc = m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2)
                dy = 2.0 * m / (1.0 - p) ** 2 * (p - xc)
        else:
            yc = 0.0
            dy = 0.0
        theta = math.atan(dy)
        upper = (x - yt * math.sin(theta), yc * chord_mm + yt * math.cos(theta))
        lower = (x + yt * math.sin(theta), yc * chord_mm - yt * math.cos(theta))
        raw_upper.append(upper)
        raw_lower.append(lower)

    all_y = [y for _, y in raw_upper + raw_lower]
    raw_min, raw_max = min(all_y), max(all_y)
    if raw_max - raw_min <= 1e-12:
        raise ValueError("Airfoil profile is degenerate.")
    scale = height_mm / (raw_max - raw_min)
    mid = 0.5 * (raw_min + raw_max)

    def _map(point: tuple[float, float]) -> tuple[float, float]:
        return (point[0], (point[1] - mid) * scale)

    upper = [_map(point) for point in raw_upper]
    lower = [_map(point) for point in raw_lower]
    # Camber line at the same chord stations as the scaled profile.
    camber: list[tuple[float, float]] = []
    for index in range(n_points):
        if cosine_spacing:
            xc = 0.5 * (1.0 - math.cos(math.pi * index / (n_points - 1)))
        else:
            xc = index / (n_points - 1)
        x = xc * chord_mm
        if m > 0 and p > 0:
            yc = (m / p**2 * (2.0 * p * xc - xc**2) if xc < p
                  else m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2))
        else:
            yc = 0.0
        camber.append((x, (yc * chord_mm - mid) * scale))

    return AirfoilProfile(
        upper=upper,
        lower=lower,
        camber=camber,
        chord_mm=chord_mm,
        height_mm=height_mm,
        thickness_percent=thickness_percent,
        camber_percent=camber_percent,
        camber_position_percent=camber_position_percent,
    )


def profile_from_dimensions(dimensions: dict[str, float]) -> AirfoilProfile:
    return generate_naca4_scaled_profile(
        chord_mm=float(dimensions["chord_mm"]),
        height_mm=float(dimensions["height_mm"]),
        thickness_percent=float(dimensions["airfoil_thickness_percent"]),
        camber_percent=float(dimensions["airfoil_camber_percent"]),
        camber_position_percent=float(dimensions["airfoil_camber_position_percent"]),
        n_points=int(dimensions["airfoil_sample_points"]),
    )
