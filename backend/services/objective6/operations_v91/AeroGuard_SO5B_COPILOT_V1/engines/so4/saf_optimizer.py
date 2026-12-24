
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


CONFIG_PATH = (
    Path(__file__).parent
    / "optimization_config.json"
)


def load_config():

    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def optimize_saf(
    total_fuel_t=None,
    budget_musd=None,
    required_blend=None,
    resource_multiplier=1.0,
    objective="max_abatement",
    resource_overrides=None,
    jet_price_usd_kg=None,
    saf_price_multiplier=1.0,
    max_saf_fraction=None,
    config=None
):

    cfg = load_config() if config is None else config

    total_fuel_t = (
        cfg["default_total_fuel_t"]
        if total_fuel_t is None
        else float(total_fuel_t)
    )

    total_fuel_kt = total_fuel_t / 1000

    if not np.isfinite(total_fuel_kt) or total_fuel_kt <= 0:
        raise ValueError("Total fuel must be positive")

    if not np.isfinite(resource_multiplier) or resource_multiplier < 0:
        raise ValueError("Invalid resource multiplier")

    if not np.isfinite(saf_price_multiplier) or saf_price_multiplier <= 0:
        raise ValueError("Invalid SAF price multiplier")

    blend_cap = (
        cfg["max_saf_fraction"]
        if max_saf_fraction is None
        else float(max_saf_fraction)
    )

    if not 0 <= blend_cap <= cfg["max_saf_fraction"]:
        raise ValueError("Invalid maximum SAF fraction")

    jet_price = (
        cfg["jet_price_usd_kg"]
        if jet_price_usd_kg is None
        else float(jet_price_usd_kg)
    )

    if not np.isfinite(jet_price) or jet_price < 0:
        raise ValueError("Invalid Jet-A1 price")

    pathways = cfg["pathways"]
    n = len(pathways)

    prices = (
        np.asarray(cfg["saf_prices_usd_kg"])
        * saf_price_multiplier
    )

    cost = prices - jet_price

    abatement = (
        cfg["fuel_lhv_mj_kg"]
        * (
            cfg["jet_lcef"]
            - np.asarray(cfg["saf_lcef"])
        )
        / 1000
    )

    A = np.asarray(
        cfg["constraint_matrix"],
        dtype=float
    ).copy()

    b = np.asarray(
        cfg["constraint_limits"],
        dtype=float
    ).copy()

    names = cfg["constraint_names"]

    # Recalculate blending limit for new fuel demand.

    b[0] = total_fuel_kt * blend_cap

    # Apply resource stress assumptions.

    b[1:] *= resource_multiplier

    # Optional explicit resource constraints.

    if resource_overrides:

        for name, value in resource_overrides.items():

            if name not in names[1:]:
                raise ValueError(
                    f"Unknown resource: {name}"
                )

            value = float(value)

            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid resource limit")

            b[names.index(name)] = value

    resource_A = A.copy()
    resource_b = b.copy()

    bounds = [
        (
            0,
            total_fuel_kt * min(limit, blend_cap)
        )
        for limit in cfg["individual_blend_limits"]
    ]

    if budget_musd is not None:

        budget_musd = float(budget_musd)

        if not np.isfinite(budget_musd) or budget_musd < 0:
            raise ValueError("Invalid budget")

        A = np.vstack([A, cost])
        b = np.append(b, budget_musd)

    A_eq = None
    b_eq = None

    if required_blend is not None:

        required_blend = float(required_blend)

        if not 0 <= required_blend <= blend_cap:
            raise ValueError("Invalid SAF blend")

        A_eq = np.ones((1, n))

        b_eq = np.array([
            total_fuel_kt * required_blend
        ])

    if objective == "max_abatement":

        c = -abatement

    elif objective == "min_cost":

        c = cost

    else:

        raise ValueError("Unknown objective")

    result = linprog(
        c=c,
        A_ub=A,
        b_ub=b,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if not result.success:

        return {
            "success": False,
            "message": str(result.message)
        }

    x = result.x

    if not np.all(A @ x <= b + 1e-6):
        raise RuntimeError("Constraint violation")

    if A_eq is not None:
        if not np.allclose(A_eq @ x, b_eq):
            raise RuntimeError("Blend target violation")

    avoided_kt = float(abatement @ x)

    baseline_co2e_kt = (
        total_fuel_kt
        * cfg["fuel_lhv_mj_kg"]
        * cfg["jet_lcef"]
        / 1000
    )

    incremental_cost = float(cost @ x)

    baseline_cost = total_fuel_kt * jet_price

    return {

        "success": True,

        "total_fuel_t": total_fuel_t,

        "saf_required_t":
            float(x.sum() * 1000),

        "jet_required_t":
            float((total_fuel_kt - x.sum()) * 1000),

        "saf_blend_pct":
            float(x.sum() / total_fuel_kt * 100),

        "avoided_co2e_t":
            avoided_kt * 1000,

        "remaining_co2e_t":
            (baseline_co2e_kt - avoided_kt) * 1000,

        "reduction_pct":
            avoided_kt / baseline_co2e_kt * 100,

        "incremental_cost_musd":
            incremental_cost,

        "total_cost_musd":
            baseline_cost + incremental_cost,

        "abatement_cost_usd_tco2e":
            incremental_cost / avoided_kt * 1000
            if avoided_kt > 1e-9 else None,

        "allocations_t": {
            pathway: float(quantity * 1000)
            for pathway, quantity in zip(pathways, x)
        },

        "resource_usage": [
            {
                "constraint": name,
                "unit": unit,
                "used": float(used),
                "limit": float(limit)
            }

            for name, unit, used, limit in zip(
                names,
                cfg["constraint_units"],
                resource_A @ x,
                resource_b
            )
        ],

        "actual_supply_verified": False,

        "operational_feasibility_verified": False
    }
