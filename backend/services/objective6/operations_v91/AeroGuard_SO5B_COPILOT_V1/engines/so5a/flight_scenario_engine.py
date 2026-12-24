
"""AeroGuard SO5-A — Exploratory scientific scenario engine."""

import json
import numpy as np
import pandas as pd

from pathlib import Path
from importlib.metadata import version
from itertools import product

from scipy.optimize import milp, Bounds, LinearConstraint

from openap import aero, Drag, Thrust, FuelFlow
from pycontrails.models.pcr import pcr as compute_pcr
from pycontrails.physics import thermo


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

CONFIG = json.loads(
    (ROOT / "engine_config.json").read_text()
)

for package, key in [
    ("openap", "openap_version"),
    ("pycontrails", "pycontrails_version")
]:

    if version(package) != CONFIG[key]:

        raise RuntimeError(
            f"Unexpected {package} version"
        )


JET_LCEF = CONFIG["jet_lcef_gco2e_mj"]
JET_PRICE_USD_KG = CONFIG["jet_price_usd_kg"]
FUEL_LHV_MJ_KG = CONFIG["fuel_lhv_mj_kg"]

ENGINE_EFFICIENCY = CONFIG["engine_efficiency"]
EI_H2O = CONFIG["ei_h2o"]
JET_COMBUSTION_HEAT = CONFIG["jet_combustion_heat"]
RH_WATER_MAX = CONFIG["rh_water_max"]

MS_PER_KT = CONFIG["ms_per_kt"]
R_AIR = CONFIG["r_air"]

BASELINE_FUEL_KG = CONFIG["baseline_fuel_kg"]
BASELINE_CO2E_KG = CONFIG["baseline_co2e_kg"]
BASELINE_COST_USD = CONFIG["baseline_cost_usd"]
BASELINE_DURATION_MIN = CONFIG["baseline_duration_min"]

baseline_ids = CONFIG["baseline_ids"]

optimization_candidates = pd.read_parquet(
    DATA / "optimization_candidates.parquet"
)

REFERENCES = pd.read_parquet(
    DATA / "reference_profiles.parquet"
).set_index("baseline_id")

MASS_OPTIONS = pd.read_parquet(
    DATA / "mass_options.parquet"
)

FUEL_CONFIGURATIONS = pd.read_csv(
    DATA / "fuel_configurations.csv"
)

FUELS = FUEL_CONFIGURATIONS.drop_duplicates(
    "fuel_pathway"
).set_index("fuel_pathway")

CATALOG = pd.read_parquet(
    DATA / "combined_scenarios.parquet"
)

STRATEGIES = pd.read_csv(
    DATA / "portfolio_strategies.csv"
)



def reconstruct_atmosphere(
    altitude_m,
    tas_ms,
    isa_deviation_k
):

    pressure_pa, density, temperature_k = aero.atmos(
        altitude_m,
        dT=isa_deviation_k
    )

    pressure_pa = float(np.asarray(pressure_pa).item())
    density = float(np.asarray(density).item())
    temperature_k = float(
        np.asarray(temperature_k).item()
    )

    mach = float(np.asarray(
        aero.tas2mach(
            tas_ms,
            altitude_m,
            dT=isa_deviation_k
        )
    ).item())

    cas_ms = float(np.asarray(
        aero.tas2cas(
            tas_ms,
            altitude_m,
            dT=isa_deviation_k
        )
    ).item())

    return {
        "temperature_k": temperature_k,
        "temperature_c": temperature_k - 273.15,
        "pressure_pa": pressure_pa,
        "density_kgm3": density,
        "mach": mach,
        "cas_ms": cas_ms,
        "cas_kt": cas_ms / MS_PER_KT
    }


def ground_speed_from_wind(
    tas_ms,
    along_wind_ms,
    crosswind_ms
):

    inputs = np.asarray([
        tas_ms,
        along_wind_ms,
        crosswind_ms
    ], dtype=float)

    if not np.isfinite(inputs).all():
        return np.nan

    if tas_ms <= 0:
        return np.nan

    if abs(crosswind_ms) >= tas_ms:
        return np.nan

    ground_speed = (
        np.sqrt(tas_ms**2 - crosswind_ms**2)
        + along_wind_ms
    )

    if ground_speed <= 0:
        return np.nan

    return float(ground_speed)


def effective_isa_deviation(
    altitude_m,
    temperature_k
):

    standard_temperature = float(np.asarray(
        aero.temperature(
            altitude_m,
            dT=0
        )
    ).item())

    return (
        temperature_k - standard_temperature
    )


def evaluate_contrail_conditions(
    temperature_k,
    specific_humidity,
    pressure_pa,
    efficiency=ENGINE_EFFICIENCY
):

    T = np.asarray(temperature_k, dtype=float)
    q = np.asarray(specific_humidity, dtype=float)
    p = np.asarray(pressure_pa, dtype=float)

    n = len(T)

    valid = (
        np.isfinite(T)
        & np.isfinite(q)
        & np.isfinite(p)
        & (T > 0)
        & (T < 273.15)
        & (q >= 0)
        & (q < 1)
        & (p > 0)
    )

    sac_values = np.full(n, np.nan)
    issr_values = np.full(n, np.nan)
    pcr_values = np.full(n, np.nan)
    rhi_values = np.full(n, np.nan)
    rhw_values = np.full(n, np.nan)

    if valid.any():

        rhi_values[valid] = thermo.rhi(
            q[valid], T[valid], p[valid]
        )

        rhw_values[valid] = thermo.rh(
            q[valid], T[valid], p[valid]
        )

        # Return order: PCR, SAC, ISSR.

        pcr_flag, sac_flag, issr_flag = compute_pcr(
            air_temperature=T[valid],
            specific_humidity=q[valid],
            air_pressure=p[valid],
            engine_efficiency=efficiency,
            ei_h2o=EI_H2O,
            q_fuel=JET_COMBUSTION_HEAT
        )

        pcr_values[valid] = pcr_flag
        sac_values[valid] = sac_flag
        issr_values[valid] = issr_flag

    # Conservative atmospheric screening.
    # Do not clamp or silently replace humidity.

    weather_ready = (
        valid
        & np.isfinite(rhw_values)
        & np.isfinite(rhi_values)
        & (rhw_values >= 0)
        & (rhw_values <= RH_WATER_MAX)
        & np.isin(pcr_values, [0, 1])
        & np.isin(sac_values, [0, 1])
        & np.isin(issr_values, [0, 1])
    )

    if weather_ready.any():

        assert np.array_equal(
            pcr_values[weather_ready].astype(bool),
            (
                sac_values[weather_ready].astype(bool)
                & issr_values[weather_ready].astype(bool)
            )
        )

    return pd.DataFrame({

        "sac": np.where(
            weather_ready, sac_values, np.nan
        ),

        "issr": np.where(
            weather_ready, issr_values, np.nan
        ),

        "pcr": np.where(
            weather_ready, pcr_values, np.nan
        ),

        "rhi_pct": rhi_values * 100,

        "rhw_pct": rhw_values * 100,

        "weather_screen_passed": weather_ready
    })


def _optimize_flight_saf_portfolio(
    budget_usd,
    max_positive_delay_min=2.0,
    max_portfolio_saf_fraction=0.30,
    mode="JOINT",
    pathway_caps_kg=None,
    candidates=None
):

    """
    Select exactly one flight-fuel configuration per segment.

    budget_usd:
        Maximum incremental fuel cost relative to Jet-A1
        historical reference.

    max_positive_delay_min:
        Maximum sum of positive duration increases.
        Faster segments cannot cancel slower segments.

    max_portfolio_saf_fraction:
        Maximum SAF mass fraction across the portfolio.

    mode:
        JOINT, SAF_ONLY or FLIGHT_ONLY.

    pathway_caps_kg:
        Optional hypothetical SAF quantity caps by pathway.
        No actual resource availability is assumed.
    """

    values = np.asarray([
        budget_usd,
        max_positive_delay_min,
        max_portfolio_saf_fraction
    ], dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite optimization constraints")

    if budget_usd < 0 or max_positive_delay_min < 0:
        raise ValueError("Budget and delay must be non-negative")

    if not 0 <= max_portfolio_saf_fraction <= 0.50:
        raise ValueError("Portfolio SAF fraction must be 0-0.50")

    if mode not in ["JOINT", "SAF_ONLY", "FLIGHT_ONLY"]:
        raise ValueError("Unsupported optimization mode")

    pool = (
        optimization_candidates.copy()
        if candidates is None
        else candidates.copy()
    )

    if mode == "SAF_ONLY":

        pool = pool.loc[
            pool["is_reference_profile"]
        ]

    elif mode == "FLIGHT_ONLY":

        pool = pool.loc[
            pool["saf_fraction"].eq(0)
        ]

    pool = pool.reset_index(drop=True)

    if set(pool["baseline_id"]) != set(baseline_ids):

        return {
            "success": False,
            "message": "Missing reference segment candidates"
        }, pd.DataFrame()

    n = len(pool)

    objective = pool[
        "combined_lifecycle_co2e_kg"
    ].to_numpy(dtype=float)

    incremental_cost = pool[
        "incremental_cost_usd"
    ].to_numpy(dtype=float)

    positive_delay = pool[
        "positive_delay_min"
    ].to_numpy(dtype=float)

    saf_kg = pool["saf_required_kg"].to_numpy(dtype=float)

    total_fuel = pool["total_fuel_kg"].to_numpy(dtype=float)

    assert np.isfinite(objective).all()
    assert np.isfinite(incremental_cost).all()
    assert np.isfinite(positive_delay).all()
    assert np.isfinite(saf_kg).all()
    assert np.isfinite(total_fuel).all()

    rows = []
    lower = []
    upper = []

    # Constraint 1:
    # Exactly one configuration per reference segment.

    for baseline_id in baseline_ids:

        rows.append(
            pool["baseline_id"]
            .eq(baseline_id)
            .to_numpy(dtype=float)
        )

        lower.append(1.0)
        upper.append(1.0)

    # Constraint 2: incremental fuel budget.

    rows.append(incremental_cost)
    lower.append(-np.inf)
    upper.append(float(budget_usd))

    # Constraint 3: positive duration increases.

    rows.append(positive_delay)
    lower.append(-np.inf)
    upper.append(float(max_positive_delay_min))

    # Constraint 4: aggregate SAF fraction.
    #
    # sum(SAF) <= max_fraction * sum(total fuel)

    rows.append(
        saf_kg
        - max_portfolio_saf_fraction * total_fuel
    )

    lower.append(-np.inf)
    upper.append(0.0)

    # Constraint 5: optional user-defined pathway caps.

    if pathway_caps_kg is not None:

        valid_pathways = set(
            optimization_candidates["fuel_pathway"]
        ) - {"JET_A1"}

        for pathway, cap in pathway_caps_kg.items():

            if pathway not in valid_pathways:
                raise ValueError(
                    f"Unknown SAF pathway: {pathway}"
                )

            if not np.isfinite(cap) or cap < 0:
                raise ValueError(
                    "Invalid pathway quantity cap"
                )

            pathway_mask = pool[
                "fuel_pathway"
            ].eq(pathway).to_numpy(dtype=float)

            rows.append(pathway_mask * saf_kg)
            lower.append(-np.inf)
            upper.append(float(cap))

    constraints = LinearConstraint(
        np.vstack(rows),
        np.asarray(lower),
        np.asarray(upper)
    )

    # Binary variables x in {0, 1}.

    result = milp(

        c=objective,

        integrality=np.ones(n, dtype=int),

        bounds=Bounds(
            np.zeros(n),
            np.ones(n)
        ),

        constraints=constraints,

        options={
            "mip_rel_gap": 0.0
        }
    )

    if not result.success:

        return {
            "success": False,
            "solver_status": int(result.status),
            "message": str(result.message)
        }, pd.DataFrame()

    assert np.allclose(
        result.x, np.round(result.x), atol=1e-5
    )

    selected = pool.loc[
        result.x > 0.5
    ].copy().sort_values("baseline_id")

    assert len(selected) == len(baseline_ids)
    assert selected["baseline_id"].is_unique

    # Independently recompute portfolio totals.

    fuel = float(selected["total_fuel_kg"].sum())

    saf = float(selected["saf_required_kg"].sum())

    emissions = float(
        selected["combined_lifecycle_co2e_kg"].sum()
    )

    cost = float(
        selected["combined_fuel_cost_usd"].sum()
    )

    extra_cost = cost - BASELINE_COST_USD

    delay = float(
        selected["positive_delay_min"].sum()
    )

    duration = float(
        selected["scenario_duration_min"].sum()
    )

    blend = saf / fuel

    avoided = BASELINE_CO2E_KG - emissions

    tol = 1e-5

    assert extra_cost <= budget_usd + tol

    assert delay <= max_positive_delay_min + tol

    assert blend <= max_portfolio_saf_fraction + tol

    assert np.isclose(emissions, result.fun)

    assert selected["jet_pcr_screen_robust"].all()

    if pathway_caps_kg is not None:

        for pathway, cap in pathway_caps_kg.items():

            used = selected.loc[
                selected["fuel_pathway"].eq(pathway),
                "saf_required_kg"
            ].sum()

            assert used <= cap + tol

    summary = {

        "success": True,
        "solver_status": int(result.status),
        "solver_message": str(result.message),

        "mode": mode,

        "budget_usd": float(budget_usd),

        "max_positive_delay_min":
            float(max_positive_delay_min),

        "max_portfolio_saf_fraction":
            float(max_portfolio_saf_fraction),

        "selected_segments": len(selected),

        "modified_profiles": int(
            (~selected["is_reference_profile"]).sum()
        ),

        "fuel_kg": fuel,
        "saf_kg": saf,
        "aggregate_saf_pct": 100 * blend,

        "fuel_savings_kg":
            BASELINE_FUEL_KG - fuel,

        "fuel_savings_pct":
            100 * (BASELINE_FUEL_KG - fuel)
            / BASELINE_FUEL_KG,

        "lifecycle_co2e_kg": emissions,
        "avoided_co2e_kg": avoided,

        "lifecycle_reduction_pct":
            100 * avoided / BASELINE_CO2E_KG,

        "total_fuel_cost_usd": cost,
        "incremental_cost_usd": extra_cost,

        "duration_min": duration,

        "net_duration_change_min":
            duration - BASELINE_DURATION_MIN,

        "positive_delay_min": delay,

        "abatement_cost_usd_tco2e": (
            extra_cost / (avoided / 1000)
            if avoided > 1e-9 else None
        ),

        "actual_saf_supply_verified": False,

        "operational_feasibility_verified": False,

        "saf_specific_contrail_effect_modeled": False
    }

    return summary, selected




# ============================================================
# Public scientific tools
# ============================================================

def records(df):

    """Return JSON-compatible records, preserving unknowns."""

    return json.loads(
        df.to_json(
            orient="records",
            double_precision=12
        )
    )


def scalar(value):

    return float(np.asarray(value).item())


def bounded_number(name, value, lower, upper):

    if isinstance(value, (bool, np.bool_)):

        raise ValueError(f"{name} must be numeric")

    value = float(value)

    if not np.isfinite(value):

        raise ValueError(f"{name} must be finite")

    if not lower <= value <= upper:

        raise ValueError(
            f"{name} outside experimental bounds "
            f"[{lower}, {upper}]"
        )

    return value


def list_references():

    columns = [
        "baseline_id",
        "aircraft_type",
        "scenario_altitude_ft",
        "scenario_tas_kt",
        "scenario_mass_kg",
        "target_distance_km",
        "reference_duration_min",
        "openap_reference_fuel_kg"
    ]

    return records(
        REFERENCES.reset_index()[columns]
    )


def list_fuels():

    return records(
        FUELS.reset_index()[[
            "fuel_pathway",
            "saf_lcef_gco2e_mj",
            "saf_price_usd_kg"
        ]]
    )


def get_scenario(
    scenario_id,
    fuel_configuration_id="JET_A1_000"
):

    """Retrieve a previously simulated configuration."""

    rows = CATALOG.loc[

        CATALOG["scenario_id"].eq(scenario_id)

        & CATALOG["fuel_configuration_id"]
        .eq(fuel_configuration_id)
    ]

    if len(rows) != 1:

        raise ValueError(
            "Unknown scenario or fuel configuration"
        )

    return records(rows)[0]


def get_strategies():

    return records(STRATEGIES)


def compare_fuels(
    reference_fuel_kg,
    scenario_fuel_kg,
    pathway,
    saf_fraction
):

    """Calculate the four paired comparison situations."""

    if pathway not in FUELS.index:

        raise ValueError("Unknown SAF pathway")

    b = bounded_number(
        "saf_fraction", saf_fraction, 0, 0.50
    )

    if pathway == "JET_A1" and b != 0:

        raise ValueError(
            "JET_A1 requires zero SAF fraction"
        )

    f0 = float(reference_fuel_kg)
    f1 = float(scenario_fuel_kg)

    if not np.isfinite([f0, f1]).all():

        raise ValueError("Non-finite fuel values")

    if f0 <= 0 or f1 <= 0:

        raise ValueError("Fuel must be positive")

    fuel = FUELS.loc[pathway]

    lcef = float(fuel["saf_lcef_gco2e_mj"])
    price = float(fuel["saf_price_usd_kg"])

    mixed_lcef = (
        (1 - b) * JET_LCEF + b * lcef
    )

    mixed_price = (
        (1 - b) * JET_PRICE_USD_KG + b * price
    )

    situations = {}

    for name, amount, factor, unit_price in [

        ("REFERENCE", f0, JET_LCEF,
         JET_PRICE_USD_KG),

        ("FLIGHT_ONLY", f1, JET_LCEF,
         JET_PRICE_USD_KG),

        ("SAF_ONLY", f0, mixed_lcef,
         mixed_price),

        ("FLIGHT_AND_SAF", f1, mixed_lcef,
         mixed_price)

    ]:

        situations[name] = {

            "fuel_kg": amount,

            "lifecycle_co2e_kg":
                amount * FUEL_LHV_MJ_KG
                * factor / 1000,

            "fuel_cost_usd":
                amount * unit_price
        }

    e0 = situations["REFERENCE"][
        "lifecycle_co2e_kg"
    ]

    e1 = situations["FLIGHT_AND_SAF"][
        "lifecycle_co2e_kg"
    ]

    c0 = situations["REFERENCE"][
        "fuel_cost_usd"
    ]

    c1 = situations["FLIGHT_AND_SAF"][
        "fuel_cost_usd"
    ]

    avoided = e0 - e1

    return {

        "fuel_pathway": pathway,

        "saf_fraction": b,

        "saf_required_kg": f1 * b,

        "jet_required_kg": f1 * (1 - b),

        "combined_reduction_pct":
            100 * avoided / e0,

        "combined_abatement_kg": avoided,

        "incremental_cost_usd": c1 - c0,

        "abatement_cost_usd_tco2e": (
            (c1 - c0) / (avoided / 1000)
            if avoided > 1e-9 else None
        ),

        "situations": situations,

        "equal_lhv_assumed": True,

        "saf_specific_contrail_effect_modeled": False
    }


# ============================================================
# Dynamic flight simulation — including off-grid values
# ============================================================

def simulate_custom_profile(

    baseline_id,

    altitude_delta_ft=0,

    tas_delta_kt=0,

    mass_scenario="MEDIUM",

    isa_delta_k=0,

    pathway="JET_A1",

    saf_fraction=0.0

):

    if baseline_id not in REFERENCES.index:

        raise ValueError("Unknown reference segment")

    dh = bounded_number(
        "altitude_delta_ft",
        altitude_delta_ft,
        -2000, 2000
    )

    dv = bounded_number(
        "tas_delta_kt",
        tas_delta_kt,
        -20, 20
    )

    dt = bounded_number(
        "isa_delta_k",
        isa_delta_k,
        -5, 5
    )

    if mass_scenario not in [
        "LIGHT", "MEDIUM", "HEAVY"
    ]:

        raise ValueError("Unknown mass scenario")

    # Validate fuel parameters before simulation.

    compare_fuels(
        1, 1, pathway, saf_fraction
    )

    ref = REFERENCES.loc[baseline_id]

    aircraft = str(ref["aircraft_type"])

    mass = float(

        MASS_OPTIONS.loc[

            MASS_OPTIONS["baseline_id"]
            .eq(baseline_id)

            & MASS_OPTIONS["mass_scenario"]
            .eq(mass_scenario),

            "scenario_mass_kg"

        ].iloc[0]
    )

    altitude_ft = (
        float(ref["scenario_altitude_ft"]) + dh
    )

    altitude_m = (
        float(ref["scenario_altitude_m"])
        + dh * 0.3048
    )

    tas_kt = (
        float(ref["scenario_tas_kt"]) + dv
    )

    tas_ms = (
        float(ref["scenario_tas_ms"])
        + dv * MS_PER_KT
    )

    isa = (
        float(ref["scenario_isa_deviation_k"])
        + dt
    )

    atmosphere = reconstruct_atmosphere(
        altitude_m,
        tas_ms,
        isa
    )

    reasons = []

    # Physical and atmospheric screening.

    if not np.isfinite(
        list(atmosphere.values())
    ).all():

        reasons.append("INVALID_ATMOSPHERE")

    if min(
        atmosphere["temperature_k"],
        atmosphere["pressure_pa"],
        atmosphere["density_kgm3"]
    ) <= 0:

        reasons.append("INVALID_ATMOSPHERE")

    if not 0 <= altitude_m <= ref["aircraft_ceiling_m"]:

        reasons.append("ALTITUDE_ABOVE_CEILING")

    if not 0 < atmosphere["mach"] <= ref[
        "aircraft_maximum_mach"
    ]:

        reasons.append("MACH_LIMIT_EXCEEDED")

    if not 0 < atmosphere["cas_kt"] <= ref[
        "aircraft_vmo_kt"
    ]:

        reasons.append("VMO_LIMIT_EXCEEDED")

    if not ref["aircraft_oew_kg"] <= mass <= ref[
        "aircraft_mtow_kg"
    ]:

        reasons.append("MASS_OUTSIDE_BOUNDS")

    effective_isa = effective_isa_deviation(
        altitude_m,
        atmosphere["temperature_k"]
    )

    if abs(effective_isa - isa) > 0.1:

        reasons.append("ISA_REQUEST_MISMATCH")

    if reasons:

        return {

            "success": False,

            "baseline_id": baseline_id,

            "rejection_reasons": reasons,

            "operational_feasibility_verified": False
        }

    required_thrust = scalar(

        Drag(aircraft).clean(

            mass=mass,

            tas=tas_kt,

            alt=altitude_ft,

            vs=0,

            dT=isa
        )
    )

    available_thrust = scalar(

        Thrust(aircraft).cruise(

            tas=tas_kt,

            alt=altitude_ft,

            dT=isa
        )
    )

    thrust_ratio = (

        required_thrust / available_thrust

        if available_thrust > 0 else np.nan
    )

    if not np.isfinite(thrust_ratio) or not (
        0 < thrust_ratio <= 1
    ):

        reasons.append(
            "MODELED_THRUST_LIMIT_EXCEEDED"
        )

    gs = ground_speed_from_wind(

        tas_ms,

        float(ref["reference_along_track_wind_ms"]),

        float(ref["reference_crosswind_abs_ms"])
    )

    gs += float(
        ref["wind_reference_residual_ms"]
    )

    if not np.isfinite(gs) or gs <= 0:

        reasons.append("INVALID_GROUND_SPEED")

    if reasons:

        return {

            "success": False,

            "baseline_id": baseline_id,

            "rejection_reasons": reasons,

            "operational_feasibility_verified": False
        }

    duration = (

        float(ref["target_distance_km"])
        * 1000 / gs / 60
    )

    # Calculate new fuel demand with OpenAP.

    fuel_flow = scalar(

        FuelFlow(aircraft).enroute(

            mass=mass,

            tas=tas_kt,

            alt=altitude_ft,

            vs=0,

            acc=0,

            dT=isa,

            limit=True
        )
    )

    fuel_kg = fuel_flow * duration * 60

    if not np.isfinite(fuel_kg) or fuel_kg <= 0:

        return {

            "success": False,

            "baseline_id": baseline_id,

            "rejection_reasons": [
                "INVALID_FUEL_ESTIMATE"
            ]
        }

    reference_fuel = float(
        ref["openap_reference_fuel_kg"]
    )

    # Reconstruct atmospheric conditions for PCR.
    # Reuse the A6 anchored-atmosphere approach.

    t0 = float(
        ref["contrail_ref_temperature_k"]
    )

    p0 = float(
        ref["contrail_ref_pressure_pa"]
    )

    q0 = float(
        ref["contrail_ref_specific_humidity"]
    )

    t1 = (

        t0

        + atmosphere["temperature_k"]

        - float(ref["scenario_temperature_k"])
    )

    p1 = (

        p0

        * atmosphere["pressure_pa"]

        / float(ref["scenario_pressure_pa"])
    )

    pcr_cases = []
    nominal = {}

    for multiplier, efficiency in product(

        CONFIG["humidity_multipliers"],

        CONFIG["efficiency_levels"]
    ):

        q = q0 * multiplier

        r = evaluate_contrail_conditions(
            [t0], [q], [p0], efficiency
        ).iloc[0]

        s = evaluate_contrail_conditions(
            [t1], [q], [p1], efficiency
        ).iloc[0]

        comparable = bool(

            r["weather_screen_passed"]

            and s["weather_screen_passed"]
        )

        change = (

            int(s["pcr"] - r["pcr"])

            if comparable else None
        )

        pcr_cases.append({

            "humidity_multiplier": multiplier,

            "engine_efficiency": efficiency,

            "comparable": comparable,

            "pcr_change": change
        })

        if multiplier == 1.0 and efficiency == ENGINE_EFFICIENCY:

            nominal = {

                "reference_pcr": (
                    int(r["pcr"]) if comparable else None
                ),

                "scenario_pcr": (
                    int(s["pcr"]) if comparable else None
                ),

                "pcr_change": change
            }

    comparable_count = sum(
        case["comparable"] for case in pcr_cases
    )

    robust_pcr = (

        comparable_count == 9

        and all(
            case["pcr_change"] <= 0
            for case in pcr_cases
        )
    )

    result = {

        "success": True,

        "baseline_id": baseline_id,

        "aircraft_type": aircraft,

        "simulation_method": "OPENAP_DIRECT",

        "altitude_delta_ft": dh,

        "tas_delta_kt": dv,

        "isa_delta_k": dt,

        "mass_scenario": mass_scenario,

        "altitude_ft": altitude_ft,

        "tas_kt": tas_kt,

        "assumed_mass_kg": mass,

        "mach": atmosphere["mach"],

        "thrust_ratio": thrust_ratio,

        "distance_km": float(
            ref["target_distance_km"]
        ),

        "duration_min": duration,

        "duration_change_min": (
            duration
            - float(ref["reference_duration_min"])
        ),

        "reference_fuel_kg": reference_fuel,

        "scenario_fuel_kg": fuel_kg,

        "fuel_savings_pct":
            100 * (reference_fuel - fuel_kg)
            / reference_fuel,

        "jet_combustion_co2_kg":
            fuel_kg * CONFIG["co2_factor_jet"],

        "conventional_fuel_contrail_screen": {

            **nominal,

            "comparable_sensitivity_cases":
                comparable_count,

            "no_deterioration_all_nine_cases":
                robust_pcr
        },

        "pcr_sensitivity_cases": pcr_cases,

        "fuel_comparison": compare_fuels(
            reference_fuel,
            fuel_kg,
            pathway,
            saf_fraction
        ),

        "d1_direct_prediction": None,

        "d1_ood_evaluated": False,

        "actual_mass_available": False,

        "actual_weather_verified": False,

        "operational_feasibility_verified": False,

        "actual_saf_supply_verified": False,

        "saf_specific_contrail_effect_modeled": False,

        "included_in_milp_candidate_set": False
    }

    return result


# ============================================================
# Public optimization interface for the Climate Copilot
# ============================================================

def optimize_portfolio(

    budget_usd,

    max_positive_delay_min=2.0,

    max_portfolio_saf_fraction=0.30,

    mode="JOINT",

    pathway_caps_kg=None

):

    # Only the validated candidate set may be used.
    # The LLM cannot inject an arbitrary dataframe.

    summary, allocation = _optimize_flight_saf_portfolio(

        budget_usd=budget_usd,

        max_positive_delay_min=max_positive_delay_min,

        max_portfolio_saf_fraction=max_portfolio_saf_fraction,

        mode=mode,

        pathway_caps_kg=pathway_caps_kg
    )

    return {

        "summary": summary,

        "allocation": records(allocation),

        "candidate_scope":
            "VALIDATED_A8_FINITE_CANDIDATE_SET",

        "robust_optimization_performed": False,

        "operational_feasibility_verified": False
    }

