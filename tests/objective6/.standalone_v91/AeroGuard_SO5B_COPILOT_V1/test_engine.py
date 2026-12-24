
import json
import sys
import math

from pathlib import Path

# Import exclusively from the portable package.

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent)
)

from scientific_tool_engine import (
    execute_scientific_tool,
    list_tools
)

assert len(list_tools()) == 11

TESTS = [

    (
        "REFERENCES",
        "list_flight_references",
        {}
    ),

    (
        "FUELS",
        "list_fuel_options",
        {}
    ),

    (
        "CATALOG",
        "get_catalog_scenario",
        {
            "scenario_id": "SCN_000896",
            "fuel_configuration_id": "HEFA_UCO_030"
        }
    ),

    (
        "CUSTOM_SIMULATION",
        "simulate_flight_profile",
        {
            "baseline_id": "BASE_0004",
            "altitude_delta_ft": 500,
            "tas_delta_kt": 5,
            "mass_scenario": "MEDIUM",
            "pathway": "HEFA_UCO",
            "saf_fraction": 0.25
        }
    ),

    (
        "STRATEGIES",
        "get_portfolio_strategies",
        {}
    ),

    (
        "PORTFOLIO",
        "optimize_flight_portfolio",
        {
            "budget_usd": 500,
            "max_positive_delay_min": 2,
            "max_portfolio_saf_fraction": 0.3
        }
    ),

    (
        "SAF_OPTIMIZATION",
        "optimize_saf_allocation",
        {
            "total_fuel_t": 64009.12016436482,
            "budget_musd": 15
        }
    ),

    (
        "CO2",
        "calculate_jet_co2",
        {"fuel_kg": 1000}
    ),

    (
        "D1_REFERENCES",
        "list_prediction_references",
        {
            "aircraft_type": "A20N",
            "limit": 5
        }
    ),

    (
        "D1_PREDICTION",
        "predict_reference_fuel",
        {"sample_id": 107223}
    ),

    (
        "UNCERTAINTY",
        "get_fuel_uncertainty",
        {
            "sample_id": 107223,
            "nominal_level": 90
        }
    )
]

results = {}

for test_id, tool, args in TESTS:

    result = execute_scientific_tool(
        tool, args
    )

    assert result["success"], (
        test_id, result
    )

    results[test_id] = result

    print(test_id, "| PASSED")


def close(actual, expected, atol=0.001):

    return math.isclose(
        actual,
        expected,
        abs_tol=atol,
        rel_tol=0
    )


simulation = results[
    "CUSTOM_SIMULATION"
]["result"]

saf = results[
    "SAF_OPTIMIZATION"
]["result"]

prediction = results[
    "D1_PREDICTION"
]["result"]

uncertainty = results[
    "UNCERTAINTY"
]["result"]

checks = {

    "custom_fuel_reproduced": close(

        simulation["scenario_fuel_kg"],

        191.37775636613276
    ),

    "combined_reduction_reproduced": close(

        simulation["fuel_comparison"][
            "combined_reduction_pct"
        ],

        22.03197034230076
    ),

    "so4_reproduced": close(

        saf["avoided_co2e_t"],

        73392.49129230768,

        atol=0.1
    ),

    "co2_reproduced": close(

        results["CO2"]["result"][
            "combustion_co2_kg"
        ],

        3160
    ),

    "d1_reproduced": close(

        prediction["predicted_fuel_kg"],

        84.8415756225586
    ),

    "absolute_uncertainty_reproduced": close(

        uncertainty["absolute_interval"][
            "fuel_upper_kg"
        ],

        415.0498275756586
    ),

    "normalized_uncertainty_reproduced": close(

        uncertainty["normalized_interval"][
            "fuel_upper_kg"
        ],

        187.5294942625586
    ),

    "uncertainty_limitation_preserved": (

        uncertainty["formal_coverage_guarantee"]
        is False
    )
}

assert all(checks.values()), checks

print("\nNUMERICAL REPRODUCTION")

print(json.dumps(checks, indent=2))

INVALID_TESTS = [

    ("unknown_tool", {}),

    ("calculate_jet_co2", {"fuel_kg": -10}),

    (
        "simulate_flight_profile",
        {
            "baseline_id": "BASE_9999"
        }
    ),

    (
        "simulate_flight_profile",
        {
            "baseline_id": "BASE_0004",
            "saf_fraction": 25
        }
    ),

    (
        "predict_reference_fuel",
        {"sample_id": -1}
    ),

    (
        "get_fuel_uncertainty",
        {
            "sample_id": 107223,
            "nominal_level": 99
        }
    ),

    (
        "optimize_flight_portfolio",
        {"budget_usd": -500}
    ),

    (
        "predict_reference_fuel",
        {
            "sample_id": 107223,
            "fabricated_feature": 123
        }
    )
]

for tool, args in INVALID_TESTS:

    result = execute_scientific_tool(
        tool, args
    )

    assert not result["success"], (
        tool, result
    )

print("\nInvalid requests rejected:",
      len(INVALID_TESTS))

summary = {

    "independent_process": True,

    "registered_tools": len(list_tools()),

    "positive_tests": len(TESTS),

    "positive_tests_passed": len(results),

    "invalid_requests_rejected": len(INVALID_TESTS),

    "numerical_checks": checks,

    "all_numerical_checks_passed": True,

    "status": "SCIENTIFIC_RUNTIME_VALIDATED"
}

root = Path(__file__).resolve().parent

(root / "independent_test_summary.json").write_text(

    json.dumps(summary, indent=2),

    encoding="utf-8"
)

print("\nINDEPENDENT SCIENTIFIC RUNTIME: PASSED")
