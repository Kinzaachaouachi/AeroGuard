
import json
import numpy as np
import pandas as pd

from pathlib import Path

import flight_scenario_engine as engine

ROOT = Path(__file__).resolve().parent

checks = []


def passed(name):

    checks.append(name)
    print(name + ": PASSED")


# ------------------------------------------------------------
# Test 1 — Engine inventory
# ------------------------------------------------------------

references = engine.list_references()

assert len(references) == 8
assert len(engine.list_fuels()) == 8
assert len(engine.get_strategies()) == 3

passed("Engine inventory")


# ------------------------------------------------------------
# Test 2 — Reproduce historical physical references
# ------------------------------------------------------------

for ref in references:

    result = engine.simulate_custom_profile(
        baseline_id=ref["baseline_id"]
    )

    assert result["success"], result

    assert np.isclose(

        result["scenario_fuel_kg"],

        ref["openap_reference_fuel_kg"],

        atol=0.002,

        rtol=1e-6
    )

    assert np.isclose(
        result["fuel_savings_pct"],
        0,
        atol=0.001
    )

    assert np.isclose(
        result["duration_min"],
        ref["reference_duration_min"],
        atol=1e-6
    )

    assert result[
        "conventional_fuel_contrail_screen"
    ]["pcr_change"] == 0

passed("Eight physical references reproduced")


# ------------------------------------------------------------
# Test 3 — Reproduce a known A7 combined scenario
# ------------------------------------------------------------

expected = engine.get_scenario(

    "SCN_000896",

    "HEFA_UCO_030"
)

reproduced = engine.simulate_custom_profile(

    baseline_id="BASE_0004",

    altitude_delta_ft=2000,

    tas_delta_kt=20,

    mass_scenario="MEDIUM",

    isa_delta_k=0,

    pathway="HEFA_UCO",

    saf_fraction=0.30
)

assert reproduced["success"], reproduced

assert np.isclose(

    reproduced["scenario_fuel_kg"],

    expected["total_fuel_kg"],

    atol=0.002
)

assert np.isclose(

    reproduced["fuel_comparison"][
        "combined_reduction_pct"
    ],

    expected["combined_reduction_pct"],

    atol=0.001
)

assert np.isclose(

    reproduced["fuel_comparison"][
        "incremental_cost_usd"
    ],

    expected["incremental_cost_usd"],

    atol=0.002
)

assert reproduced[
    "conventional_fuel_contrail_screen"
]["scenario_pcr"] == expected["jet_scenario_pcr"]

passed("Known flight-SAF scenario reproduced")


# ------------------------------------------------------------
# Test 4 — New custom off-grid simulation
# ------------------------------------------------------------

custom = engine.simulate_custom_profile(

    baseline_id="BASE_0004",

    altitude_delta_ft=500,

    tas_delta_kt=5,

    mass_scenario="MEDIUM",

    isa_delta_k=0,

    pathway="HEFA_UCO",

    saf_fraction=0.25
)

assert custom["success"], custom

assert custom["scenario_fuel_kg"] > 0

assert custom["d1_direct_prediction"] is None

assert not custom["d1_ood_evaluated"]

assert not custom["operational_feasibility_verified"]

assert np.isclose(

    custom["fuel_comparison"]["saf_required_kg"],

    custom["scenario_fuel_kg"] * 0.25
)

print("\nNEW OFF-GRID SCENARIO")

print(json.dumps(custom, indent=2))

passed("Custom off-grid simulation")


# ------------------------------------------------------------
# Test 5 — Reproduce A9 custom optimization requests
# ------------------------------------------------------------

requests = [

    (
        "CUSTOM_BUDGET_500",

        {
            "budget_usd": 500,

            "max_positive_delay_min": 1,

            "max_portfolio_saf_fraction": 0.25
        }
    ),

    (
        "NO_SAF_NO_DELAY",

        {
            "budget_usd": 0,

            "max_positive_delay_min": 0,

            "max_portfolio_saf_fraction": 0
        }
    ),

    (
        "LIMITED_UCO_SUPPLY",

        {
            "budget_usd": 500,

            "max_positive_delay_min": 2,

            "max_portfolio_saf_fraction": 0.30,

            "pathway_caps_kg": {
                "HEFA_UCO": 100
            }
        }
    )
]

expected_tests = pd.read_csv(

    ROOT / "data" / "custom_optimization_tests.csv"

).set_index("test_name")

for name, parameters in requests:

    result = engine.optimize_portfolio(
        **parameters
    )

    summary = result["summary"]

    assert summary["success"]

    assert len(result["allocation"]) == 8

    assert np.isclose(

        summary["lifecycle_co2e_kg"],

        expected_tests.loc[
            name, "lifecycle_co2e_kg"
        ],

        atol=0.001
    )

    assert summary["incremental_cost_usd"] <= (
        parameters["budget_usd"] + 1e-5
    )

    if name == "LIMITED_UCO_SUPPLY":

        used = sum(

            row["saf_required_kg"]

            for row in result["allocation"]

            if row["fuel_pathway"] == "HEFA_UCO"
        )

        assert used <= 100 + 1e-5

    print(

        name,

        "reduction:",

        round(
            summary["lifecycle_reduction_pct"], 4
        ),

        "%"
    )

    passed(name)


# ------------------------------------------------------------
# Test 6 — Invalid inputs
# ------------------------------------------------------------

invalid_cases = [

    lambda: engine.simulate_custom_profile(
        "UNKNOWN_BASELINE"
    ),

    lambda: engine.simulate_custom_profile(
        "BASE_0004",
        altitude_delta_ft=10000
    ),

    lambda: engine.simulate_custom_profile(
        "BASE_0004",
        tas_delta_kt=200
    ),

    lambda: engine.simulate_custom_profile(
        "BASE_0004",
        mass_scenario="UNKNOWN"
    ),

    lambda: engine.simulate_custom_profile(
        "BASE_0004",
        isa_delta_k=30
    ),

    lambda: engine.simulate_custom_profile(
        "BASE_0004",
        pathway="HEFA_UCO",
        saf_fraction=0.80
    ),

    lambda: engine.optimize_portfolio(
        budget_usd=-100
    ),

    lambda: engine.get_scenario(
        "UNKNOWN_SCENARIO"
    )
]

for call in invalid_cases:

    rejected = False

    try:

        call()

    except ValueError:

        rejected = True

    assert rejected

passed("Eight invalid requests rejected")


# ------------------------------------------------------------
# Test 7 — Knowledge integrity
# ------------------------------------------------------------

knowledge_file = (

    ROOT

    / "knowledge"

    / "SO5A_knowledge_base.jsonl"
)

knowledge = [

    json.loads(line)

    for line in knowledge_file.read_text()
    .splitlines()

    if line.strip()
]

assert len(knowledge) > 0

assert len({

    record["document_id"]

    for record in knowledge

}) == len(knowledge)

for record in knowledge:

    assert (
        ROOT / record["source_file"]
    ).is_file()

    assert not record["operationally_validated"]

passed("Knowledge integrity")


# ------------------------------------------------------------
# Final independent test report
# ------------------------------------------------------------

report = {

    "success": True,

    "independent_python_process": True,

    "passed_test_groups": checks,

    "physical_references_reproduced": 8,

    "known_combined_scenario_reproduced": True,

    "off_grid_simulation_passed": True,

    "custom_optimization_tests_passed": 3,

    "invalid_requests_rejected": 8,

    "knowledge_records_verified": len(knowledge),

    "custom_simulation_example": custom,

    "status": "ENGINE_VALIDATION_PASSED"
}

(ROOT / "engine_validation.json").write_text(

    json.dumps(report, indent=2)
)

print("\nINDEPENDENT ENGINE VALIDATION: PASSED")
