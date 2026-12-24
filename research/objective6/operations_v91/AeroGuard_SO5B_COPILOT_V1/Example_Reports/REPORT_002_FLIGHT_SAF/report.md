# Custom Flight Profile and SAF Simulation

**Report ID:** REPORT_002_FLIGHT_SAF

**Generated:** 2026-12-08T18:52:51.280898+00:00

## 1. Scientific objective

Evaluate a modified cruise profile combined with a 25% HEFA-UCO SAF blend.

## 2. Results and interpretation

Scientific scenario: BASE_0004

Modified cruise conditions:
- Altitude variation: +500 ft
- True airspeed variation: +5 knots
- Aircraft mass assumption: MEDIUM
- SAF pathway: HEFA-UCO
- SAF blend: 25%

Scientific results:
- Simulated fuel consumption: 191.378 kg
- Combined lifecycle CO2e reduction: 22.032%

The results were calculated using the existing SO5-A
OpenAP and SAF scenario engine. [T1]

These results concern an exploratory cruise-segment
simulation, not an entire flight or a measured outcome.

Operational feasibility and actual SAF availability
are not verified.

## 3. Scientific methods and evidence

### T1 — simulate_flight_profile

Execution successful: True

```json

{
  "success": true,
  "tool": "simulate_flight_profile",
  "source": "SO5-A / OpenAP scenario engine",
  "input_arguments": {
    "baseline_id": "BASE_0004",
    "altitude_delta_ft": 500,
    "tas_delta_kt": 5,
    "mass_scenario": "MEDIUM",
    "isa_delta_k": 0,
    "pathway": "HEFA_UCO",
    "saf_fraction": 0.25
  },
  "result": {
    "success": true,
    "baseline_id": "BASE_0004",
    "aircraft_type": "A319",
    "simulation_method": "OPENAP_DIRECT",
    "altitude_delta_ft": 500.0,
    "tas_delta_kt": 5.0,
    "isa_delta_k": 0.0,
    "mass_scenario": "MEDIUM",
    "altitude_ft": 37491.385491666675,
    "tas_kt": 457.99960863930886,
    "assumed_mass_kg": 58150.0,
    "mach": 0.7860587577816562,
    "thrust_ratio": 0.8010759426452982,
    "distance_km": 69.52839506174399,
    "duration_min": 4.944431372902699,
    "duration_change_min": -0.054868627097302,
    "reference_fuel_kg": 193.67637181972097,
    "scenario_fuel_kg": 191.3777563661328,
    "fuel_savings_pct": 1.1868331856855492,
    "jet_combustion_co2_kg": 604.7537101169796,
    "conventional_fuel_contrail_screen": {
      "reference_pcr": 0,
      "scenario_pcr": 0,
      "pcr_change": 0,
      "comparable_sensitivity_cases": 9,
      "no_deterioration_all_nine_cases": true
    },
    "pcr_sensitivity_cases": [
      {
        "humidity_multiplier": 0.8,
        "engine_efficiency": 0.25,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 0.8,
        "engine_efficiency": 0.3,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 0.8,
        "engine_efficiency": 0.35,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 1.0,
        "engine_efficiency": 0.25,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 1.0,
        "engine_efficiency": 0.3,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 1.0,
        "engine_efficiency": 0.35,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 1.2,
        "engine_efficiency": 0.25,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 1.2,
        "engine_efficiency": 0.3,
        "comparable": true,
        "pcr_change": 0
      },
      {
        "humidity_multiplier": 1.2,
        "engine_efficiency": 0.35,
        "comparable": true,
        "pcr_change": 0
      }
    ],
    "fuel_comparison": {
      "fuel_pathway": "HEFA_UCO",
      "saf_fraction": 0.25,
      "saf_required_kg": 47.8444390915332,
      "jet_required_kg": 143.5333172745996,
      "combined_reduction_pct": 22.03197034230076,
      "combined_abatement_kg": 163.30084849917012,
      "incremental_cost_usd": 15.930376137435303,
      "abatement_cost_usd_tco2e": 97.55231698943842,
      "situations": {
        "REFERENCE": {
          "fuel_kg": 193.67637181972097,
          "lifecycle_co2e_kg": 741.1994749540721,
          "fuel_cost_usd": 169.46682534225585
        },
        "FLIGHT_ONLY": {
          "fuel_kg": 191.3777563661328,
          "lifecycle_co2e_kg": 732.4026736131901,
          "fuel_cost_usd": 167.45553682036618
        },
        "SAF_ONLY": {
          "fuel_kg": 193.67637181972097,
          "lifecycle_co2e_kg": 584.8396980747158,
          "fuel_cost_usd": 187.6239852003547
        },
        "FLIGHT_AND_SAF": {
          "fuel_kg": 191.3777563661328,
          "lifecycle_co2e_kg": 577.898626454902,
          "fuel_cost_usd": 185.39720147969115
        }
      },
      "equal_lhv_assumed": true,
      "saf_specific_contrail_effect_modeled": false
    },
    "d1_direct_prediction": null,
    "d1_ood_evaluated": false,
    "actual_mass_available": false,
    "actual_weather_verified": false,
    "operational_feasibility_verified": false,
    "actual_saf_supply_verified": false,
    "saf_specific_contrail_effect_modeled": false,
    "included_in_milp_candidate_set": false
  },
  "limitations": [
    "Actual aircraft mass is unavailable.",
    "Meteorology is reconstructed.",
    "Operational feasibility is not verified.",
    "Dynamic D1 prediction is not implemented.",
    "Dynamic OOD detection is not implemented.",
    "SAF-specific contrail effects are not modeled."
  ]
}

```

## 4. Scientific references

- [T1] SO5-A / OpenAP scenario engine —  

## 5. Scientific limitations

- Modeled results are not direct measurements.

- Operational flight feasibility is not established.

- Citation identifiers do not guarantee scientific entailment.

- The report is exploratory and requires scientific review.

- Combustion CO2 and lifecycle CO2e are distinct quantities.

- Actual aircraft mass is unavailable.

- Meteorology is reconstructed.

- Operational feasibility is not verified.

- Dynamic D1 prediction is not implemented.

- Dynamic OOD detection is not implemented.

- SAF-specific contrail effects are not modeled.

## 6. Execution and reproducibility audit

```json

{
  "status": "LOCAL_SIMULATION_COMPLETED",
  "provider": "LOCAL",
  "model": "SO5-A OpenAP",
  "tool_calls": 1,
  "successful_tool_calls": 1,
  "api_calls": 0,
  "total_tokens": 0,
  "latency_seconds": null,
  "citation_identifier_validation": true,
  "formal_answer_accuracy_verified": false,
  "citation_entailment_verified": false
}

```