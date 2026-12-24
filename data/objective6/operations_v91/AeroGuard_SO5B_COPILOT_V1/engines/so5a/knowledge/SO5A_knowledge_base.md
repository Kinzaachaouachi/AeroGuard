## SO5A_KB_001 — Physical consistency and atmospheric reconstruction

{
  "module": "SO5-A",
  "stage": "A4.1",
  "total_scenario_candidates": 2475,
  "physical_screening_passed": 1956,
  "physical_screening_rejected": 519,
  "physical_acceptance_rate_pct": 79.03030303030303,
  "fixed_distance_ready": 1656,
  "paired_comparison_ready": 1576,
  "valid_fixed_distance_references": 8,
  "physical_pass_without_duration": 300,
  "constraint_failures": {
    "Atmosphere": 0,
    "Altitude": 45,
    "Mach": 120,
    "CAS / VMO": 0,
    "Mass": 0,
    "Modeled thrust": 376
  },
  "atmospheric_model": "OpenAP atmosphere",
  "wind_model": "Anchored constant reference wind",
  "atmospheric_reconstruction_completed": true,
  "fixed_distance_preserved": true,
  "reference_duration_preserved": true,
  "actual_weather_at_new_altitude_verified": false,
  "actual_aircraft_mass_available": false,
  "full_operating_envelope_verified": false,
  "operational_feasibility_verified": false,
  "d1_synthetic_features_prepared": false,
  "ood_validation_completed": false,
  "fuel_simulation_completed": false,
  "models_retrained": false,
  "status": "A4_1_COMPLETED"
}

Source: `evidence/A4/A4_1_summary.json`

## SO5A_KB_002 — D1 feature reconstruction and OOD detection

{
  "module": "SO5-A",
  "stage": "A4.2",
  "paired_physical_scenarios": 1576,
  "synthetic_feature_rows": 1576,
  "raw_d1_features": 40,
  "transformed_d1_features": 93,
  "ood_training_background": 2048,
  "ood_method": "Aircraft-specific nearest neighbor distance",
  "ood_quantile": 0.95,
  "aircraft_with_ood_thresholds": 10,
  "cas_si_hypothesis_supported": false,
  "isa_request_not_fully_reproduced": 344,
  "feature_reconstruction_passed": 1088,
  "feature_reconstruction_failed": 488,
  "ood_flagged_scenarios": 105,
  "insufficient_background_scenarios": 213,
  "within_reference_domain": 770,
  "d1_direct_ready": 770,
  "openap_only_ready": 806,
  "same_flight_neighbors_excluded": true,
  "thresholds_based_on_training_only": true,
  "thresholds_tuned_on_test": false,
  "original_missingness_preserved": true,
  "original_preprocessors_reused": true,
  "preprocessors_refitted": false,
  "actual_weather_at_new_altitude_verified": false,
  "cloud_conditions_held_constant": true,
  "specific_humidity_held_constant": true,
  "mass_is_d1_feature": false,
  "formal_ood_guarantee_established": false,
  "models_retrained": false,
  "fuel_simulation_completed": false,
  "operational_feasibility_verified": false,
  "status": "A4_2_COMPLETED"
}

Source: `evidence/A4/A4_2_summary.json`

## SO5A_KB_003 — OpenAP and physics-guided machine learning

{
  "module": "SO5-A",
  "stage": "A5",
  "input_paired_scenarios": 1576,
  "isa_mismatch_excluded": 344,
  "eligible_primary_simulations": 1232,
  "successful_openap_simulations": 1232,
  "failed_openap_simulations": 0,
  "successful_paired_simulations": 1232,
  "successful_modified_scenarios": 1224,
  "direct_d1_predictions": 770,
  "hybrid_estimates": 770,
  "verified_reference_groups": 8,
  "positive_fuel_savings_scenarios": 612,
  "median_openap_fuel_savings_pct": 0.0021779581161473034,
  "maximum_openap_fuel_savings_pct": 16.494253889067224,
  "minimum_openap_fuel_savings_pct": -17.526223154333657,
  "hybrid_method": "D1 baseline multiplied by OpenAP fuel ratio",
  "primary_comparison_model": "OpenAP",
  "hybrid_independently_validated": false,
  "hybrid_relative_savings_identical_to_openap": true,
  "arbitrary_model_averaging": false,
  "mass_directly_available_in_d1": false,
  "ood_gating_respected": true,
  "isa_mismatches_excluded": true,
  "combustion_co2_factor_kg_per_kg": 3.16,
  "fixed_distance_comparison": true,
  "synthetic_scenarios_used_for_training": false,
  "models_retrained": false,
  "actual_weather_verified": false,
  "actual_mass_available": false,
  "actual_fuel_savings_established": false,
  "operational_feasibility_verified": false,
  "status": "A5_COMPLETED"
}

Source: `evidence/A5/A5_summary.json`

## SO5A_KB_004 — Contrail-aware environmental screening

{
  "module": "SO5-A",
  "stage": "A6",
  "pycontrails_version": "0.66.1",
  "input_scenarios": 1232,
  "modified_scenarios": 1224,
  "comparable_contrail_scenarios": 1109,
  "unknown_contrail_comparisons": 123,
  "pcr_improved_scenarios": 0,
  "pcr_deteriorated_scenarios": 153,
  "pcr_unchanged_scenarios": 948,
  "fuel_and_pcr_improvement": 0,
  "environmental_candidates": 461,
  "constant_mass_candidates": 124,
  "flight_profile_only_candidates": 73,
  "sensitivity_cases_per_scenario": 9,
  "total_sensitivity_evaluations": 11088,
  "no_pcr_deterioration_all_tested_cases": 409,
  "best_constant_mass_fuel_savings_pct": 5.226172881788693,
  "best_profile_only_fuel_savings_pct": 4.650747936745513,
  "so3_methodology_reused": true,
  "a5_fuel_predictions_preserved": true,
  "nominal_specific_humidity_held_constant": true,
  "reference_pressure_is_derived": true,
  "actual_weather_verified": false,
  "actual_engine_efficiency_verified": false,
  "sensitivity_cases_are_probabilities": false,
  "pcr_is_calibrated_probability": false,
  "cocip_reexecuted": false,
  "unet_reexecuted": false,
  "actual_contrails_observed": false,
  "radiative_forcing_calculated": false,
  "saf_contrail_effect_modeled": false,
  "operational_feasibility_verified": false,
  "models_retrained": false,
  "status": "A6_COMPLETED"
}

Source: `evidence/A6/A6_summary.json`

## SO5A_KB_005 — Combined flight and SAF lifecycle simulation

{
  "module": "SO5-A",
  "stage": "A7",
  "flight_scenarios": 1232,
  "saf_pathways": 7,
  "saf_blend_levels": [
    0.1,
    0.3,
    0.5
  ],
  "fuel_configurations": 22,
  "combined_configurations": 27104,
  "profile_saf_candidates": 1533,
  "robust_jet_pcr_screened_candidates": 1260,
  "maximum_profile_combined_reduction_pct": 48.575684280491956,
  "maximum_robust_profile_reduction_pct": 48.575684280491956,
  "profile_candidates_with_cost_savings": 4,
  "primary_fuel_model": "OpenAP",
  "jet_lcef_gco2e_mj": 89.0,
  "jet_price_usd_kg": 0.875,
  "fuel_lhv_mj_kg": 43.0,
  "so4_saf_parameters_reused": true,
  "so4_optimizer_reexecuted": false,
  "so4_resource_model_duplicated": false,
  "equal_fuel_lhv_assumed": true,
  "double_counting_prevented": true,
  "saf_specific_fuel_performance_modeled": false,
  "saf_contrail_effect_modeled": false,
  "non_co2_radiative_forcing_included": false,
  "actual_saf_supply_verified": false,
  "resource_feasibility_verified": false,
  "aircraft_fuel_compatibility_verified": false,
  "operational_feasibility_verified": false,
  "actual_emission_reductions_established": false,
  "multiobjective_optimization_completed": false,
  "models_retrained": false,
  "status": "A7_COMPLETED"
}

Source: `evidence/A7/A7_summary.json`

## SO5A_KB_006 — Joint flight-SAF MILP optimization

{
  "module": "SO5-A",
  "stage": "A8",
  "optimization_method": "Binary MILP + Epsilon Constraints",
  "solver": "HiGHS",
  "input_combined_configurations": 27104,
  "optimization_candidates": 1496,
  "reference_segments": 8,
  "distinct_flight_profiles": 68,
  "optimization_experiments": 20,
  "successful_optimizations": 20,
  "failed_optimizations": 0,
  "sampled_nondominated_portfolios": 12,
  "budget_levels_usd": [
    0.0,
    127.66,
    255.32,
    638.29,
    1276.58,
    2553.15
  ],
  "portfolio_saf_fraction_cap": 0.3,
  "baseline_fuel_kg": 2917.8866535869115,
  "baseline_lifecycle_co2e_kg": 11166.75222327711,
  "baseline_fuel_cost_usd": 2553.1508218885474,
  "eco_reduction_pct": 9.02564293086005,
  "balanced_reduction_pct": 28.269116429299746,
  "climate_reduction_pct": 29.65066032639697,
  "maximum_additional_joint_reduction_pp": 9.027800769772936,
  "budget_constraints_verified": true,
  "delay_constraints_verified": true,
  "aggregate_saf_constraint_verified": true,
  "optional_pathway_caps_tested": true,
  "one_configuration_per_segment": true,
  "constant_mass_assumption": true,
  "no_imposed_isa_shift": true,
  "robust_jet_pcr_screen_used": true,
  "complete_global_pareto_front_established": false,
  "actual_saf_supply_verified": false,
  "actual_resource_feasibility_verified": false,
  "saf_specific_contrail_effect_modeled": false,
  "operational_feasibility_verified": false,
  "models_retrained": false,
  "status": "A8_COMPLETED"
}

Source: `evidence/A8/A8_summary.json`

## SO5A_KB_007 — Scientific validation and stress testing

{
  "module": "SO5-A",
  "stage": "A9",
  "audited_portfolios": 20,
  "independent_checks_per_portfolio": 18,
  "total_independent_checks": 360,
  "portfolios_passing_all_checks": 20,
  "stress_cases_per_strategy": 81,
  "total_stress_tests": 243,
  "custom_optimization_tests_passed": 3,
  "invalid_request_tests_passed": 5,
  "sampled_all_mode_pareto_solutions": 14,
  "documented_scientific_limitations": 27,
  "portfolio_calculations_reproduced": true,
  "original_a8_constraints_verified": true,
  "upstream_pcr_sensitivity_verified": true,
  "fixed_allocation_stress_tests_completed": true,
  "stress_test_factors": {
    "jet_price": [
      0.8,
      1.0,
      1.2
    ],
    "saf_price": [
      0.8,
      1.0,
      1.2
    ],
    "saf_lcef": [
      0.9,
      1.0,
      1.1
    ],
    "fuel_saving_realization": [
      0.0,
      0.5,
      1.0
    ]
  },
  "stress_results_by_strategy": [
    {
      "strategy": "BALANCED",
      "tested_cases": 81,
      "minimum_reduction_pct": 25.609765,
      "median_reduction_pct": 27.138667,
      "maximum_reduction_pct": 28.655022,
      "minimum_incremental_cost_usd": 181.510383,
      "maximum_incremental_cost_usd": 1186.858384,
      "budget_respected_pct": 48.148148,
      "saf_cap_respected_pct": 100.0,
      "accounting_constraints_respected_pct": 48.148148,
      "positive_abatement_pct": 100.0
    },
    {
      "strategy": "CLIMATE",
      "tested_cases": 81,
      "minimum_reduction_pct": 27.1884,
      "median_reduction_pct": 28.54733,
      "maximum_reduction_pct": 29.898446,
      "minimum_incremental_cost_usd": 1712.247543,
      "maximum_incremental_cost_usd": 3549.241988,
      "budget_respected_pct": 48.148148,
      "saf_cap_respected_pct": 100.0,
      "accounting_constraints_respected_pct": 48.148148,
      "positive_abatement_pct": 100.0
    },
    {
      "strategy": "ECO",
      "tested_cases": 81,
      "minimum_reduction_pct": 6.075663,
      "median_reduction_pct": 7.60794,
      "maximum_reduction_pct": 9.136416,
      "minimum_incremental_cost_usd": -103.509203,
      "maximum_incremental_cost_usd": 171.244131,
      "budget_respected_pct": 37.037037,
      "saf_cap_respected_pct": 100.0,
      "accounting_constraints_respected_pct": 37.037037,
      "positive_abatement_pct": 100.0
    }
  ],
  "robust_optimization_performed": false,
  "formal_uncertainty_coverage_established": false,
  "stress_frequencies_are_probabilities": false,
  "actual_saf_supply_verified": false,
  "independent_real_world_validation": false,
  "operational_feasibility_verified": false,
  "models_retrained": false,
  "status": "A9_COMPLETED"
}

Source: `evidence/A9/A9_summary.json`

## SO5A_KB_008 — ECO strategy and robustness

Strategy: ECO. Nominal lifecycle reduction: 9.0256%. Modeled fuel savings: 3.0407%. Incremental fuel cost: -0.0264 USD. Across 81 deterministic stress cases, lifecycle reduction ranges from 6.0757% to 9.1364%. Budget respected in 37.0370% of the tested cases. These frequencies are not probabilities. Results apply to eight independent cruise segments, not complete flights.

Source: `evidence/A9/portfolio_stress_summary.csv`

## SO5A_KB_009 — BALANCED strategy and robustness

Strategy: BALANCED. Nominal lifecycle reduction: 28.2691%. Modeled fuel savings: 3.0407%. Incremental fuel cost: 637.0283 USD. Across 81 deterministic stress cases, lifecycle reduction ranges from 25.6098% to 28.6550%. Budget respected in 48.1481% of the tested cases. These frequencies are not probabilities. Results apply to eight independent cruise segments, not complete flights.

Source: `evidence/A9/portfolio_stress_summary.csv`

## SO5A_KB_010 — CLIMATE strategy and robustness

Strategy: CLIMATE. Nominal lifecycle reduction: 29.6507%. Modeled fuel savings: 3.0407%. Incremental fuel cost: 2550.4541 USD. Across 81 deterministic stress cases, lifecycle reduction ranges from 27.1884% to 29.8984%. Budget respected in 48.1481% of the tested cases. These frequencies are not probabilities. Results apply to eight independent cruise segments, not complete flights.

Source: `evidence/A9/portfolio_stress_summary.csv`

## SO5A_KB_011 — L01 — Data

Eight independent cruise segments, not complete flights.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_012 — L02 — Data

Pilot sample is not representative of the entire fleet.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_013 — L03 — Aircraft mass

Actual mass is unknown; nominal mass is hypothetical.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_014 — L04 — Aircraft model

Default OpenAP engine configurations are assumed.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_015 — L05 — Physical screening

Full certified operating envelope is not verified.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_016 — L06 — Flight trajectory

Altitude transition fuel and time are not modeled.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_017 — L07 — Weather

No actual ERA5 conditions at alternative altitudes.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_018 — L08 — Wind

Historical wind is held constant and anchored.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_019 — L09 — Machine learning

D1 was not trained on the generated scenarios.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_020 — L10 — OOD

Nearest-neighbor screening provides no formal guarantee.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_021 — L11 — Hybrid model

OpenAP ratio anchoring is not independently validated.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_022 — L12 — Fuel labels

Historical labels are not independently measured fuel.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_023 — L13 — Contrails

PCR is a thermodynamic indicator, not a probability.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_024 — L14 — Contrails

Actual contrails and radiative forcing are not simulated.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_025 — L15 — SAF contrails

PCR screening uses conventional Jet-A1 properties.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_026 — L16 — Fuel properties

Equal LHV and unchanged fuel performance are assumed.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_027 — L17 — Economics

Fuel prices are SO4 assumptions, not market quotations.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_028 — L18 — Economics

Crew, maintenance and full operating costs are excluded.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_029 — L19 — SAF supply

Actual SAF availability and compatibility are unverified.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_030 — L20 — Optimization

MILP optimum is conditional on the finite candidate set.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_031 — L21 — Pareto

Sampled Pareto solutions are not the exhaustive global front.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_032 — L22 — Robustness

Stress-test frequencies are not calibrated probabilities.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_033 — L23 — Robustness

Fixed allocations are stressed without reoptimization.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_034 — L24 — Robustness

Fuel-saving haircut is accounting-based, not aerodynamic.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_035 — L25 — Climate impact

Lifecycle CO2e excludes separate non-CO2 radiative effects.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_036 — L26 — Operational use

Results are exploratory and not flight-dispatch guidance.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_037 — L27 — Units

Historical vertical-rate units remain provisionally interpreted.

Source: `evidence/A9/scientific_limitations.csv`

## SO5A_KB_038 — Custom scenario engine scope

The custom scenario engine supports altitude variations between -2000 and 2000 ft, TAS variations between -20 and 20 knots, ISA variations between -5 and 5 K, three assumed mass levels, and SAF fractions from 0 to 0.5. New scenarios use direct OpenAP estimation and conventional-fuel PCR screening. Direct D1 inference is not available for new unvalidated features. Custom simulations do not automatically enter the validated MILP candidate set.

Source: `engine_config.json`