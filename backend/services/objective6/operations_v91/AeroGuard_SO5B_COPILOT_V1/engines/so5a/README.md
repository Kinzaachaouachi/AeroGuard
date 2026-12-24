
# AeroGuard SO5-A Scientific Scenario Engine

Release: 1.0.0

## Public tools

- list_references()
- list_fuels()
- get_scenario()
- get_strategies()
- simulate_custom_profile()
- optimize_portfolio()

## Scientific scope

Eight independent historical cruise segments.

Dynamic simulation uses OpenAP and thermodynamic
contrail screening under hypothetical atmospheric
conditions.

Previously calculated D1 predictions are accessible
through the scenario catalog.

Optimization uses the validated finite MILP candidate
set. New custom simulations do not automatically
become optimization candidates.

## Limitations

Results are exploratory and not flight-dispatch
guidance. Actual mass, weather, SAF availability,
fuel compatibility and operational feasibility
are not established.

The RAG knowledge base contains project evidence,
not independent real-world validation.
