# AeroGuard SO5-B Scientific Tool Engine

Portable scientific runtime containing 11 tools.

Included:
- Original SO2-C D1 inference model.
- Historical inference reference intervals.
- Original SO2-D exploratory uncertainty parameters.
- SO4 SAF allocation optimizer.
- SO5-A flight simulation and portfolio optimization.

Run independent tests:

    python test_engine.py

Example:

    from scientific_tool_engine import execute_scientific_tool

    result = execute_scientific_tool(
        "predict_reference_fuel",
        {"sample_id": 107223}
    )

Scientific constraints:
- Historical D1 inference only.
- No operational flight feasibility validation.
- No formal uncertainty coverage guarantee.
- No verified actual SAF supply.
- No dynamic D1 inference for off-grid scenarios.

Retrieval integration is pending B6.4.2.
The requirements file records tested package versions;
installation on another platform requires compatibility checks.