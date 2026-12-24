
import json
import sys
import math
import inspect
import importlib.util
import numpy as np
import pandas as pd

from pathlib import Path
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent

ENGINES_DIR = ROOT / "engines"
DATA_DIR = ROOT / "data"

def load_scientific_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise

    return module


def json_safe(value):

    if value is None or value is pd.NA:
        return None

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict("records"))

    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    raise TypeError(
        f"Unsupported scientific result: {type(value)}"
    )


def tool_calculate_jet_co2(fuel_kg):

    return {

        "success": True,

        "fuel_type": "JET_A1",

        "fuel_kg": fuel_kg,

        "emission_factor_kg_co2_per_kg_fuel":
            CO2_FACTOR_JET,

        "combustion_co2_kg":
            fuel_kg * CO2_FACTOR_JET,

        "calculation":
            "fuel_kg * emission_factor",

        "lifecycle_emissions_included": False,

        "non_co2_effects_included": False,

        "direct_emissions_measurement": False
    }


def tool_list_prediction_references(
    aircraft_type=None,
    limit=10,
    offset=0
):

    result = d1_tool_references

    if aircraft_type is not None:

        result = result.loc[
            result["aircraft_type"].eq(aircraft_type)
        ]

    total = len(result)

    selected = result.iloc[
        offset:offset + limit
    ][[
        "sample_id",
        "flight_id",
        "aircraft_type",
        "duration_min"
    ]]

    return {

        "success": True,

        "total_matching_references": total,

        "returned_references": len(selected),

        "offset": offset,

        "has_more": offset + len(selected) < total,

        "references": selected.to_dict("records"),

        "reference_type": "HISTORICAL_INTERVAL",

        "independent_test_provenance_guaranteed": False
    }


def get_reference_row(sample_id):

    if sample_id not in reference_lookup.index:

        raise ValueError(
            f"Unknown historical sample_id: {sample_id}"
        )

    return reference_lookup.loc[[sample_id]]


def tool_predict_reference_fuel(sample_id):

    row = get_reference_row(sample_id)

    # Actual model inference, not a lookup of saved predictions.

    prediction = scientific_d1_predictor.predict(

        row[D1_FEATURES],

        mode="primary"
    )

    fuel_kg = float(np.asarray(prediction).reshape(-1)[0])

    if not np.isfinite(fuel_kg) or fuel_kg < 0:

        raise ValueError("Invalid D1 fuel prediction")

    return {

        "success": True,

        "sample_id": int(sample_id),

        "flight_id": str(row.iloc[0]["flight_id"]),

        "aircraft_type": str(row.iloc[0]["aircraft_type"]),

        "duration_min": float(row.iloc[0]["duration_min"]),

        "model": "D1_MLP_Aviation_Weather",

        "predicted_fuel_kg": fuel_kg,

        "prediction_granularity": "OBSERVED_INTERVAL",

        "combustion_co2_kg": fuel_kg * CO2_FACTOR_JET,

        "combustion_co2_factor": CO2_FACTOR_JET,

        "satellite_embeddings_required": False,

        "original_preprocessing_reused": True,

        "model_retrained": False,

        "actual_fuel_measurement": False,

        "independent_test_provenance_guaranteed": False,

        "operational_forecasting_validated": False
    }


def calculate_exploratory_bounds(
    prediction_kg,
    nominal_level,
    method
):

    if not np.isfinite(prediction_kg) or prediction_kg < 0:

        raise ValueError("Invalid fuel prediction")

    if nominal_level not in [90, 95]:

        raise ValueError("Unsupported nominal level")

    if method not in ["absolute", "normalized"]:

        raise ValueError("Unsupported uncertainty method")

    quantile = UNCERTAINTY_QUANTILES[
        f"{method}_{nominal_level}"
    ]

    if method == "absolute":

        radius = quantile

    else:

        radius = quantile * max(
            prediction_kg,
            NORMALIZATION_FLOOR_KG
        )

    lower = max(0.0, prediction_kg - radius)
    upper = prediction_kg + radius

    return {

        "nominal_level_pct": nominal_level,

        "method": method,

        "calibration_quantile": quantile,

        "radius_kg": radius,

        "fuel_lower_kg": lower,

        "fuel_upper_kg": upper,

        "interval_width_kg": upper - lower,

        "combustion_co2_lower_kg":
            lower * CO2_FACTOR_JET,

        "combustion_co2_upper_kg":
            upper * CO2_FACTOR_JET,

        "lower_bound_clipped_at_zero": True
    }


def tool_get_fuel_uncertainty(
    sample_id,
    nominal_level=90
):

    prediction = tool_predict_reference_fuel(
        sample_id
    )

    fuel_kg = prediction["predicted_fuel_kg"]

    return {

        "success": True,

        "sample_id": int(sample_id),

        "model": prediction["model"],

        "predicted_fuel_kg": fuel_kg,

        "absolute_interval":
            calculate_exploratory_bounds(
                fuel_kg,
                nominal_level,
                "absolute"
            ),

        "normalized_interval":
            calculate_exploratory_bounds(
                fuel_kg,
                nominal_level,
                "normalized"
            ),

        "normalization_floor_kg":
            NORMALIZATION_FLOOR_KG,

        "calibration_source":
            uncertainty_source.name,

        "calibration_unit": "flight",

        "status": "EXPLORATORY_ONLY",

        "formal_coverage_guarantee": False,

        "actual_fuel_measurement": False,

        "dynamic_scenario_uncertainty": False,

        "operational_forecasting_validated": False
    }


def execute_scientific_tool(tool_name, arguments=None):

    if arguments is None:
        arguments = {}

    if (
        not isinstance(tool_name, str)
        or tool_name not in TOOL_REGISTRY
    ):

        return {
            "success": False,
            "error": "UNKNOWN_TOOL"
        }

    tool = TOOL_REGISTRY[tool_name]

    try:

        # Reject NaN, Infinity and non-JSON arguments.

        json.dumps(arguments, allow_nan=False)

        validator = Draft202012Validator(
            tool["parameters"]
        )

        errors = list(
            validator.iter_errors(arguments)
        )

        if errors:

            return {

                "success": False,

                "tool": tool_name,

                "error": "INVALID_ARGUMENTS",

                "details": [
                    error.message for error in errors
                ]
            }

        # Verify compatibility with the true API.

        inspect.signature(
            tool["function"]
        ).bind(**arguments)

        result = tool["function"](**arguments)

        safe_result = json_safe(result)

        # Preserve failures returned by the engine.

        engine_success = (

            safe_result.get("success", True)

            if isinstance(safe_result, dict)

            else True
        )

        response = {

            "success": bool(engine_success),

            "tool": tool_name,

            "source": tool["source"],

            "input_arguments": arguments,

            "result": safe_result,

            "limitations": tool["limitations"]
        }

        json.dumps(response, allow_nan=False)

        return response

    except Exception as exc:

        return {

            "success": False,

            "tool": tool_name,

            "source": tool["source"],

            "error": type(exc).__name__,

            "details": str(exc)[:1000]
        }



# Load original scientific engines from relative paths.

flight_engine = load_scientific_module(
    "portable_aeroguard_flight",
    ENGINES_DIR / "so5a" / "flight_scenario_engine.py"
)

saf_engine = load_scientific_module(
    "portable_aeroguard_saf",
    ENGINES_DIR / "so4" / "saf_optimizer.py"
)

D1_PACKAGE_DIR = ENGINES_DIR / "so2c"

d1_module = load_scientific_module(
    "portable_aeroguard_d1",
    D1_PACKAGE_DIR / "inference.py"
)

scientific_d1_predictor = (
    d1_module.AeroGuardPredictor(
        package_dir=D1_PACKAGE_DIR
    )
)

d1_registry = json.loads(
    (D1_PACKAGE_DIR / "feature_registry.json")
    .read_text()
)

D1_FEATURES = (
    list(d1_registry["aviation_features"])
    + list(d1_registry["weather_features"])
)

d1_tool_references = pd.read_parquet(
    DATA_DIR / "d1_tool_references.parquet"
)

reference_lookup = d1_tool_references.set_index(
    "sample_id",
    drop=False
)

uncertainty_config = json.loads(
    (DATA_DIR / "uncertainty_tool_config.json")
    .read_text()
)

UNCERTAINTY_QUANTILES = uncertainty_config[
    "quantiles"
]

NORMALIZATION_FLOOR_KG = float(
    uncertainty_config["normalization_floor_kg"]
)

uncertainty_source = (
    DATA_DIR / uncertainty_config["source_file"]
)

assert uncertainty_source.is_file()

assert (
    uncertainty_config["formal_coverage_guarantee"]
    is False
)

flight_config = json.loads(
    (ENGINES_DIR / "so5a" / "engine_config.json")
    .read_text()
)

CO2_FACTOR_JET = float(
    flight_config["co2_factor_jet"]
)

assert len(D1_FEATURES) == 40
assert len(d1_tool_references) == 881
assert reference_lookup.index.is_unique

# Bind declarations to the original Python APIs.

FUNCTION_MAP = {

    "list_flight_references":
        flight_engine.list_references,

    "list_fuel_options":
        flight_engine.list_fuels,

    "get_catalog_scenario":
        flight_engine.get_scenario,

    "simulate_flight_profile":
        flight_engine.simulate_custom_profile,

    "get_portfolio_strategies":
        flight_engine.get_strategies,

    "optimize_flight_portfolio":
        flight_engine.optimize_portfolio,

    "optimize_saf_allocation":
        saf_engine.optimize_saf,

    "calculate_jet_co2":
        tool_calculate_jet_co2,

    "list_prediction_references":
        tool_list_prediction_references,

    "predict_reference_fuel":
        tool_predict_reference_fuel,

    "get_fuel_uncertainty":
        tool_get_fuel_uncertainty
}

declarations = json.loads(
    (ROOT / "scientific_tool_registry.json")
    .read_text()
)

TOOL_REGISTRY = {}

for declaration in declarations:

    name = declaration["name"]

    function = FUNCTION_MAP[name]

    Draft202012Validator.check_schema(
        declaration["parameters"]
    )

    assert set(
        declaration["parameters"]["properties"]
    ).issubset(
        inspect.signature(function).parameters
    )

    TOOL_REGISTRY[name] = {

        **declaration,

        "function": function
    }

assert len(TOOL_REGISTRY) == 11


def list_tools():

    return [

        {
            key: value

            for key, value in tool.items()

            if key != "function"
        }

        for tool in TOOL_REGISTRY.values()
    ]
