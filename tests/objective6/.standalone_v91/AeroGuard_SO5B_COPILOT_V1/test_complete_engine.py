
import sys
import json
import math
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from tool_engine import (
    execute_scientific_tool,
    list_tools,
    get_llm_tool_schemas
)

assert len(list_tools()) == 12
assert len(get_llm_tool_schemas()) == 12

print("COMPLETE TOOL REGISTRY: PASSED")

questions = pd.read_json(

    ROOT / "retrieval" / "benchmark_questions.jsonl",

    lines=True
)

rankings = pd.read_csv(

    ROOT / "retrieval" / "benchmark_rankings.csv"
)

method_mapping = {

    "M1_DENSE": "dense",

    "M2_BM25": "bm25",

    "M3_HYBRID": "hybrid",

    "M4_ENHANCED": "enhanced"
}

records = []

for question in questions.to_dict("records"):

    query_id = question["query_id"]

    for method_id, method in method_mapping.items():

        arguments = {

            "query": question["query"],

            "method": method,

            "top_k": 5
        }

        if question["scope"] != "MIXED":

            arguments["knowledge_origin"] = (
                question["scope"]
            )

        response = execute_scientific_tool(

            "search_scientific_knowledge",

            arguments
        )

        assert response["success"], response

        passages = response["result"]["passages"]

        actual_ids = [

            item["chunk_id"]

            for item in passages
        ]

        expected_ids = rankings.loc[

            rankings["query_id"].eq(query_id)

            & rankings["method"].eq(method_id)

        ].sort_values("rank")["chunk_id"].tolist()

        exact_match = actual_ids == expected_ids

        scope_preserved = (

            question["scope"] == "MIXED"

            or all(

                item["knowledge_origin"]
                == question["scope"]

                for item in passages
            )
        )

        overlap = len(

            set(actual_ids).intersection(expected_ids)
        )

        records.append({

            "query_id": query_id,

            "method": method_id,

            "expected_results": len(expected_ids),

            "actual_results": len(actual_ids),

            "exact_rank_match": exact_match,

            "top5_overlap": overlap,

            "scope_preserved": scope_preserved,

            "expected_ids": "|".join(expected_ids),

            "actual_ids": "|".join(actual_ids)
        })

        print(

            query_id,

            method_id,

            "|",

            "PASSED" if exact_match else "REVIEW"
        )

audit = pd.DataFrame(records)

audit.to_csv(

    ROOT / "retrieval_reproduction_audit.csv",

    index=False
)

# Verify module filtering.

filter_test = json.loads(

    (ROOT / "retrieval" / "filter_test.json")
    .read_text()
)

filtered = execute_scientific_tool(

    "search_scientific_knowledge",

    filter_test["arguments"]
)

assert filtered["success"]

filter_passages = filtered["result"]["passages"]

assert [

    item["chunk_id"]

    for item in filter_passages

] == filter_test["expected_chunk_ids"]

assert all(

    item["module"] == "SO5-A"

    and item["knowledge_origin"] == "INTERNAL"

    for item in filter_passages
)

print("MODULE FILTER: PASSED")

# Verify retrieval default.

default_response = execute_scientific_tool(

    "search_scientific_knowledge",

    {

        "query": "Sustainable aviation fuel",

        "top_k": 3
    }
)

assert default_response["success"]

assert (
    default_response["result"]["retrieval_method"]
    == "dense"
)

assert len(
    default_response["result"]["passages"]
) == 3

print("DEFAULT E5 RETRIEVER: PASSED")

# Verify scientific tools through the integrated runtime.

co2 = execute_scientific_tool(

    "calculate_jet_co2",

    {"fuel_kg": 1000}
)

assert co2["success"]

assert math.isclose(

    co2["result"]["combustion_co2_kg"],

    3160
)

prediction = execute_scientific_tool(

    "predict_reference_fuel",

    {"sample_id": 107223}
)

assert prediction["success"]

assert math.isclose(

    prediction["result"]["predicted_fuel_kg"],

    84.8415756225586,

    abs_tol=0.001,

    rel_tol=0
)

simulation = execute_scientific_tool(

    "simulate_flight_profile",

    {

        "baseline_id": "BASE_0004",

        "altitude_delta_ft": 500,

        "tas_delta_kt": 5,

        "pathway": "HEFA_UCO",

        "saf_fraction": 0.25
    }
)

assert simulation["success"]

assert math.isclose(

    simulation["result"]["scenario_fuel_kg"],

    191.37775636613276,

    abs_tol=0.001,

    rel_tol=0
)

print("INTEGRATED SCIENTIFIC TOOLS: PASSED")

# Verify invalid retrieval requests.

invalid_arguments = [

    {},

    {"query": ""},

    {"query": "SAF", "top_k": 100},

    {"query": "SAF", "method": "unknown"},

    {"query": "SAF", "module": "INVALID"},

    {"query": "SAF", "unknown_parameter": True}
]

for arguments in invalid_arguments:

    response = execute_scientific_tool(

        "search_scientific_knowledge",

        arguments
    )

    assert not response["success"], arguments

print("INVALID RETRIEVAL REQUESTS: PASSED")

assert len(audit) == 48

summary = {

    "independent_process": True,

    "registered_tools": len(list_tools()),

    "retrieval_runs": len(audit),

    "exact_ranking_matches": int(

        audit["exact_rank_match"].sum()
    ),

    "mean_top5_overlap": float(

        audit["top5_overlap"].mean()
    ),

    "all_scopes_preserved": bool(

        audit["scope_preserved"].all()
    ),

    "module_filter_verified": True,

    "default_dense_retriever_verified": True,

    "scientific_smoke_tests_passed": 3,

    "invalid_retrieval_requests_rejected":
        len(invalid_arguments),

    "status": (

        "COMPLETE_RUNTIME_VALIDATED"

        if audit["exact_rank_match"].all()

        and audit["scope_preserved"].all()

        else "RETRIEVAL_REPRODUCTION_REQUIRES_REVIEW"
    )
}

(ROOT / "complete_runtime_test_summary.json").write_text(

    json.dumps(summary, indent=2),

    encoding="utf-8"
)

print(json.dumps(summary, indent=2))
