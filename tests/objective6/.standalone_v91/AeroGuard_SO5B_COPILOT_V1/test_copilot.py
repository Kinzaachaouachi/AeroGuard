
import sys
import json
import math

from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])

# No HTTP requests are permitted through requests.
with patch(
    "requests.sessions.Session.request",
    side_effect=RuntimeError("HTTP disabled during test")
):

    import copilot as c

    assert len(c.TOOL_REGISTRY) == 12
    assert len(c.hybrid_corpus) == 2450
    assert c.ALLOW_PROJECT_DATA is False

    print("Scientific runtime: PASSED")

    # Actual local numerical calculation.

    local = c.execute_scientific_tool(
        "calculate_jet_co2",
        {"fuel_kg": 1000}
    )

    assert local["success"]
    assert local["result"]["combustion_co2_kg"] == 3160

    print("Local CO2 reproduction: PASSED")

    # Actual local retrieval.

    retrieval = c.execute_scientific_tool(
        "search_scientific_knowledge",
        {
            "query": "Persistent contrail regions SAC ISSR",
            "knowledge_origin": "EXTERNAL",
            "top_k": 2
        }
    )

    assert retrieval["success"]

    passages = retrieval["result"]["passages"]

    assert len(passages) == 2

    assert all(
        p["knowledge_origin"] == "EXTERNAL"
        for p in passages
    )

    print("Local scientific retrieval: PASSED")

    # Privacy guardrail.

    schemas = c.available_agent_tools()

    assert len(schemas) == 2

    rejected = c.execute_agent_tool(
        "predict_reference_fuel",
        {"sample_id": 107223},
        schemas
    )

    assert not rejected["success"]

    print("Tool authorization: PASSED")

    # Mock the LLM, not the scientific engine.
    # This validates orchestration without an API call.

    def mocked_llm(final_answer):

        responses = [

            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "test_call_1",
                    "type": "function",
                    "function": {
                        "name": "calculate_jet_co2",
                        "arguments": '{"fuel_kg": 1000}'
                    }
                }]
            },

            {
                "role": "assistant",
                "content": final_answer
            }
        ]

        def call(messages, tools=None, tool_choice="auto"):

            message = responses.pop(0)

            return {
                "message": message,
                "finish_reason": (
                    "tool_calls"
                    if message.get("tool_calls")
                    else "stop"
                ),
                "usage": {"total_tokens": 0},
                "model": c.LLM_MODEL,
                "provider": "MOCK",
                "latency_seconds": 0
            }

        return call

    original_llm = c.call_climate_llm

    c.call_climate_llm = mocked_llm(
        "3160 kg CO2 [Tool: calculate_jet_co2 – T1]"
    )

    result = c.climate_copilot(
        "Calculate combustion CO2 for 1000 kg of Jet A-1.",
        use_memory=True,
        verbose=False
    )

    assert result["status"] == "ANSWER_GENERATED"

    assert result["successful_tool_calls"] == 1

    assert result["citation_audit"]["normalization_applied"]

    assert "[T1]" in result["answer"]

    assert len(c.CONVERSATION_MEMORY[False]) == 2

    print("Agentic orchestration with mocked LLM: PASSED")
    print("Citation normalization: PASSED")
    print("Memory update: PASSED")

    # Ensure invalid aliases are still rejected.

    c.call_climate_llm = mocked_llm(
        "3160 kg CO2 [Tool: fake_tool – T1] [T1]"
    )

    invalid = c.climate_copilot(
        "Calculate CO2.",
        use_memory=False,
        verbose=False
    )

    assert invalid["status"] == "CITATION_REVIEW_REQUIRED"

    print("Invalid citation alias rejection: PASSED")

    c.call_climate_llm = original_llm

    # Test the actual report generator.

    report = c.export_scientific_report(
        result,
        "STANDALONE_TEST"
    )

    for key in [
        "json_path",
        "markdown_path",
        "html_path"
    ]:

        path = Path(report[key])

        assert path.is_file()
        assert path.stat().st_size > 0

    print("Standalone scientific reports: PASSED")

    c.reset_copilot_memory()

    assert not c.CONVERSATION_MEMORY[False]

    print("Memory reset: PASSED")
    print("STANDALONE_COPILOT_VALIDATED")
