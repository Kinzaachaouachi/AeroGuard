
import json
import inspect

from pathlib import Path
from jsonschema import Draft202012Validator

import scientific_tool_engine as scientific
import retrieval_engine as retrieval

ROOT = Path(__file__).resolve().parent

declarations = json.loads(
    (ROOT / "complete_tool_registry.json").read_text()
)

retrieval_declaration = next(

    item for item in declarations

    if item["name"] == "search_scientific_knowledge"
)

Draft202012Validator.check_schema(
    retrieval_declaration["parameters"]
)

assert set(
    retrieval_declaration["parameters"]["properties"]
).issubset(

    inspect.signature(
        retrieval.tool_search_knowledge
    ).parameters
)

scientific.TOOL_REGISTRY[
    "search_scientific_knowledge"
] = {

    **retrieval_declaration,

    "function": retrieval.tool_search_knowledge
}

assert len(scientific.TOOL_REGISTRY) == 12

execute_scientific_tool = scientific.execute_scientific_tool

list_tools = scientific.list_tools

TOOL_REGISTRY = scientific.TOOL_REGISTRY


def get_llm_tool_schemas():

    return json.loads(

        (ROOT / "complete_llm_tool_schemas.json")
        .read_text()
    )
