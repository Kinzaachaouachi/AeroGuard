
import os
import re
import json
import time
import copy
import math
import html
import hashlib
import requests

from pathlib import Path
from datetime import datetime, timezone
from jsonschema import Draft202012Validator

from tool_engine import (
    TOOL_REGISTRY,
    execute_scientific_tool,
    get_llm_tool_schemas
)

from retrieval_engine import hybrid_corpus

ROOT = Path(__file__).resolve().parent

LLM_TOOLS = get_llm_tool_schemas()

llm_config = json.loads(
    (ROOT / "config" / "llm_config.json")
    .read_text(encoding="utf-8")
)

agent_config = json.loads(
    (ROOT / "config" / "agent_config.json")
    .read_text(encoding="utf-8")
)

LLM_PROVIDER = llm_config["provider"]
LLM_MODEL = llm_config["model"]
LLM_BASE_URL = llm_config["base_url"]

LLM_TEMPERATURE = llm_config["temperature"]

LLM_MAX_COMPLETION_TOKENS = llm_config[
    "max_completion_tokens"
]

CLIMATE_SYSTEM_PROMPT = llm_config[
    "system_prompt"
]

MAX_TOOL_CALLS = agent_config["max_tool_calls"]
MAX_API_CALLS = agent_config["max_api_calls"]
MAX_HISTORY_TURNS = agent_config["max_history_turns"]

MAX_TOOL_RESULT_CHARS = agent_config[
    "max_tool_result_chars"
]

# Privacy-preserving default configuration.
ALLOW_PROJECT_DATA = False

CONVERSATION_MEMORY = {
    False: [],
    True: []
}

REPORTS_DIR = Path(
    os.environ.get(
        "AEROGUARD_REPORTS_DIR",
        str(Path.cwd() / "Generated_Reports")
    )
)

def get_groq_api_key():

    key = os.environ.get("GROQ_API_KEY", "").strip()

    if not key:
        raise RuntimeError(
            "Set the GROQ_API_KEY environment variable."
        )

    return key


CITATION_PATTERN = '\\[\\s*(C:[^\\]\\s]+|T\\d+)\\s*\\]'


def groq_request(method, endpoint, payload=None):

    MAX_RETRIES = 5

    for attempt in range(MAX_RETRIES + 1):

        response = requests.request(
            method,
            LLM_BASE_URL + endpoint,
            headers={
                "Authorization": f"Bearer {get_groq_api_key()}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=90
        )

        if response.ok:
            return response.json()

        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}

        # Automatic recovery from temporary rate limits
        if response.status_code == 429 and attempt < MAX_RETRIES:

            try:
                wait = float(
                    response.headers.get("Retry-After", "")
                ) + 1
            except (ValueError, TypeError):
                wait = 5 * (2 ** attempt)

            if 0 <= wait <= 60:

                print(
                    f"Rate limit reached. "
                    f"Retry {attempt + 1}/{MAX_RETRIES} "
                    f"in {wait:.1f} seconds."
                )

                time.sleep(wait)
                continue

        # Other errors or exhausted retries
        raise RuntimeError(
            f"Groq HTTP {response.status_code}: "
            f"{error.get('message', 'Request failed')}"
        )


def call_climate_llm(
    messages,
    tools=None,
    tool_choice="auto"
):

    payload = {

        "model": LLM_MODEL,

        "messages": messages,

        "temperature": LLM_TEMPERATURE,

        "max_completion_tokens":
            LLM_MAX_COMPLETION_TOKENS,

        "stream": False
    }

    if tools is not None:

        payload["tools"] = tools
        payload["tool_choice"] = tool_choice

    start = time.perf_counter()

    response = groq_request(

        "POST",

        "/chat/completions",

        payload
    )

    choice = response["choices"][0]

    return {

        "message": choice["message"],

        "finish_reason": choice.get("finish_reason"),

        "usage": response.get("usage") or {},

        "model": response.get("model"),

        "provider": LLM_PROVIDER,

        "latency_seconds":
            time.perf_counter() - start
    }


def assistant_history_message(message):

    result = {

        "role": "assistant",

        "content": message.get("content")
    }

    if message.get("tool_calls"):

        result["tool_calls"] = message["tool_calls"]

    return result


def available_agent_tools():

    tools = copy.deepcopy(LLM_TOOLS)

    if not ALLOW_PROJECT_DATA:

        tools = [
            tool for tool in tools
            if tool["function"]["name"] in [
                "search_scientific_knowledge",
                "calculate_jet_co2"
            ]
        ]

    # Limit retrieval context to reduce API token usage.

    for tool in tools:

        if tool["function"]["name"] == \
                "search_scientific_knowledge":

            properties = tool["function"][
                "parameters"
            ]["properties"]

            properties["top_k"]["maximum"] = 3
            properties["top_k"]["default"] = 2

            if not ALLOW_PROJECT_DATA:

                properties["knowledge_origin"]["enum"] = [
                    "EXTERNAL"
                ]

                properties["module"]["enum"] = sorted(
                    hybrid_corpus.loc[
                        hybrid_corpus["knowledge_origin"]
                        .eq("EXTERNAL"),
                        "module"
                    ].dropna().unique().tolist()
                )

    return tools


def remove_sensitive_fields(value):

    blocked = {
        "flight_id",
        "callsign",
        "icao24",
        "registration",
        "latitude",
        "longitude",
        "source_sha256",
        "original_provenance_json"
    }

    if isinstance(value, dict):

        return {
            key: remove_sensitive_fields(item)
            for key, item in value.items()
            if key.lower() not in blocked
        }

    if isinstance(value, list):

        return [
            remove_sensitive_fields(item)
            for item in value
        ]

    return value


def execute_agent_tool(name, arguments, schemas):

    allowed = {
        tool["function"]["name"]:
            tool["function"]["parameters"]
        for tool in schemas
    }

    if name not in allowed:

        return {
            "success": False,
            "error": "TOOL_NOT_AUTHORIZED"
        }

    arguments = dict(arguments)

    if name == "search_scientific_knowledge":

        arguments.setdefault("top_k", 2)

        if not ALLOW_PROJECT_DATA:

            arguments.setdefault(
                "knowledge_origin", "EXTERNAL"
            )

    errors = list(
        Draft202012Validator(
            allowed[name]
        ).iter_errors(arguments)
    )

    if errors:

        return {
            "success": False,
            "error": "INVALID_ARGUMENTS",
            "details": [
                error.message for error in errors
            ]
        }

    return execute_scientific_tool(
        name, arguments
    )


def prepare_evidence(response, evidence_id):

    result = remove_sensitive_fields(
        copy.deepcopy(response)
    )

    result["evidence_id"] = evidence_id

    references = []

    if result.get("success"):

        references.append({
            "citation_id": evidence_id,
            "type": "scientific_tool",
            "tool": result.get("tool"),
            "source": result.get("source")
        })

        if result.get("tool") == \
                "search_scientific_knowledge":

            for passage in result["result"]["passages"]:

                citation_id = (
                    "C:" + passage["chunk_id"]
                )

                passage["citation_id"] = citation_id

                references.append({
                    "citation_id": citation_id,
                    "type": "document",
                    "chunk_id": passage["chunk_id"],
                    "title": passage.get("title"),
                    "source_file": passage.get("source_file"),
                    "source_locator": passage.get(
                        "source_locator"
                    ),
                    "page_number": passage.get("page_number")
                })

    content = json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False
    )

    if len(content) > MAX_TOOL_RESULT_CHARS:

        result = {
            "success": False,
            "evidence_id": evidence_id,
            "error": "TOOL_RESULT_TOO_LARGE",
            "details": (
                "Request a narrower result. "
                "The full result remains local."
            )
        }

        references = []

    return result, references


def validate_citations(answer, references):

    found = set(
        re.findall(CITATION_PATTERN, answer)
    )

    allowed = {
        item["citation_id"]
        for item in references
    }

    invalid = sorted(found - allowed)

    document_citations = {
        item["citation_id"]
        for item in references
        if item["type"] == "document"
    }

    return {
        "citations_found": sorted(found),
        "invalid_citations": invalid,
        "citation_identifiers_valid": not invalid,
        "citation_present": bool(found),
        "document_citation_present": bool(
            found & document_citations
        ),
        "semantic_entailment_verified": False
    }


def climate_copilot(
    question,
    use_memory=True,
    verbose=True
):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Empty question")

    start = time.perf_counter()

    schemas = available_agent_tools()

    memory = CONVERSATION_MEMORY[
        ALLOW_PROJECT_DATA
    ]

    prompt = CLIMATE_SYSTEM_PROMPT + """

Use concise scientific answers.
For documentary claims, cite actual retrieved chunks.
For calculations, cite the corresponding tool evidence.
Never reuse previous-turn citations without new evidence.
Use at most 3 retrieved passages per search.
Stop calling tools when sufficient evidence is available.
"""

    if not ALLOW_PROJECT_DATA:

        prompt += """
Privacy mode:
Only public external knowledge and generic Jet A-1
combustion calculations are available.
Do not request internal project data.
"""

    messages = [{
        "role": "system",
        "content": prompt
    }]

    if use_memory:

        messages.extend(
            memory[-2 * MAX_HISTORY_TURNS:]
        )

    messages.append({
        "role": "user",
        "content": question
    })

    trace = []
    references = []
    api_records = []

    answer = None
    status = "MAX_API_CALLS_REACHED"

    for step in range(MAX_API_CALLS):

        remaining = MAX_TOOL_CALLS - len(trace)

        force_answer = (
            remaining == 0
            or step == MAX_API_CALLS - 1
        )

        try:

            llm = call_climate_llm(
                messages,
                tools=schemas,
                tool_choice=(
                    "none" if force_answer else "auto"
                )
            )

        except (RuntimeError, requests.RequestException) as exc:

            print("API ERROR:", str(exc))

            status = "API_ERROR"
            break

        api_records.append({
            key: value
            for key, value in llm.items()
            if key != "message"
        })

        message = llm["message"]

        calls = message.get("tool_calls") or []

        # Final answer.

        if not calls:

            answer = message.get("content")

            if llm["finish_reason"] == "length":

                status = "ANSWER_TRUNCATED"

            elif isinstance(answer, str) and answer.strip():

                status = "ANSWER_GENERATED"

            else:

                status = "EMPTY_ANSWER"

            break

        if force_answer or len(calls) > remaining:

            status = "TOOL_BUDGET_EXCEEDED"
            break

        messages.append(
            assistant_history_message(message)
        )

        # Execute the selected tools locally.

        for call in calls:

            evidence_id = f"T{len(trace) + 1}"

            name = call["function"]["name"]

            arguments = {}
            tool_start = time.perf_counter()

            try:

                arguments = json.loads(
                    call["function"]["arguments"]
                )

                if not isinstance(arguments, dict):
                    raise ValueError("Expected JSON object")

                local_result = execute_agent_tool(
                    name, arguments, schemas
                )

            except (ValueError, TypeError, KeyError):

                local_result = {
                    "success": False,
                    "error": "INVALID_TOOL_ARGUMENTS"
                }

            remote_result, new_refs = prepare_evidence(
                local_result,
                evidence_id
            )

            references.extend(new_refs)

            trace.append({
                "evidence_id": evidence_id,
                "tool": name,
                "arguments": arguments,
                "success": remote_result.get(
                    "success", False
                ),
                "response": remote_result,
                "local_result": local_result,
                "latency_seconds": (
                    time.perf_counter() - tool_start
                )
            })

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    remote_result,
                    ensure_ascii=False,
                    allow_nan=False
                )
            })

            if verbose:

                print(
                    f"[{evidence_id}]",
                    name,
                    "|",
                    "SUCCESS"
                    if remote_result.get("success")
                    else "FAILED"
                )

    if not isinstance(answer, str) or not answer.strip():

        answer = (
            "La demande n'a pas pu être terminée. "
            f"Statut : {status}"
        )

    # ========================================================
    # Normalize and validate citation identifiers
    # ========================================================

    raw_answer = answer

    tool_references = {
        ref["citation_id"]: ref.get("tool")
        for ref in references
        if ref["type"] == "scientific_tool"
    }

    invalid_aliases = []

    def normalize_tool_citation(match):

        tool_name = match.group(1)
        citation_id = match.group(2)

        if tool_references.get(citation_id) == tool_name:
            return f"[{citation_id}]"

        invalid_aliases.append(match.group(0))

        return match.group(0)

    answer = re.sub(
        r"\[\s*Tool:\s*(\w+)\s*[-–—]\s*(T\d+)\s*\]",
        normalize_tool_citation,
        answer,
        flags=re.IGNORECASE
    )

    citation_audit = validate_citations(
        answer,
        references
    )

    if invalid_aliases:

        citation_audit["invalid_citations"].extend(
            invalid_aliases
        )

        citation_audit["citation_identifiers_valid"] = False

    citation_audit["normalization_applied"] = (
        raw_answer != answer
    )



    if status == "ANSWER_GENERATED":

        if citation_audit["invalid_citations"]:

            status = "CITATION_REVIEW_REQUIRED"

        elif references and not citation_audit[
            "citation_present"
        ]:

            status = "CITATION_REVIEW_REQUIRED"

        elif any(
            ref["type"] == "document"
            for ref in references
        ) and not citation_audit[
            "document_citation_present"
        ]:

            status = "CITATION_REVIEW_REQUIRED"

    # Preserve conversation context but remove old citations.

    if use_memory and status == "ANSWER_GENERATED":

        memory.extend([
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": re.sub(
                    CITATION_PATTERN, "", answer
                )
            }
        ])

        del memory[:-2 * MAX_HISTORY_TURNS]

    return {
        "question": question,
        "answer": answer,
        "provider": LLM_PROVIDER,
        "model": LLM_MODEL,
        "status": status,
        "tool_calls": len(trace),
        "successful_tool_calls": sum(
            item["success"] for item in trace
        ),
        "trace": trace,
        "references": references,
        "citation_audit": citation_audit,
        "api_calls": len(api_records),
        "api_records": api_records,
        "total_tokens": sum(
            item["usage"].get("total_tokens", 0)
            for item in api_records
        ),
        "latency_seconds": (
            time.perf_counter() - start
        ),
        "factual_accuracy_verified": False
    }


def reset_copilot_memory():

    for memory in CONVERSATION_MEMORY.values():
        memory.clear()

    print("Conversation memory cleared")


def ask_copilot(question):

    result = climate_copilot(question)

    print("\n" + "=" * 65)
    print("AEROGUARD CLIMATE COPILOT")
    print("=" * 65)

    print(result["answer"])

    print("\nSOURCES")

    for reference in result["references"]:

        print(
            f"[{reference['citation_id']}]",
            reference.get("title")
            or reference.get("source")
        )

    print("\nEXECUTION AUDIT")

    print("Status:", result["status"])
    print("Tool calls:", result["tool_calls"])
    print("API calls:", result["api_calls"])
    print("Tokens:", result["total_tokens"])
    print(
        "Latency:",
        round(result["latency_seconds"], 2),
        "seconds"
    )
    print("Citations:", result["citation_audit"])

    return result


def escape_html(value):

    return html.escape(str(value))


def pretty_json(value):

    return json.dumps(
        value,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    )


def report_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def export_scientific_report(
    result,
    report_id,
    title="AeroGuard Scientific Report"
):

    if not re.fullmatch(r"[A-Za-z0-9_-]+", report_id):
        raise ValueError("Invalid report identifier")

    report_dir = REPORTS_DIR / report_id
    report_dir.mkdir(parents=True, exist_ok=True)

    generated_at = datetime.now(
        timezone.utc
    ).isoformat()

    question = result.get("question", "")
    answer = result.get("answer", "")
    status = result.get("status", "UNKNOWN")

    trace = result.get("trace", [])
    references = result.get("references", [])

    citation_audit = result.get(
        "citation_audit", {}
    )

    # Report only verified execution facts.
    # Do not claim that citation entailment or
    # scientific accuracy has been independently validated.

    audit = {

        "status": status,

        "provider": result.get("provider"),

        "model": result.get("model"),

        "tool_calls": len(trace),

        "successful_tool_calls": sum(
            bool(item.get("success"))
            for item in trace
        ),

        "api_calls": result.get("api_calls", 0),

        "total_tokens": result.get("total_tokens", 0),

        "latency_seconds": result.get(
            "latency_seconds"
        ),

        "citation_identifier_validation":
            citation_audit.get(
                "citation_identifiers_valid"
            ),

        "formal_answer_accuracy_verified": False,

        "citation_entailment_verified": False
    }

    limitations = [

        "Modeled results are not direct measurements.",

        "Operational flight feasibility is not established.",

        "Citation identifiers do not guarantee scientific entailment.",

        "The report is exploratory and requires scientific review.",

        "Combustion CO2 and lifecycle CO2e are distinct quantities."
    ]

    # Collect tool-specific scientific limitations.

    for item in trace:

        response = item.get("response", {})

        limitations.extend(
            response.get("limitations", [])
        )

    limitations = list(
        dict.fromkeys(limitations)
    )

    # --------------------------------------------------------
    # A. Structured JSON report
    # --------------------------------------------------------

    report = {

        "report_id": report_id,

        "title": title,

        "generated_at_utc": generated_at,

        "question": question,

        "scientific_answer": answer,

        "execution_audit": audit,

        "scientific_evidence": trace,

        "references": references,

        "citation_audit": citation_audit,

        "scientific_limitations": limitations
    }

    json_path = report_dir / "report.json"

    json_path.write_text(
        pretty_json(report),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # B. Markdown scientific report
    # --------------------------------------------------------

    markdown = [

        f"# {title}",

        f"**Report ID:** {report_id}",

        f"**Generated:** {generated_at}",

        "## 1. Scientific objective",

        question,

        "## 2. Results and interpretation",

        answer,

        "## 3. Scientific methods and evidence"
    ]

    for item in trace:

        markdown.extend([

            f"### {item.get('evidence_id')} — "
            f"{item.get('tool')}",

            f"Execution successful: {item.get('success')}",

            "```json",

            pretty_json(
                item.get("response", {})
            ),

            "```"
        ])

    markdown.append("## 4. Scientific references")

    for ref in references:

        markdown.append(

            f"- [{ref['citation_id']}] "
            f"{ref.get('title') or ref.get('source')} "
            f"— {ref.get('source_file') or ''} "
            f"{ref.get('source_locator') or ''}"
        )

    markdown.append("## 5. Scientific limitations")

    markdown.extend(
        f"- {item}" for item in limitations
    )

    markdown.extend([

        "## 6. Execution and reproducibility audit",

        "```json",

        pretty_json(audit),

        "```"
    ])

    md_path = report_dir / "report.md"

    md_path.write_text(

        "\n\n".join(markdown),

        encoding="utf-8"
    )

    # --------------------------------------------------------
    # C. HTML report for browser and PDF printing
    # --------------------------------------------------------

    evidence_html = ""

    for item in trace:

        evidence_html += f"""
        <details>
            <summary>
                {escape_html(item.get('evidence_id'))}
                — {escape_html(item.get('tool'))}
                | Success: {escape_html(item.get('success'))}
            </summary>

            <pre>{escape_html(pretty_json(
                item.get('response', {})
            ))}</pre>
        </details>
        """

    references_html = "".join(

        f"<li><strong>"
        f"[{escape_html(ref['citation_id'])}]"
        f"</strong> "
        f"{escape_html(ref.get('title') or ref.get('source'))}"
        f"<br>{escape_html(ref.get('source_file') or '')} "
        f"{escape_html(ref.get('source_locator') or '')}"
        f"</li>"

        for ref in references
    )

    limitations_html = "".join(

        f"<li>{escape_html(item)}</li>"

        for item in limitations
    )

    document = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>{escape_html(title)}</title>

<style>
body {{
    font-family: Arial, sans-serif;
    background: #f1f5f9;
    color: #172b4d;
    margin: 0;
    line-height: 1.65;
}}

main {{
    max-width: 1000px;
    margin: 35px auto;
    background: white;
    padding: 38px;
    border-radius: 12px;
}}

header {{
    border-bottom: 4px solid #159a80;
    padding-bottom: 20px;
}}

h1 {{
    color: #123b57;
}}

h2 {{
    color: #16796c;
    margin-top: 34px;
}}

.summary {{
    display: flex;
    flex-wrap: wrap;
    gap: 15px;
    margin: 25px 0;
}}

.metric {{
    flex: 1;
    min-width: 150px;
    padding: 18px;
    background: #eaf5f2;
    border-radius: 8px;
}}

.metric strong {{
    display: block;
    font-size: 23px;
}}

.answer {{
    white-space: pre-wrap;
    background: #f8fafc;
    padding: 20px;
    border-left: 4px solid #159a80;
}}

pre {{
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: #eef2f7;
    padding: 18px;
    font-size: 12px;
}}

details {{
    padding: 15px;
    margin-bottom: 10px;
    border: 1px solid #dce5ed;
    border-radius: 8px;
}}

summary {{
    cursor: pointer;
    font-weight: bold;
}}

footer {{
    margin-top: 40px;
    color: #64748b;
    border-top: 1px solid #dce5ed;
    padding-top: 15px;
}}

@media print {{
    body {{
        background: white;
    }}

    main {{
        margin: 0;
        padding: 12px;
        max-width: none;
    }}
}}
</style>
</head>

<body>
<main>

<header>
    <strong>AEROGUARD SUSTAINABILITY</strong>
    <p>Climate Copilot | Scientific Decision Support</p>
    <h1>{escape_html(title)}</h1>
    <p>Report: {escape_html(report_id)}</p>
    <p>Generated: {escape_html(generated_at)}</p>
</header>

<div class="summary">

    <div class="metric">
        Execution status
        <strong>{escape_html(status)}</strong>
    </div>

    <div class="metric">
        Scientific tools executed
        <strong>{audit['tool_calls']}</strong>
    </div>

    <div class="metric">
        API calls
        <strong>{audit['api_calls']}</strong>
    </div>

</div>

<h2>1. Scientific objective</h2>

<p>{escape_html(question)}</p>

<h2>2. Results and interpretation</h2>

<div class="answer">{escape_html(answer)}</div>

<h2>3. Scientific methods and evidence</h2>

{evidence_html}

<h2>4. Scientific references</h2>

<ul>{references_html}</ul>

<h2>5. Scientific limitations</h2>

<ul>{limitations_html}</ul>

<h2>6. Execution and reproducibility audit</h2>

<pre>{escape_html(pretty_json(audit))}</pre>

<footer>
AeroGuard Climate Copilot — SO5-B<br>
Exploratory scientific decision-support report.
Not an operational aviation recommendation.
</footer>

</main>
</body>
</html>
"""

    html_path = report_dir / "report.html"

    html_path.write_text(
        document,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # D. Report integrity manifest
    # --------------------------------------------------------

    paths = [
        json_path,
        md_path,
        html_path
    ]

    manifest = {

        "report_id": report_id,

        "files": [

            {

                "filename": path.name,

                "size_bytes": path.stat().st_size,

                "sha256": report_sha256(path)
            }

            for path in paths
        ]
    }

    (report_dir / "manifest.json").write_text(

        pretty_json(manifest),

        encoding="utf-8"
    )

    return {

        "success": True,

        "report_id": report_id,

        "json_path": str(json_path),

        "markdown_path": str(md_path),

        "html_path": str(html_path),

        "manifest": manifest
    }


def generate_scientific_report(question, report_id):

    # Only this interactive function calls the LLM.
    # Formatting and file generation remain local.

    result = climate_copilot(
        question,
        use_memory=False
    )

    report = export_scientific_report(
        result,
        report_id
    )

    print("Report generated:", report["html_path"])

    return report




if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="AeroGuard Climate Copilot"
    )

    parser.add_argument(
        "question",
        help="Scientific question"
    )

    parser.add_argument(
        "--report",
        default=None,
        help="Optional scientific report identifier"
    )

    args = parser.parse_args()

    result = ask_copilot(args.question)

    if args.report:

        if result["status"] != "ANSWER_GENERATED":
            raise RuntimeError(
                "Cannot export an unvalidated agent answer."
            )

        report = export_scientific_report(
            result,
            args.report
        )

        print("Report:", report["html_path"])
