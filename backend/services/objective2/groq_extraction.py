
import json
import os
from pathlib import Path
from groq import Groq
from .extraction_prompt import build_extraction_prompt
from .extraction_validation import validate_extraction
from .narrative_cleaning import clean_narrative

def extract_structured_fields(narrative, schema_path, api_key=None, model=None):
    cleaned = clean_narrative(narrative)
    key = api_key or os.getenv("GROQ_API_KEY")

    if not key:
        raise EnvironmentError("GROQ_API_KEY is not configured.")

    model_name = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    prompt = build_extraction_prompt(cleaned, schema_path)

    client = Groq(api_key=key, timeout=30.0, max_retries=0)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a careful aviation investigation data extractor. Return valid JSON only. Never invent missing information."
            },
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_completion_tokens=8000
    )

    result = json.loads(response.choices[0].message.content)
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validation = validate_extraction(result, cleaned, schema)

    accepted_fields = validation.get("fields", {})
    normalized_fields = {}

    for name in schema["fields"]:
        if name in accepted_fields:
            normalized_fields[name] = accepted_fields[name]
        else:
            normalized_fields[name] = {
                "value": None,
                "status": "missing",
                "evidence": None,
                "confidence": None
            }

    result["fields"] = normalized_fields
    _apply_semantic_guards(result["fields"])

    import re
    gear = result["fields"].get("fixed_retractable_first", {})
    gear_evidence = gear.get("evidence", "")

    if gear.get("status") == "extracted":
        if not re.search(
            r"\b(fixed landing gear|fixed gear|retractable landing gear|retractable gear)\b",
            gear_evidence,
            re.IGNORECASE
        ):
            result["fields"]["fixed_retractable_first"] = {
                "value": None,
                "status": "missing",
                "evidence": None,
                "confidence": None,
                "review_reason": "Landing gear type was not explicitly established."
            }

    # A verbatim quote proves only that the text occurs in the narrative; it
    # does not independently prove that the quote entails the extracted value.
    for item in result["fields"].values():
        if item.get("status") == "extracted":
            item["semantic_support_verified"] = False

    accepted_count = sum(item.get("status") == "extracted" for item in accepted_fields.values())
    errors = validation.get("errors", [])
    validation["partial"] = bool(errors) and accepted_count > 0
    validation["valid"] = not errors
    validation["accepted_field_count"] = accepted_count
    status = "completed" if validation["valid"] else ("partial" if accepted_count else "failed")

    return {
        "fields": result["fields"],
        "status": status,
        "errors": errors,
        "semantic_support_verified": False,
        "message": None,
        "validation": validation,
        "model": model_name,
        "provider": "groq"
    }



def _apply_semantic_guards(fields):
    import re

    def invalidate(name, reason, status="missing"):
        if name in fields:
            fields[name] = {
                "value": None,
                "status": status,
                "evidence": None,
                "confidence": None,
                "review_reason": reason
            }

    def has(pattern, text):
        return re.search(pattern, str(text or "").lower()) is not None

    apt = fields.get("apt_dist", {})
    evidence = apt.get("evidence", "")
    if apt.get("status") == "extracted":
        if not has(r"\b(airport|airfield|airstrip|landing facility)\b", evidence):
            invalidate("apt_dist", "Distance from an airport or landing facility was not explicitly established.")

    count = fields.get("aircraft_count", {})
    evidence = count.get("evidence", "")
    if count.get("status") == "extracted":
        explicit_count = has(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(aircraft|airplanes|helicopters)\b", evidence)
        if not explicit_count:
            invalidate("aircraft_count", "Aircraft count was not explicitly stated.")

    multiple = fields.get("multiple_aircraft", {})
    evidence = multiple.get("evidence", "")
    if multiple.get("status") == "extracted":
        value = str(multiple.get("value")).strip().lower()
        if value == "false" and not has(r"\b(only one aircraft|single aircraft involved|sole aircraft)\b", evidence):
            invalidate("multiple_aircraft", "The narrative does not explicitly establish that only one aircraft was involved.")

    weather = fields.get("wx_cond_basic", {})
    evidence = weather.get("evidence", "")
    if weather.get("status") == "extracted":
        if has(r"\b(likely|possibly|probable|perhaps|may have|might have|could have)\b", evidence):
            invalidate("wx_cond_basic", "Weather condition is expressed as uncertain rather than established.", "ambiguous")
