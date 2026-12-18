import json

def build_extraction_prompt(narrative, schema_path):
    if not isinstance(narrative, str) or not narrative.strip():
        raise ValueError("A non-empty narrative is required.")

    with open(schema_path, encoding="utf-8") as f:
        schema = json.load(f)

    instructions = """
You are an aviation information extraction system.

TASK:
Carefully inspect the entire NTSB factual narrative and extract every feature that is explicitly supported by its text.

IMPORTANT:
You must actively evaluate every feature. Do not copy the schema's default null values.
A feature should be extracted when the narrative directly supports it.
Do not mark a feature missing without checking the narrative for evidence.

RULES:
- Use only the supplied narrative. Never use outside knowledge.
- Never invent, guess, or infer unsupported values.
- Every extracted value must have an exact verbatim evidence quote from the narrative.
- Preserve the original wording in evidence, including punctuation.
- Numeric values must be JSON numbers.
- Categorical values must exactly match one of the allowed schema values.
- If the narrative does not support a feature, use status="missing" and null for value, evidence and confidence.
- If evidence is unclear or contradictory, use status="ambiguous" and null for value, evidence and confidence.
- For supported values, use status="extracted" and provide confidence between 0 and 1.
- Do not extract injury severity, fatalities, damage outcomes or probable causes.
- Do not infer aircraft count from singular wording.
- Count aircraft only when the narrative explicitly supports the number of aircraft involved.
- Set multiple_aircraft to True when the narrative explicitly establishes more than one aircraft involved.
- Set multiple_aircraft to False only when the narrative explicitly establishes that exactly one aircraft was involved.
- Set unmanned_first to False only when the narrative explicitly establishes that the aircraft was manned.
- Extract apt_dist only when the narrative explicitly gives distance from an airport or landing facility.
- Each value must match the exact meaning of its feature.
- Evaluate all schema fields individually, including categorical and numerical fields.
- Return every feature exactly once.
- Return valid JSON only, with no Markdown or explanatory text.

OUTPUT FORMAT:
{
  "fields": {
    "feature_name": {
      "value": "extracted value or null",
      "status": "extracted, missing, or ambiguous",
      "evidence": "exact narrative quote or null",
      "confidence": "number between 0 and 1 or null"
    }
  }
}
"""

    return (
        instructions
        + "\nFEATURE SCHEMA:\n"
        + json.dumps(schema, ensure_ascii=False)
        + "\n\nNTSB NARRATIVE:\n"
        + narrative
    )
