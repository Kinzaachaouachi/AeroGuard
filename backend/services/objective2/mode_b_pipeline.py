
import os
from pathlib import Path
from .mode_b_inference import load_mode_b, analyze_narrative
from .groq_extraction import extract_structured_fields

def load_investigation_pipeline(artifact_dir):
    artifact_dir = Path(artifact_dir)
    models = load_mode_b(artifact_dir)
    schema_path = artifact_dir.parent / "narrative_extraction_schema.json"

    return {
        "models": models,
        "schema_path": schema_path,
        "artifact_dir": artifact_dir
    }

def investigate_new_narrative(text, pipeline, api_key=None, top_k=5):
    hazard_result = analyze_narrative(
        text,
        pipeline["models"],
        top_k=top_k
    )

    extraction_result = None
    extraction_status = "unavailable"

    if api_key or os.getenv("GROQ_API_KEY"):
        try:
            extraction_result = extract_structured_fields(
                narrative=text,
                schema_path=pipeline["schema_path"],
                api_key=api_key
            )
            extraction_status = "completed"
        except Exception as exc:
            extraction_status = "failed"
            extraction_result = {"error": str(exc)}

    return {
        "mode": "new_narrative",
        "hazard_analysis": hazard_result,
        "structured_extraction": extraction_result,
        "extraction_status": extraction_status,
        "severity": {
            "available": False,
            "reason": "No validated narrative-only severity model is available."
        },
        "limitations": [
            "Hazard predictions are model-generated, not confirmed NTSB findings.",
            "Extracted fields require investigator review.",
            "Structural validation does not guarantee semantic correctness.",
            "Missing extracted fields are not imputed for severity prediction."
        ]
    }
