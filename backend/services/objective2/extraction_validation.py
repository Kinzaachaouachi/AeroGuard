
import math

def validate_extraction(extraction, narrative, schema):
    errors = []
    validated = {}

    if not isinstance(extraction, dict) or not isinstance(extraction.get("fields"), dict):
        return {"valid": False, "errors": ["Invalid extraction structure."], "fields": {}}

    supplied = extraction["fields"]
    expected = schema["fields"]

    for name in supplied:
        if name not in expected:
            errors.append(f"Unknown feature: {name}")

    for name, definition in expected.items():
        item = supplied.get(name)

        if not isinstance(item, dict):
            errors.append(f"{name}: missing or invalid field object.")
            continue

        value = item.get("value")
        status = item.get("status")
        evidence = item.get("evidence")
        confidence = item.get("confidence")

        if status not in ("extracted", "missing", "ambiguous"):
            errors.append(f"{name}: invalid status.")
            continue

        if status != "extracted":
            if value is not None or evidence is not None or confidence is not None:
                errors.append(f"{name}: non-extracted fields must have null value, evidence, and confidence.")
                continue
            validated[name] = {
                "value": None,
                "status": status,
                "evidence": None,
                "confidence": None
            }
            continue

        if value is None:
            errors.append(f"{name}: extracted field has null value.")
            continue

        if not isinstance(evidence, str) or not evidence.strip() or evidence not in narrative:
            errors.append(f"{name}: evidence quote is missing or not found verbatim in narrative.")
            continue

        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            errors.append(f"{name}: confidence must be between 0 and 1.")
            continue

        if definition["type"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append(f"{name}: value must be a finite number.")
                continue
        elif str(value) not in definition.get("allowed_values", []):
            errors.append(f"{name}: category is outside the training vocabulary.")
            continue

        validated[name] = {
            "value": value,
            "status": "extracted",
            "evidence": evidence,
            "confidence": float(confidence)
        }

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "fields": validated
    }
