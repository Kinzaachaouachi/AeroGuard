
from pathlib import Path
from .hazard_inference import load_hazard_predictor, predict_hazards
from .narrative_cleaning import clean_narrative

def load_mode_b(artifact_dir):
    vectorizer, classifier, vocabulary = load_hazard_predictor(artifact_dir)
    return {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "vocabulary": vocabulary
    }

def analyze_narrative(text, models, top_k=5):
    cleaned = clean_narrative(text)

    predictions = predict_hazards(
        cleaned,
        models["vectorizer"],
        models["classifier"],
        models["vocabulary"],
        top_k=top_k
    )

    return {
        "mode": "B_new_narrative",
        "original_narrative": text,
        "cleaned_narrative": cleaned,
        "hazard_predictions": predictions.to_dict(orient="records"),
        "severity": {
            "available": False,
            "reason": "No validated narrative-only severity model is currently available."
        },
        "limitations": [
            "Hazard probabilities are not calibrated.",
            "Predictions are not confirmed NTSB findings or probable causes.",
            "Severity requires a separately validated investigation-time model."
        ]
    }
