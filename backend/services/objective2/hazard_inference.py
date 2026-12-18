
from pathlib import Path
import joblib
import pandas as pd

def load_hazard_predictor(artifact_dir):
    artifact_dir = Path(artifact_dir)
    vectorizer = joblib.load(artifact_dir / "tfidf_vectorizer.joblib")
    classifier = joblib.load(artifact_dir / "tfidf_ovr_logistic.joblib")
    vocabulary = pd.read_csv(artifact_dir / "hazard_vocabulary.csv").sort_values("class_id").reset_index(drop=True)
    return vectorizer, classifier, vocabulary

def predict_hazards(text, vectorizer, classifier, vocabulary, top_k=5):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A non-empty narrative is required.")

    probabilities = classifier.predict_proba(vectorizer.transform([text]))[0]

    if len(probabilities) != len(vocabulary):
        raise ValueError("Model output and hazard vocabulary dimensions do not match.")

    results = vocabulary.copy()
    results["probability"] = probabilities
    results = results.sort_values("probability", ascending=False).head(top_k).copy()
    results["score_band"] = results["probability"].apply(
        lambda p: "Higher model score" if p >= 0.75 else
                  "Moderate model score" if p >= 0.50 else
                  "Lower model score"
    )
    results["status"] = "model_prediction_not_confirmed_finding"
    return results.reset_index(drop=True)
