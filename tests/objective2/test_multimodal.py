from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app, service
from backend.services.objective2.multimodal import (
    NB03,
    MultimodalPredictor,
    MultimodalUnavailable,
    capability_status,
)
from backend.services.objective2.service import DATA

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def predictor():
    old = os.environ.get("AERO_MULTIMODAL_ENABLED")
    os.environ["AERO_MULTIMODAL_ENABLED"] = "true"
    value = MultimodalPredictor(DATA)
    value._load()
    yield value
    if old is None:
        os.environ.pop("AERO_MULTIMODAL_ENABLED", None)
    else:
        os.environ["AERO_MULTIMODAL_ENABLED"] = old


def test_checkpoint_load_architecture_tokenizer_preprocessing_and_26_probabilities(predictor):
    torch = predictor.torch
    assert predictor.device.type in {"cpu", "cuda"}
    assert len(predictor.hazards) == 26
    assert [len(predictor.sequence_vocabs[k]) for k in ("codes", "phases", "eventsoes")] == [1257, 48, 96]
    assert predictor.network.hazard_head.out_features == 26
    assert predictor.network.fusion[0].in_features == 384

    # Compare live numeric/categorical transforms with NB03's saved validation row.
    with np.load(NB03 / "tabular_features.npz", allow_pickle=True) as arrays:
        val_id = str(arrays["val_ids"][0])
        num_expected = arrays["X_num_val"][0]
        cat_expected = arrays["X_cat_val"][0]
    numeric, categorical, _, _ = predictor._tabular(val_id)
    np.testing.assert_allclose(numeric[0], num_expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(categorical[0], cat_expected)

    # Tokenization is compared against the saved NB03 token row using the pinned
    # compatible revision; the source notebook itself did not pin its revision.
    saved = np.load(NB03 / "narrative_tokens.npz", allow_pickle=False)
    narrative_index = int(np.flatnonzero(saved["narrative_mask"])[0])
    event_id = str(saved["ev_id"][narrative_index])
    rows = predictor.narratives[predictor.narratives.ev_id.astype(str) == event_id]
    pieces = rows.narr_accf.fillna("").astype(str).str.strip()
    text = " ".join(pieces[pieces.ne("")].drop_duplicates().tolist())
    live = predictor.tokenizer(text, max_length=256, padding="max_length", truncation=True, return_tensors="np")
    np.testing.assert_array_equal(live["input_ids"][0], saved["input_ids"][narrative_index])
    np.testing.assert_array_equal(live["attention_mask"][0], saved["attention_mask"][narrative_index])

    sequence, defining, lengths, summary, sequence_status = predictor._sequence(event_id)
    assert sequence["codes"].shape == (1, 9)
    assert defining.shape == (1, 9) and lengths.shape == (1,) and summary.shape == (1, 4)
    assert sequence_status["status"] == "available"

    result = predictor.predict_event(event_id, text)
    predictions = result["hazard_predictions"]
    assert len(predictions) == 26
    assert [item["rank"] for item in predictions] == list(range(1, 27))
    assert {item["class_id"] for item in predictions} == set(range(26))
    probabilities = np.asarray([item["probability"] for item in predictions])
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.all(probabilities[:-1] >= probabilities[1:])
    assert result["modalities"]["narrative"]["status"] == "available"
    assert result["modalities"]["structured"]["feature_dimensions"] == {"numeric": 27, "categorical": 15}
    status = capability_status(predictor)
    assert status["status"] == "initialized"
    assert status["ready"] is True
    assert status["assets_ready"] is True


def test_capability_distinguishes_assets_from_lazy_model_initialization(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("AERO_MULTIMODAL_ENABLED", "true")
    predictor = SimpleNamespace(_loaded=False, _load_error=None)
    status = capability_status(predictor)
    assert status["status"] == "assets_ready"
    assert status["assets_ready"] is True
    assert status["ready"] is False
    assert status["model_status"] == "not_initialized"


def test_capability_reports_missing_checkpoint_without_claiming_asset_readiness(monkeypatch, tmp_path):
    import backend.services.objective2.multimodal as multimodal
    from types import SimpleNamespace

    monkeypatch.setenv("AERO_MULTIMODAL_ENABLED", "true")
    monkeypatch.setattr(multimodal, "CHECKPOINT", tmp_path / "missing-checkpoint.pt")
    status = capability_status(SimpleNamespace(_loaded=False, _load_error=None))
    assert status["status"] == "unavailable"
    assert status["assets_ready"] is False
    assert status["ready"] is False
    assert "missing-checkpoint.pt" in status["reason"]


def test_missing_modalities_and_required_structured_input(predictor):
    narrative_ids = set(predictor.narratives.loc[predictor.narratives.narr_accf.fillna("").astype(str).str.strip().ne(""), "ev_id"].astype(str))
    sequence_ids = set(predictor.sequence_groups)
    candidates = [str(value) for value in predictor.events.ev_id.astype(str) if str(value) not in narrative_ids and str(value) not in sequence_ids]
    assert candidates, "Recovered data should include events missing both narrative and sequence."
    event_id = candidates[0]
    result = predictor.predict_event(event_id, "")
    assert result["modalities"]["narrative"]["status"] == "missing"
    assert result["modalities"]["occurrence_sequence"]["status"] == "missing"
    assert len(result["hazard_predictions"]) == 26
    with pytest.raises(MultimodalUnavailable, match="event row"):
        predictor.predict_event("not-a-real-event", "text")


def test_tfidf_default_and_multimodal_api_errors(monkeypatch):
    monkeypatch.setenv("AERO_MULTIMODAL_ENABLED", "false")
    client = TestClient(app)
    event_id = str(service.events.ev_id.iloc[0])
    default = client.post("/api/investigation/historical", json={"ev_id": event_id})
    assert default.status_code == 200
    assert default.json()["hazard_method"] == "tfidf"
    assert default.json()["hazard_predictions"]
    disabled = client.post("/api/investigation/historical", json={"ev_id": event_id, "hazard_method": "multimodal"})
    assert disabled.status_code == 503
    assert "disabled" in disabled.json()["detail"].lower()
    narrative_only = client.post("/api/investigation/new-narrative", json={"narrative": "An aircraft experienced turbulence.", "hazard_method": "multimodal"})
    assert narrative_only.status_code == 503
    assert "structured accident fields" in narrative_only.json()["detail"]
    assert capability_status()["status"] == "disabled"
    status = capability_status(service.multimodal)
    assert status["ready"] is False
    assert status["model_status"] == "not_initialized"


def test_multimodal_api_invokes_distinct_selectable_method(monkeypatch):
    monkeypatch.setenv("AERO_MULTIMODAL_ENABLED", "true")
    event_id = str(service.events.ev_id.iloc[0])
    captured = {}

    def fake_predict(requested_id, text):
        captured.update(ev_id=requested_id, text=text)
        return {"hazard_predictions": [], "hazard_method": "multimodal_nb04", "analysis_method": "Multimodal Analysis", "modalities": {}, "source_information": {}, "interpretation": "Predicted hazard categories are analytical estimates, not confirmed causes or official NTSB findings."}

    monkeypatch.setattr(service.multimodal, "predict_event", fake_predict)
    response = TestClient(app).post("/api/investigation/historical", json={"ev_id": event_id, "hazard_method": "multimodal"})
    assert response.status_code == 200
    assert response.json()["hazard_method"] == "multimodal_nb04"
    assert response.json()["multimodal_analysis"]["analysis_method"] == "Multimodal Analysis"
    assert captured["ev_id"] == event_id


def test_multimodal_historical_api_and_report_use_loaded_nb04_model(predictor, monkeypatch):
    monkeypatch.setattr(service, "multimodal", predictor)
    saved = np.load(NB03 / "narrative_tokens.npz", allow_pickle=False)
    narrative_index = int(np.flatnonzero(saved["narrative_mask"])[0])
    event_id = str(saved["ev_id"][narrative_index])

    client = TestClient(app)
    response = client.post(
        "/api/investigation/historical",
        json={"ev_id": event_id, "hazard_method": "multimodal"},
    )

    assert response.status_code == 200
    snapshot = response.json()
    assert snapshot["hazard_method"] == "multimodal_nb04"
    assert len(snapshot["hazard_predictions"]) == 26
    assert snapshot["modality_availability"]["narrative"]["status"] == "available"
    assert snapshot["multimodal_analysis"]["modalities"]["narrative"]["status"] == "available"

    report_response = client.post(
        "/api/investigation/report",
        json={"mode": "historical", "ev_id": event_id, "snapshot": snapshot},
    )
    assert report_response.status_code == 200
    report = report_response.json()
    assert report["mode"] == "historical"
    assert report["investigation_snapshot"] == snapshot

