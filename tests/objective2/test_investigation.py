import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app, service

client = TestClient(app)


def test_artifacts_and_models_load():
    assert service.vectorizer is not None
    assert service.classifier is not None
    assert len(service.vocabulary) == 26


def test_historical_lookup_and_chronology_evidence():
    result = service.historical("20150101X15630")
    assert result is not None
    assert result["event"]["ntsb_no"] == "WPR15FA072"
    assert result["chronology"]
    assert result["evidence"]
    assert len(result["hazard_predictions"]) == 5
    assert result["similar_cases_status"] == "available"
    assert result["similar_cases_source"] == "live_narrative_bm25"
    assert result["similar_cases"][0]["similarity_reason"].startswith("Shared factual-narrative terms:")


def test_evidence_sentence_source_references_are_preserved_without_factor_attribution():
    result = service.historical("20150101X15630")
    assert result["evidence"]
    for item in result["evidence"]:
        assert item["ev_id"] == result["event"]["ev_id"]
        assert item["Aircraft_Key"] is not None
        assert item["sentence_no"] is not None
        assert item["source_field"] == "narr_accf"
        source_row = service.evidence[
            (service.evidence.ev_id.astype(str) == str(item["ev_id"]))
            & (service.evidence.Aircraft_Key.astype(str) == str(item["Aircraft_Key"]))
            & (service.evidence.sentence_no.astype(str) == str(item["sentence_no"]))
            & (service.evidence.source_field == item["source_field"])
        ]
        assert not source_row.empty
    assert result["evidence_sections"]["factual_narrative"]["sentence_count"] == len(result["evidence"])
    assert result["hazard_predictions"]
    assert [item["rank"] for item in result["hazard_predictions"]] == list(range(1, len(result["hazard_predictions"]) + 1))
    assert all(item["evidence_attribution"]["status"] == "unavailable" for item in result["hazard_predictions"])
    assert all(item["evidence_attribution"]["sentence_references"] == [] for item in result["hazard_predictions"])


def test_official_findings_are_reported_as_counts_only_when_detail_is_absent():
    result = service.historical("20150101X15630")
    findings = result["official_findings"]
    assert findings["status"] == "count_only"
    assert findings["recorded_count"] == result["event"]["finding_record_count"]
    assert findings["detail_available"] is False
    assert "individual NTSB finding statements" in findings["reason"]


def test_missing_narrative_and_evidence_are_explicit():
    evidence_ids = set(service.evidence.ev_id.astype(str))
    query_id = next(
        str(ev_id) for ev_id in service.events.ev_id.astype(str)
        if str(ev_id) not in evidence_ids and not service._narrative_by_event.get(str(ev_id), "")
    )
    result = service.historical(query_id)
    assert result["evidence"] == []
    assert result["evidence_sections"]["factual_narrative"]["status"] == "unavailable"
    missing_fields = {item["field"] for item in result["missing_information"]}
    assert "Factual narrative" in missing_fields
    assert "Narrative sentence excerpts" in missing_fields


def test_multi_aircraft_chronology_is_retained_per_aircraft_without_global_order():
    aircraft_counts = service.chronology.groupby("ev_id").Aircraft_Key.nunique()
    query_id = str(aircraft_counts[aircraft_counts > 1].index[0])
    result = service.historical(query_id)
    chronology = result["chronology"]
    assert len({str(item["Aircraft_Key"]) for item in chronology}) > 1
    assert result["evidence_sections"]["occurrence_sequence"]["order_scope"] == "per_aircraft"
    for aircraft_key in {item["Aircraft_Key"] for item in chronology}:
        occurrence_numbers = [item["Occurrence_No"] for item in chronology if item["Aircraft_Key"] == aircraft_key]
        assert occurrence_numbers == sorted(occurrence_numbers)
    assert all("accident_timestamp" not in item for item in chronology)


def test_missing_accident_profile_information_is_not_inferred():
    query_id = str(service.events.loc[service.events.ev_city.isna(), "ev_id"].iloc[0])
    result = service.historical(query_id)
    assert result["event"]["ev_city"] is None
    city = next(item for item in result["missing_information"] if item["field"] == "City")
    assert city["reason"] == "Not recorded in the supplied event row."
    assert any(item["source"] == "master_events.csv" for item in result["environmental_information"])


def test_search_and_api_historical():
    assert service.search("WPR15FA072")
    response = client.post("/api/investigation/historical", json={"ev_id": "20150101X15630"})
    assert response.status_code == 200


def test_search_scans_loaded_historical_data_case_insensitive_partial_and_limits():
    assert len(service.events) == 17973
    # Select known searchable values from the actual in-memory data rather than
    # relying on a hard-coded sample narrative or location.
    narrative = service.events["factual_narrative"].dropna().iloc[0]
    word = next(token.strip(".,;:()[]{}\"'") for token in narrative.split() if len(token.strip(".,;:()[]{}\"'")) >= 5)
    partial = word[:4]
    expected = service.events["factual_narrative"].fillna("").astype(str).str.contains(partial, case=False, regex=False).sum()
    found = service.search(partial.lower(), limit=100)
    assert found
    assert len(found) == min(expected, 100)
    assert service.search(partial.upper(), limit=5) == service.search(partial.lower(), limit=5)
    assert len(service.search(partial, limit=3)) <= 3


def test_event_id_and_whitespace_and_unmatched_search():
    event_id = str(service.events["ev_id"].iloc[0])
    result = service.search(event_id.lower(), limit=5)
    assert result and result[0]["ev_id"] == event_id
    assert service.search("   ") == []
    assert service.search("unlikely-query-token-zzqv") == []


def test_search_endpoint_uses_loaded_narrative_and_preserves_contract():
    text = service.events["factual_narrative"].dropna().iloc[0]
    token = next(token.strip(".,;:()[]{}\"'") for token in text.split() if len(token.strip(".,;:()[]{}\"'")) >= 5)
    response = client.get("/api/events/search", params={"q": token[:4].upper(), "limit": 2})
    assert response.status_code == 200
    payload = response.json()
    assert "results" in payload
    assert 0 < len(payload["results"]) <= 2


def test_discovery_search_browse_filters_pagination_and_aircraft_details():
    first = service.search_page("", limit=1)
    assert first["total"] == 17973
    assert len(first["results"]) == 1
    row = first["results"][0]
    assert "aircraft" in row
    assert first["has_more"] is True
    second = service.search_page("", limit=1, offset=1)
    assert second["results"][0]["ev_id"] != row["ev_id"]

    event = service.events.iloc[0]
    filters = {
        "year": str(event.get("event_year", event.get("ev_year"))),
        "event_type": str(event["ev_type"]),
    }
    if pd.notna(event.get("ev_highest_injury")):
        filters["severity"] = str(event["ev_highest_injury"])
    result = service.search_page("", limit=100, **filters)
    assert result["total"] > 0
    assert all(str(item.get("ev_type")) == filters["event_type"] for item in result["results"])
    assert all(str(item.get("ev_year", item.get("event_year"))) == filters["year"] for item in result["results"])


def test_discovery_endpoint_and_filter_options():
    filters = client.get("/api/events/filters")
    assert filters.status_code == 200
    assert filters.json()["years"]
    result = client.get("/api/events/search", params={"limit": 3, "offset": 0})
    assert result.status_code == 200
    payload = result.json()
    assert payload["total"] == 17973
    assert payload["has_more"] is True
    assert len(payload["results"]) == 3
    card = payload["results"][0]
    assert "aircraft" in card and "ev_highest_injury" in card


def test_missing_event_and_similar_case_status():
    assert service.historical("not-a-real-event") is None
    response = service.historical("20150101X15630")
    assert isinstance(response["similar_cases_available"], bool)


def test_narrative_without_api_key_and_severity_unavailable(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = service.new_narrative("A single-engine airplane experienced an engine failure during climb.")
    assert result["extraction_status"] == "unavailable"
    assert "GROQ_API_KEY" in result["extraction_message"]
    assert result["hazard_predictions"]
    assert result["severity"]["available"] is False


def test_narrative_validation_and_api():
    assert client.post("/api/investigation/new-narrative", json={"narrative": "   "}).status_code == 422
    assert client.post("/api/investigation/new-narrative", json={"narrative": "The aircraft landed safely after a precautionary engine shutdown."}).status_code == 200


def test_extraction_validation_requires_verbatim_evidence():
    import json
    from backend.services.objective2.extraction_validation import validate_extraction
    from backend.services.objective2.service import SCHEMA_PATH
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validation = validate_extraction({"fields": {"event_year": {"value": 2020, "status": "extracted", "evidence": "inferred year", "confidence": .8}}}, "The flight occurred.", schema)
    assert not validation["valid"]


def test_missing_api_key_behavior():
    from backend.services.objective2.groq_extraction import extract_structured_fields
    import json
    from backend.services.objective2.service import SCHEMA_PATH
    old = os.environ.pop("GROQ_API_KEY", None)
    try:
        with pytest.raises(EnvironmentError):
            extract_structured_fields("The flight occurred.", SCHEMA_PATH)
    finally:
        if old is not None:
            os.environ["GROQ_API_KEY"] = old


def test_report_generation_and_metrics_api():
    snapshot = service.historical("20150101X15630")
    report = service.report("historical", {"ev_id": "20150101X15630"}, snapshot=snapshot)
    assert "observed_facts" in report["categories"]
    assert "model_predictions" in report["categories"]
    assert report["categories"]["similar_cases_source"] == "live_narrative_bm25"
    assert report["investigation_snapshot"] == snapshot
    assert report["investigation_snapshot"]["evidence"] == snapshot["evidence"]
    assert report["investigation_snapshot"]["similar_cases"][0]["similarity_method"] == "live_narrative_bm25"
    assert client.get("/api/models/metrics").status_code == 200


def test_report_requires_a_reviewed_snapshot_and_rejects_mismatched_event():
    response = client.post("/api/investigation/report", json={"mode": "historical", "ev_id": "20150101X15630"})
    assert response.status_code == 422
    snapshot = service.historical("20150101X15630")
    mismatch = client.post("/api/investigation/report", json={"mode": "historical", "ev_id": "different", "snapshot": snapshot})
    assert mismatch.status_code == 422


def test_report_narrative_uses_snapshot_without_second_extraction(monkeypatch):
    import json
    import backend.services.objective2.groq_extraction as groq_extraction

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(service, "_hazards", lambda text: [])
    calls = []

    def extract(text, schema_path):
        calls.append(text)
        return {"status": "partial", "fields": {"event_year": {"status": "extracted", "value": 2020, "evidence": "In 2020, the flight departed."}}, "errors": ["One field failed validation."], "validation": {"valid": False, "partial": True, "errors": ["One field failed validation."]}}

    monkeypatch.setattr(groq_extraction, "extract_structured_fields", extract)
    submitted = "  In 2020, the flight departed.  "
    snapshot = service.new_narrative(submitted)
    assert snapshot["submitted_narrative"] == submitted
    report = service.report("new_narrative", {"narrative": submitted}, snapshot=snapshot)
    assert len(calls) == 1
    assert report["investigation_snapshot"]["extraction_status"] == "partial"
    assert report["investigation_snapshot"]["extraction_errors"] == ["One field failed validation."]
    assert report["investigation_snapshot"]["field_status"]["event_year"]["evidence"] == "In 2020, the flight departed."


@pytest.mark.parametrize("status", ["failed", "unavailable"])
def test_report_preserves_failed_and_unavailable_extraction_status(monkeypatch, status):
    import backend.services.objective2.groq_extraction as groq_extraction

    monkeypatch.setattr(service, "_hazards", lambda text: [])
    calls = []
    if status == "unavailable":
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        def extract(text, schema_path):
            calls.append(text)
            return {"status": "failed", "fields": {}, "errors": ["No usable fields."], "validation": {"valid": False, "partial": False, "errors": ["No usable fields."]}}

        monkeypatch.setattr(groq_extraction, "extract_structured_fields", extract)
    snapshot = service.new_narrative("A flight narrative for report status testing.")
    assert snapshot["extraction_status"] == status
    report = service.report("new_narrative", {"narrative": snapshot["submitted_narrative"]}, snapshot=snapshot)
    assert report["investigation_snapshot"]["extraction_status"] == status
    assert report["investigation_snapshot"]["extraction_errors"] == snapshot["extraction_errors"]
    assert len(calls) == (1 if status == "failed" else 0)


def test_similar_cases_use_preserved_precomputed_results_without_self_or_duplicates():
    query_id = str(service.retrieval.query_ev_id.astype(str).iloc[0])
    response = client.get(f"/api/events/{query_id}/similar", params={"limit": 5})
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "precomputed_validation"
    assert payload["status"] == "available"
    expected_rows = service.retrieval[service.retrieval.query_ev_id.astype(str) == query_id].sort_values("rank")
    candidates = [item["event"]["ev_id"] for item in payload["results"]]
    assert len(candidates) == 5
    assert candidates == expected_rows.retrieved_ev_id.astype(str).tolist()
    assert query_id not in candidates
    assert len(candidates) == len(set(candidates))
    assert all(item["similarity_reason"] is None for item in payload["results"])
    assert payload["explanation_note"]
    assert all("aircraft" in item for item in payload["results"])


def test_live_lexical_retrieval_for_event_outside_precomputed_set():
    precomputed_ids = set(service.retrieval.query_ev_id.astype(str))
    query_id = next(
        str(ev_id) for ev_id in service.events.ev_id.astype(str)
        if str(ev_id) not in precomputed_ids and service._narrative_by_event.get(str(ev_id), "")
    )
    response = client.get(f"/api/events/{query_id}/similar", params={"limit": 3})
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "live_narrative_bm25"
    assert payload["status"] == "available"
    assert "lexical overlap" in payload["explanation_note"]
    assert "temporal/split restriction" in payload["explanation_note"]
    assert 0 < len(payload["results"]) <= 3
    candidates = [item["event"]["ev_id"] for item in payload["results"]]
    assert query_id not in candidates
    assert len(candidates) == len(set(candidates))
    assert all(item["similarity_method"] == "live_narrative_bm25" for item in payload["results"])
    assert all(item["shared_terms"] and item["similarity_reason"].startswith("Shared factual-narrative terms:") for item in payload["results"])
    assert all("rrf_score" not in item for item in payload["results"])


def test_event_without_narrative_returns_explicit_unavailable_retrieval():
    precomputed_ids = set(service.retrieval.query_ev_id.astype(str))
    query_id = next(
        str(ev_id) for ev_id in service.events.ev_id.astype(str)
        if str(ev_id) not in precomputed_ids and not service._narrative_by_event.get(str(ev_id), "")
    )
    payload = client.get(f"/api/events/{query_id}/similar").json()
    assert payload["status"] == "unavailable"
    assert payload["results"] == []
    assert "No factual narrative" in payload["reason"]


def test_live_retrieval_handles_incomplete_aircraft_and_empty_lexical_matches():
    precomputed_ids = set(service.retrieval.query_ev_id.astype(str))
    incomplete_ids = set(service.aircraft.loc[service.aircraft["acft_series"].isna(), "ev_id"].astype(str))
    query_id = next(
        ev_id for ev_id in incomplete_ids
        if ev_id not in precomputed_ids and service._narrative_by_event.get(ev_id, "")
    )
    result = service.similar_cases_for(query_id, limit=2)
    assert result["status"] == "available"
    assert all(isinstance(item["aircraft"], list) for item in result["results"])
    assert service._live_lexical_matches("qzxvuniquetermnotinthiscorpus", query_id, 5) == []


def test_empty_live_retrieval_has_explicit_unavailable_reason(monkeypatch):
    precomputed_ids = set(service.retrieval.query_ev_id.astype(str))
    query_id = next(
        str(ev_id) for ev_id in service.events.ev_id.astype(str)
        if str(ev_id) not in precomputed_ids and service._narrative_by_event.get(str(ev_id), "")
    )
    monkeypatch.setitem(service._narrative_by_event, query_id, "qzxvuniquetermnotinthiscorpus")
    result = service.similar_cases_for(query_id)
    assert result["status"] == "unavailable"
    assert result["results"] == []
    assert "No other historical narrative" in result["reason"]


def test_similar_cases_reject_invalid_ids():
    assert client.get("/api/events/not-a-real-event/similar").status_code == 404


def _mock_extractor(monkeypatch, content, capture=None, failure=None):
    import backend.services.objective2.groq_extraction as groq_extraction

    class FakeGroq:
        def __init__(self, **kwargs):
            if capture is not None:
                capture.update(kwargs)

        @property
        def chat(self):
            return self

        @property
        def completions(self):
            return self

        def create(self, **kwargs):
            if failure:
                raise failure
            return type("Response", (), {"choices": [type("Choice", (), {"message": type("Message", (), {"content": content})()})()]})()

    monkeypatch.setattr(groq_extraction, "Groq", FakeGroq)
    return groq_extraction


def _extraction_payload(evidence=None, gear_value="RETR"):
    import json
    from backend.services.objective2.service import SCHEMA_PATH

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    fields = {name: {"value": None, "status": "missing", "evidence": None, "confidence": None} for name in schema["fields"]}
    fields["fixed_retractable_first"] = {"value": gear_value, "status": "extracted", "evidence": evidence, "confidence": 0.9}
    return json.dumps({"fields": fields})


def test_extraction_success_timeout_regex_and_no_semantic_claim(monkeypatch):
    import json
    from backend.services.objective2.service import SCHEMA_PATH

    captured = {}
    evidence = "The aircraft has retractable landing gear."
    module = _mock_extractor(monkeypatch, _extraction_payload(evidence), capture=captured)
    result = module.extract_structured_fields(evidence, SCHEMA_PATH, api_key="test-key")
    assert result["status"] == "completed"
    assert result["fields"]["fixed_retractable_first"]["status"] == "extracted"
    assert result["fields"]["fixed_retractable_first"]["semantic_support_verified"] is False
    assert result["semantic_support_verified"] is False
    assert captured["timeout"] == 30.0
    assert captured["max_retries"] == 0


def test_extraction_partial_preserves_validation_errors(monkeypatch):
    import json
    from backend.services.objective2.service import SCHEMA_PATH
    evidence = "The aircraft has retractable landing gear."
    payload = json.loads(_extraction_payload("this quote is absent"))
    payload["fields"]["event_year"] = {"value": 2020, "status": "extracted", "evidence": "In 2020, the flight departed.", "confidence": 0.8}
    content = json.dumps(payload)
    module = _mock_extractor(monkeypatch, content)
    result = module.extract_structured_fields("In 2020, the flight departed. " + evidence, SCHEMA_PATH, api_key="test-key")
    assert result["status"] == "partial"
    assert result["validation"]["partial"] is True
    assert result["errors"]
    assert any("not found verbatim" in message for message in result["errors"])


def test_extraction_failed_when_no_usable_fields_and_provider_errors_are_hidden(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _mock_extractor(monkeypatch, "not-json")
    monkeypatch.setattr(service, "_hazards", lambda text: [])
    result = service.new_narrative("A flight narrative with enough content.")
    assert result["extraction_status"] == "failed"
    assert "test-key" not in str(result)
    assert "JSONDecodeError" not in str(result)


def test_provider_exception_is_sanitized(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "do-not-return-this")
    _mock_extractor(monkeypatch, "", failure=RuntimeError("do-not-return-this provider payload"))
    monkeypatch.setattr(service, "_hazards", lambda text: [])
    result = service.new_narrative("A flight narrative with enough content.")
    assert result["extraction_status"] == "failed"
    assert "do-not-return-this" not in str(result)


def test_health_reports_configuration_without_secret(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = service.new_narrative("A flight narrative with enough content.")
    assert result["extraction_status"] == "unavailable"
    health = client.get("/api/health").json()
    assert health["historical_events"] == 17973
    assert isinstance(health["narrative_extraction"]["configured"], bool)
    assert "do-not-return-this" not in str(health)


def test_health_distinguishes_api_from_optional_provider():
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["api"] == "available"
    assert payload["status"] == "ok"
    assert payload["optional_providers"]["narrative_extraction"]["status"] in {"ready", "unavailable"}


def test_unhandled_api_error_is_sanitized(monkeypatch):
    from backend.main import app

    def fail(_):
        raise RuntimeError("internal-secret-and-stack-detail")

    monkeypatch.setattr(service, "historical", fail)
    response = TestClient(app, raise_server_exceptions=False).get("/api/events/any-event")
    assert response.status_code == 500
    assert response.json() == {"detail": "The request could not be completed due to an internal server error."}
    assert "internal-secret" not in response.text


def test_narrative_request_size_and_blank_validation():
    assert client.post("/api/investigation/new-narrative", json={"narrative": "  "}).status_code == 422
    assert client.post("/api/investigation/new-narrative", json={"narrative": "x" * 100001}).status_code == 422


def test_live_preprocessing_mismatch_with_masked_held_out_example():
    import numpy as np
    from backend.services.objective2.service import PREPROCESSING_CONSISTENCY, DATA
    from backend.services.objective2.narrative_cleaning import clean_narrative

    event_id = "20230103106524"
    archive = np.load(DATA / "metrics/test_masked_hazard_evaluation.npz", allow_pickle=False)
    index = list(archive["ev_id"].astype(str)).index(event_id)
    evaluation_text = str(archive["texts"][index])
    row = service.narratives.loc[service.narratives["ev_id"].astype(str) == event_id].iloc[0]
    live_text = clean_narrative(str(row["narr_accf"]))
    assert "[OUTCOME_REDACTED]" in evaluation_text
    assert evaluation_text != live_text
    assert PREPROCESSING_CONSISTENCY["status"] == "unresolved"
