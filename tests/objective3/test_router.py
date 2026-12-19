"""Request validation, response shapes, and lazy-init behavior for the
Objective 3 router. No network, no API key required."""

from __future__ import annotations

import threading
import urllib.parse

from backend.services.objective3 import service
from backend.services.objective3.schemas import (
    AirportsResponse,
    DaysResponse,
    FlightDetailResponse,
    FlightsResponse,
    StatusResponse,
)


def _encode(flight_key: str) -> str:
    return urllib.parse.quote(flight_key, safe="")


# ---------------------------------------------------------------------------
# /status
# ---------------------------------------------------------------------------


def test_status_does_not_load_the_bundle(client):
    response = client.get("/api/objective3/status")
    assert response.status_code == 200
    StatusResponse.model_validate(response.json())
    assert service.get_singleton()._loaded is False


def test_status_reports_assets_and_never_leaks_the_api_key(client):
    response = client.get("/api/objective3/status")
    body = response.json()
    assert body["module"] == "objective3"
    assert isinstance(body["assets"], list) and body["assets"]
    for asset in body["assets"]:
        assert set(asset) == {"name", "path", "present", "bytes"}
    # The key itself must never appear anywhere in the response body.
    assert "GROQ_API_KEY" not in str(body)
    assert body["llm"]["configured"] in (True, False)


# ---------------------------------------------------------------------------
# /days, /airports
# ---------------------------------------------------------------------------


def test_days_shape(client):
    response = client.get("/api/objective3/days")
    assert response.status_code == 200
    body = DaysResponse.model_validate(response.json())
    assert len(body.days) == 3
    kinds = {day.kind for day in body.days}
    assert kinds == {"summer_storm", "radar_outage", "ordinary"}


def test_airports_without_date(client):
    response = client.get("/api/objective3/airports")
    assert response.status_code == 200
    body = AirportsResponse.model_validate(response.json())
    assert body.date is None
    assert len(body.airports) == 10  # 10 bundled hub airports


def test_airports_with_valid_date(client):
    response = client.get("/api/objective3/airports", params={"date": "2026-04-02"})
    assert response.status_code == 200
    body = AirportsResponse.model_validate(response.json())
    assert body.date == "2026-04-02"
    assert len(body.airports) > 0


def test_airports_bad_date_format_is_422(client):
    response = client.get("/api/objective3/airports", params={"date": "04-02-2026"})
    assert response.status_code == 422


def test_airports_unknown_date_is_404(client):
    response = client.get("/api/objective3/airports", params={"date": "2030-01-01"})
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# /flights
# ---------------------------------------------------------------------------


def test_flights_requires_airport_and_date(client):
    response = client.get("/api/objective3/flights", params={"airport": "DEN"})
    assert response.status_code == 422
    response = client.get("/api/objective3/flights", params={"date": "2026-04-02"})
    assert response.status_code == 422


def test_flights_bad_airport_format_is_422(client):
    response = client.get("/api/objective3/flights", params={"airport": "den", "date": "2026-04-02"})
    assert response.status_code == 422
    response = client.get("/api/objective3/flights", params={"airport": "DENV", "date": "2026-04-02"})
    assert response.status_code == 422


def test_flights_unknown_airport_is_404(client):
    response = client.get("/api/objective3/flights", params={"airport": "BOS", "date": "2026-04-02"})
    assert response.status_code == 404


def test_flights_unknown_date_is_404(client):
    response = client.get("/api/objective3/flights", params={"airport": "DEN", "date": "2030-01-01"})
    assert response.status_code == 404


def test_flights_shape_and_sort_order(client):
    response = client.get("/api/objective3/flights", params={"airport": "DEN", "date": "2026-04-02"})
    assert response.status_code == 200
    body = FlightsResponse.model_validate(response.json())
    assert body.airport == "DEN"
    assert body.date == "2026-04-02"
    assert len(body.flights) == body.counts.green + body.counts.orange + body.counts.red
    sched = [item.sched_dep_utc for item in body.flights]
    assert sched == sorted(sched)
    for item in body.flights:
        assert item.alert in {"green", "orange", "red"}


# ---------------------------------------------------------------------------
# /flights/{flight_key}
# ---------------------------------------------------------------------------


def _first_flight_key(client) -> str:
    response = client.get("/api/objective3/flights", params={"airport": "DEN", "date": "2026-04-02"})
    return response.json()["flights"][0]["flight_key"]


def test_flight_detail_malformed_key_is_422(client):
    response = client.get(f"/api/objective3/flights/{_encode('not-a-valid-key')}")
    assert response.status_code == 422


def test_flight_detail_unknown_key_is_404(client):
    bogus = "2026-04-02|ZZ|9999|XXX|YYY|0000"
    response = client.get(f"/api/objective3/flights/{_encode(bogus)}")
    assert response.status_code == 404


def test_flight_detail_shape(client):
    flight_key = _first_flight_key(client)
    response = client.get(f"/api/objective3/flights/{_encode(flight_key)}")
    assert response.status_code == 200
    body = FlightDetailResponse.model_validate(response.json())
    assert body.flight.flight_key == flight_key
    assert body.alert in {"green", "orange", "red"}
    assert body.inference.level in {"A", "B"}


def test_flight_detail_recompute_default_is_false_and_null(client):
    flight_key = _first_flight_key(client)
    response = client.get(f"/api/objective3/flights/{_encode(flight_key)}")
    assert response.status_code == 200
    body = response.json()
    assert body["inference"]["recomputed"] is None


def test_flight_detail_recompute_true_without_level_b_is_a_noop(client, monkeypatch):
    """`recompute=true` must never error even when Level B is unavailable (or not
    installed in this checkout): it is simply ignored and `inference.recomputed`
    stays `null`, per API_CONTRACT.md."""

    from backend.services.objective3 import service as service_module

    monkeypatch.setattr(service_module, "_inference_hook",
                        lambda: {"available": False, "loaded": False, "verified": None,
                                 "detail": None})
    flight_key = _first_flight_key(client)
    response = client.get(f"/api/objective3/flights/{_encode(flight_key)}",
                          params={"recompute": "true"})
    assert response.status_code == 200
    body = response.json()
    assert body["inference"]["level"] == "A"
    assert body["inference"]["recomputed"] is None
    assert body["inference"]["detail"] is None


def test_flight_detail_recompute_true_surfaces_engine_errors_without_500(client, monkeypatch):
    """A Level-B engine exception during on-demand recompute must never bubble up as a
    500: `inference.recomputed` stays `null` and `inference.detail` carries a short
    explanation instead."""

    from backend.services.objective3 import service as service_module

    monkeypatch.setattr(service_module, "_inference_hook",
                        lambda: {"available": True, "loaded": False, "verified": None,
                                 "detail": "level B assets present"})

    class _BoomEngine:
        def recompute(self, flight_key):
            raise RuntimeError("boom: simulated engine failure")

    def _get_engine():
        return _BoomEngine()

    # Simulate the Level-B engine being importable but failing on this call, exactly as
    # `_recompute_hook`'s try/except is written to handle.
    import types

    fake_inference_module = types.ModuleType("backend.services.objective3.inference")
    fake_inference_module.get_engine = _get_engine
    monkeypatch.setitem(__import__("sys").modules,
                        "backend.services.objective3.inference", fake_inference_module)

    flight_key = _first_flight_key(client)
    response = client.get(f"/api/objective3/flights/{_encode(flight_key)}",
                          params={"recompute": "true"})
    assert response.status_code == 200
    body = response.json()
    assert body["inference"]["level"] == "B"
    assert body["inference"]["recomputed"] is None
    assert body["inference"]["detail"] is not None
    assert "boom" in body["inference"]["detail"]


def test_flight_detail_top_reasons_exclude_bias(client):
    flight_key = _first_flight_key(client)
    response = client.get(f"/api/objective3/flights/{_encode(flight_key)}")
    reasons = response.json()["top_reasons"]
    assert all(reason["feature"] != "bias" for reason in reasons)
    for reason in reasons:
        assert reason["direction"] in {"lowers", "raises"}


# ---------------------------------------------------------------------------
# /flights/{flight_key}/explain (routing only; explain.py logic has its own
# focused tests in test_explain.py)
# ---------------------------------------------------------------------------


def test_explain_malformed_key_is_422(client):
    response = client.post(f"/api/objective3/flights/{_encode('bad-key')}/explain")
    assert response.status_code == 422


def test_explain_unknown_key_is_404(client):
    bogus = "2026-04-02|ZZ|9999|XXX|YYY|0000"
    response = client.post(f"/api/objective3/flights/{_encode(bogus)}/explain")
    assert response.status_code == 404


def test_explain_forced_template_always_succeeds(client, no_groq_key):
    flight_key = _first_flight_key(client)
    response = client.post(
        f"/api/objective3/flights/{_encode(flight_key)}/explain",
        json={"force_template": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "template"
    assert body["fallback_reason"] == "forced"
    assert body["check"]["passed"] is True


def test_explain_no_body_defaults_to_not_forced(client, no_groq_key):
    flight_key = _first_flight_key(client)
    response = client.post(f"/api/objective3/flights/{_encode(flight_key)}/explain")
    assert response.status_code == 200
    body = response.json()
    assert body["fallback_reason"] == "no_api_key"


# ---------------------------------------------------------------------------
# Lazy, thread-safe initialization
# ---------------------------------------------------------------------------


def test_lazy_init_happens_once_under_concurrent_threads(app):
    """Many concurrent requests that each need the bundle must trigger
    exactly one `_load()`, even though the dependency is a module-level
    singleton with no FastAPI lifespan constructing it up front."""

    from fastapi.testclient import TestClient

    barrier = threading.Barrier(16)
    results = []

    def worker():
        with TestClient(app) as local_client:
            barrier.wait(timeout=5)
            response = local_client.get("/api/objective3/days")
            results.append(response.status_code)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert results.count(200) == 16
    assert service.get_singleton().load_count == 1
