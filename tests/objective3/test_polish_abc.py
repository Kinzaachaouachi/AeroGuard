"""Tests for the A/B/C polish pass:

A. explain.py -- unsigned-magnitude/direction payload fields, the semantic
   phrasing guard ("-0.2 minutes early" / "arriv*"), PROMPT_VERSION in the
   cache key.
B. service.py -- next_leg parsed from the flight_key when the next leg is
   not itself in the bundle.
C. service.py -- bundle timestamps (space-separated in the source CSV)
   normalized to strict ISO-8601 ("T" separator) everywhere a timestamp is
   returned.

No network, no API key required.
"""

from __future__ import annotations

import pytest

from backend.services.objective3 import config, explain
from backend.services.objective3.service import Objective3Service

# ---------------------------------------------------------------------------
# A1 -- _direction_and_abs rounding rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected_abs,expected_direction",
    [
        (None, None, None),
        (0.0, 0.0, "on time"),
        (-0.04, 0.0, "on time"),  # rounds to -0.0 == 0.0 -> "on time"
        (0.04, 0.0, "on time"),  # rounds to 0.0 -> "on time"
        (-0.2, 0.2, "early"),  # the worked example from the live test
        (0.2, 0.2, "late"),
        (-6.0, 6.0, "early"),
        (6.0, 6.0, "late"),
        (-0.05, 0.1, "early"),  # rounds away from zero at the .05 boundary
    ],
)
def test_direction_and_abs_rounding_rule(value, expected_abs, expected_direction):
    abs_value, direction = explain._direction_and_abs(value)
    assert abs_value == expected_abs
    assert direction == expected_direction


def test_build_payload_carries_abs_and_direction_fields():
    detail = {
        "flight": {"airline": "F9", "flight_number": "2746", "origin": "DEN", "dest": "TPA"},
        "alert": "green",
        "prediction": {"production": {"delay_min": -0.2, "p_late15": 0.05, "next_delay_min": -4.94}},
        "next_leg": {"flight_key": "x", "origin": "TPA", "dest": "PHL", "pred_delay_min": -4.94},
        "top_reasons": [],
        "weather": {"origin": {}, "dest": {}},
    }
    payload = explain.build_payload(detail)
    assert payload["departure_delay_min"] == -0.2
    assert payload["departure_delay_abs_min"] == 0.2
    assert payload["departure_direction"] == "early"
    assert payload["next_leg"]["predicted_delay_abs_min"] == 4.9
    assert payload["next_leg"]["predicted_delay_direction"] == "early"
    # back-compat alias still present and consistent
    assert payload["predicted_delay_min"] == payload["departure_delay_min"]


def test_build_payload_next_leg_omits_unknown_dest_never_prints_mco_question_mark():
    detail = {
        "flight": {"airline": "F9", "flight_number": "2746", "origin": "DEN", "dest": "TPA"},
        "alert": "green",
        "prediction": {"production": {"delay_min": -0.2, "p_late15": 0.05, "next_delay_min": None}},
        "next_leg": {"flight_key": "x", "origin": "TPA", "dest": None, "pred_delay_min": -4.94},
        "top_reasons": [],
        "weather": {"origin": {}, "dest": {}},
    }
    payload = explain.build_payload(detail)
    assert payload["next_leg"]["route"] == "TPA"
    assert "?" not in payload["next_leg"]["route"]


# ---------------------------------------------------------------------------
# A2 -- semantic_violations: reject "-0.2 minutes early" and "arriv*";
# accept "0.2 minutes early".
# ---------------------------------------------------------------------------


def test_semantic_violations_rejects_negative_directly_before_early():
    text = (
        "Flight F9 2746 is predicted to depart -0.2 minutes early, a green alert. "
        "No other contributing detail is available for this flight."
    )
    violations = explain.semantic_violations(text)
    assert any("double negative" in v for v in violations)


def test_semantic_violations_rejects_negative_with_unicode_minus_before_early():
    # Groq sometimes renders the sign with a Unicode minus/en-dash/em-dash.
    text = "Flight F9 2746 is predicted to depart −0.2 minutes early. It is a green alert flight."
    violations = explain.semantic_violations(text)
    assert any("double negative" in v for v in violations)


def test_semantic_violations_rejects_any_arrival_wording():
    text = (
        "Flight F9 2746 is predicted to arrive 0.2 minutes early, a green alert. "
        "No other contributing detail is available for this flight."
    )
    violations = explain.semantic_violations(text)
    assert any("arrival" in v for v in violations)


def test_semantic_violations_accepts_correct_unsigned_early_phrasing():
    text = (
        "Flight F9 2746 is predicted to depart 0.2 minutes early, a green alert. "
        "No other contributing detail is available for this flight."
    )
    assert explain.semantic_violations(text) == []


def test_check_explanation_fails_on_negative_early_even_though_number_matches_payload():
    """-0.2 legitimately matches departure_delay_min, so the plain number check alone
    would pass this text; the semantic guard must still fail it."""

    detail = {
        "flight": {"airline": "F9", "flight_number": "2746", "origin": "DEN", "dest": "TPA"},
        "alert": "green",
        "prediction": {"production": {"delay_min": -0.2, "p_late15": 0.05, "next_delay_min": None}},
        "next_leg": None,
        "top_reasons": [],
        "weather": {"origin": {}, "dest": {}},
    }
    payload = explain.build_payload(detail)
    text = (
        "Flight F92746 DEN-TPA is predicted to depart -0.2 minutes early, a green alert. "
        "No further contributing detail is available for this flight."
    )
    result = explain.check_explanation(text, payload)
    assert result["passed"] is False
    assert result["unmatched"] == []  # the number itself does match
    assert any("double negative" in v for v in result["semantic_violations"])


def test_check_explanation_passes_correct_phrasing_for_the_same_payload():
    detail = {
        "flight": {"airline": "F9", "flight_number": "2746", "origin": "DEN", "dest": "TPA"},
        "alert": "green",
        "prediction": {"production": {"delay_min": -0.2, "p_late15": 0.05, "next_delay_min": None}},
        "next_leg": None,
        "top_reasons": [],
        "weather": {"origin": {}, "dest": {}},
    }
    payload = explain.build_payload(detail)
    text = (
        "Flight F92746 DEN-TPA is predicted to depart 0.2 minutes early, a green alert. "
        "No further contributing detail is available for this flight."
    )
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True


# ---------------------------------------------------------------------------
# A3 -- template passes the checker for every early/late/on-time combination,
# and never trips the semantic guard on its own weather/reasons wording.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delay_min", [-0.2, -0.04, 0.0, 0.04, 6.0, -6.0])
@pytest.mark.parametrize("has_next_leg", [True, False])
def test_template_passes_checker_across_early_late_on_time_combinations(delay_min, has_next_leg):
    detail = {
        "flight": {"airline": "F9", "flight_number": "2746", "origin": "DEN", "dest": "TPA"},
        "alert": "orange",
        "prediction": {"production": {"delay_min": delay_min, "p_late15": 0.12, "next_delay_min": -0.2}},
        "next_leg": (
            {"flight_key": "x", "origin": "TPA", "dest": "PHL", "pred_delay_min": -0.2}
            if has_next_leg
            else None
        ),
        "top_reasons": [
            {"feature": "x_prev_dep_delay", "label": "Previous leg departure delay", "value": -6.0,
             "contribution_min": 3.0, "direction": "raises"},
        ],
        "weather": {
            "origin": {"metar": {"wind_kt": {"value": 10.0}}, "taf": {}, "radar": {}},
            "dest": {"metar": {}, "taf": {}, "radar": {}},
        },
    }
    payload = explain.build_payload(detail)
    text = explain.template_explanation(payload)
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True, (delay_min, has_next_leg, text, result)
    assert "arriv" not in text.lower()


def test_weather_summary_never_contains_arrival_wording():
    """'destination' does not match the arriv* regex, but guard against regressions
    (e.g. someone later writing 'arrival weather')."""

    text = explain._weather_summary_text({
        "origin": {"metar": {"wind_kt": {"value": 10.0}}},
        "dest": {"metar": {"wind_kt": {"value": 5.0}}},
    })
    assert "arriv" not in text.lower()


# ---------------------------------------------------------------------------
# A4 -- PROMPT_VERSION is part of the cache key: a version bump is a cache miss.
# ---------------------------------------------------------------------------


def test_prompt_version_bumped_to_v4():
    # v3 -> v4: fixed the radar share_ge40 double-percent unit bug (payload used to
    # multiply an already-percent 0-100 value by 100 again, e.g. "130%" instead of
    # "1.3%" -- see explain.py's PROMPT_VERSION comment), so any entry cached under the
    # old, wrongly-scaled payload must be a cache miss.
    assert explain.PROMPT_VERSION == "v4"


def test_cache_key_includes_prompt_version_so_a_version_bump_is_a_cache_miss(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: None)  # force template path
    detail = {
        "flight": {"airline": "F9", "flight_number": "2746", "origin": "DEN", "dest": "TPA"},
        "alert": "green",
        "prediction": {"production": {"delay_min": -0.2, "p_late15": 0.05, "next_delay_min": None}},
        "next_leg": None,
        "top_reasons": [],
        "weather": {"origin": {}, "dest": {}},
    }
    first = explain.generate_explanation("FK-PV", detail)
    assert first["cached"] is False
    second = explain.generate_explanation("FK-PV", detail)
    assert second["cached"] is True

    # Simulate a future prompt-version bump: the old entry must not be served.
    monkeypatch.setattr(explain, "PROMPT_VERSION", "v5")
    third = explain.generate_explanation("FK-PV", detail)
    assert third["cached"] is False


# ---------------------------------------------------------------------------
# B -- next_leg parsed from flight_key when the next leg is outside the bundle.
# Real bundled example (found via the service itself):
#   2026-04-02|F9|2746|DEN|TPA|0013 -> next leg 2026-04-02|F9|2340|TPA|PHL|0720
#   (not itself one of the 18,937 bundled flights).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded_service():
    service = Objective3Service()
    service.ensure_loaded()
    return service


def test_next_leg_not_in_bundle_is_parsed_from_the_flight_key(loaded_service):
    flight_key = "2026-04-02|F9|2746|DEN|TPA|0013"
    assert flight_key in loaded_service.flights.index
    detail = loaded_service.get_flight_detail(flight_key)
    next_leg = detail["next_leg"]
    assert next_leg is not None
    assert next_leg["in_bundle"] is False
    assert next_leg["flight_key"] == "2026-04-02|F9|2340|TPA|PHL|0720"
    assert next_leg["origin"] == "TPA"
    assert next_leg["dest"] == "PHL"
    assert next_leg["airline"] == "F9"
    assert next_leg["flight_number"] == "2340"
    assert next_leg["sched_dep_local_hhmm"] == "0720"
    # HHMM in the key is local time; there is no timezone to convert it with.
    assert next_leg["sched_dep_utc"] is None


def test_next_leg_in_bundle_reads_fields_from_the_bundle_row_not_the_key(loaded_service):
    flight_key = "2026-08-14|F9|3346|ORD|SJU|0044"
    detail = loaded_service.get_flight_detail(flight_key)
    next_leg = detail["next_leg"]
    assert next_leg is not None
    assert next_leg["in_bundle"] is False  # this particular example's next leg is also out-of-bundle
    assert next_leg["flight_key"] == "2026-08-14|F9|2265|SJU|BWI|0734"
    assert next_leg["dest"] == "BWI"


def test_some_bundled_flight_has_its_next_leg_in_bundle(loaded_service):
    """Sanity check the in_bundle=True path still exists and behaves (dest/airline/
    flight_number come from the bundle row, sched_dep_utc is populated, not the
    key-parsed HHMM)."""

    flights = loaded_service.flights
    idx = set(flights.index)
    found = False
    for key, next_key in flights["aux_next_flight_key"].items():
        if isinstance(next_key, str) and next_key and next_key in idx:
            detail = loaded_service.get_flight_detail(key)
            next_leg = detail["next_leg"]
            assert next_leg["in_bundle"] is True
            assert next_leg["sched_dep_utc"] is not None
            assert next_leg["sched_dep_local_hhmm"] is None
            found = True
            break
    assert found, "expected at least one bundled flight whose next leg is also in the bundle"


# ---------------------------------------------------------------------------
# C -- ISO-8601 timestamps (list, detail, next_leg).
# ---------------------------------------------------------------------------


def test_to_iso_timestamp_rewrites_space_separator():
    from backend.services.objective3.service import _to_iso_timestamp

    assert _to_iso_timestamp("2026-04-02 11:00:00+00:00") == "2026-04-02T11:00:00+00:00"
    # Already-ISO, None, and non-strings pass through unchanged.
    assert _to_iso_timestamp("2026-04-02T11:00:00+00:00") == "2026-04-02T11:00:00+00:00"
    assert _to_iso_timestamp(None) is None
    assert _to_iso_timestamp(42) == 42


def test_flight_list_and_detail_timestamps_are_strict_iso8601(loaded_service):
    frame = loaded_service.flights_for("DEN", "2026-04-02")
    assert frame["flights"], "expected at least one DEN flight on 2026-04-02"
    for item in frame["flights"][:5]:
        assert "T" in item["sched_dep_utc"]
        assert " " not in item["sched_dep_utc"]
        assert "T" in item["sched_arr_utc"]
        assert " " not in item["sched_arr_utc"]

    flight_key = frame["flights"][0]["flight_key"]
    detail = loaded_service.get_flight_detail(flight_key)
    assert "T" in detail["flight"]["sched_dep_utc"]
    assert " " not in detail["flight"]["sched_dep_utc"]
    assert "T" in detail["flight"]["sched_arr_utc"]


def test_next_leg_sched_dep_utc_is_iso_when_in_bundle(loaded_service):
    flights = loaded_service.flights
    idx = set(flights.index)
    for key, next_key in flights["aux_next_flight_key"].items():
        if isinstance(next_key, str) and next_key and next_key in idx:
            detail = loaded_service.get_flight_detail(key)
            sched = detail["next_leg"]["sched_dep_utc"]
            assert sched is not None
            assert "T" in sched and " " not in sched
            return
    pytest.fail("expected at least one bundled flight whose next leg is also in the bundle")
