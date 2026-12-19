"""Explanation layer (Step 3): number checker, template fallback paths,
and in-memory caching. No network, no API key required (Groq is stubbed)."""

from __future__ import annotations

import pytest

from backend.services.objective3 import config, explain


class _FakeGroqMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeGroqChoice:
    def __init__(self, content: str):
        self.message = _FakeGroqMessage(content)


class _FakeGroqResponse:
    def __init__(self, content: str):
        self.choices = [_FakeGroqChoice(content)]


class _FakeGroqCompletions:
    def __init__(self, text_or_error):
        self._text_or_error = text_or_error
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if isinstance(self._text_or_error, Exception):
            raise self._text_or_error
        return _FakeGroqResponse(self._text_or_error)


class _FakeGroqChat:
    def __init__(self, text_or_error):
        self.completions = _FakeGroqCompletions(text_or_error)


class FakeGroqClient:
    """Stub for `groq.Groq`, swapped in via `explain._get_client`."""

    def __init__(self, text_or_error):
        self.chat = _FakeGroqChat(text_or_error)


def _sample_payload() -> dict:
    return {
        "flight": "DL1234 ATL-JFK",
        "alert_tier": "red",
        "predicted_delay_min": 40.0,
        "p_delay_15_pct": 80,
        "next_leg": {"route": "JFK-BOS", "predicted_delay_min": 25.0},
        "top_reasons": [
            "Previous leg departure delay (value -6.0) raises the prediction by 30.0 minutes",
            "Thunderstorm forecast at departure raises the prediction by 12.5 minutes",
        ],
        "weather_summary": "Origin weather: heavy thunderstorm, gusts 28 kt, ceiling 1200 ft.",
    }


def _sample_detail() -> dict:
    """A minimal flight-detail dict shaped like
    `schemas.FlightDetailResponse`, enough for `build_payload`."""

    return {
        "flight": {"airline": "DL", "flight_number": "1234", "origin": "ATL", "dest": "JFK"},
        "alert": "red",
        "prediction": {
            "production": {"delay_min": 40.0, "p_late15": 0.80, "next_delay_min": 25.0},
        },
        "next_leg": {"flight_key": "x", "origin": "JFK", "dest": "BOS", "pred_delay_min": 25.0},
        "top_reasons": [
            {"feature": "x_prev_dep_delay", "label": "Previous leg departure delay", "value": -6.0,
             "contribution_min": 30.0, "direction": "raises"},
        ],
        "weather": {
            "origin": {"metar": {"wind_kt": {"label": "Wind speed", "unit": "knots", "value": 28.0}},
                       "taf": {}, "radar": {"n_frames": {"label": "Usable radar frames", "unit": "count", "value": 3}}},
            "dest": {"metar": {}, "taf": {}, "radar": {}},
        },
    }


# ---------------------------------------------------------------------------
# Number extraction / checking
# ---------------------------------------------------------------------------


def test_extract_numbers_handles_signs_decimals_percent_times_dates():
    text = "Delayed -4.7 minutes, a 15% chance, at 06:13, on 2026-08-14, flight DL1234."
    numbers = explain.extract_numbers(text)
    assert -4.7 in numbers
    assert 15.0 in numbers
    assert 6.0 in numbers and 13.0 in numbers
    assert 2026.0 in numbers
    assert 1234.0 in numbers


def test_extract_numbers_does_not_truncate_plain_large_numbers():
    numbers = explain.extract_numbers("ceiling 8000 ft and distance 1123 miles")
    assert 8000.0 in numbers
    assert 1123.0 in numbers
    assert 800.0 not in numbers


def test_check_accepts_text_using_only_payload_numbers():
    payload = _sample_payload()
    text = (
        "Flight DL1234 is predicted to depart about 40.0 minutes late, an 80% chance of a "
        "delay of 15 minutes or more. The next leg (JFK-BOS) should run about 25.0 minutes late."
    )
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True
    assert result["unmatched"] == []


def test_check_rejects_invented_number():
    payload = _sample_payload()
    text = (
        "Flight DL1234 is predicted to depart about 40.0 minutes late, an 80% chance of a "
        "delay of 15 minutes or more. We also expect 999 minutes of extra ground time."
    )
    result = explain.check_explanation(text, payload)
    assert result["passed"] is False
    assert 999.0 in result["unmatched"]


def test_check_rejects_too_many_sentences():
    payload = _sample_payload()
    one_sentence = "Flight DL1234 is predicted to depart about 40.0 minutes late."
    text = " ".join([one_sentence] * 5)
    result = explain.check_explanation(text, payload)
    assert result["passed"] is False


def test_check_rejects_too_few_sentences():
    payload = _sample_payload()
    text = "Flight DL1234 is predicted to depart about 40.0 minutes late."
    result = explain.check_explanation(text, payload)
    assert result["passed"] is False


def test_literal_15_always_allowed_even_if_absent_from_payload():
    payload = {"flight": "DL1234 ATL-JFK", "alert_tier": "green", "predicted_delay_min": 1.0,
               "p_delay_15_pct": 2, "next_leg": None, "top_reasons": [], "weather_summary": "Clear."}
    text = "Flight DL1234 is unlikely to be delayed 15 minutes or more. It should depart on time."
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True


# ---------------------------------------------------------------------------
# Bug fix: "15" is only ever auto-allowed as the delay>=15-minute *definition*
# (immediately followed by a minutes unit); any other "15" -- especially a
# percentage -- must match the payload like every other number. Real example
# that slipped through the old checker: flight
# 2026-04-02|DL|362|DEN|DTW|0035, true P(delay>=15)=8.4% (payload percent 8),
# Groq said "a 15-percent probability of delay" and PASSED.
# ---------------------------------------------------------------------------


def _low_probability_payload() -> dict:
    return {
        "flight": "DL362 DEN-DTW",
        "alert_tier": "green",
        "predicted_delay_min": -4.0,
        "p_delay_15_pct": 8,
        "next_leg": None,
        "top_reasons": [],
        "weather_summary": "Origin weather data is unavailable; destination weather data is unavailable.",
    }


@pytest.mark.parametrize(
    "phrase",
    ["a 15-percent probability of delay", "a 15 percent probability of delay", "a 15% probability of delay"],
)
def test_fifteen_as_a_percentage_is_rejected_when_payload_percent_is_eight(phrase):
    payload = _low_probability_payload()
    text = f"Flight DL362 is predicted to depart about on time. There is {phrase}."
    result = explain.check_explanation(text, payload)
    assert result["passed"] is False
    assert 15.0 in result["unmatched"]


@pytest.mark.parametrize(
    "phrase",
    [
        "delayed 15 minutes or more",
        "delayed 15-minute",
        "at least 15 min",
        "15+ minutes",
        ">= 15 min",
        "≥15 minutes",
    ],
)
def test_fifteen_as_the_delay_definition_is_still_accepted(phrase):
    payload = _low_probability_payload()
    text = f"Flight DL362 is unlikely to be {phrase}. It should depart about on time."
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True, (text, result)


def test_eight_percent_is_accepted_when_payload_percent_is_eight():
    payload = _low_probability_payload()
    text = (
        "Flight DL362 is predicted to depart about on time, with an 8% chance of a delay of "
        "15 minutes or more. No other contributing detail is available for this flight."
    )
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True, (text, result)


def test_percent_tagged_number_does_not_match_an_unrelated_non_percent_payload_value():
    # The payload's only "10.0"-shaped number is a non-percent field
    # (visibility), so "10%" must NOT be accepted just because a plain 10.0
    # happens to be traceable to the payload.
    payload = {
        "flight": "F94278 LAS-IAD",
        "alert_tier": "red",
        "predicted_delay_min": 27.2,
        "p_delay_15_pct": 62,
        "next_leg": None,
        "top_reasons": [],
        "weather_summary": "Origin weather: visibility 10.0 sm; destination weather data is unavailable.",
    }
    text = "Flight F94278 is predicted to depart about 27.2 minutes late. There is a 10% chance of a short delay."
    result = explain.check_explanation(text, payload)
    assert result["passed"] is False
    assert 10.0 in result["unmatched"]


# ---------------------------------------------------------------------------
# build_payload / template_explanation (template must pass its own checker)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_next_leg", [True, False])
@pytest.mark.parametrize("has_reasons", [True, False])
def test_template_explanation_passes_its_own_checker(has_next_leg, has_reasons):
    detail = _sample_detail()
    if not has_next_leg:
        detail["next_leg"] = None
    if not has_reasons:
        detail["top_reasons"] = []

    payload = explain.build_payload(detail)
    text = explain.template_explanation(payload)
    result = explain.check_explanation(text, payload)
    assert result["passed"] is True, (text, result)
    assert 2 <= result["sentence_count"] <= 4


def test_build_payload_prerounds_numbers():
    detail = _sample_detail()
    payload = explain.build_payload(detail)
    assert payload["predicted_delay_min"] == 40.0
    assert payload["p_delay_15_pct"] == 80
    assert payload["next_leg"]["predicted_delay_min"] == 25.0


# ---------------------------------------------------------------------------
# generate_explanation: fallback paths
# ---------------------------------------------------------------------------


def test_no_api_key_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: None)
    detail = _sample_detail()
    result = explain.generate_explanation("FK1", detail)
    assert result["source"] == "template"
    assert result["fallback_reason"] == "no_api_key"
    assert result["check"]["passed"] is True
    assert result["cached"] is False


def test_llm_error_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: "fake-key")
    monkeypatch.setattr(explain, "_get_client", lambda api_key: FakeGroqClient(RuntimeError("boom")))
    detail = _sample_detail()
    result = explain.generate_explanation("FK2", detail)
    assert result["source"] == "template"
    assert result["fallback_reason"] == "llm_error"
    assert result["check"]["passed"] is True


def test_number_check_failure_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: "fake-key")
    bad_text = "This flight will be delayed by 999 invented minutes for no good reason at all."
    monkeypatch.setattr(explain, "_get_client", lambda api_key: FakeGroqClient(bad_text))
    detail = _sample_detail()
    result = explain.generate_explanation("FK3", detail)
    assert result["source"] == "template"
    assert result["fallback_reason"] == "number_check_failed"
    assert result["check"]["passed"] is True  # the *template* that replaced it passes


def test_successful_llm_call_is_used_when_check_passes(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: "fake-key")
    monkeypatch.setattr(config, "groq_model", lambda: "test-model")
    good_text = (
        "Flight DL1234 is predicted to depart about 40.0 minutes late, with an 80% chance of a "
        "delay of 15 minutes or more. The next leg (JFK-BOS) is expected to run about "
        "25.0 minutes late."
    )
    monkeypatch.setattr(explain, "_get_client", lambda api_key: FakeGroqClient(good_text))
    detail = _sample_detail()
    result = explain.generate_explanation("FK4", detail)
    assert result["source"] == "llm"
    assert result["fallback_reason"] is None
    assert result["model"] == "test-model"
    assert result["check"]["passed"] is True


def test_forced_template_reason_is_forced_even_with_a_working_key(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: "fake-key")
    monkeypatch.setattr(explain, "_get_client", lambda api_key: FakeGroqClient("should not be called"))
    detail = _sample_detail()
    result = explain.generate_explanation("FK5", detail, force_template=True)
    assert result["source"] == "template"
    assert result["fallback_reason"] == "forced"


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


def test_cache_hit_on_second_call(monkeypatch):
    monkeypatch.setattr(config, "groq_api_key", lambda: "fake-key")
    monkeypatch.setattr(config, "groq_model", lambda: "test-model")
    good_text = (
        "Flight DL1234 is predicted to depart about 40.0 minutes late, with an 80% chance of a "
        "delay of 15 minutes or more. The next leg (JFK-BOS) is expected to run about "
        "25.0 minutes late."
    )
    client = FakeGroqClient(good_text)
    monkeypatch.setattr(explain, "_get_client", lambda api_key: client)
    detail = _sample_detail()

    first = explain.generate_explanation("FK6", detail)
    assert first["cached"] is False
    assert client.chat.completions.calls == 1

    second = explain.generate_explanation("FK6", detail)
    assert second["cached"] is True
    assert second["text"] == first["text"]
    assert client.chat.completions.calls == 1  # no second Groq call


def test_cache_is_separate_for_template_fallback_and_llm_success(monkeypatch, no_groq_key):
    detail = _sample_detail()
    first = explain.generate_explanation("FK7", detail)
    assert first["source"] == "template"
    second = explain.generate_explanation("FK7", detail)
    assert second["cached"] is True
    assert second["source"] == "template"


def test_delay_factor_described_as_minutes_early_is_accepted():
    # A factor that is itself a delay in minutes ("Previous leg departure delay
    # (minutes) (value -6.0)") may be written as "6.0 minutes early"; a minutes
    # quantity with the wrong direction is still rejected.
    from backend.services.objective3 import explain
    payload = {
        "departure_delay_min": -1.5,
        "next_leg": {"predicted_delay_min": -4.9},
        "top_reasons": [
            "Previous leg departure delay (minutes) (value -6.0) lowers the prediction by 3.3 minutes",
        ],
    }
    assert explain._binding_violations("The previous leg departed 6.0 minutes early.", payload) == []
    assert explain._binding_violations("The previous leg departed 6.0 minutes late.", payload) != []
    assert explain._binding_violations("The flight departs 4.7 minutes early.", payload) != []


def test_llm_text_from_flight_f9_2746_passes_the_check():
    # Real Groq output for 2026-04-02|F9|2746|DEN|TPA|0013 that used to be refused
    # only because "6.0" (the previous leg's -6.0 min) was written as a magnitude.
    from backend.services.objective3 import explain
    payload = {
        "flight": "F92746 DEN-TPA", "alert_tier": "orange",
        "departure_delay_min": -1.5, "departure_delay_abs_min": 1.5, "departure_direction": "early",
        "p_delay_15_pct": 24, "predicted_delay_min": -1.5,
        "next_leg": {"route": "TPA-PHL", "predicted_delay_min": -4.9,
                     "predicted_delay_abs_min": 4.9, "predicted_delay_direction": "early"},
        "top_reasons": [
            "Previous leg departure delay (minutes) (value -6.0) lowers the prediction by 3.3 minutes",
            "Share of late flights in the local network (value 0.3) raises the prediction by 2.3 minutes",
        ],
        "weather_summary": "Origin weather: wind 4 kt, visibility 10.0 sm, ceiling 8000 ft, no usable radar frames; destination weather: wind 5 kt, gusting 19 kt, visibility 10.0 sm, no usable radar frames.",
    }
    text = (
        "The flight is predicted to depart 1.5 minutes early, with a 24 % chance of a 15\u2011minute\u2011or\u2011more delay. "
        "The next leg, TPA\u2011PHL, is expected to depart 4.9 minutes early. "
        "The prediction was lowered by 3.3 minutes because the previous leg departed 6.0 minutes early, "
        "and it was raised by 2.3 minutes due to a 0.3 share of late flights in the local network. "
        "Weather at both origin and destination shows moderate wind and good visibility, with no usable radar frames."
    )
    assert explain.check_explanation(text, payload)["passed"] is True
    # The same sentence with the wrong direction is still refused.
    assert explain.check_explanation(text.replace("6.0 minutes early", "6.0 minutes late"), payload)["passed"] is False
