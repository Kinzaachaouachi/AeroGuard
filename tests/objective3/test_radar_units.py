"""Regression tests for the radar coverage unit bug found in live testing.

Bug: flight `2026-08-14|OO|5336|ORD|CRW|0700` has `x_o_radar_share_ge40 = 1.302` in
`data/objective3/weather_readable.csv`. The research source (`src/transform/crop_radar.py`'s
`share_at_least`, "% of the crop's pixels"; `src/transform/schemas.py`'s `number(0, 100)` range
check) defines `share_ge20`/`share_ge40`/`share_ge50` as ALREADY a percent 0-100 -- the bundle's
own max is 86.0, well above 1.0. But `service.py` used to label the unit "fraction 0-1" and
`explain.py` multiplied by 100 again (`share40 * 100`), so the LLM payload and the deterministic
template both said "radar echo coverage 130% at or above 40 dBZ" for a real 1.302% reading.
`trend_ge40` is likewise percentage points (schema range `(-100, 100)`), not "fraction change".

No network, no API key required.
"""

from __future__ import annotations

import pytest

from backend.services.objective3 import explain
from backend.services.objective3.service import (
    _RADAR_NO_ECHO_DBZ,
    _WEATHER_UNITS,
    Objective3Service,
)

BUG_FLIGHT_KEY = "2026-08-14|OO|5336|ORD|CRW|0700"


@pytest.fixture(scope="module")
def loaded_service() -> Objective3Service:
    service = Objective3Service()
    service.ensure_loaded()
    return service


# ---------------------------------------------------------------------------
# Units dict matches the audited research-source definitions.
# ---------------------------------------------------------------------------


def test_weather_units_dict_matches_audited_research_source_definitions():
    # share_ge20/share_ge40: percent 0-100 (crop_radar.py::share_at_least, schemas.py
    # number(0, 100)) -- NOT "fraction 0-1".
    assert _WEATHER_UNITS["share_ge20"] == "percent"
    assert _WEATHER_UNITS["share_ge40"] == "percent"
    # trend_ge40: percentage points (schemas.py (-100, 100) range on a percent quantity)
    # -- NOT "fraction change".
    assert _WEATHER_UNITS["trend_ge40"] == "percentage points"
    # Untouched by this fix, confirmed still correct against the research source:
    assert _WEATHER_UNITS["age_min"] == "minutes"
    assert _WEATHER_UNITS["age_h"] == "hours"
    assert _WEATHER_UNITS["wind_kt"] == "knots"
    assert _WEATHER_UNITS["gust_kt"] == "knots"
    assert _WEATHER_UNITS["vis_sm"] == "statute miles"
    assert _WEATHER_UNITS["ceiling_ft"] == "feet"
    assert _WEATHER_UNITS["ts_max_prob"] == "percent"
    assert _WEATHER_UNITS["max_dbz_near"] == "dBZ"


def test_no_echo_sentinel_constant_matches_research_source():
    # src/transform/crop_radar.py::NO_ECHO_DBZ = -35.0
    assert _RADAR_NO_ECHO_DBZ == -35.0


# ---------------------------------------------------------------------------
# The real bug flight, end to end: bundle value -> service weather dict -> payload ->
# template text -> number checker.
# ---------------------------------------------------------------------------


def test_bug_flight_is_in_the_bundle_with_the_documented_raw_value(loaded_service):
    assert BUG_FLIGHT_KEY in loaded_service.weather.index
    row = loaded_service.weather.loc[BUG_FLIGHT_KEY]
    assert row["x_o_radar_share_ge40"] == pytest.approx(1.302)


def test_service_weather_dict_exposes_the_raw_percent_value_unchanged(loaded_service):
    detail = loaded_service.get_flight_detail(BUG_FLIGHT_KEY)
    share40 = detail["weather"]["origin"]["radar"]["share_ge40"]
    assert share40["value"] == pytest.approx(1.302)
    assert share40["unit"] == "percent"


def test_payload_and_template_render_1_point_3_percent_not_130_percent(loaded_service):
    detail = loaded_service.get_flight_detail(BUG_FLIGHT_KEY)
    payload = explain.build_payload(detail)

    assert "130%" not in payload["weather_summary"]
    assert "1.3%" in payload["weather_summary"]
    # Explicit "pct"-named field, independent of the summary sentence's exact wording.
    assert payload["weather_origin_radar_ge40_pct"] == pytest.approx(1.3)

    text = explain.template_explanation(payload)
    assert "130%" not in text
    check = explain.check_explanation(text, payload)
    assert check["passed"] is True


def test_the_old_wrong_130_percent_text_is_rejected_by_the_checker(loaded_service):
    detail = loaded_service.get_flight_detail(BUG_FLIGHT_KEY)
    payload = explain.build_payload(detail)

    bad_text = (
        "Flight OO5336 is predicted to depart about on time. There is radar echo coverage "
        "130% at or above 40 dBZ at the origin."
    )
    result = explain.check_explanation(bad_text, payload)
    assert result["passed"] is False
    assert 130.0 in result["unmatched"]


def test_1_point_3_percent_phrasing_is_accepted_by_the_checker(loaded_service):
    detail = loaded_service.get_flight_detail(BUG_FLIGHT_KEY)
    payload = explain.build_payload(detail)

    good_text = (
        "Flight OO5336 is predicted to depart about on time. There is radar echo coverage "
        "1.3% at or above 40 dBZ at the origin, a minor factor in the prediction."
    )
    result = explain.check_explanation(good_text, payload)
    assert result["passed"] is True, result


def test_max_dbz_near_no_echo_sentinel_is_shown_honestly(loaded_service):
    """Any flight whose origin/dest max_dbz_near is exactly -35.0 (research source's
    NO_ECHO_DBZ, "the radar saw nothing") must be surfaced as "no echo", not a literal
    "-35 dBZ" reading."""

    frame = loaded_service.weather
    no_echo_mask = (frame["x_o_radar_max_dbz_near"] == -35.0) | (
        frame["x_d_radar_max_dbz_near"] == -35.0
    )
    assert no_echo_mask.any(), "expected at least one no-echo flight in the bundle"
    flight_key = frame.index[no_echo_mask][0]

    detail = loaded_service.get_flight_detail(flight_key)
    for side in ("origin", "dest"):
        field = detail["weather"][side]["radar"].get("max_dbz_near")
        if field is None:
            continue
        if field["value"] == "no echo":
            assert field["unit"] == ""
        elif isinstance(field["value"], (int, float)):
            assert field["value"] != -35.0
