"""Step 3 — LLM explanation of a flight's prediction.

Design (research plan `docs/project_plan.md` section 13, "LLM layer rules"):
the LLM turns a structured, already-computed prediction into 2-4 plain
sentences. It never predicts anything itself, and every number it writes
must be traceable back to the JSON payload we hand it. If the Groq call is
unavailable, errors, times out, or the generated text fails the number
check, we fall back to a deterministic template built from the same JSON —
the template is itself checked by the same checker (tested in
tests/objective3/test_explain.py), so the fallback can never emit a result
that would fail its own contract.

No secret is ever logged or returned: only `GROQ_API_KEY`/`GROQ_MODEL`
(read via `config.py`, which loads `.env` once, the same way
`backend/services/objective2/service.py` does) are consulted, and the
Groq client is constructed lazily, on first real use.
"""

from __future__ import annotations

import re
import threading
from typing import Any

from . import config

# Bumped from "v2": the number checker used to always allow a bare literal
# "15" (`_ALWAYS_ALLOWED = {15.0}`), rationalized as "the delay>=15min
# definition" -- but that let the LLM state ANY "15" (e.g. "a 15-percent
# probability") and pass, even when the real p_delay_15_pct was something
# else entirely (observed live: flight 2026-04-02|DL|362|DEN|DTW|0035, true
# P(delay>=15)=8.4%, Groq said "a 15-percent probability of delay" and
# PASSED). Replaced with `_extract_tagged_numbers`' narrow, context-aware
# "15 is the delay definition" check (see its docstring) plus percent-aware
# matching; any entry cached under the old, looser checker must not be
# served, so the version is part of the cache key (see `_cache` below).
#
# Bumped from "v3" to "v4": fixed a live unit bug where the radar >=40 dBZ coverage
# share (`share_ge40`) -- already a percent 0-100 in the research source (see
# `src/transform/crop_radar.py::share_at_least`) -- was being multiplied by 100 again in
# `_weather_field_sentence`, e.g. flight 2026-08-14|OO|5336|ORD|CRW|0700's real 1.302%
# coverage was rendered as "130% at or above 40 dBZ". The payload now also exposes the
# share under explicit "pct"-named keys (`weather_origin_radar_ge40_pct` /
# `weather_dest_radar_ge40_pct`), so any cached text written under the old, wrongly-scaled
# payload must not be served.
PROMPT_VERSION = "v5"

# Numbers are matched with this tolerance to allow for the LLM reproducing a
# pre-rounded figure with one fewer/extra trailing zero (e.g. "4.7" vs "4.70").
_NUMBER_TOLERANCE = 0.05

# Either a comma-grouped number ("1,200", "12,345") or a plain digit run of
# any length ("8000", "15", "2746"), each with an optional decimal part.
# (A naive `\d{1,3}(?:,\d{3})*` would wrongly chop a plain 4+ digit number
# with no commas, e.g. splitting "8000" into "800" and "0".)
_NUMBER_PATTERN = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Semantic guard (beyond the plain number check): a number can be *in* the
# payload yet still describe the model's output confusingly. Two concrete,
# previously-observed failure shapes:
#  1. "-0.2 minutes early" -- the signed minus and the word "early" both say
#     "ahead of schedule", so this reads as a double negative. The number
#     -0.2 legitimately matches `departure_delay_min`, so the plain number
#     check alone would accept it; this regex catches the phrasing itself.
#  2. "...is predicted to arrive..." -- the model only ever predicts
#     *departure* delay (see `predicted_delay_min` / `next_leg.*`), never an
#     arrival time, so any "arriv*" wording about the prediction is wrong by
#     construction. Since the payload never contains arrival data, flagging
#     any "arriv" substring is a safe, simple check (no false positives are
#     possible against this payload shape).
# MINUS SIGN, EN DASH, EM DASH, HYPHEN, NON-BREAKING HYPHEN -- a real Groq
# response (gpt-oss-20b) was observed writing the latter two in e.g.
# "15‑minute‑or‑more delay" (non-breaking hyphen, U+2011);
# without normalizing it, `_DELAY_DEFINITION_SUFFIX_RE`'s `[\s-]*` would not
# recognize the gap between "15" and "minute" and the number would fall
# through to the general/plain check instead of being recognized as the
# delay definition.
_DASH_CHARS = ("−", "–", "—", "‐", "‑")
_NEGATIVE_EARLY_RE = re.compile(r"-\s*\d[\d,]*(?:\.\d+)?\s*(?:min(?:ute)?s?)\s*early", re.IGNORECASE)
_ARRIVE_RE = re.compile(r"arriv", re.IGNORECASE)


def _normalize_dashes(text: str) -> str:
    for dash in _DASH_CHARS:
        text = text.replace(dash, "-")
    return text


def _direction_and_abs(value: float | None) -> tuple[float | None, str | None]:
    """Return `(abs_value, direction)` for a signed minutes quantity, rounded
    to 1 decimal first (same precision the payload echoes elsewhere).

    Rule (documented here since it is the one place behavior is decided):
    round to 1 decimal, then "on time" if that rounds to exactly 0.0,
    "early" if negative, "late" if positive. Rounding first (rather than a
    fixed |x| < 0.5 cutoff) is what makes a small-but-nonzero value like
    -0.2 come out as "early" (abs 0.2) rather than "on time" -- matching the
    worked example this rule was written for ("0.2 minutes early").
    """

    if value is None:
        return None, None
    rounded = round(float(value), 1)
    if rounded == 0.0:
        return 0.0, "on time"
    if rounded < 0:
        return round(abs(rounded), 1), "early"
    return round(rounded, 1), "late"


_SYSTEM_PROMPT = (
    "You explain an already-computed flight delay prediction to a non-technical "
    "reader. The model predicts DEPARTURE delay only -- never an arrival time -- "
    "so never write 'arrive' or 'arrival' about the prediction. A next-leg "
    "delay is a propagation estimate: the predicted departure delay of that "
    "same aircraft's next flight, not an arrival delay either. "
    "You never predict anything yourself and never invent a number, "
    "date, time, or fact that is not already present in the JSON you are given. "
    "Write 2 to 4 plain-language sentences, no bullet points, no headers. "
    "Reuse the numbers from the JSON exactly as given (same rounding, same sign, "
    "same digits); do not recompute, round differently, flip a sign, or combine "
    "numbers into a new one. Every minutes quantity is given twice: a signed "
    "value (e.g. 'departure_delay_min': -0.2) and an unsigned magnitude plus a "
    "direction word (e.g. 'departure_delay_abs_min': 0.2, 'departure_direction': "
    "'early'). Prefer the plain-language form: write the magnitude with its "
    "direction word, for example '0.2 minutes early' or '6.0 minutes late' -- "
    "and when the direction is 'on time', say so in words (e.g. 'about on "
    "time') rather than writing '0.0 minutes'. Never combine a minus sign with "
    "the word 'early' (never write '-0.2 minutes early'): a negative number "
    "already means early, so pairing it with the word 'early' is a confusing "
    "double negative -- use the unsigned magnitude with 'early' instead. The "
    "probability of a 15-minute-or-more delay is given as 'p_delay_15_pct'; "
    "never state any other percentage, and never state a percentage that is "
    "not exactly that field's value. If the input marks something as "
    "unavailable or low-confidence, say so plainly. Each 'top_reasons' entry "
    "already names a factor and says whether it raised or lowered the "
    "prediction: keep the factor's name and that verb, for example 'the airline "
    "lowered the predicted delay by 5.2 minutes', and never turn it into a vague "
    "noun such as 'a 5.2-minute reduction from the airline'."
)


# ---------------------------------------------------------------------------
# Number extraction / checking
# ---------------------------------------------------------------------------


# Every extracted number is tagged, and the tag decides which payload-derived
# set it must match:
#
#  - "delay15_def": the literal "15" used ONLY as the delay>=15-minute
#    *definition* itself -- "15 minutes", "15-minute", "15 min", "15+
#    minutes", ">= 15 min", "≥15 minutes", "at least 15 min", "15
#    minutes or more". Requires the value be exactly 15 AND immediately
#    followed (ignoring an optional "+" and a run of spaces/hyphens) by a
#    minutes unit -- see `_DELAY_DEFINITION_SUFFIX_RE`. Always allowed,
#    independent of the payload, because this phrasing names the *name* of
#    the target variable, not a value the model produced.
#  - "percent": the number is immediately followed by "%"/"percent"/"per
#    cent" (see `_PERCENT_SUFFIX_RE`), e.g. "15%", "a 15 percent chance".
#    Checked ONLY against the payload's *percent* numbers (see
#    `allowed_numbers_from_payload`'s `percent` set) -- never against a
#    plain, non-percent payload number. This is the fix for the live bug:
#    without it, a bare "15" (e.g. "a 15-percent probability") would slip
#    past the "15 is always allowed" rule above, and more generally a
#    percent-tagged number could coincidentally match an unrelated
#    non-percent payload value (e.g. "10%" matching visibility 10.0 sm).
#  - "plain": every other number. Checked against every number collected
#    from the payload (pre-existing behavior, unchanged).
_PERCENT_SUFFIX_RE = re.compile(r"\A[\s-]*(?:%|percent\b|per\s*cent\b)", re.IGNORECASE)
_DIRECTION_AFTER_RE = re.compile(r"\A\s*(?:late|early|behind|ahead)\b", re.IGNORECASE)
_MINUTES_DIRECTION_RE = re.compile(
    r"(\d+(?:\.\d+)?)[\s-]*min(?:ute)?s?\s+(late|early|behind|ahead)\b", re.IGNORECASE)
_NUMBER_WORD_RE = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred)\b[\s-]*(?:min|percent|per\s*cent|%)", re.IGNORECASE)
_DELAY_DEFINITION_SUFFIX_RE = re.compile(r"\A\+?[\s-]*min(?:ute)?s?(?:\s+or\s+more)?\b", re.IGNORECASE)
# A payload dict key is treated as a percentage field (its numeric value, or
# every number embedded in its string value, counts as a "percent" number)
# when its name contains "pct" or "percent" (e.g. "p_delay_15_pct").
_PERCENT_KEY_RE = re.compile(r"pct|percent", re.IGNORECASE)


def _extract_tagged_numbers(text: str) -> list[tuple[float, str]]:
    """Like `extract_numbers`, but returns `(value, tag)` pairs, tag one of
    "delay15_def" / "percent" / "plain" per the module comment above."""

    # Some providers render a negative number with a Unicode dash (MINUS
    # SIGN U+2212, EN DASH U+2013, EM DASH U+2014) instead of ASCII
    # hyphen-minus; normalize so it is still read as a sign rather than
    # silently dropped (which would make the checker treat e.g. "-1.5" as
    # "1.5" and miss a genuine mismatch).
    text = _normalize_dashes(text)

    tagged: list[tuple[float, str]] = []
    for match in _NUMBER_PATTERN.finditer(text):
        token = match.group().replace(",", "")
        try:
            value = float(token)
        except ValueError:
            continue
        rest = text[match.end():]
        suffix = _DELAY_DEFINITION_SUFFIX_RE.match(rest)
        if value == 15.0 and suffix and not _DIRECTION_AFTER_RE.match(rest[suffix.end():]):
            tagged.append((value, "delay15_def"))
        elif _PERCENT_SUFFIX_RE.match(rest):
            tagged.append((value, "percent"))
        else:
            tagged.append((value, "plain"))
    return tagged


def extract_numbers(text: str) -> list[float]:
    """Extract every number-looking token from `text` as a float.

    Handles signs, decimals, thousands separators, percentages ("15%"),
    "N-minute" phrasing, clock times ("06:13" -> 6.0 and 13.0), and
    dates ("2026-08-14" -> 2026.0, -8.0, -14.0, since a leading "-" before a
    digit run is read as a sign) -- deliberately permissive, since an
    over-matched number that happens to coincide with an allowed value is
    harmless, while under-matching would let an invented figure slip past
    the checker.
    """

    return [value for value, _tag in _extract_tagged_numbers(text)]


def _collect_allowed_numbers(
    payload: Any, general: set[float], percent: set[float], key_is_percent: bool = False
) -> None:
    if isinstance(payload, bool):
        return
    if isinstance(payload, (int, float)):
        value = round(float(payload), 4)
        general.add(value)
        if key_is_percent:
            percent.add(value)
        return
    if isinstance(payload, str):
        for value, tag in _extract_tagged_numbers(payload):
            rounded = round(value, 4)
            general.add(rounded)
            if key_is_percent or tag == "percent":
                percent.add(rounded)
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            is_percent_key = bool(_PERCENT_KEY_RE.search(key)) if isinstance(key, str) else False
            _collect_allowed_numbers(value, general, percent, key_is_percent=is_percent_key)
        return
    if isinstance(payload, (list, tuple)):
        for value in payload:
            _collect_allowed_numbers(value, general, percent, key_is_percent=key_is_percent)
        return


def allowed_numbers_from_payload(payload: dict[str, Any]) -> tuple[set[float], set[float]]:
    """Return `(general, percent)`. `general` is every number traceable to
    the payload (every field, recursively -- unchanged from before). `percent`
    is the subset that are themselves percentages: a numeric value under a
    key whose name contains "pct"/"percent" (e.g. `p_delay_15_pct`), or any
    number found inside a payload *string* immediately next to a literal "%"
    (e.g. the weather summary's "42% at or above 40 dBZ" radar-coverage
    figure). A "percent"-tagged number in the LLM's text is checked only
    against this `percent` set (see `_matches_any` / `check_explanation`).
    """

    general: set[float] = set()
    percent: set[float] = set()
    _collect_allowed_numbers(payload, general, percent, key_is_percent=False)
    # A factor that is itself a delay in minutes (e.g. "Previous leg departure
    # delay (minutes) (value -6.0)") may be written as its magnitude with a
    # direction word ("6.0 minutes early"); `_binding_violations` checks that the
    # direction matches the sign.
    for reason in payload.get("top_reasons") or []:
        match = _DELAY_REASON_VALUE_RE.search(str(reason))
        if match:
            try:
                general.add(abs(float(match.group(1))))
            except ValueError:
                pass
    return general, percent


def _matches_any(value: float, allowed: set[float]) -> bool:
    for candidate in allowed:
        if abs(value - candidate) <= _NUMBER_TOLERANCE:
            return True
    return False


def count_sentences(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    parts = [part for part in _SENTENCE_SPLIT.split(stripped) if part.strip()]
    return len(parts)


def semantic_violations(text: str) -> list[str]:
    """Catch phrasing that a plain number-in-payload check would miss (see
    the comment above `_NEGATIVE_EARLY_RE` / `_ARRIVE_RE`). Returns a list of
    short human-readable reasons, empty if none found.
    """

    violations: list[str] = []
    normalized = _normalize_dashes(text)
    if _NEGATIVE_EARLY_RE.search(normalized):
        violations.append("a negative number is written directly next to 'early' (double negative)")
    if _ARRIVE_RE.search(text):
        violations.append("mentions arrival wording, but this model only predicts departure delay")
    return violations



def _feature_labels(node: Any) -> list[str]:
    """Every 'label' string in the payload (the module's own feature names)."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "label" and isinstance(value, str) and value.strip():
                found.append(value)
            else:
                found.extend(_feature_labels(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_feature_labels(item))
    return found


def _without_feature_labels(text: str, payload: dict[str, Any]) -> str:
    """Remove the payload's own feature labels before the arrival-wording check,
    so a factor named e.g. 'Previous leg arrival delay (minutes)' is not
    mistaken for the explanation talking about this flight's arrival."""
    for label in sorted(_feature_labels(payload), key=len, reverse=True):
        text = re.sub(re.escape(label), " ", text, flags=re.IGNORECASE)
    return text

_DELAY_REASON_VALUE_RE = re.compile(
    r"delay[^()]*\(minutes\)\s*\(value\s*(-?\d+(?:\.\d+)?)\)", re.IGNORECASE)


def _direction_pairs(payload: dict[str, Any]) -> list[tuple[float, str]]:
    """(abs minutes, 'late'|'early') for each predicted delay, derived from the signed values."""
    pairs = []
    signed = payload.get("departure_delay_min", payload.get("predicted_delay_min"))
    next_leg = payload.get("next_leg") or {}
    values = [signed, next_leg.get("predicted_delay_min")]
    # A factor that is itself a delay in minutes (e.g. "Previous leg departure delay
    # (minutes) (value -6.0)") may also be described as "6.0 minutes early/late".
    for reason in payload.get("top_reasons") or []:
        match = _DELAY_REASON_VALUE_RE.search(str(reason))
        if match:
            try:
                values.append(float(match.group(1)))
            except ValueError:
                pass
    for value in values:
        magnitude, direction = _direction_and_abs(value)
        if direction in ("late", "early"):
            pairs.append((magnitude, direction))
    return pairs


def _binding_violations(text: str, payload: dict[str, Any]) -> list[str]:
    """'N minutes late/early' must be one of the predicted delays WITH its own direction."""
    normalized = _normalize_dashes(text)
    pairs = _direction_pairs(payload)
    out = []
    for match in _MINUTES_DIRECTION_RE.finditer(normalized):
        value = float(match.group(1))
        word = match.group(2).lower()
        direction = "late" if word in ("late", "behind") else "early"
        if not any(abs(value - v) <= _NUMBER_TOLERANCE and direction == d for v, d in pairs):
            out.append(f"'{match.group(0)}' is not a predicted delay with that direction")
    if _NUMBER_WORD_RE.search(normalized):
        out.append("a number is written in words, so it cannot be checked")
    return out


def check_explanation(text: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Verify every number in `text` is traceable to `payload`, that the
    text is 2-4 sentences, and that it has none of the confusing phrasing
    `semantic_violations` checks for. Returns {"passed", "numbers_in_text",
    "unmatched", "sentence_count", "semantic_violations"}.
    """

    general_allowed, percent_allowed = allowed_numbers_from_payload(payload)
    tagged_numbers = _extract_tagged_numbers(text)
    numbers_in_text = [value for value, _tag in tagged_numbers]
    unmatched = []
    for value, tag in tagged_numbers:
        if tag == "delay15_def":
            continue
        if tag == "percent":
            if not _matches_any(value, percent_allowed):
                unmatched.append(value)
        elif not _matches_any(value, general_allowed):
            unmatched.append(value)
    sentence_count = count_sentences(text)
    violations = semantic_violations(_without_feature_labels(text, payload)) + _binding_violations(text, payload)
    passed = (not unmatched) and 2 <= sentence_count <= 4 and not violations
    return {
        "passed": passed,
        "numbers_in_text": numbers_in_text,
        "unmatched": unmatched,
        "sentence_count": sentence_count,
        "semantic_violations": violations,
    }


# ---------------------------------------------------------------------------
# Payload construction (production prediction -> structured JSON for the LLM)
# ---------------------------------------------------------------------------


def build_payload(detail: dict[str, Any]) -> dict[str, Any]:
    """Build the structured JSON handed to the LLM from a flight-detail dict
    shaped like `schemas.FlightDetailResponse` (plain dicts, as produced by
    `service.Objective3Service.get_flight_detail`). Every number here is
    pre-rounded to the precision we want echoed back.
    """

    flight = detail["flight"]
    production = detail["prediction"]["production"]
    alert = detail["alert"]

    delay_min = production.get("delay_min")
    p_late15 = production.get("p_late15")
    next_delay_min = production.get("next_delay_min")

    delay_abs, delay_direction = _direction_and_abs(delay_min)
    payload: dict[str, Any] = {
        "flight": f"{flight['airline']}{flight['flight_number']} {flight['origin']}-{flight['dest']}",
        "alert_tier": alert,
        # Signed value kept for anyone who wants it verbatim, plus the
        # unsigned magnitude + direction word the prompt asks the LLM to
        # prefer (see `_direction_and_abs`'s docstring for the rounding
        # rule, e.g. -0.2 -> abs 0.2, direction "early").
        "departure_delay_min": round(delay_min, 1) if delay_min is not None else None,
        "departure_delay_abs_min": delay_abs,
        "departure_direction": delay_direction,
        "p_delay_15_pct": round(p_late15 * 100) if p_late15 is not None else None,
    }
    # Back-compat aliases (same values, old names): kept so anything that
    # still reads `predicted_delay_min` from a cached/logged payload keeps
    # working; the new fields above are what the prompt now points at.
    payload["predicted_delay_min"] = payload["departure_delay_min"]

    next_leg = detail.get("next_leg")
    if next_leg is not None:
        next_pred = next_leg.get("pred_delay_min")
        next_abs, next_direction = _direction_and_abs(next_pred)
        dest = next_leg.get("dest")
        origin = next_leg.get("origin") or "?"
        # Omit the destination entirely (never print "MCO-?") when the next
        # leg's own destination could not be determined.
        route = f"{origin}-{dest}" if dest else origin
        payload["next_leg"] = {
            "route": route,
            "predicted_delay_min": round(next_pred, 1) if next_pred is not None else None,
            "predicted_delay_abs_min": next_abs,
            "predicted_delay_direction": next_direction,
        }
    elif next_delay_min is not None:
        next_abs, next_direction = _direction_and_abs(next_delay_min)
        payload["next_leg"] = {
            "route": flight["dest"],
            "predicted_delay_min": round(next_delay_min, 1),
            "predicted_delay_abs_min": next_abs,
            "predicted_delay_direction": next_direction,
        }
    else:
        payload["next_leg"] = None

    reasons = []
    for reason in detail.get("top_reasons") or []:
        value = reason.get("value")
        contribution = reason.get("contribution_min")
        value_text = f"{value:.1f}" if isinstance(value, float) else str(value)
        reasons.append(
            f"{reason['label']} (value {value_text}) {reason['direction']} the prediction by "
            f"{abs(contribution):.1f} minutes"
        )
    payload["top_reasons"] = reasons

    weather = detail.get("weather") or {}
    payload["weather_summary"] = _weather_summary_text(weather)

    # Explicit, "pct"-named fields for the radar >=40 dBZ coverage share, in addition to
    # the number embedded in `weather_summary`'s text (see `_weather_field_sentence`).
    # `share_ge40` is ALREADY a percent 0-100 in the bundle (research source:
    # `src/transform/crop_radar.py::share_at_least` -- "% of the crop's pixels";
    # `src/transform/schemas.py`'s `number(0, 100)` range check) -- it must never be
    # multiplied by 100 again (that was the live bug: 1.302 -> "130%"). Giving it its own
    # "pct" key (rather than relying only on the adjacent "%" in the summary sentence)
    # means `allowed_numbers_from_payload` always recognizes it as a *percent* number
    # (see that function's docstring: a numeric value under a "pct"/"percent"-named key),
    # so a wrongly-scaled figure like "130%" is reliably rejected by `check_explanation`
    # even if the summary sentence's own wording ever changes.
    for side_key, side_name in (("origin", "origin"), ("dest", "dest")):
        side = weather.get(side_key) or {}
        share40 = (side.get("radar") or {}).get("share_ge40", {}).get("value")
        if isinstance(share40, (int, float)):
            payload[f"weather_{side_name}_radar_ge40_pct"] = round(float(share40), 1)

    return payload


def _weather_field_sentence(side_name: str, side: dict[str, Any]) -> str:
    bits: list[str] = []
    metar = side.get("metar", {})
    taf = side.get("taf", {})
    radar = side.get("radar", {})

    wind = metar.get("wind_kt", {}).get("value")
    gust = metar.get("gust_kt", {}).get("value")
    vis = metar.get("vis_sm", {}).get("value")
    ceiling = metar.get("ceiling_ft", {}).get("value")
    ts = metar.get("ts_weather", {}).get("value")
    n_frames = radar.get("n_frames", {}).get("value")
    share40 = radar.get("share_ge40", {}).get("value")

    if wind is not None:
        gust_text = f", gusting {gust:.0f} kt" if isinstance(gust, (int, float)) else ""
        bits.append(f"wind {wind:.0f} kt{gust_text}")
    if vis is not None:
        bits.append(f"visibility {vis:.1f} sm")
    if ceiling is not None:
        bits.append(f"ceiling {ceiling:.0f} ft")
    if ts:
        bits.append("thunderstorm reported")
    if isinstance(n_frames, (int, float)):
        if n_frames == 0:
            bits.append("no usable radar frames")
        elif isinstance(share40, (int, float)) and share40 > 0:
            # `share40` is already a percent 0-100 (see `build_payload`'s comment on the
            # "pct"-named fields) -- do NOT multiply by 100 again. Bug fix: this used to
            # write `share40 * 100`, e.g. turning a real 1.302% coverage into a nonsensical
            # "130% at or above 40 dBZ" for flight 2026-08-14|OO|5336|ORD|CRW|0700.
            bits.append(f"radar echo coverage {share40:.1f}% at or above 40 dBZ")

    if not bits:
        return f"{side_name} weather data is unavailable"
    return f"{side_name} weather: " + ", ".join(bits)


def _weather_summary_text(weather: dict[str, Any]) -> str:
    origin = weather.get("origin") or {}
    dest = weather.get("dest") or {}
    origin_sentence = _weather_field_sentence("Origin", origin)
    dest_sentence = _weather_field_sentence("destination", dest)
    return f"{origin_sentence}; {dest_sentence}."


# ---------------------------------------------------------------------------
# Deterministic template fallback (must itself pass check_explanation)
# ---------------------------------------------------------------------------


def _early_late_phrase(abs_value: float | None, direction: str | None) -> str | None:
    """'0.2 minutes early' / '6.0 minutes late' / 'about on time' -- the same
    wording the system prompt asks the LLM to prefer (see its docstring)."""

    if direction is None or abs_value is None:
        return None
    if direction == "on time":
        return "about on time"
    return f"{abs_value:.1f} minutes {direction}"


def template_explanation(payload: dict[str, Any]) -> str:
    sentences: list[str] = []

    flight = payload["flight"]
    delay = payload.get("departure_delay_min")
    delay_abs = payload.get("departure_delay_abs_min")
    delay_direction = payload.get("departure_direction")
    pct = payload.get("p_delay_15_pct")
    tier = payload.get("alert_tier")
    article = "an" if str(tier)[:1].lower() in "aeiou" else "a"
    delay_phrase = _early_late_phrase(delay_abs, delay_direction)
    if delay is not None and pct is not None and delay_phrase is not None:
        sentences.append(
            f"Flight {flight} is predicted to depart {delay_phrase}, with a "
            f"{pct:.0f}% chance of being delayed 15 minutes or more, {article} {tier} alert."
        )
    else:
        sentences.append(f"Flight {flight} is {article} {tier} alert.")

    reasons = payload.get("top_reasons") or []
    if reasons:
        sentences.append("The main contributing factors are: " + "; ".join(reasons) + ".")

    next_leg = payload.get("next_leg")
    next_leg_phrase = _early_late_phrase(
        next_leg.get("predicted_delay_abs_min") if next_leg else None,
        next_leg.get("predicted_delay_direction") if next_leg else None,
    )
    if next_leg and next_leg_phrase is not None and len(sentences) < 3:
        sentences.append(
            f"The next leg ({next_leg['route']}) is predicted to depart {next_leg_phrase}."
        )

    weather_summary = payload.get("weather_summary")
    if weather_summary and len(sentences) < 4:
        sentences.append(weather_summary)

    if len(sentences) < 2:
        sentences.append("No further contributing detail is available for this flight.")

    return " ".join(sentences[:4])


# ---------------------------------------------------------------------------
# Groq call (lazy client, short timeout, one retry)
# ---------------------------------------------------------------------------


_client_lock = threading.Lock()
_client = None
_client_key: str | None = None


def _get_client(api_key: str):
    global _client, _client_key
    with _client_lock:
        if _client is None or _client_key != api_key:
            from groq import Groq

            _client = Groq(api_key=api_key, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
            _client_key = api_key
        return _client


def _call_groq(payload: dict[str, Any], api_key: str, model: str) -> str:
    client = _get_client(api_key)
    user_content = (
        "Explain this flight's prediction in 2-4 plain sentences, using only the "
        "numbers given below exactly as written. The prediction is a DEPARTURE delay, never "
        "an arrival. For example, if the JSON says \"departure_delay_abs_min\": 0.2 and "
        "\"departure_direction\": \"early\", write \"0.2 minutes early\" -- never \"-0.2 "
        "minutes early\" (do not combine a minus sign with the word 'early'). If "
        "\"departure_direction\" is \"on time\", say \"about on time\" rather than \"0.0 "
        "minutes\". The same rule applies to \"next_leg\" (a propagation estimate for the "
        "aircraft's next departure, not an arrival). JSON:\n" + _dumps(payload)
    )
    extra_kwargs: dict[str, Any] = {}
    if "gpt-oss" in model:
        # `openai/gpt-oss-*` (and other reasoning-capable Groq models) spend
        # completion tokens on hidden reasoning before any visible content;
        # at the default effort this reliably exhausts the token budget on
        # a prompt this size and returns an empty message
        # (finish_reason="length"). A low effort leaves room for the actual
        # 2-4 sentence answer. Only passed for models known to use it, since
        # an unknown model may reject an unsupported parameter outright.
        extra_kwargs["reasoning_effort"] = "low"

    last_error: Exception | None = None
    for _attempt in range(config.LLM_MAX_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                # Low temperature: this is a constrained "rephrase this JSON
                # faithfully" task, not creative writing, so determinism is
                # worth more than variety (matches the pattern in
                # backend/services/objective2/groq_extraction.py).
                temperature=0.1,
                max_completion_tokens=500,
                **extra_kwargs,
            )
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text
            last_error = RuntimeError("Groq returned an empty completion.")
        except Exception as exc:  # noqa: BLE001 - any transport/API error triggers fallback
            last_error = exc
    assert last_error is not None
    raise last_error


def _dumps(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# In-memory cache: (flight_key, model_label, prompt_version) -> response dict
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cache: dict[tuple[str, str, str], dict[str, Any]] = {}


def _cache_get(key: tuple[str, str, str]) -> dict[str, Any] | None:
    with _cache_lock:
        cached = _cache.get(key)
        return dict(cached) if cached is not None else None


def _cache_set(key: tuple[str, str, str], value: dict[str, Any]) -> None:
    with _cache_lock:
        _cache[key] = dict(value)


def clear_cache() -> None:
    """Test helper: drop every cached explanation."""

    with _cache_lock:
        _cache.clear()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_explanation(flight_key: str, detail: dict[str, Any], force_template: bool = False) -> dict[str, Any]:
    """Return a dict shaped like `schemas.ExplainResponse` (as a plain dict)."""

    payload = build_payload(detail)
    model = config.groq_model()
    api_key = config.groq_api_key()

    if force_template:
        key = (flight_key, "template-forced", PROMPT_VERSION)
        cached = _cache_get(key)
        if cached is not None:
            result = dict(cached)
            result["cached"] = True
            return result
        text = template_explanation(payload)
        check = check_explanation(text, payload)
        result = {
            "flight_key": flight_key,
            "text": text,
            "source": "template",
            "model": None,
            "check": check,
            "cached": False,
            "fallback_reason": "forced",
        }
        _cache_set(key, result)
        return result

    if not api_key:
        return _template_fallback(flight_key, payload, "no_api_key")

    cache_key = (flight_key, model, PROMPT_VERSION)
    cached = _cache_get(cache_key)
    if cached is not None:
        result = dict(cached)
        result["cached"] = True
        return result

    try:
        text = _call_groq(payload, api_key, model)
    except Exception:  # noqa: BLE001 - Groq transport/API error -> fallback
        return _template_fallback(flight_key, payload, "llm_error")

    check = check_explanation(text, payload)
    if not check["passed"]:
        return _template_fallback(flight_key, payload, "number_check_failed")

    result = {
        "flight_key": flight_key,
        "text": text,
        "source": "llm",
        "model": model,
        "check": check,
        "cached": False,
        "fallback_reason": None,
    }
    _cache_set(cache_key, result)
    return result


def _template_fallback(flight_key: str, payload: dict[str, Any], reason: str) -> dict[str, Any]:
    key = (flight_key, "template-fallback", PROMPT_VERSION)
    cached = _cache_get(key)
    if cached is not None:
        result = dict(cached)
        result["cached"] = True
        result["fallback_reason"] = reason
        return result
    text = template_explanation(payload)
    check = check_explanation(text, payload)
    result = {
        "flight_key": flight_key,
        "text": text,
        "source": "template",
        "model": None,
        "check": check,
        "cached": False,
        "fallback_reason": reason,
    }
    _cache_set(key, result)
    return result
