"""One real Groq API call, for manual/CI verification when a key is actually
configured. Skipped entirely otherwise -- the rest of the Objective 3 suite
never needs network access or an API key."""

from __future__ import annotations

import os
import sys

import pytest

from backend.services.objective3 import config, explain

_HAS_KEY = bool(config.groq_api_key())


def _safe_print(*parts: object) -> None:
    """`print()` that never crashes on a narrow-no-break-space or other
    non-cp1252 character a real Groq response can contain (Windows' default
    console encoding is cp1252, not UTF-8) -- for manual verification output
    only, never affects the test's pass/fail outcome."""

    text = " ".join(str(part) for part in parts)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, errors="backslashreplace").decode(encoding))


@pytest.mark.skipif(not _HAS_KEY, reason="GROQ_API_KEY is not configured; skipping the live LLM call.")
def test_live_explanation_for_a_sample_flight():
    from backend.services.objective3.service import Objective3Service

    service = Objective3Service()
    service.ensure_loaded()
    flight_key = next(iter(service.flights.index))
    detail = service.get_flight_detail(flight_key)

    result = explain.generate_explanation(flight_key, detail, force_template=False)

    # Whatever happens (a real LLM success, or a graceful fallback if the
    # live call itself errors/times out/fails its own number check), the
    # response must always be well-formed and pass the checker.
    assert result["source"] in {"llm", "template"}
    assert result["check"]["passed"] is True
    if result["source"] == "llm":
        assert result["model"] == config.groq_model()
        assert result["fallback_reason"] is None
    else:
        assert result["fallback_reason"] in {"llm_error", "number_check_failed"}

    _safe_print("\n--- Objective 3 live LLM explanation (manual verification) ---")
    _safe_print("flight_key:", flight_key)
    _safe_print("source:", result["source"], "fallback_reason:", result["fallback_reason"])
    _safe_print("text:", result["text"])
    _safe_print("check:", result["check"])
