# Objective 3 backend — multimodal flight delay & propagation prediction

Serves the Level-A "replay bundle" exported from the owner's research work (see
`tools/INVENTORY.md` and `data/objective3/README.md`) behind the API in
`API_CONTRACT.md`. If `backend/services/objective3/inference/` is present and
reports itself available (Level B, owned by a separate module), `/status` and
every flight-detail response report `"level": "B"`; this module never
implements or imports inference logic beyond that defensive status check.

## Module layout

- `config.py` — all paths (resolved from `Path(__file__)`, never the CWD),
  the hub-airport set, and the Groq env var readers. Loads the project root
  `.env` once (`load_dotenv(ROOT / ".env", override=False)`), the same way
  `backend/services/objective2/service.py` does.
- `schemas.py` — pydantic v2 request/response models, one per
  `API_CONTRACT.md` shape.
- `service.py` — `Objective3Service`: lazy, thread-safe (double-checked
  locking) bundle loading, tiering, and every read used by the router.
  Nothing is deserialized at import time or construction time; the bundle is
  read on the first request that needs flight data (`ensure_loaded()`).
  `xgboost_features.csv` (needed only for `top_reasons` feature *values*) is
  indexed separately and even more lazily, on the first flight-detail
  request that needs it.
- `explain.py` — Step 3, the LLM explanation layer (see below).
- `router.py` — `APIRouter(prefix="/api/objective3", tags=["objective3"])`
  with the 6 endpoints in `API_CONTRACT.md`, plus
  `get_objective3_service(request)`: prefers
  `request.app.state.objective3_service` (so `backend/main.py` can construct
  one in its own lifespan, matching Objective 2's pattern) and otherwise
  falls back to a lazily-created, thread-safe module-level singleton.
- `tools/` — read-only export/verification scripts against the research repo
  and `C:\data\flight-delay` (Steps 0-1; not used at API runtime).

## Registering the router

Not done by this module (per the brief's hard rules, `backend/main.py` is out
of scope here — it is wired in during the integration pass once Level B
lands). To register:

```python
from backend.services.objective3.router import router as objective3_router
app.include_router(objective3_router)
```

`get_objective3_service` already works with no change to `main.py`'s
lifespan; if `main.py` later wants to construct the service eagerly (e.g. to
pre-warm the bundle), set `application.state.objective3_service =
Objective3Service()` in `lifespan()` — the dependency picks it up
automatically, same as `request.app.state.investigation_service` for
Objective 2.

## Endpoints

See `API_CONTRACT.md` for exact shapes. Summary:

| Method & path | Notes |
|---|---|
| `GET /api/objective3/status` | Stats asset files only; never deserializes the bundle. Reports `level` A/B, `inference.*`, `llm.configured`/`model` (never the key itself). |
| `GET /api/objective3/days` | The 3 replay days with their real per-day stats. |
| `GET /api/objective3/airports?date=` | Per-hub-airport flight/tier counts; `date` optional. |
| `GET /api/objective3/flights?airport=&date=` | Sorted flight list for one hub airport on one replay day. |
| `GET /api/objective3/flights/{flight_key}` | Full detail: prediction triple (production/xgboost/fusion), actual outcome, next leg, rotation chain, decoded weather, top XGBoost reasons. |
| `POST /api/objective3/flights/{flight_key}/explain` | LLM (or deterministic template) explanation; see below. |

Validation: `date` must be `YYYY-MM-DD` (422 otherwise, 404 if not one of the
3 bundled days); `airport` must be `^[A-Z]{3}$` (422 otherwise, 404 if not a
bundled hub airport); `flight_key` must match
`YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM` (422 otherwise, 404 if not in
the bundle). Any missing bundle asset raises 503 with a clear detail message
instead of a stack trace.

### Alert tiering

`green: p < cheapest_cost`, `orange: cheapest_cost <= p < best_f1`,
`red: p >= best_f1`, from `assets/models/objective3/thresholds.json`, applied
to `pred_production_late15`. Recomputed at bundle-load time and cross-checked
against the exported `alert_tier_production` column (mismatches are logged
as a warning, not raised). **Known, documented artifact**: 4 of 18,937
bundled flights (`pred_production_late15` rounded to exactly `0.1503` in
`flights.csv`, 4-decimal export rounding) land one side of the orange cutoff
(`0.15030598640441895`) when recomputed from the rounded CSV value versus
the unrounded value the export script used to assign
`alert_tier_production`. `tests/objective3/test_bundle.py` documents and
bounds this (asserts the mismatch count is this exact small number, not
zero) rather than silently hiding it.

## Step 3 — LLM explanation (`explain.py`)

Per the research plan's "LLM layer rules" (`docs/project_plan.md` §13 in the
research repo): the LLM explains, it never predicts. `build_payload()` turns
a flight-detail dict into a small, fully structured JSON (route, production
prediction pre-rounded to the precision we want echoed — minutes to 1
decimal, probability as an integer percent — next leg, top-3 reasons as
plain-language strings with their numbers embedded, a decoded weather
summary sentence). The system prompt forbids inventing any number, date, or
fact, and requires 2-4 plain sentences.

`check_explanation(text, payload)` extracts every number-looking token from
the generated text (signs, decimals, thousands separators, `%`, "N-minute"
phrasing, clock times like `06:13`, and date-shaped tokens) and verifies each
one is traceable to a number already present in `payload` (recursively,
including numbers embedded in string fields), within a small rounding
tolerance; the literal `15` (the delay-definition threshold) is always
allowed. It also checks the sentence count is 2-4.

If `GROQ_API_KEY` is not configured, the Groq call errors or times out (20s,
1 retry), the generated text fails `check_explanation`, or the caller passes
`{"force_template": true}`, the response falls back to
`template_explanation(payload)` — a deterministic sentence built from the
same JSON, guaranteed (and tested) to itself pass `check_explanation`.
`fallback_reason` is one of `no_api_key` / `llm_error` /
`number_check_failed` / `forced` / `null`.

Explanations are cached in-memory per `(flight_key, model_label,
prompt_version)` under a lock; a cache hit sets `"cached": true` on the
response. The Groq client is created lazily on first real use; `GROQ_MODEL`
defaults to `openai/gpt-oss-20b` if unset, matching Objective 2.

### Bug fix + weather unit audit (radar coverage double-percent)

Found in live testing: flight `2026-08-14|OO|5336|ORD|CRW|0700` has
`x_o_radar_share_ge40 = 1.302` in `data/objective3/weather_readable.csv`. The
research source defines `share_ge20`/`share_ge40`/`share_ge50` as **already a
percent 0-100** ("% of the crop's pixels", `src/transform/crop_radar.py`'s
`share_at_least`, ~line 90; range-checked as `number(0, 100)` in
`src/transform/schemas.py`, lines 278-280/338-339) — the bundle's own max is
86.0 (origin `share_ge20`), far above 1.0, which itself proves these are not
a 0-1 fraction. But `service.py` labelled the unit `"fraction 0-1"` and
`explain.py::_weather_field_sentence` multiplied by 100 again
(`share40 * 100`), so both the LLM payload and the deterministic template
said "radar echo coverage 130% at or above 40 dBZ" for a real 1.302% reading.
`trend_ge40` (schema range `(-100, 100)`) is the same quantity's hour-over-hour
change, i.e. percentage points, not a "fraction change".

**Fix:** `service.py`'s `_WEATHER_UNITS`/`_WEATHER_SUFFIX_LABELS` now label
`share_ge20`/`share_ge40` as `"percent"` and `trend_ge40` as `"percentage
points"`; `explain.py` no longer multiplies `share40` by 100 and additionally
exposes the value under an explicit `"pct"`-named payload key
(`weather_{origin,dest}_radar_ge40_pct`) so `check_explanation`'s percent-aware
number matching recognizes it as a percent value regardless of the summary
sentence's exact wording — a wrongly-scaled `"130%"` is now rejected rather
than silently passing. `PROMPT_VERSION` bumped `v3` -> `v4` since the payload
shape changed, invalidating anything cached under the old, wrongly-scaled
text.

Every other weather field was audited against the research repo's own field
definitions at the same time:

| Field (suffix) | Source definition (file:line) | Unit before | Unit after | Changed? |
|---|---|---|---|---|
| `metar_age_min` | Gold column spec, `schemas.py:324` (`float?`, `(0, None)`) | minutes | minutes | no |
| `metar_wind_kt` / `taf_wind_kt` | `schemas.py:249,332` (METAR/TAF group `wind_kt`) | knots | knots | no |
| `metar_gust_kt` / `taf_gust_kt` / `taf_gust_max` | `schemas.py:250,332,337` | knots | knots | no |
| `metar_vis_sm` / `taf_vis_sm` / `taf_vis_min` | `schemas.py:251,333,336` | statute miles | statute miles | no |
| `metar_ceiling_ft` / `taf_ceiling_ft` / `taf_ceiling_min` | `schemas.py:253,333,336` | feet | feet | no |
| `metar_ts_weather` / `metar_ts_remarks` / `metar_precip` / `metar_is_special` / `metar_maintenance` / `metar_ok` | METAR Gold flags, `schemas.py:324-329` (`bool?`) | bool | bool | no |
| `taf_age_h` | `schemas.py:330` (`float?`, `(0, 24)`) | hours | hours | no |
| `taf_covered` | `schemas.py:330` (`bool`) | bool | bool | no |
| `taf_kind` | `schemas.py:331`, `TAF_KINDS` list (routine/amendment/correction/delayed/other) | text | text | no |
| `taf_ts` / `taf_ts_temp_only` / `taf_precip` | `schemas.py:334,337` (`bool?`) | bool | bool | no |
| `taf_ts_max_prob` | `schemas.py:335` (`float?`, discrete values `[0.0, 30.0, 40.0, 100.0]` — already percent-valued, not 0-1) | percent | percent | no |
| `radar_max_dbz_near` | `crop_radar.py::_max_dbz`/`crop_features` (~lines 78-99), `schemas.py:340` (`(-35, 75)`); sentinel `-35.0` = `NO_ECHO_DBZ`, "no echo at all" (`crop_radar.py:74`) | dBZ (sentinel shown as literal `-35 dBZ`) | dBZ, but the `-35.0` sentinel is now shown as the string `"no echo"` (unit cleared) | **yes** |
| `radar_share_ge20` / `radar_share_ge40` | `crop_radar.py::share_at_least` (~line 90, "% of the crop's pixels"), `schemas.py:278-279,338-339` (`number(0, 100)`) | `"fraction 0-1"` (wrong) | `"percent"` | **yes — the bug fix** |
| `radar_trend_ge40` | `schemas.py:341` (`(-100, 100)`) — hour-over-hour change of the percent quantity above | `"fraction change"` (wrong) | `"percentage points"` | **yes** |
| `radar_n_frames` | `schemas.py:341` (`(0, 3)`) | count (of 3 expected) | count (of 3 expected) | no |
| radar `status_lag0/1/2` | `RADAR_STATUSES` list, `schemas.py:315-316` | text | text | no |
| `x_chain_hours` (top_reasons) | Gold column spec, `schemas.py:367` (`float?`, `(0, None)`) — hours since the rotation chain started | hours | hours | no |
| `x_buffer_min` (top_reasons) | `schemas.py:363` (`float?`) — scheduled ground time before this leg | minutes | minutes | no |
| `p_delay_15_pct` (LLM payload) | derived from `pred_production_late15` (a 0-1 probability), `* 100` in `build_payload` | percent (already correct) | percent (unchanged) | no |

Also audited: `x_net_late_share` (a top-level XGBoost feature, Gold `schemas.py:368`,
`float?`, `(0, 1)`) is genuinely a 0-1 share and is correctly labelled "Share of ..."
with no numeric unit suffix (never displayed as a bare percent); the frontend
(`frontend/src/modules/objective3/workflow.js`'s `formatWeatherValue`/`weatherFieldRows`,
`Objective3Prediction.jsx`) renders whatever `{label, unit, value}` the backend sends
without its own unit math, so no frontend fix was needed beyond updating its test
fixtures to the corrected unit strings.

## Data & asset layout

- `data/objective3/` — `flights.csv`, `weather_readable.csv`, `chains.json`,
  `xgboost_contribs.json`, `xgboost_feature_order.json`,
  `xgboost_features.csv`, `day_selection.json`, `README.md` (full data
  dictionary). Read-only at runtime; never modified by this module.
- `assets/models/objective3/` — `thresholds.json`, `bundle_manifest.json`
  (SHA-256 + size per exported file), `manifest_hashes.json`. Hash-verified;
  never modified by this module.

## Environment variables

- `GROQ_API_KEY` — optional. Unset -> `/explain` always returns a template
  explanation with `fallback_reason: "no_api_key"`; never logged or returned.
- `GROQ_MODEL` — optional, defaults to `openai/gpt-oss-20b`.

No new Python dependency was needed: `python-dotenv` and `groq` are already
pinned in the repo root `requirements.txt`/`constraints.txt` and installed in
`.venv` (used already by Objective 2).

## Tests

`tests/objective3/` (pytest, no network, no API key required for the default
suite — see `tests/objective3/test_llm_live.py` for the one test that is
skipped unless `GROQ_API_KEY` is actually configured). Run:

```
.venv\Scripts\python -m pytest tests/objective3 -q
.venv\Scripts\python -m compileall -q backend/services/objective3 tests/objective3
```
