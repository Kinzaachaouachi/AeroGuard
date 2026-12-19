# Objective 3 API contract (prefix `/api/objective3`)

Shared by backend (router/schemas/service), Level-B inference and the frontend module.
All times are ISO-8601 strings (UTC, as exported). Numbers are plain JSON numbers; missing = `null`.
`flight_key` format: `YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM` (URL-encode it: `|` -> `%7C`).
Alert tiers from `assets/models/objective3/thresholds.json` on production P(delay>=15):
`green` < cheapest_cost <= `orange` < best_f1 <= `red`.

## GET /status
```json
{"module":"objective3","ready":true,"loaded":false,"level":"A|B",
 "assets":[{"name":"flights.csv","path":"data/objective3/flights.csv","present":true,"bytes":123}],
 "missing":[], "inference":{"available":false,"loaded":false,"verified":null,"detail":"..."},
 "llm":{"configured":true,"model":"openai/gpt-oss-20b"}, "production_run":"p4_average_..."}
```
Must NOT deserialize the CSV/JSON/models on each call (stat files only; report `loaded` from the
cached service state). Never return the API key.

## GET /days
`{"days":[{"date":"2026-08-14","kind":"summer_storm|radar_outage|ordinary","label":"Summer storm day","reason":"...","n_flights":6464,"late_rate":0.37}]}`
(`kind` is the bundle's own `day_type` value, exactly as exported in `flights.csv`/`day_selection.json` —
`summer_storm`, not the shorthand `storm` an earlier draft of this contract used.)

## GET /airports?date=YYYY-MM-DD   (date optional; 422 on bad format, 404 on unknown date)
`{"date":"...","airports":[{"code":"DEN","n_flights":812,"n_red":40,"n_orange":120,"n_green":652}]}`
(airport = hub origin `id_origin`).

## GET /flights?airport=XXX&date=YYYY-MM-DD   (both required; airport = 3 uppercase letters; 422 / 404)
```json
{"airport":"DEN","date":"2026-04-02","thresholds":{"orange":0.1503,"red":0.2951},
 "counts":{"green":1,"orange":2,"red":3},
 "flights":[{"flight_key":"...","airline":"F9","flight_number":"2746","origin":"DEN","dest":"TPA",
   "tail":"N652FR","sched_dep_utc":"...","sched_arr_utc":"...",
   "pred_delay_min":-1.52,"p_late15":0.2367,"pred_next_delay_min":-4.94,"alert":"orange",
   "actual_dep_delay_min":18.0,"actual_late15":true}]}
```
Sorted by `sched_dep_utc`.

## GET /flights/{flight_key}?recompute=false   (404 unknown key; 422 malformed key)
`recompute` (optional, default `false`): when `true` AND Level B is available
(`GET /status`'s `inference.available`), recompute the flight's prediction live through the
Level-B engine (`backend/services/objective3/inference`, lazy + thread-safe) and return it in
`inference.recomputed`. When Level B is unavailable, `recompute=true` is accepted but ignored
(no error) and `inference.recomputed` stays `null`. Any engine exception (missing assets, a
flight key the Level-B bundle doesn't index, a model-load error, ...) is caught and reported as
`inference.detail`; it never raises a 500.
```json
{"flight":{...same fields as list item...,"prev_flight_key":"...","day_type":"radar_outage"},
 "alert":"orange","thresholds":{"orange":...,"red":...},
 "prediction":{"production":{"delay_min":..,"p_late15":..,"next_delay_min":..},
               "xgboost":{...same 3 keys...},"fusion":{...same 3 keys...}},
 "actual":{"dep_delay_min":18.0,"late15":true,"next_dep_delay_min":-3.0,"next_late15":false,
           "cancelled":false,"diverted":false},
 "next_leg":{"flight_key":"...","origin":"TPA","dest":"PHL or null if not in_bundle and
             unparseable","airline":"F9 or null","flight_number":"2340 or null",
             "sched_dep_local_hhmm":"0720 or null","sched_dep_utc":"... or null",
             "pred_delay_min":-4.94,"actual_dep_delay_min":-3.0, "in_bundle":true},
 "chain":[{"seq_pos":1,"flight_key":"...","origin":"ORD","dest":"DEN","status":"arrived",
           "dep_delay_min":..,"arr_delay_min":..,"known_min_delay":..,"ground_after_min":..,
           "sched_duration_min":..,"hours_before_t_pred":..}],
 "weather":{"origin":{"metar":{...},"taf":{...},"radar":{"status":"...","n_frames":0,...}},
            "dest":{...}},
 "top_reasons":[{"feature":"x_prev_dep_delay","label":"Previous leg departure delay","value":-6.0,
                 "contribution_min":-3.32,"direction":"lowers|raises"}],
 "inference":{"level":"A|B","recomputed":null,"detail":null}}
```
`top_reasons`: top XGBoost pred_contribs (excluding `bias`) for the delay-minutes model; labels are
human-readable.  `inference.recomputed` (Level B only, and only when `recompute=true` was passed) =
`{"xgboost":{...3 keys...},"fusion":{...},"production":{...},"matches_frozen":true,"max_abs_diff":{...}}`.
`inference.detail` is `null` unless a recompute was attempted and failed, in which case it is a
short human-readable string and `recomputed` is `null`.

`next_leg.dest`/`airline`/`flight_number`/`sched_dep_local_hhmm`: when `in_bundle` is `true` these
come straight from the next leg's own bundle row; when it is `false` (the next leg is outside the
3 replay days) they are parsed instead from `next_leg.flight_key` itself (format
`YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM`, `HHMM` = the next leg's scheduled **local**
departure time per `data/objective3/README.md`) -- `sched_dep_utc` stays `null` in that case since
the UTC time cannot be derived from the key alone. `dest` is only `null` if the key itself fails
to parse (should not happen for a well-formed bundle key).

All timestamp fields (`sched_dep_utc`, `sched_arr_utc`, `next_leg.sched_dep_utc`) are normalized to
strict ISO-8601 (`T` separator, e.g. `"2026-04-02T06:13:00+00:00"`), matching the first line of
this contract -- the underlying CSV export uses a space separator (`"2026-04-02 06:13:00+00:00"`);
the service converts it before returning.

## POST /flights/{flight_key}/explain   body optional: `{"force_template": false}`
```json
{"flight_key":"...","text":"2-4 sentences","source":"llm|template","model":"openai/gpt-oss-20b|null",
 "check":{"passed":true,"numbers_in_text":[..],"unmatched":[],"semantic_violations":[]},"cached":false,
 "fallback_reason":null}
```
`fallback_reason` in {null,"no_api_key","llm_error","number_check_failed","forced"}.
Errors: `{"detail":"..."}` with 404/422/503 (503 when bundle assets are missing).

`check.semantic_violations`: phrasing-level failures beyond plain number matching -- a negative
number written directly next to "early" (e.g. "-0.2 minutes early", a confusing double negative:
the sign already means early), or any "arriv*" wording about the prediction (the model predicts
**departure** delay only; a next-leg delay is that same aircraft's next predicted *departure*
delay, i.e. propagation, never an arrival). Non-empty `semantic_violations` fails the check exactly
like a non-empty `unmatched` does, and triggers the same template fallback
(`fallback_reason: "number_check_failed"`).
