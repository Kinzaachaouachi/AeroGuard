# Objective 3 replay data — data dictionary

This folder is a small, read-only "replay bundle" exported once from the owner's research repo
and frozen research artifacts (`C:\data\flight-delay`), by
`backend/services/objective3/tools/export_bundle.py`. Every number in it is a real value copied
or recomputed from those source files — nothing here is a placeholder or a mock. See
`backend/services/objective3/tools/INVENTORY.md` for how the sources were inventoried and
verified, and `assets/models/objective3/` for the frozen thresholds and hash manifests.

## The 3 replay days

Chosen automatically by `export_bundle.py` from the real per-day statistics of the test months
(2026-03 .. 2026-08; the frozen test window is 2026-03 .. 2026-10 but only these months are
built in Gold at export time). The exact dates and their data-backed justification are recorded
in `day_selection.json`. As exported:

| day_type | date | why |
|---|---|---|
| `summer_storm` | 2026-08-14 | summer day with the highest origin-storm-day share among test months |
| `radar_outage` | 2026-04-02 | inside the documented April 2026 radar gap (IEM server missing 19 hourly national radar images, 2026-04-01 20:00 → 04-02 14:00 UTC) |
| `ordinary` | 2026-06-10 | late(>=15min) rate closest to the test-period median |

Read `day_selection.json.justification` for the exact numbers (shares, rates, flight counts)
behind each pick.

## Scope

All flights departing from the 10 hub airports (ATL, ORD, DFW, DEN, LAX, JFK, CLT, LAS, PHX,
SEA) on the 3 chosen dates, with `label_ok = true` in the owner's Gold table (the row passed
every data-quality check the owner's pipeline applies before a flight is used for training or
scoring). `id_flight_key` format: `FlightDate|Airline|FlightNumber|Origin|Dest|CRSDepTime`
(CRSDepTime = scheduled local departure time, HHMM, from `sql/silver/flights.sql`).

## Files

### `flights.csv` — one row per bundled flight
Core identifiers, schedule, labels (actual outcome) and every model's prediction.

| Column | Meaning | Unit |
|---|---|---|
| `id_flight_key` | unique flight identifier (see format above) | text |
| `id_date` | flight date | date |
| `id_airline`, `id_flight_number` | marketing airline code, flight number | text |
| `id_origin`, `id_dest` | origin/destination airport (IATA) | text |
| `id_tail` | aircraft tail number (nullable) | text |
| `id_sched_dep_utc`, `id_sched_arr_utc` | scheduled departure/arrival | UTC timestamp |
| `id_t_pred` | prediction moment = scheduled departure − 2h | UTC timestamp |
| `id_split` | owner's time split (`test` for every bundled row) | text |
| `id_prev_flight_key` | the tail's previous leg's flight_key (nullable) | text |
| `day_type` | `summer_storm` / `radar_outage` / `ordinary` | text |
| `y_dep_delay` | **actual** departure delay | minutes (negative = early) |
| `y_dep_del15` | **actual** delay ≥ 15 min | 0/1 |
| `y_next_dep_delay`, `y_next_dep_del15`, `next_label_ok` | **actual** outcome of the tail's next leg, and whether that label is usable | minutes / 0-1 / bool |
| `label_ok`, `aux_next_flight_key` | row passed quality checks; the tail's next flight_key | bool / text |
| `aux_origin_storm_day` | origin airport had a METAR thunderstorm that day | bool |
| `aux_event_day` | known event-day tag (e.g. IT outage), analysis only | text/null |
| `aux_cancelled`, `aux_diverted` | actual disposition | bool |
| `aux_o_radar_status_lag0`, `aux_d_radar_status_lag0` | status of the newest origin/destination radar frame (`ok` / `missing on server` / `published after T_pred` / `outside radar`) | text |
| `x_crs_elapsed_min`, `x_distance` | scheduled block time, great-circle distance | minutes / miles |
| `x_dep_hour_local` | scheduled local departure hour | 0-23 |
| `x_has_prev`, `x_buffer_min` | has a previous leg; scheduled ground time before this leg | bool / minutes |
| `x_prev_status`, `x_prev_dep_delay`, `x_prev_arr_delay` | previous leg's status at T_pred, and its delays (known at T_pred) | text / minutes |
| `x_chain_leg_number`, `x_chain_hours` | position in the aircraft's current chain; hours since the chain started | integer / hours |
| `pred_xgb_delay`, `pred_xgb_late15` | **XGBoost-only** prediction (main_2024_2025, not production) | minutes / probability |
| `pred_next_xgb` | XGBoost-only next-leg prediction | minutes |
| `pred_fusion_delay`, `pred_fusion_late15`, `pred_fusion_next_delay` | **fusion-only** prediction (p4_cross_attention_s2026_v2, not production) | minutes / probability / minutes |
| `pred_production_delay`, `pred_production_late15`, `pred_production_next_delay` | **production** prediction = equal-weight average of XGBoost and the fusion (weights 0.5/0.5, p4_average_xgb_cross_attention_s2026_v2) | minutes / probability / minutes |
| `alert_tier_production` | green/orange/red tier of `pred_production_late15` against the frozen thresholds (see `assets/models/objective3/thresholds.json`) | text |

### `xgboost_features.csv` — XGBoost input feature matrix, model order
One row per bundled flight, columns in the exact order the frozen XGBoost **delay** and
**next_delay** models expect (`main_2024_2025/inputs.json: features_per_model.delay`, 82
columns after `id_flight_key`). The **late15** model uses the same 81 columns minus `x_dest`
(see `xgboost_feature_order.json`). Categorical columns (`x_airline`, `x_origin`, `x_dest`,
`x_prev_status`, `x_o_taf_kind`, `x_d_taf_kind`) are written as their training-level **text**
values here (not integer codes) for readability; `xgboost_feature_order.json.categories` has
the exact training-level lists and order the frozen model was fit with (needed to reproduce the
model's own integer encoding exactly — confirmed byte-for-byte at export time, see
`INVENTORY.md`). Floats are rounded to 4 decimals for size; this changes predictions by at most
~0.01 (checked in `verify_export.py`).

### `xgboost_feature_order.json`
`delay_and_next_delay` / `late15`: the exact ordered feature lists. `categories`: training-level
lists per categorical column (sorted, missing excluded — exactly `data.fit_categories` from the
research code, copied from the saved `inputs.json`, never re-derived). `note`: how to get the
late15 matrix from `xgboost_features.csv`.

### `xgboost_contribs.json` — XGBoost "top reasons" (pred_contribs)
`{flight_key: {"delay_min": [...], "late15": [...]}}`. Each of `delay_min` / `late15` is the
top-3 (by absolute value) SHAP-style additive feature contributions from
`Booster.predict(..., pred_contribs=True)` on the frozen `delay.ubj` / `late15.ubj` models,
computed at export time from `xgboost_features.csv`. `delay_min` contributions sum (plus every
other feature's contribution + bias) to `pred_xgb_delay` in minutes; `late15` contributions sum
to the **logit** of `pred_xgb_late15` (apply `sigmoid` to compare to the probability). Export
time faithfulness check (recomputed margin vs the owner's saved `pred_xgb_delay` /
`pred_xgb_late15` over all bundled flights): see `INVENTORY.md` for the measured max difference.
Each entry: `{"feature": <column name or "bias">, "contrib": <float, 4 decimals>}`.

### `weather_readable.csv` — decoded weather fields for explanations
One row per bundled flight: the parsed METAR/TAF/radar numbers (origin `x_o_*`, destination
`x_d_*`) in human-readable units (wind/gust in knots, visibility in statute miles, ceiling in
feet, radar echo shares (`*_radar_share_ge20`/`*_radar_share_ge40`) and trend
(`*_radar_trend_ge40`) as **percent 0-100** (research source:
`src/transform/crop_radar.py::share_at_least`, "% of the crop's pixels"; schema range checks
`number(0, 100)` / `(-100, 100)` -- NOT a 0-1 fraction; e.g. `x_o_radar_share_ge40 = 1.302`
means 1.302%, not 130.2%), `*_radar_max_dbz_near` in dBZ with a sentinel of exactly `-35.0`
meaning "no echo at all" (`crop_radar.py::NO_ECHO_DBZ`), `x_o_radar_n_frames`/
`x_d_radar_n_frames` = usable radar frames out of 3 expected), plus the raw per-frame radar
status flags
(`aux_*_radar_status_lag0/1/2`) that show exactly which frames were missing/late/outside the
composite — this is the evidence behind the `radar_outage` day pick. `x_o_taf_kind` /
`x_d_taf_kind` are the TAF product kind (routine / amendment / correction / delayed).
`x_*_metar_ts_weather` / `_ts_remarks` are 0/1 thunderstorm-mention flags (body / remarks).

### `chains.json` — aircraft rotation (earlier legs in the current chain)
`{flight_key: [ordered leg dicts, oldest first]}`, copied from the owner's own
`phase3/test_months/units/rotation_legs_parts/rotation_legs_<month>.parquet` cache (the exact
per-flight chain history the fusion model's rotation GRU reads — not recomputed). Each leg:
`seq_pos` (0 = oldest), `leg_flight_key`, `leg_status` (`arrived` / `in the air` / `late, still
on the ground` / `no previous leg` / `broken link`), `origin`, `dest`, `dep_delay_min`,
`arr_delay_min` (known at this flight's T_pred only), `known_min_delay`, `ground_after_min`
(scheduled ground time before the next leg), `sched_duration_min`, `hours_before_t_pred`. A
flight absent from this file has no earlier leg in its current chain (`x_has_prev = false` or
a broken link) — consistent with `flights.csv.x_has_prev`. The bundled flight's own next leg is
in `flights.csv` (`aux_next_flight_key`, `y_next_dep_delay`, `pred_*_next_delay`) — chains.json
holds the *earlier* legs only, matching what the fusion model actually consumes.

### `day_selection.json`
The 3 chosen dates and a one-paragraph, numbers-backed justification for each (see table above).

## Embeddings fusion needs but this bundle does NOT include

The fusion model needs frozen text (MiniLM, 384-dim) and radar (ResNet18, 512-dim) embeddings
per flight, keyed by **unit**, not by flight: text by SHA-1 of the decoded METAR/TAF sentence
(`phase3/cache/text/minilm/<metar|taf>_decoded.parquet`, columns `text_sha`, `emb`), radar by
crop key (`phase3/test_months/cache/radar/resnet18/part_<month>.parquet`, columns `unit_key`,
`emb`; the crop keys for a flight are `id_o_crop_key_lag0/1/2` and `id_d_crop_key_lag0/1/2` in
Gold). These caches are multi-GB per encoder and keyed by content, not by the ~19,000 bundled
flights, so copying the needed rows would not shrink meaningfully below the full cache and was
left out of this bundle to stay under the size target. **Level B / real-time inference should
read these caches directly** (by crop key / text_sha) rather than duplicate them here; this is
recorded as an obstacle in `INVENTORY.md`.
