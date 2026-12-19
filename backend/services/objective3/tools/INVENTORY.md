# Objective 3 — Step 0 inventory + notes for Steps 2-6

Read-only inventory of the research repo and `C:\data\flight-delay`, done for the Level A export
(`export_bundle.py`). Nothing in either read-only location was modified; no training or report
script was run there.

## 1. Research repo (read-only)

`C:\Users\abidi\Desktop\here we go\expr\multimodal-flight-delay-propagation`

Read: `README.md`, `docs/results.md` (1413 lines), `docs/project_plan.md` (1383 lines, §13
"Thresholds...", §23 referenced from config.yaml for the chain-break/availability-margin/radar
decisions), `config.yaml`, `src/models/production.py`, `fusion.py`, `tabular.py`, `rotation.py`,
`data.py`, `boosting.py`, `report.py` (MODEL_NAMES), plus `src/transform/schemas.py` (Gold
column spec), `sql/silver/flights.sql` (flight_key format).

Repo's own `.venv` (Python 3.12.10): pandas 3.0.6, pyarrow 25.0.1, xgboost 3.4.1, torch
2.14.1+cu130, numpy 2.5.4. Used **read-only** to run `export_bundle.py` (no `src/` package
imported, so nothing was written there, no `__pycache__` created: `PYTHONDONTWRITEBYTECODE=1`
was exported anyway as a precaution for the early exploratory `python -c` calls that did import
nothing from `src/`).

## 2. `C:\data\flight-delay` inventory

### Freeze manifest
`results/phase4_freeze.json` (≈280 KB, 4,596 lines) — the research repo's own frozen manifest.
Lists 81 models (4 Phase 2, 12 Phase 3, XGBoost+embeddings, the average, 63 v2 fusion runs),
each with its files + SHA-256, validation thresholds (`best_f1`, `cheapest_cost`, `ece`,
`precision`, `recall`, `f1`, `cost_per_1000`), settings, and a `production` flag (exactly one
true). Also: `fusion_rule` text + its SHA-256, `code_sha256` (every `src/**/*.py` + `sql/**/*.sql`
file), `encoders` (frozen weight file hashes: ResNet18, EfficientNet-B0, ConvNeXt-Tiny, MiniLM,
small CNN, radar scale.json).

### Production run (verified)
`production.run = "p4_average_xgb_cross_attention_s2026_v2"`, equal-weight average (0.5/0.5) of:
- **XGBoost**: `main_2024_2025` (`models/delay.ubj` 24,190,921 bytes, `models/late15.ubj`
  6,436,740 bytes, `models/next_delay.ubj` 22,232,292 bytes, plus `metrics.json`,
  `settings.json`, `inputs.json`) — SHA-256 verified against `phase4_freeze.json`: **match**.
- **Fusion**: `p4_cross_attention_s2026_v2` (`model.pt` 3,877,564 bytes, cross-attention
  architecture, seed 2026, modalities tabular+rotation+text+radar, `settings.json`,
  `inputs.json`, `metrics.json`) — SHA-256 verified: **match**.
- **Average itself**: `p4_average_xgb_cross_attention_s2026_v2/{metrics.json,settings.json}` —
  SHA-256 verified: **match**. (Its `files` entry in the freeze has no `inputs.json`; a sibling
  `inputs.json` exists on disk but is not part of the frozen file set, consistent with
  `model_entries()` in `production.py`.)

All SHA-256 checks above were re-run independently by `verify_export.py` (`check_phase4_freeze_
still_valid`), not just trusted from the manifest text.

### Frozen alert thresholds (production = the average)
```
best_f1       = 0.2951408848166466   (P(delay>=15min) that maximizes F1 on validation)
cheapest_cost = 0.1503059864044190   (P(delay>=15min) that minimizes cost on validation)
ece           = 0.0071577690263856
precision     = 0.5784235995297592   (at cheapest_cost)
recall        = 0.5935891141193800   (at cheapest_cost)
f1            = 0.5859082380797430   (at cheapest_cost)
cost_per_1000 = 94.80510909930828    (at cheapest_cost; cost_missed_delay=1.0, cost_false_alarm=0.2)
```
**Tier mapping used by this export** (the source freezes two thresholds, not three colors;
`project_plan.md` line 75 names a 3-color UI — green/orange/red — without giving exact cutoffs):
`green: score < cheapest_cost`, `orange: cheapest_cost <= score < best_f1`, `red: score >=
best_f1`. This choice is recorded in `assets/models/objective3/thresholds.json.semantics` so a
later step can change it without re-reading the source.

### Test-month predictions and Gold rows
- `results/main_2024_2025/test/{predictions,next_predictions}.parquet` (XGBoost-only test
  scores, 1,181,748 / 780,067 rows).
- `results/p4_cross_attention_s2026_v2/test/predictions.parquet` (fusion-only, 1,181,748 rows,
  includes `pred_next_delay`).
- `results/p4_average_xgb_cross_attention_s2026_v2/test/predictions.parquet` (production,
  1,181,748 rows).
- `gold/gold_2026_{03..08}.parquet` (test months actually built; the frozen test window is
  2026-03..2026-10 per `phase4_freeze.json` but 09/10 are not yet on disk — the export only uses
  03-08, where the 3 replay days all fall).
- `phase3/test_months/units/rotation_legs_parts/rotation_legs_2026_{03..09}.parquet` (per-flight
  earlier-leg chain history, used for `chains.json`).

### Text / radar embedding caches (not duplicated in the bundle — see below)
- `phase3/cache/text/minilm/{metar,taf}_{raw,decoded,raw_stripped}.parquet` — keyed by
  `text_sha` (SHA-1 of the text), 384-dim MiniLM embeddings as float16 bytes.
- `phase3/test_months/cache/radar/{resnet18,efficientnet_b0,convnext_tiny}/part_2026_*.parquet`
  and `phase3/cache/radar/small_cnn*` — keyed by `unit_key` (crop key), various dims (512 /
  1,280 / 768 / 128).
- `phase3/cache/radar/scale.json`: `mean_dbz=-27.967`, `std_dbz=13.997` (training units only).

These caches are multi-GB and keyed by content/crop, not by flight, so copying only the rows the
~19,000 bundled flights need would still require joining through `id_o_crop_key_lag*` /
`id_d_crop_key_lag*` (radar) and re-deriving `text_sha` from the decoded METAR/TAF sentence
(requires `src/features/weather_text.py`'s decode function + Silver METAR/TAF text, not just
Gold's already-parsed numeric fields) — judged out of scope for Level A given the ~50 MB target.
**Recorded as the main obstacle for Level B** (see §4).

## 3. Model architecture / inputs summary

- **XGBoost** (`main_2024_2025`, Phase 2): 3 independent boosters — `delay` (regression,
  `reg:absoluteerror`-style minutes), `late15` (binary, P(delay>=15min)), `next_delay`
  (regression, next-leg minutes). `tree_method=hist`, categorical columns native
  (`enable_categorical`). 82 input features (`x_` Gold columns only); `late15` drops `x_dest`
  (307 levels, "dropped" setting to fight overfitting); `delay`/`next_delay` use `x_dest`
  "regularised" (`max_cat_threshold=16`). Training-fitted category levels for `x_airline`,
  `x_origin`, `x_dest`, `x_prev_status`, `x_o_taf_kind`, `x_d_taf_kind` are saved verbatim in
  `main_2024_2025/inputs.json["categories"]` — **re-used directly by the export**, not
  re-derived, and confirmed byte-faithful (see §5).
- **Fusion** (`p4_cross_attention_s2026_v2`, Phase 4): one network, 4 modalities (tabular MLP
  512->256, rotation GRU over the chain, 4 text slots origin/dest METAR+TAF via frozen MiniLM +
  trainable projection, 2 radar slots origin/dest via frozen ResNet18 + trainable projection),
  cross-attention (one token per slot + a learned summary token, 2 transformer layers, 4 heads,
  token_dim=128, dropout 0.1). Modality dropout in training only (0.15 per whole source,
  text/radar, both sides at once — simulates a real outage). 3 heads: minutes (L1), P(late>=15,
  BCE), next-leg minutes (L1). `n_params=962,423`. Validation MAE 15.049, ROC-AUC 0.8182 (best
  epoch 8/11).
- **Production = equal-weight average** of the two above (`production.py::make_average`),
  weights fixed in advance (0.5/0.5), never tuned. Outputs: delay minutes, P(late>=15min),
  next-leg minutes — exactly the 3 outputs the README's "Model output" example describes.

## 4. What fusion needs for real inference (Level B obstacles)

1. **Text/radar embeddings** are cached by content key, not by flight (see §2). Level B needs
   either (a) a join path from flight -> `id_o/d_crop_key_lag*` (radar, already in Gold) and
   flight -> decoded-METAR/TAF `text_sha` (requires reproducing `weather_text.py`'s decode
   function on Silver text, since Gold only stores the already-parsed numeric fields, not the
   sentence), or (b) pre-materializing a small per-flight embedding lookup once as part of
   Level B's own setup (outside this bundle, still read-only against the source caches).
2. **TabularPrep / SequencePrep scalers**: the fusion model's tabular and rotation encoders use
   their own fitted preprocessing (`tabular.TabularPrep`, `rotation.SequencePrep` — clip
   quantiles, mean/std, category code tables, NAN_MEANS_NONE fills), fit on training rows only.
   These are **not** in `main_2024_2025/inputs.json` (that file's `categories` are for XGBoost
   only) — they live inside the fusion run's own `inputs.json`
   (`p4_cross_attention_s2026_v2/inputs.json`, 40,394 bytes) and were not parsed in Level A;
   Level B must read that file to reproduce the exact tabular/rotation encoding the frozen
   `model.pt` expects.
3. **torch version skew**: research repo's venv has torch 2.14.1+cu130 (training machine);
   AeroGuard's `.venv` has torch 2.6.0+cpu. `model.pt` was saved with `torch.save` — loading it
   under torch 2.6 should work (state_dict + plain tensors are forward-compatible across these
   versions) but was **not yet tested** in this step; flag for Step 4.
4. **xgboost version skew**: research repo's venv has xgboost 3.4.1 (used to compute
   `pred_contribs` in this export); AeroGuard's `.venv` has xgboost 3.2.0. The `.ubj` format is
   designed to be forward/backward compatible across xgboost versions, and the export's own
   faithfulness check (recomputed margin vs the owner's saved prediction, loaded with 3.4.1)
   passed almost exactly (see §5) — but this was not cross-checked by loading the same model
   under 3.2.0. Flag for Step 4 / backend's own xgboost.
5. **pyarrow absent from AeroGuard's `.venv`**: fine for Level A (this export's CSV/JSON outputs
   need no parquet reader at runtime) but if a later step ever needs to read parquet directly
   from AeroGuard's own backend process, pyarrow must be added via a new
   `objective3-requirements.txt` (pinned, `-c constraints.txt`) and installed into `.venv` —
   not done here since nothing in the bundle or the backend module currently needs it.

## 5. Verification results (this step)

- `phase4_freeze.json` SHA-256 of every file belonging to `main_2024_2025` (xgboost),
  `p4_cross_attention_s2026_v2` (fusion) and `p4_average_xgb_cross_attention_s2026_v2`
  (production): **all match** (re-hashed independently, not just read from the manifest).
- XGBoost `pred_contribs` faithfulness, computed **in-process** at export time (full float64
  precision, no CSV round-trip): recomputed `delay.ubj` margin vs the owner's saved
  `pred_xgb_delay` over the 18,937 bundled flights: **max abs diff 0.000259 minutes**;
  recomputed `late15.ubj` sigmoid(margin) vs saved `pred_xgb_late15`: **max abs diff 0.000001**.
  Both effectively exact (the categorical encoding — training-level lists copied from
  `inputs.json["categories"]` — reproduces the frozen model's own encoding byte-for-byte).
- `verify_export.py` (re-run after every export, independent of `export_bundle.py`'s own inline
  check above) re-reads the **exported CSV** (`xgboost_features.csv`, values rounded to 6
  decimals) and recomputes `delay.ubj` predictions from it: mean abs diff vs the saved
  prediction **0.00735 min**, 14 of 18,937 rows (0.07%) shifted by more than 1 minute, largest
  single-row shift **2.83 min**. This is *not* a data error: with 336 trees at max depth 10, a
  few flights sit exactly on a split boundary, and even 6-decimal rounding of one input can flip
  which branch they take. `flights.csv`'s own `pred_xgb_delay`/`pred_xgb_late15` columns are
  copied **verbatim** from the owner's saved `predictions.parquet` (not recomputed from the
  rounded CSV), so this rounding artifact affects only a hypothetical re-run from
  `xgboost_features.csv`, never the predictions actually shown in `flights.csv`. Recorded here
  for Level B: don't round the feature matrix before feeding a booster if bit-exactness matters.
- Also checked: every file in `bundle_manifest.json` matches its recorded SHA-256/size;
  `thresholds.json` equals `phase4_freeze.json`'s production thresholds; `flights.csv`
  labels/predictions match source Gold/parquet exactly (`y_dep_delay`, `y_dep_del15`,
  `x_distance` bit-exact; `pred_xgb_delay` matches to the exported 4-decimal rounding, max abs
  diff 0.00005); every `chains.json` key is a bundled flight. **Final run: 10/10 checks pass.**
- Known CSV round-trip gotcha (fixed in `verify_export.py`, worth noting for Level B too): a
  pandas bool column written to CSV becomes the literal text `"True"`/`"False"`; naively calling
  `pd.to_numeric` on it yields an all-NaN column instead of 1/0. `xgboost_features.csv`'s boolean
  feature columns (`x_has_prev`, `x_is_holiday`, `x_*_metar_ts_weather`, `x_*_metar_is_special`,
  `x_*_metar_maintenance`, `x_d_metar_ok`, `x_d_taf_covered`, …) need this handled explicitly by
  any later reader.

## 6. Installed package versions (AeroGuard `.venv`, Python 3.10.11)

```
pandas    2.3.3
pyarrow   MISSING  (not needed at runtime: bundle is CSV/JSON only)
xgboost   3.2.0
torch     2.6.0+cpu
numpy     2.2.6
fastapi   0.162.5
pydantic  2.14.4
uvicorn   0.54.0
```

Research repo `.venv`, Python 3.12.10 (used read-only for this export):
```
pandas    3.0.6
pyarrow   25.0.1
xgboost   3.4.1
torch     2.14.1+cu130
numpy     2.5.4
```
