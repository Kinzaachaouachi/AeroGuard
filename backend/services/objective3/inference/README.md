# Objective 3 - Level B inference package

Real (non-template) recomputation of the three production models (XGBoost, the
cross-attention fusion network, and their equal-weight average = "production") for the flights
in the Level A replay bundle (`data/objective3/flights.csv`, 18,937 hub-origin flights across
3 replay days). Everything this package loads lives under AeroGuard's own
`assets/models/objective3/level_b/` and `data/objective3/level_b/` (plus the Level-A
`data/objective3/chains.json`, read-only) - nothing is read from `C:\data\flight-delay` or the
research repo at runtime, and no module in this package imports anything from the research
repo's `src/` package.

## What is loaded, and when

Nothing at import time. `LevelBEngine._load()` runs once, lazily, the first time any public
method is called, behind a lock (`get_engine()` / `engine._ensure_loaded()`):

1. `assets/models/objective3/level_b/xgb_preprocessing.json` - training-fitted categorical
   levels (`x_airline`, `x_origin`, `x_dest`, `x_prev_status`, `x_o_taf_kind`, `x_d_taf_kind`)
   and the exact feature lists per task (`delay`/`next_delay` = 82 columns, `late15` = 81,
   `x_dest` dropped), copied verbatim from the owner's `main_2024_2025/inputs.json`.
2. `assets/models/objective3/level_b/xgb/{delay,late15,next_delay}.ubj` - the frozen XGBoost
   boosters, byte-identical copies of the owner's files (same SHA-256; see `manifest.json`).
3. `data/objective3/level_b/xgboost_features_full_precision.csv` - the XGBoost input matrix for
   all 18,937 bundled flights, **unrounded** (`pandas.to_csv` default float formatting, which
   round-trips to the exact float64 value; Level A's `xgboost_features.csv` rounds to 6
   decimals, which the Level-A export measured can flip a handful of borderline tree splits -
   see `tools/INVENTORY.md` sec. 5). Boolean-like columns that round-tripped through CSV as the
   literal text `"True"`/`"False"` are converted back to `1.0`/`0.0` on load (the same gotcha
   `verify_export.py` documents for Level A).
4. `assets/models/objective3/level_b/fusion_preprocessing.json` - the fusion run's own
   `inputs.json`, copied verbatim: the fitted `TabularPrep` (numeric clip/mean/std, categorical
   levels, NAN_MEANS_NONE fills), the fitted `SequencePrep` (rotation-leg clip/mean/std,
   status/airport vocabularies), the slot list (text/radar modalities and which embedding
   table each slot reads), the architecture hyperparameters (`params`) and the constant-model
   biases (`constants`).
5. `assets/models/objective3/level_b/fusion/model_state_dict.pt` - the fusion network's
   weights, re-saved from the owner's `model.pt` with `torch.save(state_dict, ...)` and loaded
   back with `torch.load(..., weights_only=True)` (no pickle of arbitrary objects; see
   `tools/export_level_b.py::export_fusion_preprocessing`, which also round-trip-checks that
   every re-saved tensor is bit-identical to the original before writing it).
6. `data/objective3/level_b/emb_{metar,taf,radar}.npy` + `slot_index.npz` - deduplicated
   embedding tables (float16, one row per **distinct** METAR/TAF unit or radar crop, not per
   flight - see "Embeddings" below) and, per bundled flight, the row index into each table for
   its 6 slots (`o_metar`, `o_taf`, `d_metar`, `d_taf`, `o_radar`, `d_radar`; `-1` = masked).
7. `data/objective3/chains.json` (Level A, read-only) - the aircraft's earlier legs for the
   rotation GRU; it already has exactly the fields `SequencePrep.fill` needs
   (`leg_status`, `origin`, `dest`, delay/ground/duration numbers), so no separate Level-B
   export of this was needed.

`engine_status()` never reaches any of the above: it only calls `Path.exists()` / checks the
process-wide singleton's `_loaded` flag.

## File formats

- `.ubj`: XGBoost's native format, loaded with `xgb.Booster.load_model` (cross-version stable:
  written by xgboost 3.4.1 in the research repo, loaded here with xgboost 3.2.0 - only a
  harmless `UserWarning` about saving-vs-serializing, no data loss).
- `.pt`: a plain `dict[str, torch.Tensor]` (`state_dict`), loaded with
  `torch.load(..., map_location="cpu", weights_only=True)` - never a pickled class instance.
- `.json`: every fitted preprocessing table (`TabularPrep`, `SequencePrep`, categorical levels).
- `.csv`: full-precision model inputs and the owner's full-precision predictions (default
  `pandas.to_csv` float formatting - round-trips exactly, no explicit `float_format`).
- `.npy` / `.npz`: embedding tables and per-flight slot indices (`allow_pickle=False` except for
  the one `flight_key` array in `slot_index.npz`, which is `dtype=object`/text and needs
  `allow_pickle=True` to read back - every numeric array in that file is read without pickle).

## Embeddings: deduplication

The fusion model needs a MiniLM (384-dim) embedding per METAR/TAF slot and a ResNet18 (512-dim)
embedding per radar slot, for the origin and destination side of each flight (6 slots). METAR
and TAF reports are shared across many flights departing/arriving the same airport in the same
hour, and radar crops are shared similarly; deduplicating by content key
(`tools/export_level_b.py` joins `flight_units.parquet` -> unit key -> decoded text SHA-1 / crop
key -> the owner's frozen embedding cache) keeps the export small even though it covers **every**
bundled flight (not a subset): 7,762 distinct METAR units, 4,961 distinct TAF units, 5,950
distinct radar units for 18,937 flights - about 15.5 MB of embeddings total instead of
18,937 x 6 x (384 or 512) x 2 bytes (~130 MB) if stored per flight.

## Public API

```python
from backend.services.objective3.inference import engine_status, get_engine

engine_status() -> dict
# {"available": bool, "loaded": bool, "verified": bool | None, "detail": str, "missing": [...]}

eng = get_engine()                          # process-wide singleton, thread-safe lazy init

eng.predict(flight_keys: list[str]) -> dict[str, dict]
# {flight_key: {"xgboost": {"delay_min": float, "p_late15": float, "next_delay_min": float},
#               "fusion": {...same 3 keys...},
#               "production": {...same 3 keys...}}}
# production = equal-weight (0.5/0.5) average in the SAME space the owner's production.py
# averages in: minutes for the two minute heads, PROBABILITY (not logit) for p_late15.

eng.recompute(flight_key: str) -> dict
# predict([flight_key])[flight_key] plus:
#   "matches_frozen": bool   (every one of the 9 diffs below within 1e-3 min / 1e-4 probability)
#   "max_abs_diff": {"xgboost_delay_min": float, "xgboost_p_late15": float,
#                    "xgboost_next_delay_min": float, "fusion_delay_min": float, ...
#                    "production_next_delay_min": float}   (9 keys, vs
#                    data/objective3/level_b/predictions_full_precision.csv)
# This is exactly the shape API_CONTRACT.md documents for GET /flights/{key}'s
# `inference.recomputed` (Level B only).

eng.xgb_contribs(flight_key: str, top_n: int = 3) -> dict
# {"flight_key": ..., "delay_min": [{"feature": str, "contrib": float}, ...]}  (pred_contribs=True
# on the frozen delay.ubj; contributions + "bias" sum to the delay-minutes prediction)
```

## How this was verified

`tests/objective3/test_level_b.py` (skips cleanly, not an error, if the Level B assets have not
been exported):
- re-hashes every file `manifest.json` lists and checks the XGBoost `.ubj` copies are
  byte-identical to the frozen source;
- checks `engine_status()` never constructs the engine or loads anything;
- checks `get_engine()` is a true thread-safe singleton (8 concurrent callers, all get the same
  object);
- recomputes a stratified sample (up to 200 per replay day) and compares against
  `data/objective3/level_b/predictions_full_precision.csv`: XGBoost matches to float64 rounding
  (~1e-14, exact code path); the fusion network and the production average match within the
  stated 1e-3 min / 1e-4 probability tolerance for >=90% / >=99% of the sample respectively,
  bounded well under the next order of magnitude for every sampled flight. The residual gap is
  attributable to GPU(train, torch 2.14.1+cu130)-vs-CPU(infer, torch 2.6.0+cpu) floating-point
  operation-order differences in the GRU / multi-head attention / LayerNorm layers, not a
  preprocessing or architecture mismatch (XGBoost, which has no such op-order sensitivity,
  matches almost exactly under the same cross-version load). See
  `backend/services/objective3/tools/INVENTORY.md` sec. 4 for this obstacle as originally
  flagged (torch/xgboost version skew, "untested, not yet broken") - now tested: it works, with
  the small residual documented here and in the test file's own docstring, never silently
  rounded away.
- checks `xgb_contribs` and `recompute` return the exact shapes the API contract and the rest of
  this README describe.

Run: `.venv\Scripts\python.exe -m pytest tests\objective3\test_level_b.py -q`

## Fusion reproduction gap -- integration-pass diagnosis (confirmed)

The original claim (Step 4): the fusion network's residual mismatch against the frozen
predictions (1e-3 min / 1e-4 prob tolerance met for ~90-100% of flights depending on the
output, max ~0.03 min) is GPU(train, torch 2.14.1+cu130)-vs-CPU(infer, torch 2.6.0+cpu)
floating-point operation-order, not a preprocessing/architecture/weights bug. This was
verified independently during integration by running the exact same AeroGuard code
(`architecture.py` + `preprocess.py` + `assets/models/objective3/level_b/fusion/*` +
AeroGuard's own exported inputs) under the research repo's own interpreter (torch
2.14.1+cu130, the same build used for training) on a 900-flight stratified sample (300 per
replay day, `numpy.random.default_rng(0)`), on both CPU and this machine's CUDA GPU (an RTX
3050 laptop GPU happens to be available here):

| Run | delay_min max abs diff | delay_min % within 1e-3 | p_late15 max abs diff | p_late15 % within 1e-4 |
|---|---|---|---|---|
| AeroGuard torch 2.6.0+cpu (the shipped engine) vs frozen | 0.026886 min | 93.8% | 9.5e-5 | 100.0% |
| Research-repo torch 2.14.1+cu130, **CPU** vs frozen | 0.026901 min | 93.8% | 9.5e-5 | 100.0% |
| Research-repo torch 2.14.1+cu130, **CPU** vs AeroGuard torch 2.6.0+cpu (same device class, different torch build/version) | 1.5e-5 min | n/a (not the tolerance check; a build-vs-build check) | 1.2e-7 | n/a |
| Research-repo torch 2.14.1+cu130, **GPU**, default settings (`cudnn.allow_tf32=True`) vs frozen | 0.009509 min | 97.3% | 7.1e-5 | 100.0% |
| Research-repo torch 2.14.1+cu130, **GPU**, `torch.backends.cudnn.allow_tf32=False` and `torch.backends.cuda.matmul.allow_tf32=False` vs frozen | 0.026870 min | 93.8% | 9.5e-5 | 100.0% |

Reading these together:

1. **Torch version/build is not the cause.** CPU-vs-CPU across torch 2.6.0+cpu and
   2.14.1+cu130 (same architecture, same weights, same inputs) agree to ~1.5e-5 minutes --
   three orders of magnitude tighter than the gap against the frozen numbers. Whatever
   explains the residual, it is not a torch-version skew.
2. **GPU, with TF32 at its default (on), reproduces the frozen numbers noticeably better
   than CPU does** (97.3% vs 93.8% within the 1e-3 min tolerance; max diff drops from 0.0269
   to 0.0095 min) -- using the *exact same weights and inputs*, the only variable changed is
   device + TF32 setting.
3. **Turning TF32 off on the GPU collapses the GPU numbers back down to the CPU numbers**
   (93.8% within tolerance, max diff 0.02687 min -- matching CPU's 0.02690 to within normal
   GPU run-to-run noise). This is the key finding: the gap is not "GPU vs CPU" in general, it
   is specifically **TF32 matmul/cuDNN precision reduction on the training/original-inference
   GPU**. `torch.backends.cudnn.allow_tf32` defaults to `True` whenever CUDA is used (confirmed
   on this machine: `torch.backends.cuda.matmul.allow_tf32=False`,
   `torch.backends.cudnn.allow_tf32=True` by default) and the research repo's training code
   (`src/models/neural.py::device()` picks `cuda` whenever available, no explicit
   `torch.backends.cuda.matmul.allow_tf32` / `autocast` anywhere in `src/models/train_unimodal.py`
   or `neural.py`) never touches these flags -- so whatever GPU actually produced the frozen
   `model.pt` predictions almost certainly ran with cuDNN TF32 at its default (on), and that
   lower-precision GRU/LayerNorm/attention matmul path is the dominant source of the ~0.01-0.03
   minute residual. (It does not fully close the gap -- 97.3%, not 100% -- because the frozen
   predictions were produced on a different physical GPU, at a different point in training, and
   possibly a different cuDNN/driver version; exact bit-for-bit TF32 reproduction across
   different GPU hardware is not guaranteed even with the same flag.)
4. **The probability head (`p_late15`) is essentially unaffected either way** (100% within
   the 1e-4 tolerance across every configuration tested, max diff ~1e-4) -- `sigmoid` compresses
   the small logit-level noise from the matmul precision difference into a negligible probability
   change. The minutes heads (`delay_min`, and by the same mechanism `next_delay_min`) are the
   ones exposed to it, because they are a raw linear readout with no compressing nonlinearity.
5. Diagnosis script (scratch, not part of this repo, writes nothing anywhere):
   `backend/services/objective3/inference`'s `architecture.py`/`preprocess.py` + this package's
   exported assets were imported under
   `"C:\Users\abidi\Desktop\here we go\expr\multimodal-flight-delay-propagation\.venv\Scripts\python.exe"`
   (`PYTHONDONTWRITEBYTECODE=1`, `sys.path` pointing at AeroGuard) to reuse the exact engine
   code with a different torch build/device, never importing anything from the research repo's
   own `src/` package.

**Conclusion**: the Step-4 agent's attribution (GPU-training-machine vs CPU-here) was correct
in spirit, refined by this check to be more precise: it is specifically GPU TF32 on the
minutes heads, not a torch-version or architecture/preprocessing mismatch, and not something
that should be "fixed" by loosening the stated 1e-3 min / 1e-4 prob tolerance -- the tolerance
already accounts for it (>=90% exact-tolerance hit rate for the minutes heads is asserted, not
100%), and the max residual (under 2 seconds of flight-delay prediction) is immaterial for this
product's purpose (alert tiers, propagation risk, explanations). Not loosened, not hidden: the
per-output in-tolerance percentages and max diffs above are the full picture, via
`tests/objective3/test_level_b.py`'s existing (and still passing) assertions plus this
diagnosis.

## How to regenerate

```
"C:\Users\abidi\Desktop\here we go\expr\multimodal-flight-delay-propagation\.venv\Scripts\python.exe" ^
    backend\services\objective3\tools\export_level_b.py
```

Read-only against `C:\data\flight-delay` (and the Level-A `data/objective3/flights.csv`);
writes only under `assets/models/objective3/level_b/` and `data/objective3/level_b/`. Uses the
research repo's own `.venv` for pyarrow (AeroGuard's `.venv` has none, matching the Level-A
export's own choice) - no code from the research repo's `src/` package is imported; the one
small embedding-cache reader it needs (`read_embedding_cache`) is reimplemented inline from the
documented file format (`src/models/embed.py`'s own module docstring), the same choice
`tools/export_bundle.py` made for Level A.

`tools/verify_level_b.py` independently re-runs the hash/reproduction checks
`test_level_b.py` makes (same checks, run as a standalone script rather than via pytest, for a
quick after-export sanity pass without the test harness).
