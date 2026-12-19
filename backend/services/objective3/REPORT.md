# Objective 3 — final report

Multimodal flight delay & propagation prediction, integrated into AeroGuard from the owner's
research work (production model `p4_average_xgb_cross_attention_s2026_v2` = equal-weight
average of XGBoost `main_2024_2025` + cross-attention fusion `p4_cross_attention_s2026_v2`,
seed 2026, v2). Detailed per-step logs: `PROGRESS.md`; inventory: `tools/INVENTORY.md`;
API: `API_CONTRACT.md`; data dictionary: `data/objective3/README.md`; Level B:
`inference/README.md`.

## Orchestration
- The main session planned, split, reviewed and verified the work. Each sub-agent got a
  standalone brief that carried all of the hard rules.
- Sub-agents: 8 in total (Step 0+1, Steps 2+3, Step 4, Step 5, integration, two polish passes,
  units audit). One polish pass was cut off by the monthly spend limit (HTTP 429) and was
  finished by a fresh agent after the resume.
- Model: the Agent tool only offers the `sonnet` alias. The API reported that this alias runs
  `claude-sonnet-5`; a "Sonnet 5.5" model id was not offered. Effort cannot be set through the
  Agent tool, so "high effort" was requested in every brief.
- /advisor: the first sub-agent was told to use it, but `/advisor` is a UI command and could not
  be invoked from a non-interactive sub-agent. After the user's change, no brief mentioned it.
  The sub-agent settings are saved in PROGRESS.md.

## Step 0 — Inventory (read only)
- **Read:** README, docs/results.md, project_plan §13/§23, config.yaml, and src/models/
  {fusion, production, tabular, rotation, data, boosting, neural}.py.
- **Located in `C:\data\flight-delay`:**
  - `results/phase4_freeze.json`
  - XGBoost models: delay.ubj 24.2 MB, late15.ubj 6.4 MB, next_delay.ubj 22.2 MB
  - fusion `model.pt` (3.9 MB) with its settings.json and inputs.json
  - the frozen thresholds and the test-month predictions
  - Gold rows for the test months 2026-03..08, the rotation chains, and the text/radar
    embedding caches
- **SHA-256:** every frozen file in the production chain matches phase4_freeze.json. Nothing was
  missing.
- **Read-only check:**
  - No file in the research repo's working tree or in `C:\data\flight-delay` has an mtime after
    2026-12-18 00:00.
  - The only newer item is `.git/FETCH_HEAD` (2026-12-18 10:15). It predates this work, whose
    first file was written on 2026-12-19 at 00:06, so it came from an earlier fetch on the
    owner's side.

## Step 1 — Export bundle (level A)
- **Export scripts:**
  - `tools/export_bundle.py` reads only. It was run with the research repo's own .venv, which
    has pyarrow; the output is CSV/JSON only, so AeroGuard does not need pyarrow.
  - `tools/verify_export.py` verifies the export: 10/10 checks pass.
- **Replay days**, chosen from the data:
  - **2026-08-14**, summer storm: 58% of hub departures on an origin-thunderstorm day; 37%
    late, against a 26.4% median.
  - **2026-04-02**, radar outage: inside the documented April 2026 IEM radar gap; 35.8% of
    flights have no origin radar frame.
  - **2026-06-10**, ordinary day: late rate closest to the median.
- **Contents:** 18,937 hub-origin flights (10 hubs). Each flight has:
  - schedule
  - production, XGBoost and fusion predictions (minutes, P(delay>=15), next-leg minutes)
  - actual outcome
  - next leg and chain
  - full XGBoost feature row
  - top-3 `pred_contribs` reasons
  - decoded weather
- **Also included:** the frozen thresholds, a copy of the manifest hashes, and
  `bundle_manifest.json` (SHA-256 of every file).
- **Numbers:** labels are bit-exact. The prediction columns are the owner's saved values
  (4 decimals in flights.csv; full precision in the Level-B file).

## Step 2 — Backend (`/api/objective3`)
- **Files:** `router.py`, `schemas.py` (pydantic v2), `service.py`, `config.py`.
- **Paths:** all resolved from `Path(__file__)`.
- **Loading:** nothing is loaded at import. The service starts lazily through the dependency
  `get_objective3_service`, with double-checked locking. It prefers
  `app.state.objective3_service` when set; a test with 16 threads confirms it loads only once.
- **Endpoints:** GET /status, /days, /airports, /flights, /flights/{key} (with an optional
  `?recompute=true`), and POST /flights/{key}/explain.
  - /status only stats the files and never deserializes them. It reports missing assets, the
    level, the inference state and whether the LLM is configured, and never returns the key.
  - Validation gives 422 for malformed input, 404 for unknown keys or days, and 503 when assets
    are missing.
- **Alert tiers:**
  - The frozen thresholds are the two cut-offs green < `cheapest_cost` (0.1503) <= orange <
    `best_f1` (0.2951) <= red.
  - The research freezes only these two thresholds. The three-colour mapping is this module's
    own choice and is documented in thresholds.json.
  - Tiers are computed from the full-precision production probability: 0 mismatches against
    the exported tiers across all 18,937 flights.

## Step 3 — LLM explanation (Groq, plan §13)
- **Setup:** `explain.py` reuses the group's `GROQ_API_KEY`/`GROQ_MODEL` (openai/gpt-oss-20b).
  The key is never printed or logged.
- **Design:**
  - The input is structured JSON only. The LLM explains and never predicts, in 2–4 sentences.
  - An automatic checker extracts every number from the text and requires a match in the JSON.
    - "%" numbers may match only percentage fields.
    - The literal 15 is allowed only as the "15 minutes" delay definition.
  - Semantic guards reject "-X minutes early" and any arrival wording, because the model
    predicts departure delay.
  - A deterministic template is used whenever there is no key, the call errors or times out,
    the check fails, or the template is forced. The template passes the same checker.
  - Explanations are cached per (flight, model, prompt version).
- **Bugs found and fixed during live testing:**
  1. gpt-oss spent its whole token budget on hidden reasoning. Fixed with
     `reasoning_effort=low`.
  2. "-0.2 minutes early" and "arrive" wording. Fixed by adding an unsigned value plus a
     direction word to the payload.
  3. "15-percent probability" passed the check when the real P was 8.4%. Fixed with
     percent-aware matching.
  4. **Radar coverage shown ×100** ("130%"). The research source defines `share_ge*` as
     0–100 %, and the module was multiplying it by 100 again. A full units audit against the
     research schemas found nothing else wrong, except that the −35 dBZ sentinel is now shown
    as "no echo". The audit table is in README.md.
- **Live checks with the real key:** `test_llm_live.py` passes, and several real calls (one per
  replay day) came back as `source=llm` with the check passing. When the LLM output fails the
  check, the template is served instead.

## Step 4 — Level B (real inference)
- **Files** in `assets/models/objective3/level_b/` (55 MB) and `data/objective3/level_b/`:
  - byte-identical copies of the 3 `.ubj` files (same SHA-256 as the freeze)
  - the fusion weights re-saved as a plain state_dict, loaded with `weights_only=True`
  - XGBoost and fusion preprocessing as JSON (no pickle)
  - full-precision inputs and frozen predictions
  - embeddings deduplicated by content key in `.npy` files, loaded with `allow_pickle=False`
- **Code:** the architecture is copied into `inference/architecture.py`; nothing from the
  research `src/` is imported.
- **Results** under xgboost 3.2 and torch 2.6 CPU, all 18,937 flights covered:
  - **XGBoost:** matches the frozen predictions to about 1e-14 for every flight checked.
  - **Fusion:** on a 900-flight sample, 93.8% of flights are within 1e-3 min, with a maximum
    difference of 0.027 min (about 1.6 s). The probability heads are 99.8–100% within 1e-4.
- **Why fusion differs:** the cause was isolated by running the same AeroGuard code under the
  research torch 2.14:
  - CPU gives the same result as torch 2.6 CPU, to 1.5e-5. So torch version skew is ruled out.
  - GPU with cuDNN TF32 on (the default, which the research code never disables) gets closer to
    the frozen numbers: 97.3% within tolerance, max 0.0095 min.
  - GPU with TF32 off falls back to the CPU numbers.
  - Conclusion: the remaining gap comes from TF32 precision on the training GPU, not from a bug.
- **Status:** level B is active. The tolerances in the test were not loosened, and the measured
  percentages are documented.
- **API:** `?recompute=true` runs the real models for a flight and returns `matches_frozen` plus
  the maximum differences. The engine never loads during /status; a subprocess test confirms
  that torch and xgboost are not imported.

## Step 5 — Frontend (`frontend/src/modules/objective3/`)
- **Files:**
  - `Objective3Prediction.jsx` (default and named export)
  - `requests.js` (uses `shared/api/client.js` only)
  - `workflow.js` (a pure reducer and helpers)
  - `styles/objective3.css` (scoped under `.objective3`, uses tokens)
  - colocated `*.test.js` files
- **Screens:**
  - status banner
  - day cards
  - airport picker with tier counts
  - coloured flight list with tier filter and search
  - flight detail:
    - production prediction and tier thresholds
    - next-leg risk
    - XGBoost / fusion / production comparison
    - the actual outcome, labelled as known after the fact
    - recharts aircraft-chain chart
    - top reasons
    - decoded weather with the radar outage highlighted
    - Explain panel with source, fallback and check badges
    - "Recompute with real models" button (Level B)
- **States:** explicit loading, empty, unavailable and error states.
- **Fixtures:** the test fixtures were captured from real API payloads and are labelled.
- **No new npm dependencies.**

## Step 6 — Tests and verification (run by the main session after the last change)
| Check | Result |
|---|---|
| `python -m compileall -q backend tests` | clean |
| `pytest -q` (whole repo) | **177 passed** |
| `pytest tests/objective3` | **116 passed**: validation, shapes, lazy init, status without loading, tiers, checker and fallbacks, cache, bundle SHA-256, Level B, units, status import, plus the live LLM test (runs only when the key is set) |
| `npm test` | 49/50. The one failure is the **pre-existing** Objective 2 test "historical accident case view…". The tree was clean before this work and the test does not touch Objective 3. |
| `npm run build` | OK. Objective 3 is not in the bundle until App.jsx imports it; it was also bundle-checked on its own. |
| Live server | `backend.main:app` (unmodified) plus `include_router(objective3_router)`, started from a working directory outside the repo. Every endpoint returned 200, the bad inputs returned 422/404, objective1/2 routes still mount, and the server was stopped afterwards. |
| Runtime path audit | A Python audit hook in the server logged 4,138 opened files: **none** in `C:\data` or the research repo. Objective 3 read only `assets/models/objective3/**` and `data/objective3/**`. The `.ubj` paths are hard-coded under `ROOT/assets/...`. |
| `git status` | Only `backend/services/objective3/`, `frontend/src/modules/objective3/`, `tests/objective3/`, `assets/models/objective3/` and `data/objective3/` changed. No `objective3-requirements.txt` was needed. |

## Things the group should know
- **Not stored in Git LFS:** `.ubj` files (delay.ubj 24.2 MB, next_delay.ubj 22.2 MB) are not
  matched by `.gitattributes`, so they go into normal git. That is under GitHub's 100 MB limit,
  but it adds to the repo history. `data/objective3/*.json` (chains.json 14 MB,
  xgboost_contribs 11 MB) are also not in LFS.
  - Optional group decision: add `*.ubj filter=lfs diff=lfs merge=lfs -text` to
    `.gitattributes`. This work did not change it.
- **Already in LFS:** `.csv` under `data/`, `.pt`, `.npy` and `.npz`. A clone needs `git lfs pull`
  to get them.
- **Total size:** about 55 MB in assets plus 76 MB in data. Level A alone is 50.3 MB.
- **Pre-existing failure:** the Objective 2 frontend test was failing before this work.
- **Research paths in the code:** they appear only in documentation (as provenance) and as the
  CLI defaults of the one-off `tools/export_*.py` scripts, which are never imported at runtime.

## Registration (NOT applied; for the group to decide)
`backend/main.py`:
```python
from backend.services.objective3.router import router as objective3_router   # with the other router imports
app.include_router(objective3_router)                                          # after app.include_router(objective2_router)
```
(Optional) eager construction in `lifespan`: `application.state.objective3_service = Objective3Service()`
from `backend.services.objective3.service`. This is not required: the dependency creates the
service lazily.

`frontend/src/App.jsx`:
```jsx
const Objective3Prediction = lazy(() => import('./modules/objective3/Objective3Prediction.jsx'));
// in the render, between the objective1 element and the final `: <ModuleErrorBoundary key="objective2" …>`:
: page === 'objective3'
  ? <ModuleErrorBoundary key="objective3" moduleName="Flight Delay & Propagation"><Suspense fallback={<div className="inline-note" role="status">Opening Flight Delay & Propagation…</div>}><Objective3Prediction/></Suspense></ModuleErrorBoundary>
```
`frontend/src/app/AppShell.jsx`:
```jsx
import { Activity, ArrowUpRight, BookOpen, Compass, Plane, Radar, Search, ShieldCheck } from 'lucide-react';
// navigation array:
{ id: 'objective3', label: 'Flight delay & propagation', icon: Radar, group: 'Research objectives' },
const pendingObjectives = [4, 5, 6];
```
`frontend/src/app/HomePage.jsx` (optional): replace the pending Objective 3 card with
`{ number: '03', title: 'Flight Delay & Propagation Prediction', description: 'Replay frozen test-month delay and next-leg predictions with explanations.', icon: Radar, destination: 'objective3', state: 'available', action: 'Open delay prediction' }`
and map `[4, 5, 6]` (icons `[Database, BookOpen, ShieldCheck][number - 4]`).
