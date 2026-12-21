# AEROguard

AEROguard is a university research application for aviation investigation support. It combines one FastAPI backend with one React frontend and keeps each research objective in an independently owned module. It is a local research prototype, not an official NTSB system or a clinical/pilot fitness assessment.

## Repository map

```text
backend/
  main.py                         FastAPI composition, lifespan, shared middleware
  services/objective1/            Pilot audio, video, optional tracking workflow
  services/objective2/            NTSB archive, investigation, reports, NB04
  services/objective3/            Flight delay and propagation analysis
  services/objective4/            Aircraft video, image, and engine-audio analysis
  services/objective5-6/           Ownership READMEs only; no features yet
frontend/src/
  app/                             Shared application shell and navigation
  shared/                          API transport, shared UI and design tokens
  modules/objective1-4/             Implemented module pages, components and styles
  modules/objective5-6/              Ownership READMEs only; no features yet
data/objective2/                    Historical records and evaluation data
assets/models/objective1/           Runtime Objective 1 checkpoints and metadata
assets/models/objective2/           TF-IDF, NB04, tokenizer and severity artifacts
research/objective1/                Objective 1 notebooks, experiments and source archives
research/objective2/                Objective 2 notebooks, experiment outputs and provenance
research/objective4/                Objective 4 training notebooks and model checkpoints
tests/objective1-6/                  Objective-owned backend tests; shared fixtures at tests/
docs/                               Architecture, setup and integration guidance
```

All original research outputs and source archives are retained under `research/`; Objective 4 currently loads its supplied checkpoints directly from `research/objective4/experiments/`. Other runtime assets and datasets are stored separately. `research/` and `assets/` each have a short inventory README. No `.env` file is part of the shared configuration: use `.env.example` and keep credentials private.

## Objectives

- **Objective 1 — Pilot State & Behavioral Analysis:** accepts recorded MP4/MOV/MKV/AVI/M4V media and returns experimental audio/video estimates and their existing late-fusion result. Optional prepared OpenFace-compatible tracking CSVs produce behavioral representations; the application does not run OpenFace. Diagnostic annotated video review is generated separately. These outputs are not validated pilot-state measurements or diagnoses.
- **Objective 2 — Historical Aviation Accident Investigation:** searches the supplied 17,973-event historical archive, presents event evidence and chronology, and supports TF-IDF hazard estimates, similar-record retrieval, investigation snapshots/reports, and an optional NB04 multimodal historical hazard method. Predictions are estimates, not confirmed causes; official findings are presented as supplied source records. Narrative-only submissions do not run NB04 or severity inference.
- **Objective 4 — Airplane A & B Checks:** samples uploaded aircraft video for multi-label image defect estimates and runs overlapping engine-audio classification/anomaly windows. Model outputs are experimental, unvalidated observations and do not replace approved maintenance procedures or inspections.

## Install and run

Supported/tested environment: Python 3.10.x (tested 3.10.8, Windows CPU), Node.js 20.19+ in the 20.x line or 22.12+, and npm 10+. The pinned PyTorch setup is CPU-only. Linux/macOS and GPU builds have not been validated.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
cd frontend
npm ci
cd ..
```

The root Python requirements install the backend and Objective 1 and 4 runtimes. For the full backend test suite and optional features, install:

```powershell
python -m pip install -r requirements-dev.txt -r multimodal-requirements.txt -r extraction-requirements.txt
```

NB04 requires the local checkpoint, NB03 feature/sequence assets, and pinned tokenizer under `assets/models/objective2/multimodal/`. It is opt-in: set `AERO_MULTIMODAL_ENABLED=true` in `.env`. Narrative extraction requires the optional Groq package, `GROQ_API_KEY`, and provider connectivity. WavLM weights are not included in pip dependencies; use the Hugging Face cache or set `AERO_WAVLM_MODEL_PATH`. Downloads are disabled by default; `AERO_WAVLM_LOCAL_ONLY=false` permits first-use retrieval. See `.env.example` for supported settings; never commit or print `.env` values.

Start the backend from the root:

```powershell
uvicorn backend.main:app --reload
```

In another terminal:

```powershell
cd frontend
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). FastAPI documentation is at `http://localhost:8000/docs`; health is at `/api/health`.

### Large assets and GitHub

The preserved model and research bundles include files larger than GitHub's regular-file limit. `.gitattributes` marks model/data/archive formats for Git LFS, and `.gitignore` explicitly keeps runtime assets eligible for version control. Install Git LFS before adding/committing the files (`git lfs install`, then `git lfs track` rules are already recorded); collaborators must run `git lfs pull` before using the application. Git LFS storage and bandwidth quotas apply. The current workspace does not include a `.git` directory, so initialize/attach the intended GitHub remote in your own publishing workflow.

## Tests and builds

```powershell
# From repository root
.\.venv\Scripts\python.exe -m compileall -q backend tests
.\.venv\Scripts\python.exe -m pytest -q

# Frontend
cd frontend
npm.cmd test
npm.cmd run build
```

The backend suite loads real supplied Objective 2 assets, including NB04 inference. Objective 1 has checkpoint, upload, pipeline, and diagnostic-rendering tests, but successful inference with a suitable real pilot recording has not been validated. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for detailed implementation and verification history.

## Adding Objectives 5–6

Each student owns one `backend/services/objectiveN/` package, `frontend/src/modules/objectiveN/` module, `tests/objectiveN/` suite, and any module-specific research/assets. Add real features only; the remaining empty module README files describe ownership and registration. Register the backend router and lifespan-managed dependencies in `backend/main.py`; add one navigation/module entry in the frontend composition layer and use `frontend/src/shared/api/client.js` for transport. Keep schemas, service logic, views, styles, assets, and tests inside the module. Preserve existing routes and response behavior. Full instructions and a review checklist are in [docs/integration/student-module-contract.md](docs/integration/student-module-contract.md).
