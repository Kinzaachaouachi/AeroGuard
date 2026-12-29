# AEROguard

AEROguard is a university research application for aviation investigation support. It combines the research dashboard with an engineering design studio and routes both through one browser-facing frontend and API port. It is a local research prototype, not an official NTSB system or a clinical/pilot fitness assessment.

## Repository map

```text
backend/
  main.py                         FastAPI composition, lifespan, shared middleware
  gateway/                        Shared API entry point on port 8000
  orchestration/                  Engineering agents and tools (internal port 8002)
  rag_system/                     Local knowledge API (port 8088)
  services/objective1/            Pilot audio, video, optional tracking workflow
  services/objective2/            NTSB archive, investigation, reports, NB04
  services/objective3/            Flight delay and propagation prediction
  services/objective4/            Video-based A and B check review workflow
  services/objective5/            Engine image, sensor, and fusion inference
  services/objective6/            Ownership README only; no feature yet
frontend/src/
  app/                             Shared application shell and navigation
  shared/                          API transport, shared UI and design tokens
  modules/objective1-5/             Implemented objective pages, components and styles
  modules/objective5/               Engine Health Assistant
  modules/objective6/               Ownership README only; no feature yet
frontend/engineering-studio/        Engineering design studio under /studio
data/objective2/                    Historical records and evaluation data
data/objective5/                    Objective 5 demonstration and test inputs
assets/models/objective1/           Runtime Objective 1 checkpoints and metadata
assets/models/objective2/           TF-IDF, NB04, tokenizer and severity artifacts
assets/models/objective4/           Image, audio and late-fusion checkpoints
assets/models/objective5/           Exported engine image and sensor models
research/objective1/                Objective 1 notebooks, experiments and source archives
research/objective2/                Objective 2 notebooks, experiment outputs and provenance
research/objective4/notebooks/      Objective 4 model research notebooks
tests/objective1-5/                  Objective-owned backend tests
tests/objective5/                    Objective 5 backend and API tests
tests/objective6/                    Ownership README only; no feature tests yet
docs/                               Architecture, setup and integration guidance
```

All original research outputs and source archives are retained under `research/`; runtime assets and datasets are stored separately. `research/` and `assets/` each have a short inventory README. No `.env` file is part of the shared configuration: use `.env.example` and keep credentials private.

## Objectives

- **Objective 1 — Pilot State & Behavioral Analysis:** accepts recorded MP4/MOV/MKV/AVI/M4V media and returns experimental audio/video estimates and their existing late-fusion result. Optional prepared OpenFace-compatible tracking CSVs produce behavioral representations; the application does not run OpenFace. Diagnostic annotated video review is generated separately. These outputs are not validated pilot-state measurements or diagnoses.
- **Objective 2 — Historical Aviation Accident Investigation:** searches the supplied 17,973-event historical archive, presents event evidence and chronology, and supports TF-IDF hazard estimates, similar-record retrieval, investigation snapshots/reports, and an optional NB04 multimodal historical hazard method. Predictions are estimates, not confirmed causes; official findings are presented as supplied source records. Narrative-only submissions do not run NB04 or severity inference.
- **Objective 3 — Flight Delay & Propagation:** presents recorded flight/weather/radar conditions, predicts hub departure delay, and estimates delay propagation to an aircraft's next leg. Results are research estimates, not operational flight guidance.
- **Objective 4 — Airplane A & B Checks:** accepts a recorded aircraft video and presents model-assisted visual defect and engine-audio observations. The late-fusion output is explicitly unvalidated; results require qualified maintenance review and are not maintenance findings or airworthiness decisions.
- **Objective 5 — Engine Health Assistant:** analyzes an inspection image, one engine's sensor-cycle CSV, or both using the supplied Keras and LightGBM models and saved preprocessing/calibration. Image, sensor, and fused anomaly probabilities, estimated remaining useful life, and model-guided image contours are experimental outputs, not certified maintenance diagnoses or airworthiness determinations.

## Install and run

For the Engineering Studio on Windows, the end-to-end installer is
[`scripts/install-engineering.ps1`](scripts/install-engineering.ps1). It sets up
the pinned Sculta engine, engineering APIs, frontend packages, and local tool
paths; then start the app with `scripts/start-engineering.ps1`. See
[`docs/setup/ENGINEERING_INSTALL.md`](docs/setup/ENGINEERING_INSTALL.md) for
what it installs and the WSL/OpenFOAM note. The local orchestrator snapshot is
restored only when no runtime database exists.

Supported/tested environment: Python 3.10.x (tested 3.10.8, Windows CPU), Node.js 20.19+ in the 20.x line or 22.12+, and npm 10+. The pinned PyTorch setup is CPU-only. Linux/macOS and GPU builds have not been validated.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item backend/orchestration/.env.example backend/orchestration/.env
Copy-Item backend/rag_system/.env.example backend/rag_system/.env
Copy-Item frontend/engineering-studio/.env.example frontend/engineering-studio/.env.local
cd frontend
npm ci
cd ..
python -m venv .venv-services
.\.venv-services\Scripts\python.exe -m pip install -r backend/services-requirements.txt
cd frontend/engineering-studio
npm ci
cd ../..
```

The root Python requirements install the backend and Objective 1–5 runtimes. Objective 4 adds `noisereduce`; Objective 5's Windows CPU runtime uses TensorFlow Intel 2.18 and Keras 3.12.4. Their compatible package versions, including Objective 5's NumPy/protobuf pins, are captured in `constraints.txt`. For backend tests and other optional features, install:

```powershell
python -m pip install -r requirements-dev.txt -r multimodal-requirements.txt -r extraction-requirements.txt
```

NB04 requires the local checkpoint, NB03 feature/sequence assets, and pinned tokenizer under `assets/models/objective2/multimodal/`. It is opt-in: set `AERO_MULTIMODAL_ENABLED=true` in `.env`. Narrative extraction requires the optional Groq package, `GROQ_API_KEY`, and provider connectivity. WavLM weights are not included in pip dependencies; use the Hugging Face cache or set `AERO_WAVLM_MODEL_PATH`. Downloads are disabled by default; `AERO_WAVLM_LOCAL_ONLY=false` permits first-use retrieval. See `.env.example` for supported settings; never commit or print `.env` values.

The public app uses one frontend origin (`http://127.0.0.1:5173`) and one API origin (`http://127.0.0.1:8000`). The research API stays internal on 8001, engineering orchestration on 8002, and the knowledge API on 8088. Keep the matching `.env` files locally configured and run the stack launcher from the repository root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-stack.ps1
```

Open `http://127.0.0.1:5173` for the research dashboard and `http://127.0.0.1:5173/studio/design` for the engineering studio. The studio includes a Return to AeroGuard page. The shared API gateway routes research endpoints to port 8001 and `/api/v1` engineering endpoints to port 8002. Knowledge search remains on port 8088. The app can only use engineering tools that are installed and configured in the orchestration `.env`.

### Large assets and GitHub

The preserved model and research bundles include files larger than GitHub's regular-file limit. `.gitattributes` marks model/data/archive formats, including Objective 4 `.pt` and Objective 5 `.keras` weights, for Git LFS; `.gitignore` keeps runtime assets eligible for version control. Install Git LFS before adding/committing files (`git lfs install`, then use the recorded rules). A fresh clone needs the required LFS runtime assets before model tests; Git LFS storage and bandwidth quotas apply. To retrieve only Objective 4 checkpoints, run `git lfs pull --include="assets/models/objective4/**"` from the repository root. Local knowledge corpus PDFs and backups remain in the working copy and are ignored by Git.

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

The backend suite loads real supplied Objective 2 assets, including NB04 inference, and Objective 4 tests load all four Git LFS checkpoints before exercising image/audio model shapes and preprocessing. Objective 1 has checkpoint, upload, pipeline, and diagnostic-rendering tests, but successful inference with a suitable real pilot recording has not been validated. Objective 4 fusion labels and training targets remain unvalidated; review the module disclaimer before interpreting any output.

## Adding Objective 6

Objective 6 owns `backend/services/objective6/`, `frontend/src/modules/objective6/`, `tests/objective6/`, and any module-specific runtime assets. Add real features only; its module README files describe ownership and registration. Register its backend router in `backend/main.py`; add one navigation/module entry in the frontend composition layer and use `frontend/src/shared/api/client.js` for transport. Keep service logic, views, styles, assets, and tests inside the module. Preserve existing routes and response behavior. Full instructions and a review checklist are in [docs/integration/student-module-contract.md](docs/integration/student-module-contract.md).
