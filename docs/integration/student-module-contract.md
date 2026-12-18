# Student module integration contract

Each of Objectives 3–6 is independently owned. Do not put feature logic in `backend/main.py`, `App.jsx`, or shared components merely for convenience.

## Backend

1. Implement router, `schemas.py`, `service.py`, focused configuration, and module tests under `backend/services/objectiveN/` and `tests/objectiveN/`.
2. Define request/response models in that module. Preserve existing Objective 1 and Objective 2 routes and response contracts.
3. Construct expensive data/model services in the FastAPI lifespan (`backend/main.py`) or via an injected dependency backed by `app.state`; the router must not initialize datasets/checkpoints at import time.
4. Add the module router in the central app composition and document its route prefix. Health/capability endpoints must distinguish missing assets, configured assets, and loaded models without deserializing large checkpoints on every request.
5. Resolve paths from `Path(__file__)` or an explicit module setting, never an assumed current working directory. Put runtime weights in `assets/models/objectiveN/`, research data in `research/objectiveN/`, and production input datasets in `data/objectiveN/`.

## Frontend

1. Add `frontend/src/modules/objectiveN/` with a module entry point, pages/components, local styles, and workflow tests.
2. Register one navigation entry and render the entry point from the application composition layer. Keep state transitions and API calls inside the module.
3. Use `frontend/src/shared/api/client.js`; do not create duplicate fetch/error/download plumbing. Keep loading, empty, unavailable, and error states explicit. Do not use placeholder or mock results in user-facing flows.
4. Use shared UI only when multiple modules need the same behavior. Keep feature styles scoped to the module.

## Review before integration

- Backend tests cover request validation, response shape, initialization, and at least one service workflow without external credentials.
- Frontend tests cover the key submission/search and error/result transitions.
- Check all source paths, environment names, and optional assets; include focused clean-install notes for unusual dependencies.
- Run Python compilation, full backend tests, frontend tests, and production build. Validate real-data/model workflows only where their required assets and credentials are available; label fixtures as fixtures.
- Update the README map and module notes without overwriting another student's data or model assets.
