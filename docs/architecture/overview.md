# Architecture overview

AEROguard is a modular monolith: `backend/main.py` composes one FastAPI app and owns shared middleware/lifespan; `backend/services/objectiveN/` owns each backend module's router, schemas, service, and assets configuration. `frontend/src/app/` composes the application shell and navigation; `frontend/src/modules/objectiveN/` owns module views and styles. `frontend/src/shared/` contains cross-module transport and UI primitives.

The implemented routes remain `/api/objective1/...` and the existing Objective 2 `/api/...` routes. Keep module services lazily initialized through FastAPI lifespan/dependencies. Do not load datasets or checkpoints during module import or health requests. Module-owned configuration and assets use project-root-resolved paths. See the student module contract for the registration sequence.
