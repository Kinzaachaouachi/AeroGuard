"""Only Objective 6, for local smoke tests if the team assets are absent."""
from fastapi import FastAPI
from .router import router

app = FastAPI(title="AeroGuard Objective 6 isolated preview",
              description="Only Objective 6 is available; Objectives 1–5 are not loaded.")
app.include_router(router)
