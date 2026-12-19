"""Shared fixtures for Objective 3 tests.

Builds a minimal FastAPI app with only the Objective 3 router (not
`backend.main`, which eagerly owns Objective 1/2 state via the top-level
`tests/conftest.py` autouse fixture regardless of which test file runs —
that fixture is out of this module's control and is left untouched).
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.services.objective3 import explain, service
from backend.services.objective3.router import router


@pytest.fixture(autouse=True)
def _reset_objective3_module_state(monkeypatch):
    """Objective3Service is a lazily-created module-level singleton (by
    design, matching the contract's dependency-injection shape) and the LLM
    explanation cache is also module-level. Reset both before every test so
    tests cannot see each other's loaded bundle / cached explanations /
    GROQ_API_KEY.
    """

    monkeypatch.setattr(service, "_singleton", None)
    explain.clear_cache()
    yield
    monkeypatch.setattr(service, "_singleton", None)
    explain.clear_cache()


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.include_router(router)
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


@pytest.fixture
def no_groq_key(monkeypatch):
    """Remove GROQ_API_KEY from the environment for this test."""

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    yield
