import pytest

from backend.main import app, service


@pytest.fixture(autouse=True)
def initialize_application_service():
    """Provide lifespan-equivalent state for legacy TestClient instances."""
    app.state.investigation_service = service.initialize()
    yield
    app.state.investigation_service = None
