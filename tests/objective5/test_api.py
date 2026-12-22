from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.services.objective5.router import router
from backend.services.objective5.schemas import AnalysisResponse, Objective5Status
from backend.services.objective5.service import Objective5Service


@pytest.fixture
def client():
    app = FastAPI()
    app.state.objective5_service = Objective5Service()
    app.include_router(router)
    return TestClient(app)


def test_status_is_lazy_and_has_a_stable_response_shape(client):
    response = client.get("/api/objective5/status")

    assert response.status_code == 200
    body = Objective5Status.model_validate(response.json())
    assert body.module == "objective5"
    assert body.loaded == {"image": False, "sensor": False, "fusion": False}
    assert body.assets
    assert all(asset.path.startswith("assets/models/objective5/") for asset in body.assets)


def test_analysis_requires_at_least_one_input(client):
    response = client.post("/api/objective5/analyze", data={})

    assert response.status_code == 422
    assert "Provide an inspection image" in response.json()["detail"]


def test_analysis_rejects_unsupported_image_extension(client):
    response = client.post(
        "/api/objective5/analyze",
        files={"image": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415


def test_analysis_rejects_invalid_image_before_loading_models(client):
    response = client.post(
        "/api/objective5/analyze",
        files={"image": ("engine.png", b"not an image", "image/png")},
    )

    assert response.status_code == 422
    assert "valid supported image" in response.json()["detail"]


def test_analysis_response_matches_the_declared_contract(monkeypatch):
    from backend.services.objective5 import service as service_module

    monkeypatch.setattr(
        service_module,
        "load_image_bundle",
        lambda directory: ({"img_size": 224}, {}, object()),
    )
    monkeypatch.setattr(
        service_module,
        "predict_image",
        lambda image, config, models, keras: {
            "probability": 0.2,
            "threshold": 0.6,
            "visible": False,
            "model": "test fixture",
        },
    )
    result = Objective5Service().analyze(image_bytes=b"test image")

    validated = AnalysisResponse.model_validate(result)
    assert validated.workflow == "image"
    assert validated.image is not None
    assert validated.image.anomaly is False
    assert validated.status == "NORMAL"


def test_invalid_sensor_encoding_is_reported_as_input_error():
    from backend.services.objective5.service import Objective5InputError

    with pytest.raises(Objective5InputError, match="parse the sensor CSV"):
        Objective5Service().analyze(sensor_csv=b"\xff")
