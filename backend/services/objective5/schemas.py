from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AssetStatus(BaseModel):
    name: str
    path: str
    present: bool
    bytes: int | None = None


class Objective5Status(BaseModel):
    module: Literal["objective5"] = "objective5"
    ready: bool
    assets_ready: bool
    loaded: dict[str, bool]
    assets: list[AssetStatus]
    missing: list[str]
    dependencies: dict[str, bool]


class ImageResult(BaseModel):
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    anomaly: bool
    model: str
    contour_png_base64: str | None = None
    contour_zones: int | None = None
    contour_error: str | None = None


class SensorResult(BaseModel):
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    remaining_life_cycles: float
    status: Literal["CRITICAL ANOMALY", "EARLY DEGRADATION", "NORMAL"]
    model: str


class FusionResult(BaseModel):
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    image_weight: float = Field(ge=0, le=1)
    validation_pr_auc: float = Field(ge=0, le=1)
    status: Literal["ANOMALY", "NORMAL"]


class AnalysisResponse(BaseModel):
    workflow: Literal["image", "sensor", "multimodal"]
    status: str
    summary: str
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    image: ImageResult | None = None
    sensor: SensorResult | None = None
    fusion: FusionResult | None = None
    disclaimer: str
