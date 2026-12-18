from typing import Literal

from pydantic import BaseModel, Field


class HistoricalRequest(BaseModel):
    ev_id: str = Field(min_length=1, max_length=40)
    hazard_method: Literal["tfidf", "multimodal"] = "tfidf"


class NarrativeRequest(BaseModel):
    narrative: str = Field(min_length=1, max_length=100000)
    hazard_method: Literal["tfidf", "multimodal"] = "tfidf"


class ReportRequest(BaseModel):
    mode: str
    ev_id: str | None = None
    narrative: str | None = None
    # Exact response returned by the investigation endpoint and reviewed by the user.
    snapshot: dict | None = None

