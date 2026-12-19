"""Pydantic v2 response/request models for the Objective 3 API.

These mirror `backend/services/objective3/API_CONTRACT.md` field-for-field.
Shared by the backend router/service; the Level-B inference module and the
frontend module read the same contract but do not import this file.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# GET /status
# ---------------------------------------------------------------------------


class AssetStatus(BaseModel):
    name: str
    path: str
    present: bool
    bytes: int | None = None


class InferenceStatus(BaseModel):
    available: bool
    loaded: bool
    verified: bool | None = None
    detail: str | None = None


class LlmStatus(BaseModel):
    configured: bool
    model: str | None = None


class StatusResponse(BaseModel):
    module: Literal["objective3"] = "objective3"
    ready: bool
    loaded: bool
    level: Literal["A", "B"]
    assets: list[AssetStatus]
    missing: list[str]
    inference: InferenceStatus
    llm: LlmStatus
    production_run: str | None = None


# ---------------------------------------------------------------------------
# GET /days
# ---------------------------------------------------------------------------


class DayInfo(BaseModel):
    date: str
    kind: str
    label: str
    reason: str
    n_flights: int
    late_rate: float


class DaysResponse(BaseModel):
    days: list[DayInfo]


# ---------------------------------------------------------------------------
# GET /airports
# ---------------------------------------------------------------------------


class AirportInfo(BaseModel):
    code: str
    n_flights: int
    n_red: int
    n_orange: int
    n_green: int


class AirportsResponse(BaseModel):
    date: str | None = None
    airports: list[AirportInfo]


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


class Thresholds(BaseModel):
    orange: float
    red: float


class FlightListItem(BaseModel):
    flight_key: str
    airline: str
    flight_number: str
    origin: str
    dest: str
    tail: str | None = None
    sched_dep_utc: str
    sched_arr_utc: str
    pred_delay_min: float | None = None
    p_late15: float | None = None
    pred_next_delay_min: float | None = None
    alert: Literal["green", "orange", "red"]
    actual_dep_delay_min: float | None = None
    actual_late15: bool | None = None


# ---------------------------------------------------------------------------
# GET /flights
# ---------------------------------------------------------------------------


class FlightsCounts(BaseModel):
    green: int
    orange: int
    red: int


class FlightsResponse(BaseModel):
    airport: str
    date: str
    thresholds: Thresholds
    counts: FlightsCounts
    flights: list[FlightListItem]


# ---------------------------------------------------------------------------
# GET /flights/{flight_key}
# ---------------------------------------------------------------------------


class FlightDetail(FlightListItem):
    prev_flight_key: str | None = None
    day_type: str


class PredictionTriple(BaseModel):
    delay_min: float | None = None
    p_late15: float | None = None
    next_delay_min: float | None = None


class Prediction(BaseModel):
    production: PredictionTriple
    xgboost: PredictionTriple
    fusion: PredictionTriple


class Actual(BaseModel):
    dep_delay_min: float | None = None
    late15: bool | None = None
    next_dep_delay_min: float | None = None
    next_late15: bool | None = None
    cancelled: bool | None = None
    diverted: bool | None = None


class NextLeg(BaseModel):
    flight_key: str
    origin: str | None = None
    dest: str | None = None
    # `airline`/`flight_number`/`sched_dep_local_hhmm` are parsed straight out of
    # `flight_key` (format `YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM`) so they are
    # available even when the next leg itself is not `in_bundle` (and `dest` there has to
    # come from the same parse, since there is no bundle row to read it from).
    airline: str | None = None
    flight_number: str | None = None
    sched_dep_local_hhmm: str | None = None
    sched_dep_utc: str | None = None
    pred_delay_min: float | None = None
    actual_dep_delay_min: float | None = None
    in_bundle: bool


class ChainLeg(BaseModel):
    seq_pos: int
    flight_key: str
    origin: str | None = None
    dest: str | None = None
    status: str
    dep_delay_min: float | None = None
    arr_delay_min: float | None = None
    known_min_delay: float | None = None
    ground_after_min: float | None = None
    sched_duration_min: float | None = None
    hours_before_t_pred: float | None = None


class WeatherField(BaseModel):
    label: str
    unit: str
    value: Any = None


class WeatherSide(BaseModel):
    metar: dict[str, WeatherField] = Field(default_factory=dict)
    taf: dict[str, WeatherField] = Field(default_factory=dict)
    radar: dict[str, WeatherField] = Field(default_factory=dict)


class WeatherBlock(BaseModel):
    origin: WeatherSide
    dest: WeatherSide


class TopReason(BaseModel):
    feature: str
    label: str
    value: Any = None
    contribution_min: float
    direction: Literal["lowers", "raises"]


class InferenceInfo(BaseModel):
    level: Literal["A", "B"]
    recomputed: dict[str, Any] | None = None
    detail: str | None = None


class FlightDetailResponse(BaseModel):
    flight: FlightDetail
    alert: Literal["green", "orange", "red"]
    thresholds: Thresholds
    prediction: Prediction
    actual: Actual
    next_leg: NextLeg | None = None
    chain: list[ChainLeg]
    weather: WeatherBlock
    top_reasons: list[TopReason]
    inference: InferenceInfo


# ---------------------------------------------------------------------------
# POST /flights/{flight_key}/explain
# ---------------------------------------------------------------------------


class ExplainRequest(BaseModel):
    force_template: bool = False


class ExplainCheck(BaseModel):
    passed: bool
    numbers_in_text: list[float]
    unmatched: list[float]
    # Phrasing-level guard beyond plain number matching (e.g. "-0.2 minutes early", or
    # "arrive" wording about a departure-delay prediction) -- see
    # `explain.semantic_violations`. Empty list when none found.
    semantic_violations: list[str] = Field(default_factory=list)


class ExplainResponse(BaseModel):
    flight_key: str
    text: str
    source: Literal["llm", "template"]
    model: str | None = None
    check: ExplainCheck
    cached: bool
    fallback_reason: Literal["no_api_key", "llm_error", "number_check_failed", "forced"] | None = None
