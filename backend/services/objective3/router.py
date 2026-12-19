"""Objective 3 FastAPI router. See `API_CONTRACT.md` for the exact shapes.

The router never constructs the service eagerly: `get_objective3_service`
prefers `request.app.state.objective3_service` (so `backend/main.py` can
construct it in its own lifespan later, exactly like Objective 2's
`InvestigationService`), and otherwise falls back to a lazily-created,
thread-safe module-level singleton. Either way, the *data bundle* itself is
only loaded by `Objective3Service.ensure_loaded()`, called from inside the
handlers that actually need flight data -- never from `/status` and never
from the dependency itself.
"""

from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from . import explain
from .schemas import (
    AirportsResponse,
    DaysResponse,
    ExplainRequest,
    ExplainResponse,
    FlightDetailResponse,
    FlightsResponse,
    StatusResponse,
)
from .service import BundleUnavailable, NotFoundError, Objective3Service, _validate_airport, _validate_date, _validate_flight_key, get_singleton

router = APIRouter(prefix="/api/objective3", tags=["objective3"])

_dependency_lock = threading.Lock()


def get_objective3_service(request: Request) -> Objective3Service:
    existing = getattr(request.app.state, "objective3_service", None)
    if existing is not None:
        return existing
    return get_singleton()


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


def _not_found(exc: Exception) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


def _unavailable(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


@router.get("/status", response_model=StatusResponse)
def get_status(service: Objective3Service = Depends(get_objective3_service)) -> dict[str, Any]:
    return service.status()


@router.get("/days", response_model=DaysResponse)
def get_days(service: Objective3Service = Depends(get_objective3_service)) -> dict[str, Any]:
    try:
        return {"days": service.days()}
    except BundleUnavailable as exc:
        raise _unavailable(exc) from exc


@router.get("/airports", response_model=AirportsResponse)
def get_airports(
    date: str | None = Query(default=None),
    service: Objective3Service = Depends(get_objective3_service),
) -> dict[str, Any]:
    if date is not None:
        try:
            _validate_date(date)
        except ValueError as exc:
            raise _bad_request(exc) from exc
    try:
        return service.airports(date)
    except BundleUnavailable as exc:
        raise _unavailable(exc) from exc
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/flights", response_model=FlightsResponse)
def get_flights(
    airport: str = Query(...),
    date: str = Query(...),
    service: Objective3Service = Depends(get_objective3_service),
) -> dict[str, Any]:
    try:
        _validate_airport(airport)
        _validate_date(date)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    try:
        return service.flights_for(airport, date)
    except BundleUnavailable as exc:
        raise _unavailable(exc) from exc
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/flights/{flight_key}", response_model=FlightDetailResponse)
def get_flight(
    flight_key: str,
    recompute: bool = Query(default=False),
    service: Objective3Service = Depends(get_objective3_service),
) -> dict[str, Any]:
    try:
        _validate_flight_key(flight_key)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    try:
        return service.get_flight_detail(flight_key, recompute=recompute)
    except BundleUnavailable as exc:
        raise _unavailable(exc) from exc
    except NotFoundError as exc:
        raise _not_found(exc) from exc


@router.post("/flights/{flight_key}/explain", response_model=ExplainResponse)
def explain_flight(
    flight_key: str,
    payload: ExplainRequest | None = None,
    service: Objective3Service = Depends(get_objective3_service),
) -> dict[str, Any]:
    try:
        _validate_flight_key(flight_key)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    try:
        detail = service.get_flight_detail(flight_key)
    except BundleUnavailable as exc:
        raise _unavailable(exc) from exc
    except NotFoundError as exc:
        raise _not_found(exc) from exc

    force_template = bool(payload.force_template) if payload is not None else False
    return explain.generate_explanation(flight_key, detail, force_template=force_template)
