from fastapi import APIRouter, HTTPException, Query, Request

from .schemas import HistoricalRequest, NarrativeRequest, ReportRequest
from .service import InvestigationService
from .multimodal import MultimodalUnavailable, capability_status

router = APIRouter(tags=["objective2"])


def _service(request: Request) -> InvestigationService:
    current = getattr(request.app.state, "investigation_service", None)
    if current is None:
        raise RuntimeError("The investigation service is unavailable outside application lifespan.")
    return current


@router.get("/api/health")
def health(request: Request):
    current = _service(request)
    multimodal = capability_status(current.multimodal)
    return {"status": "ok", "api": "available", "historical_events": len(current.events), "hazard_classes": len(current.vocabulary), "severity_loaded": current.severity_model is not None, "narrative_extraction": current.extraction_configuration, "optional_providers": {"narrative_extraction": current.extraction_configuration, "multimodal_hazard": multimodal}, "multimodal_hazard": multimodal}


@router.get("/api/investigation/multimodal-status")
def multimodal_status(request: Request):
    return capability_status(_service(request).multimodal)


@router.get("/api/events/search")
def search_events(request: Request, q: str = Query(default="", max_length=300), limit: int = Query(default=12, ge=1, le=100), offset: int = Query(default=0, ge=0), year: str | None = Query(default=None, max_length=4), aircraft: str | None = Query(default=None, max_length=100), location: str | None = Query(default=None, max_length=100), event_type: str | None = Query(default=None, max_length=20), severity: str | None = Query(default=None, max_length=20), weather: str | None = Query(default=None, max_length=20)):
    return _service(request).search_page(q, limit, offset, year, aircraft, location, event_type, severity, weather)


@router.get("/api/events/filters")
def event_search_filters(request: Request):
    return _service(request).search_filters()


@router.get("/api/events/{ev_id}/similar")
def similar_events(ev_id: str, request: Request, limit: int = Query(default=5, ge=1, le=20)):
    result = _service(request).similar_cases_for(ev_id, limit=limit)
    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["reason"])
    return result


@router.get("/api/events/{ev_id}")
def get_event(ev_id: str, request: Request):
    result = _service(request).historical(ev_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Event ID was not found in the supplied historical dataset.")
    return result


@router.post("/api/investigation/historical")
def investigate_historical(request: Request, payload: HistoricalRequest):
    try:
        result = _service(request).historical(payload.ev_id, hazard_method=payload.hazard_method)
    except MultimodalUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Event ID was not found in the supplied historical dataset.")
    return result


@router.post("/api/investigation/new-narrative")
def investigate_narrative(request: Request, payload: NarrativeRequest):
    try:
        return _service(request).new_narrative(payload.narrative, hazard_method=payload.hazard_method)
    except MultimodalUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/api/investigation/report")
def generate_report(request: Request, payload: ReportRequest):
    if payload.mode == "historical" and payload.ev_id:
        values = {"ev_id": payload.ev_id}
    elif payload.mode == "new_narrative" and payload.narrative:
        values = {"narrative": payload.narrative}
    else:
        raise HTTPException(status_code=422, detail="Provide mode=historical with ev_id, or mode=new_narrative with narrative.")
    try:
        return _service(request).report(payload.mode, values, snapshot=payload.snapshot)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/models/metrics")
def model_metrics(request: Request):
    return _service(request).metrics
