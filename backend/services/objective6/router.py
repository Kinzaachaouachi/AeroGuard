from __future__ import annotations

import json
import re
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from pydantic import ValidationError

from .config import PREFIX, UI_DIR, MAX_REQUEST_BYTES
from .schemas import OperationsAction, OperationsStatus
from .service import OperationsService, OperationsUnavailable, UpstreamResponse

router = APIRouter(prefix=PREFIX, tags=["objective6"])
# Local-only transport. No authentication is added to the team app; run both
# Vite and uvicorn bound to loopback, not on a public/LAN interface.
LOCAL_ORIGINS = {
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:8000", "http://127.0.0.1:8000",
}
STATIC = {
    "index.html": "text/html",
    "app.js": "application/javascript",
    "style.css": "text/css",
    "style-v9-base.css": "text/css",
}
NO_CACHE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
       "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'self'; object-src 'none'; base-uri 'none'; form-action 'self'")


def guard(request: Request):
    # Restrict cross-origin browser requests, including those relayed by Vite.
    origin = request.headers.get("origin")
    if origin and origin not in LOCAL_ORIGINS:
        raise HTTPException(403, "Objective 6 is a local research workspace.")
    referer = request.headers.get("referer")
    if referer:
        from urllib.parse import urlsplit
        parsed = urlsplit(referer)
        if f"{parsed.scheme}://{parsed.netloc}" not in LOCAL_ORIGINS:
            raise HTTPException(403, "Objective 6 is a local research workspace.")
    # The host process is expected to be loopback-bound. Reject direct
    # non-loopback clients (proxied requests still need the browser guard).
    if request.client and request.client.host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(403, "Objective 6 is a local research workspace.")


def service(request: Request) -> OperationsService:
    return getattr(request.app.state, "objective6_service", None) or OperationsService()


def error_response(message: str, status: int):
    return JSONResponse({"error": message, "detail": message}, status_code=status, headers=NO_CACHE)


def forward(upstream: UpstreamResponse, expected: str, download: str | None = None):
    # Preserve genuine scientific response and error, not fabricated values.
    actual = upstream.content_type.split(";", 1)[0].strip().lower()
    if upstream.status != 200:
        if actual == "application/json":
            # Operations uses "error"; the shared React client reads "detail".
            # Keep the original status and information, exposing the same message.
            try:
                payload = json.loads(upstream.body)
            except (ValueError, UnicodeError):
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("error"), str) and not isinstance(payload.get("detail"), str):
                return JSONResponse({**payload, "detail": payload["error"]}, status_code=upstream.status, headers=NO_CACHE)
            return Response(upstream.body, status_code=upstream.status, media_type="application/json", headers=NO_CACHE)
        return error_response("Operations could not complete this request.", upstream.status)
    if actual != expected:
        return error_response("Unexpected response type from Operations.", 502)
    headers = dict(NO_CACHE)
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{download}"'
    return Response(upstream.body, status_code=200, media_type=upstream.content_type, headers=headers)


@router.get("/status", response_model=OperationsStatus)
def status(request: Request):
    guard(request)
    return service(request).status()


@router.get("/ui/")
def ui(request: Request):
    guard(request)
    return FileResponse(UI_DIR / "index.html", media_type="text/html", headers={**NO_CACHE, "Content-Security-Policy": CSP})


@router.get("/ui/{filename}")
def ui_asset(filename: str, request: Request):
    guard(request)
    if filename not in STATIC or filename == "index.html":
        raise HTTPException(404, "File unavailable.")
    return FileResponse(UI_DIR / filename, media_type=STATIC[filename], headers=NO_CACHE)


@router.get("/data")
def data(request: Request):
    guard(request)
    try:
        return forward(service(request).data(), "application/json")
    except OperationsUnavailable as exc:
        return error_response(str(exc), 503)


@router.post("/action")
async def action(request: Request):
    guard(request)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_REQUEST_BYTES:
            return error_response("Operations request exceeds 20 KB.", 413)
    try:
        # Validate allowed action but forward the original scientific values.
        # The underlying V9.1 engine remains the authority for its parameters.
        OperationsAction.model_validate_json(bytes(body))
    except ValidationError:
        return error_response("Invalid or unsupported Operations action.", 422)
    try:
        result = await run_in_threadpool(service(request).action, bytes(body))
        return forward(result, "application/json")
    except OperationsUnavailable as exc:
        return error_response(str(exc), 503)


@router.get("/reports/{kind}/{token}")
def report(kind: str, token: str, request: Request):
    guard(request)
    if kind not in {"pdf", "csv"} or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise HTTPException(404, "Invalid report identifier.")
    try:
        return forward(service(request).export(kind, token),
                       "application/pdf" if kind == "pdf" else "text/csv",
                       f"AeroGuard_{token[:8]}.{kind}")
    except OperationsUnavailable as exc:
        return error_response(str(exc), 503)


@router.get("/assets/{filename}")
def image(filename: str, request: Request):
    guard(request)
    if filename not in {"xai.png", "modalities.png"}:
        raise HTTPException(404, "Asset unavailable.")
    try:
        return forward(service(request).image(filename), "image/png")
    except OperationsUnavailable as exc:
        return error_response(str(exc), 503)
