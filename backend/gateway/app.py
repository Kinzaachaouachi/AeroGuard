"""Route both local AEROguard APIs through one browser-facing port."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask


RESEARCH_API = os.getenv("AEROGUARD_RESEARCH_API_URL", "http://127.0.0.1:8001").rstrip("/")
ORCHESTRATION_API = os.getenv(
    "AEROGUARD_ORCHESTRATION_API_URL", "http://127.0.0.1:8002"
).rstrip("/")
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=8, read=300, write=300, pool=10),
        trust_env=False,
    )
    try:
        yield
    finally:
        await app.state.client.aclose()


app = FastAPI(title="AeroGuard Shared API Gateway", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)


def _upstream_for(path: str) -> str:
    """Keep the engineering API namespace distinct from research API paths."""
    if (
        path == "health"
        or path == "docs"
        or path == "redoc"
        or path == "openapi.json"
        or path == "api/v1"
        or path.startswith("api/v1/")
    ):
        return ORCHESTRATION_API
    return RESEARCH_API


@app.api_route(
    "/{path:path}",
    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
)
async def proxy(request: Request, path: str):
    upstream = _upstream_for(path)
    target = f"{upstream}/{path}"
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "host"
    }
    client: httpx.AsyncClient = request.app.state.client

    try:
        upstream_request = client.build_request(
            request.method,
            target,
            params=request.query_params,
            headers=headers,
            content=request.stream(),
        )
        response = await client.send(upstream_request, stream=True)
    except httpx.RequestError as exc:
        return JSONResponse(
            status_code=502,
            content={
                "detail": "An upstream AeroGuard API is unavailable.",
                "upstream": "orchestration" if upstream == ORCHESTRATION_API else "research",
                "error": type(exc).__name__,
            },
        )

    response_headers = {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }
    return StreamingResponse(
        response.aiter_raw(),
        status_code=response.status_code,
        headers=response_headers,
        background=BackgroundTask(response.aclose),
    )
