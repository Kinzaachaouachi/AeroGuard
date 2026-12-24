"""Isolate the tested Python 3.12 Operations runtime from Python 3.10."""
from __future__ import annotations

import http.client
import json
import re
from dataclasses import dataclass

from .config import OPERATIONS_HOST, OPERATIONS_PORT, MAX_RESPONSE_BYTES
from .schemas import OperationsStatus


class OperationsUnavailable(Exception):
    pass


@dataclass(frozen=True)
class UpstreamResponse:
    status: int
    content_type: str
    body: bytes
    disposition: str | None = None


class OperationsService:
    """Only explicitly supported endpoints on the loopback Operations server."""
    def __init__(self, *, port: int = OPERATIONS_PORT):
        # Non-default port is only used by isolated test fixtures.
        self._port = port

    def _request(self, method: str, path: str, *, body: bytes | None = None,
                 timeout: float = 180) -> UpstreamResponse:
        allowed_get = path in {"/api/data", "/app.js", "/xai.png", "/modalities.png"} or bool(
            re.fullmatch(r"/(?:pdf|csv)/[0-9a-f]{32}", path))
        if not ((method == "GET" and allowed_get) or (method == "POST" and path == "/api/action")):
            raise ValueError("Unsupported Operations route.")
        connection = http.client.HTTPConnection(OPERATIONS_HOST, self._port, timeout=timeout)
        try:
            headers = {"Accept": "*/*"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            # No browser credentials, cookies, authorization headers or Origin
            # forwarded. Never follow redirects or take a URL from the caller.
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            if 300 <= response.status < 400:
                raise OperationsUnavailable("Unexpected redirect from Operations.")
            content = response.read(MAX_RESPONSE_BYTES + 1)
            if len(content) > MAX_RESPONSE_BYTES:
                raise OperationsUnavailable("Operations response exceeds the integration limit.")
            return UpstreamResponse(response.status, response.getheader("Content-Type", ""),
                                    content, response.getheader("Content-Disposition"))
        except (OSError, http.client.HTTPException) as exc:
            raise OperationsUnavailable("Operations is not responding on 127.0.0.1:8765. Start server_v91.py.") from exc
        finally:
            connection.close()

    def status(self) -> OperationsStatus:
        try:
            # These routes do not load the OpenAP catalog or execute the LLM.
            data = self._request("GET", "/api/data", timeout=3)
            script = self._request("GET", "/app.js", timeout=3)
        except OperationsUnavailable as exc:
            return OperationsStatus(status="unavailable", message=str(exc))
        try:
            obj = json.loads(data.body)
            if (data.status != 200 or script.status != 200 or not isinstance(obj, dict)
                    or not isinstance(obj.get("kpis"), dict)
                    or not isinstance(obj.get("sim_references"), list)
                    or not isinstance(obj.get("engine_present"), bool)
                    or b"function profileChart(" not in script.body
                    or b"function scenarioBars(" not in script.body):
                raise ValueError("Incompatible service")
        except (ValueError, UnicodeError):
            return OperationsStatus(status="incompatible", message="Port 8765 does not serve the expected Operations V9.1 interface. Stop the old server and start server_v91.py.")
        return OperationsStatus(status="ready", version="V9.1 (compatible interface)",
                                engine_detected=obj["engine_present"],
                                copilot_key_configured=obj.get("groq_ready") is True,
                                message="Operations V9.1 connected. Model and provider availability is checked by their own workflows.")

    def data(self) -> UpstreamResponse:
        return self._request("GET", "/api/data")

    def action(self, payload: bytes) -> UpstreamResponse:
        return self._request("POST", "/api/action", body=payload)

    def export(self, kind: str, token: str) -> UpstreamResponse:
        if kind not in {"pdf", "csv"} or not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("Invalid report identifier.")
        return self._request("GET", f"/{kind}/{token}")

    def image(self, name: str) -> UpstreamResponse:
        if name not in {"xai.png", "modalities.png"}:
            raise ValueError("Unsupported asset.")
        return self._request("GET", "/" + name)
