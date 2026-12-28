from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.parse
import urllib.request

from pydantic import ValidationError

from .schemas import KnowledgeRequest, KnowledgeResponse


class KnowledgeServiceError(RuntimeError):
    """The configured Knowledge API did not return a usable retrieval result."""


class KnowledgeClient:
    def __init__(self, base_url: str | None, timeout_seconds: float = 15.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("Knowledge API timeout must be positive.")
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout_seconds = timeout_seconds
        if self.base_url:
            parsed = urllib.parse.urlsplit(self.base_url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.username
                or parsed.password
            ):
                raise ValueError(
                    "KNOWLEDGE_API_URL must be an absolute HTTP or HTTPS URL without embedded credentials."
                )

    def query(self, request: KnowledgeRequest) -> KnowledgeResponse:
        """Synchronously query RAG for use by the current synchronous graph nodes."""
        if not self.base_url:
            raise KnowledgeServiceError("KNOWLEDGE_API_URL is not configured.")

        body = json.dumps(request.model_dump(mode="json", exclude_none=True)).encode("utf-8")
        api_request = urllib.request.Request(
            f"{self.base_url}/retrieval/search",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(api_request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise KnowledgeServiceError("Knowledge API returned an invalid retrieval response object.")
            return KnowledgeResponse.model_validate(payload)
        except urllib.error.HTTPError as exc:
            raise KnowledgeServiceError(f"Knowledge API returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise KnowledgeServiceError("Unable to connect to the configured Knowledge API.") from exc
        except (UnicodeDecodeError, json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise KnowledgeServiceError("Knowledge API returned an invalid retrieval response.") from exc

    async def aquery(self, request: KnowledgeRequest) -> KnowledgeResponse:
        """Run retrieval without blocking an asynchronous caller's event loop."""
        return await asyncio.to_thread(self.query, request)
