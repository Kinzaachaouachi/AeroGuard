from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any


_INPUT_DATA_MARKER = "INPUT_DATA_JSON:\n"
# Ollama's grammar converter rejects some JSON Schema keywords. These limits
# are still enforced by Pydantic validation after the response is generated.
_OLLAMA_UNSUPPORTED_SCHEMA_KEYS = frozenset({"maxLength"})


def _ollama_grammar_schema(value: Any) -> Any:
    """Return a copy of a JSON schema without keywords Ollama cannot compile."""
    if isinstance(value, dict):
        return {
            key: _ollama_grammar_schema(item)
            for key, item in value.items()
            if key not in _OLLAMA_UNSUPPORTED_SCHEMA_KEYS
        }
    if isinstance(value, list):
        return [_ollama_grammar_schema(item) for item in value]
    return value


def _strict_schema(value: Any) -> Any:
    """Return a strict-mode JSON schema declaring additionalProperties on every object.

    Groq rejects strict structured outputs with HTTP 400 when any object node
    (including Pydantic ``$defs``) omits ``additionalProperties: false``.
    """
    if isinstance(value, dict):
        result = {key: _strict_schema(item) for key, item in value.items()}
        if result.get("type") == "object":
            result.setdefault("additionalProperties", False)
        return result
    if isinstance(value, list):
        return [_strict_schema(item) for item in value]
    return value


class LLMConfigurationError(ValueError):
    """The selected provider cannot be configured from the supplied settings."""


class LLMProviderError(RuntimeError):
    """A configured provider failed to return a usable structured response."""


def _prompt_input_data(prompt: str) -> dict[str, Any]:
    if _INPUT_DATA_MARKER not in prompt:
        return {}
    try:
        value = json.loads(prompt.split(_INPUT_DATA_MARKER, 1)[1])
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class LLMProvider(ABC):
    @abstractmethod
    def complete_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Return a provider response conforming to the supplied JSON schema."""


class MockLLMProvider(LLMProvider):
    def complete_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if images:
            raise LLMProviderError("The mock language model cannot inspect attached images.")
        properties = schema.get("properties", {})
        context = _prompt_input_data(prompt)
        if "design_objective" in properties:
            return self._mock_requirements_extraction(context)
        if "critical_missing_information" in properties:
            return self._mock_completeness_review(context)
        if "structural_risks" in properties:
            return self._mock_structural_guidance(context)
        if "material_properties" in properties:
            return self._mock_material_guidance(context)
        if "tradeoffs" in properties:
            return self._mock_optimization_guidance(context)
        if "evidence_findings" in properties:
            return self._mock_aerodynamic_guidance(context)
        if "assistant_message" in properties:
            return self._mock_requirements_conversation()
        return {
            "domain": "requirements",
            "workflow": "requirements_validation",
            "summary": "The request requires structured requirements extraction and independent validation.",
            "approval_required": False,
        }

    @staticmethod
    def _mock_requirements_conversation() -> dict[str, Any]:
        """Explicit mock provider: no fake engineering analysis is fabricated."""
        return {
            "assistant_message": (
                "The mock LLM provider is active and cannot perform requirements "
                "interpretation. Configure a real LLM provider (Ollama or OpenRouter) "
                "for conversational requirements analysis. No values were changed."
            ),
            "updates": [],
            "clarification_questions": [],
            "conflicts": [],
        }

    @staticmethod
    def _mock_requirements_extraction(context: dict[str, Any]) -> dict[str, Any]:
        def as_list(value: Any) -> list[Any]:
            if value is None:
                return []
            return value if isinstance(value, list) else [value]

        request = str(context.get("user_request", ""))
        specification = context.get("design_specification", {})
        if not isinstance(specification, dict):
            specification = {}

        classified_keys = {
            "design_objective", "explicit_requirements", "numerical_parameters",
            "constraints_and_limitations", "constraints", "available_specifications",
            "assumptions", "missing_information", "ambiguities", "potential_contradictions",
        }
        supplied_specs = specification.get("available_specifications")
        if supplied_specs is None:
            supplied_specs = [
                f"{key}: {json.dumps(value, sort_keys=True, ensure_ascii=False)}"
                for key, value in sorted(specification.items())
                if key not in classified_keys
            ]

        numerical_parameters = []
        for item in as_list(specification.get("numerical_parameters")):
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            value = item.get("value")
            if name is None or value is None:
                continue
            unit = item.get("unit")
            numerical_parameters.append({
                "name": str(name),
                "value": str(value),
                "unit": str(unit) if unit is not None else None,
                "source_text": str(item.get("source_text") or f"{name}: {value}" + (f" {unit}" if unit else "")),
            })

        missing_information = [str(item) for item in as_list(specification.get("missing_information"))]
        if not any((
            as_list(specification.get("explicit_requirements")), numerical_parameters,
            as_list(specification.get("constraints_and_limitations")),
            as_list(specification.get("constraints")), as_list(supplied_specs),
        )) and not missing_information:
            missing_information.append(
                "The deterministic mock cannot extract measurable targets or operating conditions from free-text requests; provide them as structured design specifications."
            )

        return {
            "design_objective": str(specification.get("design_objective") or request),
            "explicit_requirements": [str(item) for item in as_list(specification.get("explicit_requirements"))],
            "numerical_parameters": numerical_parameters,
            "constraints_and_limitations": [str(item) for item in as_list(
                specification.get("constraints_and_limitations", specification.get("constraints"))
            )],
            "available_specifications": [str(item) for item in as_list(supplied_specs)],
            "assumptions": [str(item) for item in as_list(specification.get("assumptions"))],
            "missing_information": missing_information,
            "ambiguities": [str(item) for item in as_list(specification.get("ambiguities"))],
            "potential_contradictions": [str(item) for item in as_list(specification.get("potential_contradictions"))],
        }

    @staticmethod
    def _mock_completeness_review(context: dict[str, Any]) -> dict[str, Any]:
        extracted = context.get("requirements_extraction", {})
        if not isinstance(extracted, dict):
            extracted = {}
        missing = list(extracted.get("missing_information", []))
        contradictions = list(extracted.get("potential_contradictions", []))
        ambiguities = list(extracted.get("ambiguities", []))
        questions = [f"Please clarify: {issue}" for issue in dict.fromkeys(missing + contradictions + ambiguities)]
        critical = list(dict.fromkeys(missing + contradictions))
        sufficiently_specified = not critical and not ambiguities
        if sufficiently_specified:
            summary = "The supplied structured requirements contain no identified critical gaps or inconsistencies."
        else:
            summary = "Clarification is needed before proceeding to engineering analysis."
        return {
            "sufficiently_specified": sufficiently_specified,
            "critical_missing_information": critical,
            "optional_missing_information": [],
            "inconsistencies": contradictions,
            "clarification_questions": questions,
            "summary": summary,
        }

    @staticmethod
    def _mock_aerodynamic_guidance(context: dict[str, Any]) -> dict[str, Any]:
        retrieval = context.get("knowledge_retrieval", {})
        response = retrieval.get("response", {}) if isinstance(retrieval, dict) else {}
        citations = response.get("citations", []) if isinstance(response, dict) else []
        findings = []
        for citation in citations:
            if isinstance(citation, dict) and citation.get("citation_id"):
                findings.append({
                    "claim": str(citation.get("quote") or "Retrieved aerodynamic reference passage."),
                    "citation_ids": [str(citation["citation_id"])],
                })
        return {
            "evidence_findings": findings,
            "interpretations": [
                "The available inputs support screening-level review only; detailed aerodynamic predictions require an appropriate validated tool."
            ],
            "engineering_considerations": [
                "Confirm that geometry and flow-condition inputs match the intended operating case."
            ],
            "missing_information": [],
        }

    @staticmethod
    def _mock_structural_guidance(context: dict[str, Any]) -> dict[str, Any]:
        retrieval = context.get("knowledge_retrieval", {})
        response = retrieval.get("response", {}) if isinstance(retrieval, dict) else {}
        citations = response.get("citations", []) if isinstance(response, dict) else []
        findings = []
        for citation in citations:
            if isinstance(citation, dict) and citation.get("citation_id"):
                findings.append({
                    "claim": str(citation.get("quote") or "Retrieved structural reference passage."),
                    "citation_ids": [str(citation["citation_id"])],
                })
        return {
            "evidence_findings": findings,
            "interpretations": [
                "The supplied values support screening calculations only; detailed structural behavior requires a verified analysis tool."
            ],
            "engineering_considerations": [
                "Confirm load cases, supports, section properties, and matching material allowables."
            ],
            "structural_risks": ["Unspecified load cases may omit a governing structural condition."],
            "missing_information": [],
        }

    @staticmethod
    def _mock_material_guidance(context: dict[str, Any]) -> dict[str, Any]:
        retrieval = context.get("knowledge_retrieval", {})
        response = retrieval.get("response", {}) if isinstance(retrieval, dict) else {}
        citations = response.get("citations", []) if isinstance(response, dict) else []
        findings = []
        for citation in citations:
            if isinstance(citation, dict) and citation.get("citation_id"):
                findings.append({
                    "claim": str(citation.get("quote") or "Retrieved material reference passage."),
                    "citation_ids": [str(citation["citation_id"])],
                })
        return {
            "evidence_findings": findings,
            "material_candidates": [],
            "material_properties": [],
            "interpretations": [
                "Material suitability depends on component requirements and explicitly sourced property values."
            ],
            "manufacturing_considerations": [
                "Confirm manufacturing route, process limits, and material availability for the component."
            ],
            "missing_information": [],
            "material_risks": ["No material certification or qualification conclusion is available."],
        }

    @staticmethod
    def _mock_optimization_guidance(context: dict[str, Any]) -> dict[str, Any]:
        retrieval = context.get("retrieval", {})
        response = retrieval.get("response", {}) if isinstance(retrieval, dict) else {}
        citations = response.get("citations", []) if isinstance(response, dict) else []
        findings = []
        for citation in citations:
            if isinstance(citation, dict) and citation.get("citation_id"):
                findings.append({
                    "claim": str(citation.get("quote") or "Retrieved optimization reference passage."),
                    "citation_ids": [str(citation["citation_id"])],
                })
        return {
            "evidence_findings": findings,
            "interpretations": [
                "Review each objective and constraint independently; a lower value for one objective does not establish an overall optimum."
            ],
            "tradeoffs": [
                "Competing performance objectives may require additional comparable candidate data before a design decision."
            ],
            "missing_information": [],
        }


class HTTPJSONProvider(LLMProvider):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        protocol: str = "ollama",
        provider_name: str | None = None,
    ) -> None:
        if protocol not in {"ollama", "openai-compatible"}:
            raise LLMConfigurationError(f"Unsupported HTTP LLM protocol: {protocol}")
        if not base_url or not base_url.strip():
            raise LLMConfigurationError("LLM_BASE_URL must not be empty.")
        if not model or not model.strip():
            raise LLMConfigurationError("LLM_MODEL must not be empty.")
        parsed_url = urllib.parse.urlsplit(base_url.strip())
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise LLMConfigurationError("LLM_BASE_URL must be an absolute HTTP or HTTPS URL.")
        self.base_url = self._endpoint(base_url.strip().rstrip("/"), protocol)
        self.model = model
        self.api_key = api_key
        self.protocol = protocol
        self.provider_name = provider_name
        # Cloudflare-protected endpoints (notably Groq) reject Python's default
        # Python-urllib User-Agent with HTTP 403 error 1010.
        display_names = {
            "groq": "Groq",
            "nvidia": "NVIDIA NIM",
            "openrouter": "OpenRouter",
            "ollama": "Ollama",
        }
        self.display_name = display_names.get(provider_name or "", "") or (
            "Ollama" if protocol == "ollama" else "OpenRouter"
        )
        self.last_provider_info: dict[str, Any] | None = None

    @staticmethod
    def _endpoint(base_url: str, protocol: str) -> str:
        if protocol == "ollama":
            if base_url.endswith("/api/chat"):
                return base_url
            return f"{base_url}/api/chat" if not base_url.endswith("/api") else f"{base_url}/chat"
        if base_url.endswith("/chat/completions"):
            return base_url
        return f"{base_url}/chat/completions"

    def complete_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        image_inputs = images or []
        user_content: str | list[dict[str, Any]] = prompt
        if image_inputs and self.protocol == "ollama":
            message: dict[str, Any] = {
                "role": "user",
                "content": prompt,
                "images": [image["data_base64"] for image in image_inputs],
            }
        elif image_inputs:
            user_content = [{"type": "text", "text": prompt}]
            user_content.extend(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image['mime_type']};base64,{image['data_base64']}"
                    },
                }
                for image in image_inputs
            )
            message = {"role": "user", "content": user_content}
        else:
            message = {"role": "user", "content": user_content}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message],
            "stream": False,
        }
        if self.protocol == "ollama":
            payload["format"] = _ollama_grammar_schema(schema)
            payload["options"] = {"temperature": 0}
        else:
            sent_schema = _strict_schema(schema) if self.provider_name == "groq" else schema
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "structured_response", "strict": True, "schema": sent_schema},
            }
            payload["temperature"] = 0
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AeroGuard-Orchestration/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.base_url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()[:400]
            except Exception:
                body = ""
            detail = f" ({body})" if body else ""
            raise LLMProviderError(f"{self.display_name} returned HTTP {exc.code}{detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMProviderError(f"Could not connect to {self.display_name} at {self.base_url}.") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"{self.display_name} returned an invalid JSON response envelope.") from exc

        try:
            if self.protocol == "ollama":
                content = response_payload["message"]["content"]
            else:
                content = response_payload["choices"][0]["message"]["content"]
            result = json.loads(content) if isinstance(content, str) else content
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"{self.display_name} returned an invalid structured response.") from exc
        if not isinstance(result, dict):
            raise LLMProviderError(f"{self.display_name} structured response must be a JSON object.")
        self.last_provider_info = {
            "provider": self.provider_name or ("ollama" if self.protocol == "ollama" else "openai-compatible"),
            "model": self.model,
            "fallback_used": False,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return result
