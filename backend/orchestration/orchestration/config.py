from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, Field


DEFAULT_FRONTEND_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)


def _setting(name: str, legacy_name: str | None = None, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None and legacy_name:
        value = os.getenv(legacy_name)
    return value if value is not None else default


def _optional_path_setting(name: str) -> Path | None:
    value = os.getenv(name)
    return Path(value).expanduser() if value and value.strip() else None


def parse_frontend_origins(value: str | None) -> list[str]:
    """Parse a comma-separated CORS origin list.

    Wildcards are rejected so the API cannot be exposed to every origin by
    accident. A trailing slash is tolerated and removed.
    """
    if value is None or not value.strip():
        return list(DEFAULT_FRONTEND_ORIGINS)

    origins: list[str] = []
    for raw in value.split(","):
        origin = raw.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*":
            raise ValueError("Wildcard CORS origins are not permitted; configure explicit origins.")
        parsed = urlparse(origin)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError(
                f"Invalid CORS origin {raw!r}; expected scheme://host[:port]."
            )
        origins.append(f"{parsed.scheme}://{parsed.netloc}")

    if not origins:
        raise ValueError("At least one CORS origin must be configured.")
    return origins


class Settings(BaseModel):
    db_path: Path = Field(default_factory=lambda: Path(
        os.getenv("AEROGUARD_DB_PATH", "./data/orchestrator.db")
    ))
    knowledge_url: str | None = Field(
        default_factory=lambda: _setting("KNOWLEDGE_API_URL", "AEROGUARD_KNOWLEDGE_URL")
    )
    freecad_cmd: Path | None = Field(default_factory=lambda: _optional_path_setting("FREECAD_CMD"))
    gmsh_cmd: Path | None = Field(default_factory=lambda: _optional_path_setting("GMSH_CMD"))
    sculta_cmd: Path | None = Field(default_factory=lambda: _optional_path_setting("SCULTA_CMD"))
    openfoam_wsl_exe: Path | None = Field(default_factory=lambda: _optional_path_setting("OPENFOAM_WSL_EXE"))
    openfoam_wsl_distro: str | None = Field(default_factory=lambda: _setting("OPENFOAM_WSL_DISTRO"))
    openfoam_bashrc: str | None = Field(default_factory=lambda: _setting("OPENFOAM_BASHRC"))
    ccx_cmd: Path | None = Field(default_factory=lambda: _optional_path_setting("CCX_CMD"))
    llm_provider: str = Field(
        default_factory=lambda: _setting("LLM_PROVIDER", "AEROGUARD_LLM_PROVIDER", "ollama") or "ollama"
    )
    llm_model: str | None = Field(
        default_factory=lambda: _setting("LLM_MODEL", "AEROGUARD_LLM_MODEL")
    )
    llm_base_url: str | None = Field(
        default_factory=lambda: _setting("LLM_BASE_URL", "AEROGUARD_LLM_BASE_URL")
    )
    llm_api_key: str | None = Field(
        default_factory=lambda: _setting("LLM_API_KEY", "AEROGUARD_LLM_API_KEY")
    )
    llm_fallback_model: str | None = Field(
        default_factory=lambda: _setting("LLM_FALLBACK_MODEL", "AEROGUARD_LLM_FALLBACK_MODEL")
    )
    llm_fallback_base_url: str | None = Field(
        default_factory=lambda: _setting("LLM_FALLBACK_BASE_URL", "AEROGUARD_LLM_FALLBACK_BASE_URL")
    )
    groq_api_key: str | None = Field(
        default_factory=lambda: _setting("GROQ_API_KEY")
    )
    groq_model: str = Field(
        default_factory=lambda: (_setting("GROQ_MODEL") or "openai/gpt-oss-120b")
    )
    groq_base_url: str = Field(
        default_factory=lambda: (_setting("GROQ_BASE_URL") or "https://api.groq.com/openai/v1")
    )
    approval_token: str | None = Field(
        default_factory=lambda: _setting("AEROGUARD_APPROVAL_TOKEN")
    )
    frontend_origins: list[str] = Field(
        default_factory=lambda: parse_frontend_origins(
            os.getenv("AEROGUARD_FRONTEND_ORIGINS")
        )
    )
