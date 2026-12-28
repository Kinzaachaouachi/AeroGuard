"""Run the AeroGuard orchestration API with local environment configuration.

Environment variables are loaded from ``AI-Orchestration/.env`` before the
application module is imported. Real process environment variables always win,
so container/CI deployments stay authoritative. Importing
``orchestration.api.main`` directly (for tests or embedding) does not trigger
``.env`` loading.
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn


def load_local_environment() -> Path | None:
    """Load the service ``.env`` file when python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - optional dependency
        return None
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
        return env_path
    return None


def main() -> None:
    load_local_environment()
    uvicorn.run(
        "orchestration.api.main:app",
        host=os.getenv("AEROGUARD_API_HOST", "127.0.0.1"),
        port=int(os.getenv("AEROGUARD_API_PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    main()
