"""Integration check: importing the Objective 3 router and calling GET /status must stay cheap.

`inference/__init__.py` -> `engine.py` used to do `from . import architecture, preprocess` at
module level, and `architecture.py` does `import torch` at module level (it defines
`nn.Module` subclasses) -- so merely importing the `inference` package (which
`service.py::_inference_hook()` does defensively on every `/status` call) pulled torch into the
process (~3.4s on this machine) even though `engine_status()` itself never deserializes
anything. Fixed by deferring the `architecture` import to inside `LevelBEngine._load()`.

This must be checked in a fresh subprocess (once a test module in the same pytest session has
imported torch/xgboost for an unrelated reason, `sys.modules` would show a false pass).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_CHECK_SCRIPT = """
import sys
import backend.services.objective3.router  # noqa: F401
from backend.services.objective3.router import get_objective3_service
from fastapi import FastAPI
from fastapi.testclient import TestClient

app = FastAPI()
app.include_router(backend.services.objective3.router.router)
with TestClient(app) as client:
    response = client.get("/api/objective3/status")
assert response.status_code == 200, response.text

heavy = sorted(m for m in ("torch", "xgboost") if m in sys.modules)
print("HEAVY_MODULES=" + ",".join(heavy))
print("STATUS_OK")
"""


def test_import_router_and_call_status_does_not_import_torch_or_xgboost():
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_SCRIPT],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "STATUS_OK" in result.stdout
    heavy_line = next(line for line in result.stdout.splitlines() if line.startswith("HEAVY_MODULES="))
    heavy = heavy_line.split("=", 1)[1]
    assert heavy == "", f"importing router + calling /status pulled in heavy module(s): {heavy}"
