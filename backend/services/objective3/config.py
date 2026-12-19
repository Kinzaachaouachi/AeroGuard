"""Objective 3 module configuration.

All paths are resolved from this file's own location (never the process's
current working directory), per the student-module integration contract.
Nothing here deserializes a bundle asset; this module only computes paths
and reads environment variables (and the project's own `.env`, exactly the
way `backend/services/objective2/service.py` already does).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# backend/services/objective3/config.py -> parents[0]=objective3, [1]=services,
# [2]=backend, [3]=repo root.
ROOT = Path(__file__).resolve().parents[3]

# Load the project root configuration without replacing explicitly supplied
# process environment values. No configuration values are logged or returned.
load_dotenv(ROOT / ".env", override=False)

DATA_DIR = ROOT / "data" / "objective3"
ASSETS_DIR = ROOT / "assets" / "models" / "objective3"

FLIGHTS_CSV = DATA_DIR / "flights.csv"
WEATHER_CSV = DATA_DIR / "weather_readable.csv"
CHAINS_JSON = DATA_DIR / "chains.json"
CONTRIBS_JSON = DATA_DIR / "xgboost_contribs.json"
FEATURE_ORDER_JSON = DATA_DIR / "xgboost_feature_order.json"
DAY_SELECTION_JSON = DATA_DIR / "day_selection.json"
THRESHOLDS_JSON = ASSETS_DIR / "thresholds.json"
BUNDLE_MANIFEST_JSON = ASSETS_DIR / "bundle_manifest.json"

# xgboost_features.csv is not strictly part of the "bundle" loaded on first data
# request; it backs top_reasons feature *values* only and is indexed lazily,
# the first time a flight-detail request actually needs it.
XGB_FEATURES_CSV = DATA_DIR / "xgboost_features.csv"

# Level B's unrounded production predictions (owned by the inference module's own export
# tool), read here only for tiering -- see `service.py::_load()`'s tier-authority comment.
# `flights.csv`'s `pred_production_late15` is rounded to 4 decimals, which can flip a tier for
# a flight whose probability sits within CSV-rounding distance of a threshold; the full-precision
# column removes that artifact. Optional: Level A keeps working unchanged if this file is absent.
LEVEL_B_DIR = DATA_DIR / "level_b"
LEVEL_B_FULL_PRECISION_CSV = LEVEL_B_DIR / "predictions_full_precision.csv"

# Assets reported by GET /status (name -> absolute path). Order matches the
# contract's illustrative asset list.
STATUS_ASSETS: list[tuple[str, Path]] = [
    ("flights.csv", FLIGHTS_CSV),
    ("weather_readable.csv", WEATHER_CSV),
    ("chains.json", CHAINS_JSON),
    ("xgboost_contribs.json", CONTRIBS_JSON),
    ("xgboost_feature_order.json", FEATURE_ORDER_JSON),
    ("xgboost_features.csv", XGB_FEATURES_CSV),
    ("day_selection.json", DAY_SELECTION_JSON),
    ("thresholds.json", THRESHOLDS_JSON),
    ("bundle_manifest.json", BUNDLE_MANIFEST_JSON),
]

# The 10 hub airports the bundle covers (id_origin values).
HUB_AIRPORTS = {"ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "CLT", "LAS", "PHX", "SEA"}

GROQ_MODEL_DEFAULT = "openai/gpt-oss-20b"
LLM_TIMEOUT_SECONDS = 20.0
# One retry beyond the first attempt (two attempts total) before falling back
# to the deterministic template.
LLM_MAX_ATTEMPTS = 2


_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def is_real_file(path: Path) -> bool:
    """True for a real asset; False when missing or when it is only a Git LFS pointer
    (a fresh clone without `git lfs pull`)."""
    if not path.is_file():
        return False
    if path.stat().st_size > 1024:
        return True
    with path.open("rb") as handle:
        return not handle.read(len(_LFS_POINTER_PREFIX)).startswith(_LFS_POINTER_PREFIX)


def relative_path(path: Path) -> str:
    """Render an absolute asset path as a forward-slash repo-relative string."""
    try:
        rel = path.relative_to(ROOT)
    except ValueError:
        return str(path)
    return str(rel).replace(os.sep, "/")


def groq_api_key() -> str | None:
    value = os.getenv("GROQ_API_KEY", "").strip()
    return value or None


def groq_model() -> str:
    value = os.getenv("GROQ_MODEL", "").strip()
    return value or GROQ_MODEL_DEFAULT
