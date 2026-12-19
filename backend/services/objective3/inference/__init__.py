"""Objective 3 - Level B real inference package.

Nothing here is imported or evaluated at import time beyond plain class/function definitions:
every model file is opened lazily, the first time `get_engine().predict(...)` (or any other
engine method) is actually called, behind a threading.Lock (see `engine.py`).

Public API (see engine.py for exact signatures):
    engine_status() -> dict          cheap (stat only, no deserialization)
    get_engine() -> LevelBEngine      thread-safe singleton
    LevelBEngine.predict(flight_keys) -> dict[key, {"xgboost":..., "fusion":..., "production":...}]
    LevelBEngine.recompute(flight_key) -> dict (matches API_CONTRACT.md's inference.recomputed)
    LevelBEngine.xgb_contribs(flight_key) -> dict
"""
from .engine import LevelBEngine, engine_status, get_engine

__all__ = ["LevelBEngine", "engine_status", "get_engine"]
