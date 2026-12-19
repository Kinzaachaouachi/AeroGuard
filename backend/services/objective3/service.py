"""Objective 3 service: lazy, thread-safe access to the Level-A replay bundle.

Nothing here runs at import time beyond defining the class and small module
constants (see `config.py` for the one `.env` load, which is also how
`backend/services/objective2/service.py` behaves). The bundle itself
(`data/objective3/*` + `assets/models/objective3/thresholds.json`) is read
once, on the first request that actually needs flight data, guarded by a
lock with double-checked locking so concurrent requests only pay the load
cost once.

Level B (real-time inference) is an optional, separately-owned module
(`backend/services/objective3/inference/`). This service never imports it
except through the defensive hook in `_inference_hook()` — if that module
does not exist, or raises on import, Objective 3 silently stays at Level A.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger("aero.objective3")


class BundleUnavailable(RuntimeError):
    """Raised when a required bundle asset is missing or unreadable."""


class NotFoundError(LookupError):
    """Raised when a lookup key (date, airport, flight_key) is well-formed
    but not present in the loaded bundle."""


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------


def _clean(value: Any) -> Any:
    """Convert pandas/NumPy NaN to None and NumPy scalar types to native
    Python types (so the JSON encoder never sees e.g. numpy.int64)."""

    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _clean_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: _clean(value) for key, value in row.items()}


def _as_bool(value: Any) -> bool | None:
    value = _clean(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value == "True":
            return True
        if value == "False":
            return False
        return None
    try:
        return bool(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    value = _clean(value)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


FLIGHT_KEY_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})\|(?P<airline>[A-Z0-9]{1,3})\|(?P<number>\d{1,5})\|"
    r"(?P<origin>[A-Z]{3})\|(?P<dest>[A-Z]{3})\|(?P<hhmm>\d{4})$"
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
AIRPORT_RE = re.compile(r"^[A-Z]{3}$")

# Weather CSV columns whose source text is "True"/"False" mixed with blanks
# (pandas keeps these as `object` dtype instead of `bool` because of the
# NaNs); every other True/False-looking column in these two CSVs has no NaN
# and pandas already parses it to real `bool` on read.
_WEATHER_BOOL_TEXT_COLUMNS = (
    "x_d_metar_ts_weather",
    "x_d_metar_ts_remarks",
    "x_d_metar_precip",
    "x_d_taf_ts",
    "x_d_taf_precip",
)

# Non-weather XGBoost feature labels (x_* columns that are not x_o_*/x_d_*
# METAR/TAF/radar fields, which are labelled generically in
# `_prettify_feature` below).
_FEATURE_LABELS: dict[str, str] = {
    "x_airline": "Airline",
    "x_origin": "Origin airport",
    "x_dest": "Destination airport",
    "x_dep_hour_local": "Scheduled departure hour (local)",
    "x_weekday": "Day of week",
    "x_month": "Month",
    "x_crs_elapsed_min": "Scheduled flight time (minutes)",
    "x_distance": "Distance (miles)",
    "x_days_to_holiday": "Days to nearest holiday",
    "x_is_holiday": "Holiday flag",
    "x_traffic_origin_dep_1h": "Origin departures in the surrounding hour",
    "x_traffic_origin_dep_3h": "Origin departures in the surrounding 3 hours",
    "x_traffic_dest_arr_1h": "Destination arrivals in the surrounding hour",
    "x_has_prev": "Aircraft has a previous leg",
    "x_buffer_min": "Scheduled ground time before this leg (minutes)",
    "x_prev_status": "Previous leg status",
    "x_prev_dep_delay": "Previous leg departure delay (minutes)",
    "x_prev_arr_delay": "Previous leg arrival delay (minutes)",
    "x_prev_known_min_delay": "Previous leg known minimum delay (minutes)",
    "x_chain_leg_number": "Position in aircraft's current chain",
    "x_chain_hours": "Hours since the chain started",
    "x_chain_max_known_delay": "Max known delay earlier in the chain (minutes)",
    "x_net_n_flights": "Flights in the local network",
    "x_net_late_share": "Share of late flights in the local network",
}

_WEATHER_SUFFIX_LABELS: dict[str, str] = {
    "age_min": "METAR age (minutes)",
    "age_h": "TAF age (hours)",
    "wind_kt": "wind speed (kt)",
    "gust_kt": "wind gust (kt)",
    "vis_sm": "visibility (sm)",
    "vis_min": "minimum forecast visibility (sm)",
    "ceiling_ft": "ceiling (ft)",
    "ceiling_min": "minimum forecast ceiling (ft)",
    "gust_max": "maximum forecast gust (kt)",
    "ts_weather": "thunderstorm reported in METAR body",
    "ts_remarks": "thunderstorm mentioned in METAR remarks",
    "ts_temp_only": "temporary thunderstorm forecast",
    "ts_max_prob": "max thunderstorm probability (%)",
    "ts": "thunderstorm forecast",
    "precip": "precipitation reported",
    "is_special": "special METAR observation",
    "maintenance": "station maintenance flag",
    "ok": "METAR available",
    "covered": "TAF covers this flight",
    "kind": "forecast type",
    "share_ge20": "radar echo coverage >=20 dBZ (% of pixels)",
    "share_ge40": "radar echo coverage >=40 dBZ (% of pixels)",
    "max_dbz_near": "max nearby radar reflectivity (dBZ, or no echo)",
    "trend_ge40": "trend in >=40 dBZ coverage (percentage points)",
    "n_frames": "usable radar frames (of 3)",
    "status_lag0": "radar frame status (newest)",
    "status_lag1": "radar frame status (previous)",
    "status_lag2": "radar frame status (oldest)",
}


def _prettify_feature(name: str) -> str:
    """Generic fallback label for an x_* feature not in `_FEATURE_LABELS`."""

    stripped = name
    if stripped.startswith("x_"):
        stripped = stripped[2:]
    side = None
    if stripped.startswith("o_"):
        side, stripped = "Origin", stripped[2:]
    elif stripped.startswith("d_"):
        side, stripped = "Destination", stripped[2:]

    category = None
    for prefix, label in (("metar_", "METAR"), ("taf_", "TAF"), ("radar_", "Radar")):
        if stripped.startswith(prefix):
            category, suffix = label, stripped[len(prefix):]
            break
    else:
        suffix = stripped

    attr = _WEATHER_SUFFIX_LABELS.get(suffix)
    if attr is not None and side is not None and category is not None:
        text = f"{side} {category} {attr}"
    elif side is not None:
        text = f"{side} {stripped.replace('_', ' ')}"
    else:
        text = stripped.replace("_", " ")
    return text[:1].upper() + text[1:]


def feature_label(name: str) -> str:
    if name in _FEATURE_LABELS:
        return _FEATURE_LABELS[name]
    return _prettify_feature(name)


def _weather_field_label(column: str) -> tuple[str, str]:
    """Return (readable_key, label) for a weather CSV column suffix such as
    'wind_kt' within its metar/taf/radar bucket."""

    label = _WEATHER_SUFFIX_LABELS.get(column, column.replace("_", " "))
    return column, label[:1].upper() + label[1:]


_WEATHER_UNITS: dict[str, str] = {
    "age_min": "minutes", "age_h": "hours", "wind_kt": "knots", "gust_kt": "knots",
    "vis_sm": "statute miles", "vis_min": "statute miles", "ceiling_ft": "feet",
    "ceiling_min": "feet", "gust_max": "knots", "ts_weather": "bool", "ts_remarks": "bool",
    "ts_temp_only": "bool", "ts_max_prob": "percent", "ts": "bool", "precip": "bool",
    "is_special": "bool", "maintenance": "bool", "ok": "bool", "covered": "bool",
    "kind": "text", "share_ge20": "percent", "share_ge40": "percent",
    "max_dbz_near": "dBZ", "trend_ge40": "percentage points", "n_frames": "count (of 3 expected)",
    "status_lag0": "text", "status_lag1": "text", "status_lag2": "text",
}
# Bug fix: `share_ge20`/`share_ge40` were mislabeled "fraction 0-1" and `trend_ge40` as
# "fraction change", but the research source already exports these as percent values
# 0-100 (see `src/transform/crop_radar.py::share_at_least` -- "% of the crop's pixels" --
# and `src/transform/schemas.py`'s `number(0, 100)` / `(-100, 100)` range checks for
# `radar_share_ge{20,40}` / `radar_trend_ge40`). The bundle's own max is 86.0 (origin
# share_ge20), well above 1.0, confirming these are already percent, not a 0-1 fraction.
# This mislabeling, combined with `explain.py` multiplying by 100 again, produced the
# live bug: flight `2026-08-14|OO|5336|ORD|CRW|0700` has `x_o_radar_share_ge40 = 1.302`
# (i.e. 1.302%) but the old template said "radar echo coverage 130% at or above 40 dBZ".

# Sentinel used by the research source for "no echo at all in this crop" (see
# `src/transform/crop_radar.py::NO_ECHO_DBZ = -35.0`, chosen below any real dBZ value,
# which starts at -32.0): a `max_dbz`/`max_dbz_near` reading of exactly -35.0 means "the
# radar saw nothing here", not a literal reflectivity of -35 dBZ, so it is surfaced as the
# string "no echo" (unit cleared) rather than a misleading "-35 dBZ".
_RADAR_NO_ECHO_DBZ = -35.0
_RADAR_MAX_DBZ_KEYS = ("max_dbz", "max_dbz_near")


def _validate_date(value: str) -> None:
    if not DATE_RE.match(value):
        raise ValueError(f"'{value}' is not a YYYY-MM-DD date.")
    try:
        year, month, day = (int(part) for part in value.split("-"))
        from datetime import date as _date

        _date(year, month, day)
    except ValueError as exc:
        raise ValueError(f"'{value}' is not a valid calendar date.") from exc


def _validate_airport(value: str) -> None:
    if not AIRPORT_RE.match(value):
        raise ValueError(f"'{value}' is not a 3-letter uppercase airport code.")


def _validate_flight_key(value: str) -> None:
    if not FLIGHT_KEY_RE.match(value):
        raise ValueError(
            f"'{value}' is not a valid flight_key "
            "(expected YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM)."
        )


def _parse_flight_key(value: str) -> dict[str, str] | None:
    """Pull the fields back out of a `flight_key`, format
    `YYYY-MM-DD|AIRLINE|NUMBER|ORIGIN|DEST|HHMM` (HHMM = scheduled *local*
    departure time, per `data/objective3/README.md`). Used as a fallback for
    a next-leg flight that is not itself in the bundle (so there is no row
    to read `dest`/`airline`/etc. from) -- returns `None` for anything that
    does not match the expected shape (defensive only; every key this is
    called on either came from `aux_next_flight_key` in the bundle itself or
    was already validated by `_validate_flight_key`)."""

    match = FLIGHT_KEY_RE.match(value)
    if not match:
        return None
    return match.groupdict()


_ISO_TIMESTAMP_SPACE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}.*)$")


def _to_iso_timestamp(value: Any) -> Any:
    """Normalize a bundle timestamp string to strict ISO-8601 (`T` separator).

    `flights.csv`'s `id_sched_dep_utc`/`id_sched_arr_utc` are exported as
    pandas' default string rendering, `"YYYY-MM-DD HH:MM:SS+00:00"` (a space,
    not a `T`) -- but `API_CONTRACT.md` promises plain ISO-8601. Only
    rewrites a value that actually matches the space-separated shape;
    anything else (already-`T` timestamps, `None`, a non-string) passes
    through unchanged, so this is safe to call on every timestamp field
    without first checking its exact source.
    """

    value = _clean(value)
    if not isinstance(value, str):
        return value
    match = _ISO_TIMESTAMP_SPACE_RE.match(value)
    if not match:
        return value
    return f"{match.group(1)}T{match.group(2)}"


def _inference_hook() -> dict[str, Any]:
    """Defensively check for the (separately owned) Level-B inference module.

    Returns a dict shaped like `schemas.InferenceStatus`'s fields, defaulting
    to Level A ("available": False) whenever the module is absent or its own
    status hook raises.
    """

    try:
        from .inference import engine_status  # type: ignore[import-not-found]
    except ImportError:
        return {"available": False, "loaded": False, "verified": None, "detail": None}
    try:
        status = engine_status()
        return {
            "available": bool(status.get("available", False)),
            "loaded": bool(status.get("loaded", False)),
            "verified": status.get("verified"),
            "detail": status.get("detail"),
        }
    except Exception as exc:  # noqa: BLE001 - never let Level B break Level A
        logger.warning("objective3 inference.engine_status() raised %s: %s", type(exc).__name__, exc)
        return {"available": False, "loaded": False, "verified": None, "detail": f"engine_status() raised {type(exc).__name__}"}


def _recompute_hook(flight_key: str) -> tuple[dict[str, Any] | None, str | None]:
    """Defensively call the (separately owned) Level-B engine's `recompute()` for one flight.

    Returns `(recomputed_dict_or_None, detail_or_None)`. Never raises: any import error, a
    missing/unknown flight key in the Level-B bundle, or any other engine exception yields
    `(None, "<a short detail string>")` instead of a 500 -- recompute is a best-effort
    on-demand extra, not a required part of the response. `get_engine()` is itself a lazy,
    thread-safe singleton (see `inference/engine.py`), so concurrent recompute requests are
    safe without any locking here.
    """

    try:
        from .inference import get_engine  # type: ignore[import-not-found]
    except ImportError as exc:
        return None, f"Level B inference module unavailable: {exc}"
    try:
        engine = get_engine()
        return engine.recompute(flight_key), None
    except Exception as exc:  # noqa: BLE001 - never let Level B break the flight-detail response
        logger.warning(
            "objective3 inference engine.recompute(%r) raised %s: %s",
            flight_key, type(exc).__name__, exc,
        )
        return None, f"recompute() raised {type(exc).__name__}: {exc}"


class Objective3Service:
    def __init__(self) -> None:
        self._bundle_lock = threading.Lock()
        self._loaded = False
        self.load_count = 0  # test hook: how many times `_load()` actually ran

        self.flights: pd.DataFrame | None = None
        self.weather: pd.DataFrame | None = None
        self.chains: dict[str, list[dict[str, Any]]] = {}
        self.contribs: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self.feature_order: dict[str, Any] = {}
        self.day_selection: dict[str, Any] = {}
        self.thresholds_raw: dict[str, Any] = {}
        self.tier_mismatch_count: int | None = None
        self.tier_source: str | None = None  # "full_precision" | "exported", set by `_load()`

        self._xgb_lock = threading.Lock()
        self._xgb_loaded = False
        self.xgb_features: pd.DataFrame | None = None

    # -- status (never deserializes the bundle) -----------------------------

    def status(self) -> dict[str, Any]:
        assets = []
        missing = []
        for name, path in config.STATUS_ASSETS:
            present = config.is_real_file(path)
            size = path.stat().st_size if present else None
            assets.append({"name": name, "path": config.relative_path(path), "present": present, "bytes": size})
            if not present:
                missing.append(name)

        inference = _inference_hook()
        level = "B" if inference["available"] else "A"

        production_run = None
        if config.THRESHOLDS_JSON.is_file():
            try:
                with config.THRESHOLDS_JSON.open(encoding="utf-8") as handle:
                    production_run = json.load(handle).get("production_run")
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("objective3: could not read thresholds.json for /status: %s", exc)

        return {
            "module": "objective3",
            "ready": not missing,
            "loaded": self._loaded,
            "level": level,
            "assets": assets,
            "missing": missing,
            "inference": inference,
            "llm": {"configured": config.groq_api_key() is not None, "model": config.groq_model()},
            "production_run": production_run,
        }

    # -- bundle loading (lazy, double-checked locking) -----------------------

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._bundle_lock:
            if self._loaded:
                return
            self._load()
            self._loaded = True

    def _require(self, path: Path, label: str) -> None:
        if not config.is_real_file(path):
            raise BundleUnavailable(
                f"Objective 3 bundle asset '{label}' is missing at {config.relative_path(path)}."
            )

    def _load(self) -> None:
        for name, path in (
            ("flights.csv", config.FLIGHTS_CSV),
            ("weather_readable.csv", config.WEATHER_CSV),
            ("chains.json", config.CHAINS_JSON),
            ("xgboost_contribs.json", config.CONTRIBS_JSON),
            ("xgboost_feature_order.json", config.FEATURE_ORDER_JSON),
            ("day_selection.json", config.DAY_SELECTION_JSON),
            ("thresholds.json", config.THRESHOLDS_JSON),
        ):
            self._require(path, name)

        flights = pd.read_csv(config.FLIGHTS_CSV, low_memory=False)
        flights = flights.set_index("id_flight_key", drop=False)

        weather = pd.read_csv(config.WEATHER_CSV, low_memory=False)
        for column in _WEATHER_BOOL_TEXT_COLUMNS:
            if column in weather.columns:
                weather[column] = weather[column].map({"True": True, "False": False})
        weather = weather.set_index("id_flight_key", drop=False)

        with config.CHAINS_JSON.open(encoding="utf-8") as handle:
            chains = json.load(handle)
        with config.CONTRIBS_JSON.open(encoding="utf-8") as handle:
            contribs = json.load(handle)
        with config.FEATURE_ORDER_JSON.open(encoding="utf-8") as handle:
            feature_order = json.load(handle)
        with config.DAY_SELECTION_JSON.open(encoding="utf-8") as handle:
            day_selection = json.load(handle)
        with config.THRESHOLDS_JSON.open(encoding="utf-8") as handle:
            thresholds_raw = json.load(handle)

        thresholds = thresholds_raw.get("thresholds", {})
        orange_cut = float(thresholds["cheapest_cost"])
        red_cut = float(thresholds["best_f1"])

        # Tier authority: `flights.csv`'s own `pred_production_late15` is rounded to 4
        # decimals for the CSV export, which can flip a flight's tier when its probability
        # lands within rounding distance of a cutoff (documented export artifact, see
        # README.md's "Alert tiering" section). When Level B's unrounded
        # `predictions_full_precision.csv` is present (it ships with every Level-B export,
        # and covers every bundled flight), recompute tiers from THAT exact probability
        # instead -- this exactly reproduces the unrounded value the original export script
        # used to assign `alert_tier_production`, so the two must then match for every
        # flight. If Level B's export is absent, fall back to the exported
        # `alert_tier_production` column directly (trivially authoritative, no rounding
        # recomputation involved) rather than guessing from the rounded CSV value.
        full_precision_path = config.LEVEL_B_FULL_PRECISION_CSV
        full_precision_source = full_precision_path.is_file()
        if full_precision_source:
            full_precision = pd.read_csv(full_precision_path).set_index("id_flight_key")
            probs = full_precision["pred_production_late15"].reindex(flights.index)
            # Defensive only: every bundled flight is expected to be present in the
            # Level-B export (it covers the full Level-A bundle), but fall back to the
            # rounded CSV value for any flight that, unexpectedly, is not.
            probs = probs.fillna(flights["pred_production_late15"])
            computed_tier = pd.cut(
                probs, bins=[-float("inf"), orange_cut, red_cut, float("inf")],
                labels=["green", "orange", "red"], right=False,
            ).astype(str)
            flights["alert_tier_computed"] = computed_tier
            mismatches = int(
                (flights["alert_tier_computed"] != flights["alert_tier_production"]).sum())
            if mismatches:
                logger.warning(
                    "objective3: %d/%d flights have alert_tier_computed (from Level B's "
                    "full-precision probability) != alert_tier_production "
                    "(thresholds orange=%.6f red=%.6f)",
                    mismatches, len(flights), orange_cut, red_cut,
                )
        else:
            # No full-precision export available: the exported `alert_tier_production`
            # column IS the tier, by definition -- no recomputation, no mismatch possible.
            flights["alert_tier_computed"] = flights["alert_tier_production"]
            mismatches = 0

        self.tier_source = "full_precision" if full_precision_source else "exported"
        self.flights = flights
        self.weather = weather
        self.chains = chains
        self.contribs = contribs
        self.feature_order = feature_order
        self.day_selection = day_selection
        self.thresholds_raw = thresholds_raw
        self.tier_mismatch_count = mismatches
        self.load_count += 1

    def _ensure_xgb_features(self) -> None:
        if self._xgb_loaded:
            return
        with self._xgb_lock:
            if self._xgb_loaded:
                return
            if config.XGB_FEATURES_CSV.is_file():
                df = pd.read_csv(config.XGB_FEATURES_CSV, low_memory=False)
                self.xgb_features = df.set_index("id_flight_key", drop=False)
            else:
                self.xgb_features = None
            self._xgb_loaded = True

    # -- thresholds / tiering -------------------------------------------------

    def threshold_pair(self) -> dict[str, float]:
        thresholds = self.thresholds_raw.get("thresholds", {})
        return {"orange": round(float(thresholds["cheapest_cost"]), 4), "red": round(float(thresholds["best_f1"]), 4)}

    # -- GET /days -------------------------------------------------------------

    def days(self) -> list[dict[str, Any]]:
        self.ensure_loaded()
        out = []
        for day_type, group in self.flights.groupby("day_type"):
            date = str(group["id_date"].iloc[0])
            n_flights = int(len(group))
            late_rate = float(group["y_dep_del15"].mean())
            label, reason = _day_label_and_reason(day_type, self.day_selection)
            out.append({
                "date": date, "kind": day_type, "label": label, "reason": reason,
                "n_flights": n_flights, "late_rate": round(late_rate, 4),
            })
        out.sort(key=lambda item: item["date"])
        return out

    def known_dates(self) -> set[str]:
        self.ensure_loaded()
        return set(self.flights["id_date"].astype(str).unique())

    # -- GET /airports -----------------------------------------------------

    def airports(self, date: str | None) -> dict[str, Any]:
        self.ensure_loaded()
        frame = self.flights
        if date is not None:
            if date not in self.known_dates():
                raise NotFoundError(f"No bundled flights on date '{date}'.")
            frame = frame[frame["id_date"] == date]

        rows = []
        for airport, group in frame.groupby("id_origin"):
            counts = group["alert_tier_computed"].value_counts()
            rows.append({
                "code": str(airport),
                "n_flights": int(len(group)),
                "n_red": int(counts.get("red", 0)),
                "n_orange": int(counts.get("orange", 0)),
                "n_green": int(counts.get("green", 0)),
            })
        rows.sort(key=lambda item: item["code"])
        return {"date": date, "airports": rows}

    # -- GET /flights ---------------------------------------------------------

    def flights_for(self, airport: str, date: str) -> dict[str, Any]:
        self.ensure_loaded()
        if date not in self.known_dates():
            raise NotFoundError(f"No bundled flights on date '{date}'.")
        frame = self.flights[(self.flights["id_origin"] == airport) & (self.flights["id_date"] == date)]
        if frame.empty and airport not in set(self.flights["id_origin"].unique()):
            raise NotFoundError(f"'{airport}' is not one of the bundled hub airports.")

        frame = frame.sort_values("id_sched_dep_utc")
        counts = frame["alert_tier_computed"].value_counts()
        items = [self._flight_list_item(row) for _, row in frame.iterrows()]
        return {
            "airport": airport,
            "date": date,
            "thresholds": self.threshold_pair(),
            "counts": {
                "green": int(counts.get("green", 0)),
                "orange": int(counts.get("orange", 0)),
                "red": int(counts.get("red", 0)),
            },
            "flights": items,
        }

    def _flight_list_item(self, row: pd.Series) -> dict[str, Any]:
        return {
            "flight_key": row["id_flight_key"],
            "airline": row["id_airline"],
            "flight_number": str(row["id_flight_number"]),
            "origin": row["id_origin"],
            "dest": row["id_dest"],
            "tail": _clean(row["id_tail"]),
            "sched_dep_utc": _to_iso_timestamp(row["id_sched_dep_utc"]),
            "sched_arr_utc": _to_iso_timestamp(row["id_sched_arr_utc"]),
            "pred_delay_min": _as_float(row["pred_production_delay"]),
            "p_late15": _as_float(row["pred_production_late15"]),
            "pred_next_delay_min": _as_float(row["pred_production_next_delay"]),
            "alert": row["alert_tier_computed"],
            "actual_dep_delay_min": _as_float(row["y_dep_delay"]),
            "actual_late15": _as_bool(row["y_dep_del15"]),
        }

    # -- GET /flights/{flight_key} ---------------------------------------------

    def get_flight_detail(self, flight_key: str, recompute: bool = False) -> dict[str, Any]:
        self.ensure_loaded()
        if flight_key not in self.flights.index:
            raise NotFoundError(f"flight_key '{flight_key}' was not found in the bundle.")
        row = self.flights.loc[flight_key]
        if isinstance(row, pd.DataFrame):  # defensive: duplicate index values
            row = row.iloc[0]

        item = self._flight_list_item(row)
        flight_detail = dict(item)
        flight_detail["prev_flight_key"] = _clean(row["id_prev_flight_key"])
        flight_detail["day_type"] = row["day_type"]

        prediction = {
            "production": {
                "delay_min": _as_float(row["pred_production_delay"]),
                "p_late15": _as_float(row["pred_production_late15"]),
                "next_delay_min": _as_float(row["pred_production_next_delay"]),
            },
            "xgboost": {
                "delay_min": _as_float(row["pred_xgb_delay"]),
                "p_late15": _as_float(row["pred_xgb_late15"]),
                "next_delay_min": _as_float(row["pred_next_xgb"]),
            },
            "fusion": {
                "delay_min": _as_float(row["pred_fusion_delay"]),
                "p_late15": _as_float(row["pred_fusion_late15"]),
                "next_delay_min": _as_float(row["pred_fusion_next_delay"]),
            },
        }

        actual = {
            "dep_delay_min": _as_float(row["y_dep_delay"]),
            "late15": _as_bool(row["y_dep_del15"]),
            "next_dep_delay_min": _as_float(row["y_next_dep_delay"]),
            "next_late15": _as_bool(row["y_next_dep_del15"]),
            "cancelled": _as_bool(row["aux_cancelled"]),
            "diverted": _as_bool(row["aux_diverted"]),
        }

        next_leg = self._next_leg_block(row)
        chain = self._chain_for(flight_key)
        weather = self._weather_for(flight_key)
        top_reasons = self._top_reasons_for(flight_key)
        inference = _inference_hook()
        level = "B" if inference["available"] else "A"
        recomputed: dict[str, Any] | None = None
        detail: str | None = None
        if recompute and inference["available"]:
            recomputed, detail = _recompute_hook(flight_key)

        return {
            "flight": flight_detail,
            "alert": item["alert"],
            "thresholds": self.threshold_pair(),
            "prediction": prediction,
            "actual": actual,
            "next_leg": next_leg,
            "chain": chain,
            "weather": weather,
            "top_reasons": top_reasons,
            "inference": {"level": level, "recomputed": recomputed, "detail": detail},
        }

    def _next_leg_block(self, row: pd.Series) -> dict[str, Any] | None:
        next_key = _clean(row["aux_next_flight_key"])
        if next_key is None:
            return None
        in_bundle = next_key in self.flights.index
        dest = None
        airline = None
        flight_number = None
        sched_dep_local_hhmm = None
        sched_dep_utc = None
        if in_bundle:
            next_row = self.flights.loc[next_key]
            if isinstance(next_row, pd.DataFrame):
                next_row = next_row.iloc[0]
            dest = next_row["id_dest"]
            airline = next_row["id_airline"]
            flight_number = str(next_row["id_flight_number"])
            sched_dep_utc = _to_iso_timestamp(next_row["id_sched_dep_utc"])
            # sched_dep_local_hhmm stays None: the exact UTC timestamp above is strictly
            # more useful, and is already available.
        else:
            # Next leg falls outside the 3 bundled replay days: there is no row to read
            # dest/airline/etc. from, but the flight_key itself encodes them (see
            # `_parse_flight_key`'s docstring) -- parse it rather than leaving the
            # frontend to print e.g. "MCO-?" for a destination we actually know.
            parsed = _parse_flight_key(next_key)
            if parsed is not None:
                dest = parsed["dest"]
                airline = parsed["airline"]
                flight_number = parsed["number"]
                sched_dep_local_hhmm = parsed["hhmm"]
            # sched_dep_utc stays None: HHMM in the key is a *local* time (see
            # data/objective3/README.md), and we have no timezone to convert it with.
        return {
            "flight_key": next_key,
            "origin": row["id_dest"],
            "dest": dest,
            "airline": airline,
            "flight_number": flight_number,
            "sched_dep_local_hhmm": sched_dep_local_hhmm,
            "sched_dep_utc": sched_dep_utc,
            "pred_delay_min": _as_float(row["pred_production_next_delay"]),
            "actual_dep_delay_min": _as_float(row["y_next_dep_delay"]),
            "in_bundle": in_bundle,
        }

    def _chain_for(self, flight_key: str) -> list[dict[str, Any]]:
        legs = self.chains.get(flight_key, [])
        out = []
        for leg in legs:
            out.append({
                "seq_pos": leg.get("seq_pos"),
                "flight_key": leg.get("leg_flight_key"),
                "origin": leg.get("origin"),
                "dest": leg.get("dest"),
                "status": leg.get("leg_status"),
                "dep_delay_min": _as_float(leg.get("dep_delay_min")),
                "arr_delay_min": _as_float(leg.get("arr_delay_min")),
                "known_min_delay": _as_float(leg.get("known_min_delay")),
                "ground_after_min": _as_float(leg.get("ground_after_min")),
                "sched_duration_min": _as_float(leg.get("sched_duration_min")),
                "hours_before_t_pred": _as_float(leg.get("hours_before_t_pred")),
            })
        return out

    def _weather_for(self, flight_key: str) -> dict[str, Any]:
        empty_side = {"metar": {}, "taf": {}, "radar": {}}
        if flight_key not in self.weather.index:
            return {"origin": empty_side, "dest": dict(empty_side)}
        row = self.weather.loc[flight_key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        sides: dict[str, dict[str, dict[str, Any]]] = {
            "origin": {"metar": {}, "taf": {}, "radar": {}},
            "dest": {"metar": {}, "taf": {}, "radar": {}},
        }
        for column in self.weather.columns:
            if column == "id_flight_key":
                continue
            if column.startswith("x_o_"):
                side, rest = "origin", column[4:]
            elif column.startswith("x_d_"):
                side, rest = "dest", column[4:]
            elif column.startswith("aux_o_radar_status_lag"):
                side, rest = "origin", "status_lag" + column[-1]
            elif column.startswith("aux_d_radar_status_lag"):
                side, rest = "dest", "status_lag" + column[-1]
            else:
                continue

            if rest.startswith("metar_"):
                bucket, key = "metar", rest[len("metar_"):]
            elif rest.startswith("taf_"):
                bucket, key = "taf", rest[len("taf_"):]
            elif rest.startswith("radar_") or rest.startswith("status_lag"):
                bucket = "radar"
                key = rest[len("radar_"):] if rest.startswith("radar_") else rest
            else:
                continue

            readable_key, label = _weather_field_label(key)
            unit = _WEATHER_UNITS.get(key, "")
            value = _clean(row[column])
            if unit == "bool" and value is not None:
                value = bool(value)
            elif (
                key in _RADAR_MAX_DBZ_KEYS
                and isinstance(value, (int, float))
                and float(value) == _RADAR_NO_ECHO_DBZ
            ):
                value = "no echo"
                unit = ""
            sides[side][bucket][readable_key] = {"label": label, "unit": unit, "value": value}

        return sides

    def _top_reasons_for(self, flight_key: str) -> list[dict[str, Any]]:
        entry = self.contribs.get(flight_key)
        if not entry:
            return []
        delay_contribs = entry.get("delay_min", [])
        self._ensure_xgb_features()
        feature_row = None
        if self.xgb_features is not None and flight_key in self.xgb_features.index:
            feature_row = self.xgb_features.loc[flight_key]
            if isinstance(feature_row, pd.DataFrame):
                feature_row = feature_row.iloc[0]

        out = []
        for item in delay_contribs:
            feature = item.get("feature")
            if feature is None or feature == "bias":
                continue
            contribution = round(float(item.get("contrib", 0.0)), 2)
            value = None
            if feature_row is not None and feature in feature_row.index:
                value = _clean(feature_row[feature])
            out.append({
                "feature": feature,
                "label": feature_label(feature),
                "value": value,
                "contribution_min": contribution,
                "direction": "raises" if contribution > 0 else "lowers",
            })
        return out


def _day_label_and_reason(day_type: str, day_selection: dict[str, Any]) -> tuple[str, str]:
    justification = day_selection.get("justification", {})
    mapping = {
        "summer_storm": ("storm_day", "Summer storm day"),
        "radar_outage": ("outage_day", "Radar outage day"),
        "ordinary": ("ordinary_day", "Ordinary day"),
    }
    key, label = mapping.get(day_type, (None, day_type.replace("_", " ").title()))
    reason = ""
    if key and key in justification:
        reason = justification[key].get("reason", "")
    return label, reason


# ---------------------------------------------------------------------------
# Module-level lazily-created singleton (used when the app did not construct
# one on `request.app.state`), guarded by double-checked locking.
# ---------------------------------------------------------------------------

_singleton: Objective3Service | None = None
_singleton_lock = threading.Lock()


def get_singleton() -> Objective3Service:
    global _singleton
    if _singleton is not None:
        return _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = Objective3Service()
        return _singleton
