"""Objective 3 - Level B real inference engine.

Lazy, thread-safe: nothing under assets/models/objective3/level_b or data/objective3/level_b
(or chains.json, the Level-A replay data) is opened until the first call to a method that needs
it (`_ensure_loaded`, behind `self._lock`). `engine_status()` only stats files; it never
deserializes a model.

Everything this module reads was produced by `tools/export_level_b.py` (read-only against the
owner's frozen research artifacts) or by the Level-A `tools/export_bundle.py` (`chains.json`,
read here too, never modified). No pickle: XGBoost models are `.ubj`, the fusion weights are a
plain `state_dict` loaded with `torch.load(..., weights_only=True)`, every preprocessing table is
JSON.

Public API:
    engine_status() -> dict
    get_engine() -> LevelBEngine                         (process-wide singleton)
    LevelBEngine.predict(flight_keys: list[str]) -> dict[str, dict]
    LevelBEngine.recompute(flight_key: str) -> dict       (API_CONTRACT.md inference.recomputed)
    LevelBEngine.xgb_contribs(flight_key: str, top_n: int = 3) -> dict
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from . import preprocess

# `architecture` imports torch at module level (it defines nn.Module subclasses), so it is
# imported lazily, only inside `_load()` (and `_legs_frame`'s module reference below is just
# `preprocess`, which has no torch dependency) -- never at package-import time, so that
# `from .inference import engine_status` (used defensively by `service.py`'s `/status` hook)
# never pulls torch into the process. See the module docstring and `__init__.py`.

ROOT = Path(__file__).resolve().parents[4]
ASSETS = ROOT / "assets" / "models" / "objective3" / "level_b"
DATA = ROOT / "data" / "objective3" / "level_b"
LEVEL_A_DATA = ROOT / "data" / "objective3"

REQUIRED_FILES = [
    ASSETS / "xgb" / "delay.ubj", ASSETS / "xgb" / "late15.ubj",
    ASSETS / "xgb" / "next_delay.ubj", ASSETS / "fusion" / "model_state_dict.pt",
    ASSETS / "fusion_preprocessing.json", ASSETS / "xgb_preprocessing.json",
    ASSETS / "manifest.json", DATA / "xgboost_features_full_precision.csv",
    DATA / "predictions_full_precision.csv", DATA / "emb_metar.npy", DATA / "emb_taf.npy",
    DATA / "emb_radar.npy", DATA / "slot_index.npz", LEVEL_A_DATA / "chains.json",
]

DELAY_TOL_MIN = 1e-3
PROB_TOL = 1e-4

_SINGLETON: list = [None]
_SINGLETON_LOCK = threading.Lock()


def _missing_files() -> list[str]:
    from ..config import is_real_file
    return [str(p.relative_to(ROOT)).replace("\\", "/") for p in REQUIRED_FILES if not is_real_file(p)]


def engine_status() -> dict:
    """Cheap status for GET /status: stats files only, never deserializes anything."""
    missing = _missing_files()
    eng = _SINGLETON[0]
    loaded = bool(eng is not None and eng._loaded)
    verified = eng._verified if eng is not None else None
    detail = "level B assets present" if not missing else f"missing {len(missing)} file(s)"
    return {"available": not missing, "loaded": loaded, "verified": verified, "detail": detail,
            "missing": missing}


def get_engine() -> "LevelBEngine":
    """Process-wide singleton, created lazily behind a lock (double-checked locking)."""
    if _SINGLETON[0] is None:
        with _SINGLETON_LOCK:
            if _SINGLETON[0] is None:
                _SINGLETON[0] = LevelBEngine()
    return _SINGLETON[0]


class LevelBEngine:
    """Not constructed directly by callers other than `get_engine()` / tests. Nothing happens
    in `__init__` beyond setting empty state; `_ensure_loaded()` does the real work once, the
    first time any public method is called."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._verified: bool | None = None
        self._boosters: dict = {}
        self._net = None
        self._spec = None
        self._slots: list = []
        self._xgb_cfg: dict = {}
        self._fusion_cfg: dict = {}
        self._tab_prep: preprocess.TabularPrep | None = None
        self._seq_prep: preprocess.SequencePrep | None = None
        self._xgb_features: pd.DataFrame | None = None
        self._predictions: pd.DataFrame | None = None
        self._chains: dict = {}
        self._slot_index: dict = {}
        self._emb: dict = {}
        self._flight_pos: dict = {}

    # ---- lazy load --------------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._load()
            self._loaded = True

    def _load(self) -> None:
        import torch
        import xgboost as xgb

        from . import architecture

        missing = _missing_files()
        if missing:
            raise FileNotFoundError(f"Level B assets are missing ({len(missing)}): {missing[:5]}")

        self._xgb_cfg = json.loads((ASSETS / "xgb_preprocessing.json").read_text(
            encoding="utf-8"))
        self._boosters = {}
        for name in ("delay", "late15", "next_delay"):
            booster = xgb.Booster()
            booster.load_model(str(ASSETS / "xgb" / f"{name}.ubj"))
            self._boosters[name] = booster

        xgb_cfg_for_load = json.loads((ASSETS / "xgb_preprocessing.json").read_text(
            encoding="utf-8"))
        cat_cols = set(xgb_cfg_for_load["categories"])
        raw = pd.read_csv(DATA / "xgboost_features_full_precision.csv", low_memory=False)
        raw = raw.set_index("id_flight_key")
        # CSV round-trip gotcha (see INVENTORY.md Sec.5): a bool column becomes the literal
        # text "True"/"False" on write; a non-categorical column mixing that text with blanks
        # (NaN) across the file can come back as pandas dtype "object". Every non-categorical
        # column must be numeric for xgboost (bool is numeric; object/category are not, unless
        # explicitly re-declared as category just before predicting).
        for col in raw.columns:
            if col in cat_cols:
                continue
            if raw[col].dtype == object:
                mapped = raw[col].map(lambda v: {"True": 1.0, "False": 0.0, True: 1.0,
                                                 False: 0.0}.get(v, v))
                raw[col] = pd.to_numeric(mapped, errors="raise")
        self._xgb_features = raw
        self._predictions = pd.read_csv(
            DATA / "predictions_full_precision.csv").set_index("id_flight_key")

        self._fusion_cfg = json.loads((ASSETS / "fusion_preprocessing.json").read_text(
            encoding="utf-8"))
        self._tab_prep = preprocess.TabularPrep.from_dict(self._fusion_cfg["tabular_prep"])
        seq_cfg = self._fusion_cfg.get("sequence")
        self._seq_prep = (preprocess.SequencePrep.from_dict(seq_cfg["prep"])
                          if seq_cfg else None)
        gru_hidden = seq_cfg["gru_hidden"] if seq_cfg else 64

        self._chains = json.loads((LEVEL_A_DATA / "chains.json").read_text(encoding="utf-8"))

        slot_npz = np.load(DATA / "slot_index.npz", allow_pickle=False)
        self._slot_index = {k: slot_npz[k] for k in slot_npz.files if k != "flight_key"}
        flight_key_arr = np.load(DATA / "slot_index.npz", allow_pickle=True)["flight_key"]
        self._flight_pos = {str(k): i for i, k in enumerate(flight_key_arr)}

        self._emb = {"metar": np.load(DATA / "emb_metar.npy"),
                     "taf": np.load(DATA / "emb_taf.npy"),
                     "radar": np.load(DATA / "emb_radar.npy")}

        spec = architecture.FusionSpec(self._fusion_cfg["modalities"],
                                       self._fusion_cfg["no_destination"],
                                       self._fusion_cfg["drop_sources"])
        self._spec = spec
        self._slots = spec.slots
        table_dim = {"metar": self._emb["metar"].shape[1], "taf": self._emb["taf"].shape[1],
                    "radar": self._emb["radar"].shape[1]}
        slot_dims = [table_dim[t] for _, t, _ in self._slots]

        sequence = None
        if self._seq_prep is not None:
            sequence = architecture.RotationEncoder(
                len(self._seq_prep.numeric_names), self._seq_prep.n_statuses,
                self._seq_prep.n_airports, hidden=gru_hidden)

        params, constants = self._fusion_cfg["params"], self._fusion_cfg["constants"]
        net = architecture.FusionNet(
            self._fusion_cfg["arch"], spec, slot_dims,
            n_numbers=len(self._tab_prep.numeric_names),
            cardinalities=self._tab_prep.cardinalities, sequence=sequence,
            median=constants["median_delay_min"], late_rate=constants["late_rate"],
            next_median=constants["next_median_delay_min"], token_dim=params["token_dim"],
            tabular_hidden=tuple(params["tabular_hidden"]), hidden=tuple(params["hidden"]),
            dropout=params["dropout"], modality_dropout=params["modality_dropout"],
            heads=params["heads"], layers=params["layers"], hidden_tabular=None)
        state = torch.load(ASSETS / "fusion" / "model_state_dict.pt", map_location="cpu",
                           weights_only=True)
        net.load_state_dict(state)
        net.eval()
        self._net = net

    # ---- XGBoost -----------------------------------------------------------------------------

    def _xgb_frame(self, flight_keys: list[str], features: list[str]) -> pd.DataFrame:
        rows = self._xgb_features.loc[flight_keys, features].copy()
        for col, levels in self._xgb_cfg["categories"].items():
            if col in rows.columns:
                rows[col] = rows[col].astype("category").cat.set_categories(levels)
        return rows

    def _xgb_predict(self, flight_keys: list[str]) -> dict:
        import xgboost as xgb

        delay_features = self._xgb_cfg["features_per_model"]["delay"]
        late15_features = self._xgb_cfg["features_per_model"]["late15"]
        x_delay = self._xgb_frame(flight_keys, delay_features)
        x_late15 = self._xgb_frame(flight_keys, late15_features)
        d_delay = xgb.DMatrix(x_delay, enable_categorical=True, feature_names=list(x_delay.columns))
        d_late15 = xgb.DMatrix(x_late15, enable_categorical=True,
                               feature_names=list(x_late15.columns))
        delay = self._boosters["delay"].predict(d_delay)
        late15 = self._boosters["late15"].predict(d_late15)
        next_delay = self._boosters["next_delay"].predict(d_delay)
        return {key: {"delay_min": float(delay[i]), "p_late15": float(late15[i]),
                     "next_delay_min": float(next_delay[i])}
               for i, key in enumerate(flight_keys)}

    def xgb_contribs(self, flight_key: str, top_n: int = 3) -> dict:
        """pred_contribs=True on the frozen delay model, for one flight. Same semantics as the
        Level-A bundle's xgboost_contribs.json: contributions + bias sum to the prediction in
        minutes; `feature`/`contrib` pairs, largest |contrib| first."""
        self._ensure_loaded()
        import xgboost as xgb

        delay_features = self._xgb_cfg["features_per_model"]["delay"]
        x = self._xgb_frame([flight_key], delay_features)
        dmat = xgb.DMatrix(x, enable_categorical=True, feature_names=list(x.columns))
        contribs = self._boosters["delay"].predict(dmat, pred_contribs=True)[0]
        names = list(x.columns) + ["bias"]
        order = np.argsort(-np.abs(contribs))[:top_n]
        return {"flight_key": flight_key,
                "delay_min": [{"feature": names[i], "contrib": float(contribs[i])}
                             for i in order]}

    # ---- fusion --------------------------------------------------------------------------------

    def _legs_frame(self, flight_keys: list[str]) -> pd.DataFrame:
        """chains.json (Level A, per-flight earlier legs) -> the DataFrame SequencePrep.fill
        expects (id_flight_key, seq_pos, leg_status, origin, dest + LEG_NUMBERS)."""
        rename = {"dep_delay_min": "dep_delay", "arr_delay_min": "arr_delay",
                  "known_min_delay": "known_min_delay", "ground_after_min": "ground_after_min",
                  "sched_duration_min": "sched_duration_min",
                  "hours_before_t_pred": "hours_before_t_pred"}
        rows = []
        for key in flight_keys:
            for leg in self._chains.get(key, []):
                row = {"id_flight_key": key, "seq_pos": leg["seq_pos"],
                      "leg_status": leg["leg_status"], "origin": leg["origin"],
                      "dest": leg["dest"]}
                for src, dst in rename.items():
                    row[dst] = leg.get(src)
                rows.append(row)
        if not rows:
            return pd.DataFrame(columns=["id_flight_key", "seq_pos", "leg_status", "origin",
                                         "dest", *preprocess.LEG_NUMBERS])
        return pd.DataFrame(rows)

    def _fusion_predict(self, flight_keys: list[str]) -> dict:
        import torch

        n = len(flight_keys)
        rows = self._xgb_features.loc[flight_keys, self._fusion_cfg["tabular_features"]]
        numbers = torch.as_tensor(self._tab_prep.numbers(rows))
        codes = torch.as_tensor(self._tab_prep.codes(rows)).long()

        slot_tensors, present_cols = [], []
        for slot, table, _ in self._slots:
            rows_idx = np.array([self._slot_index[slot][self._flight_pos[k]]
                                 if k in self._flight_pos else -1 for k in flight_keys])
            emb = self._emb[table]
            here = rows_idx >= 0
            gathered = np.zeros((n, emb.shape[1]), dtype=np.float32)
            if here.any():
                gathered[here] = emb[rows_idx[here]].astype(np.float32)
            slot_tensors.append(torch.as_tensor(gathered))
            present_cols.append(here.astype(np.float32))
        present = torch.as_tensor(np.stack(present_cols, axis=1)) if present_cols else \
            torch.zeros((n, 0))

        seq_numbers = seq_codes = seq_len = None
        if self._seq_prep is not None:
            legs = self._legs_frame(flight_keys)
            seq_numbers, seq_codes, seq_len = self._seq_prep.arrays(flight_keys, legs)
            seq_numbers = torch.as_tensor(seq_numbers)
            seq_codes = torch.as_tensor(seq_codes.astype(np.int64))
            seq_len = torch.as_tensor(seq_len.astype(np.int64))

        batch = {"y_delay": torch.zeros(n), "y_late": torch.zeros(n), "numbers": numbers,
                 "codes": codes, "slots": slot_tensors, "present": present}
        if seq_numbers is not None:
            batch["seq_numbers"], batch["seq_codes"], batch["seq_len"] = (
                seq_numbers, seq_codes, seq_len)

        with torch.no_grad():
            minutes, logit, next_minutes = self._net(batch)
            prob = torch.sigmoid(logit)
        return {key: {"delay_min": float(minutes[i]), "p_late15": float(prob[i]),
                     "next_delay_min": float(next_minutes[i])}
               for i, key in enumerate(flight_keys)}

    # ---- public API --------------------------------------------------------------------------

    def predict(self, flight_keys: list[str]) -> dict:
        """{flight_key: {"xgboost": {...}, "fusion": {...}, "production": {...}}}. Production
        is the equal-weight (0.5/0.5) average of the two models' outputs, computed in the same
        space the owner's production.py averages in (minutes for the two minute heads,
        PROBABILITY -- not logit -- for late15: src/models/production.py::average_frames
        averages the 'pred_late15' column, which already holds a probability)."""
        self._ensure_loaded()
        unknown = [k for k in flight_keys if k not in self._xgb_features.index]
        if unknown:
            raise KeyError(f"unknown flight_key(s) not in the Level B bundle: {unknown[:3]}")
        xgboost_out = self._xgb_predict(flight_keys)
        fusion_out = self._fusion_predict(flight_keys)
        out = {}
        for key in flight_keys:
            x, f = xgboost_out[key], fusion_out[key]
            production = {k: 0.5 * x[k] + 0.5 * f[k] for k in
                          ("delay_min", "p_late15", "next_delay_min")}
            out[key] = {"xgboost": x, "fusion": f, "production": production}
        return out

    def recompute(self, flight_key: str) -> dict:
        """API_CONTRACT.md's `inference.recomputed`: recompute all 3 models for one flight and
        compare against the owner's frozen full-precision predictions
        (data/objective3/level_b/predictions_full_precision.csv)."""
        self._ensure_loaded()
        result = self.predict([flight_key])[flight_key]
        frozen = self._predictions.loc[flight_key]
        diffs = {
            "xgboost_delay_min": abs(result["xgboost"]["delay_min"] - frozen["pred_xgb_delay"]),
            "xgboost_p_late15": abs(result["xgboost"]["p_late15"] - frozen["pred_xgb_late15"]),
            "xgboost_next_delay_min": abs(result["xgboost"]["next_delay_min"]
                                          - frozen["pred_next_xgb"]),
            "fusion_delay_min": abs(result["fusion"]["delay_min"] - frozen["pred_fusion_delay"]),
            "fusion_p_late15": abs(result["fusion"]["p_late15"] - frozen["pred_fusion_late15"]),
            "fusion_next_delay_min": abs(result["fusion"]["next_delay_min"]
                                        - frozen["pred_fusion_next_delay"]),
            "production_delay_min": abs(result["production"]["delay_min"]
                                       - frozen["pred_production_delay"]),
            "production_p_late15": abs(result["production"]["p_late15"]
                                      - frozen["pred_production_late15"]),
            "production_next_delay_min": abs(result["production"]["next_delay_min"]
                                            - frozen["pred_production_next_delay"]),
        }
        matches = all(
            (v <= PROB_TOL if "p_late15" in k else v <= DELAY_TOL_MIN) for k, v in diffs.items())
        self._verified = bool(matches) if self._verified is None else (self._verified and matches)
        return {**result, "matches_frozen": matches,
               "max_abs_diff": {k: float(v) for k, v in diffs.items()}}
