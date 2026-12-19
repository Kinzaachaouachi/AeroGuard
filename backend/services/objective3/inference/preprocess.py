"""Fitted preprocessing, loaded from JSON (never pickled), applied to raw Gold-style feature
rows. Copied faithfully (apply-only: fitting happened once, in the owner's training run) from:

- src/models/tabular.py::TabularPrep   (numeric clip/scale, categorical codes)
- src/models/rotation.py::SequencePrep (rotation-leg numbers/codes for the GRU)

Both are plain dataclasses in the source with `to_dict`/`from_dict` (TabularPrep) or `to_dict`
(SequencePrep) methods, so the exported `fusion_preprocessing.json` (written by
tools/export_level_b.py from the owner's own `p4_cross_attention_s2026_v2/inputs.json`) holds
exactly their fitted fields. No pickle anywhere; everything below is `dict` -> numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UNSEEN, MISSING, FIRST_LEVEL = 0, 1, 2
SEQ_UNSEEN = 0
LEG_NUMBERS = ("dep_delay", "arr_delay", "known_min_delay", "ground_after_min",
              "sched_duration_min", "hours_before_t_pred")
LEG_NULLABLE = ("dep_delay", "arr_delay", "known_min_delay")


@dataclass
class TabularPrep:
    """src/models/tabular.py::TabularPrep (apply side only)."""
    numeric: list = field(default_factory=list)
    categorical: list = field(default_factory=list)
    levels: dict = field(default_factory=dict)
    reported: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    fill: dict = field(default_factory=dict)
    clip: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, values: dict) -> "TabularPrep":
        return cls(**{k: values[k] for k in (
            "numeric", "categorical", "levels", "reported", "missing", "fill", "clip", "mean",
            "std")})

    @property
    def numeric_names(self) -> list:
        return (list(self.numeric) + [f"{c}__reported" for c in self.reported]
               + [f"{c}__missing" for c in self.missing])

    @property
    def cardinalities(self) -> list:
        return [FIRST_LEVEL + len(self.levels[c]) for c in self.categorical]

    def numbers(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(rows), len(self.numeric_names)), dtype=np.float32)
        for j, col in enumerate(self.numeric):
            values = rows[col].to_numpy(dtype="float64")
            low, high = self.clip[col]
            filled = np.clip(np.where(np.isnan(values), self.fill[col], values), low, high)
            out[:, j] = (filled - self.mean[col]) / self.std[col]
        j = len(self.numeric)
        for col in self.reported:
            out[:, j] = rows[col].notna().to_numpy(dtype=np.float32)
            j += 1
        for col in self.missing:
            out[:, j] = rows[col].isna().to_numpy(dtype=np.float32)
            j += 1
        return out

    def codes(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(rows), len(self.categorical)), dtype=np.int64)
        for j, col in enumerate(self.categorical):
            series = rows[col]
            position = pd.Index(self.levels[col]).get_indexer(
                series.astype("object").where(series.notna(), None)).astype(np.int64)
            out[:, j] = np.where(series.isna().to_numpy(), MISSING,
                                 np.where(position < 0, UNSEEN, position + FIRST_LEVEL))
        return out


@dataclass
class SequencePrep:
    """src/models/rotation.py::SequencePrep (apply side only)."""
    max_legs: int = 8
    clip: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    statuses: list = field(default_factory=list)
    airports: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, values: dict) -> "SequencePrep":
        return cls(**{k: values[k] for k in (
            "max_legs", "clip", "mean", "std", "statuses", "airports")})

    @property
    def numeric_names(self) -> list:
        return [*LEG_NUMBERS, *[f"{c}__known" for c in LEG_NULLABLE]]

    @property
    def n_statuses(self) -> int:
        return 1 + len(self.statuses)

    @property
    def n_airports(self) -> int:
        return 1 + len(self.airports)

    def _codes(self, values: pd.Series, levels: list) -> np.ndarray:
        position = pd.Index(levels).get_indexer(
            values.astype("object").where(values.notna(), None))
        return np.where(position < 0, SEQ_UNSEEN, position + 1).astype(np.int16)

    def empty(self, n: int):
        return (np.zeros((n, self.max_legs, len(self.numeric_names)), dtype=np.float32),
                np.zeros((n, self.max_legs, 3), dtype=np.int16), np.zeros(n, dtype=np.int8))

    def fill(self, keys: pd.Index, legs: pd.DataFrame, numbers: np.ndarray, codes: np.ndarray,
             lengths: np.ndarray) -> int:
        """src/models/rotation.py::SequencePrep.fill, copied. `legs` must have columns
        id_flight_key, seq_pos, leg_status, origin, dest + LEG_NUMBERS."""
        row = keys.get_indexer(legs["id_flight_key"].astype(object))
        mine = row >= 0
        legs, row = legs[mine], row[mine]
        if len(legs) == 0:
            return 0
        pos = legs["seq_pos"].to_numpy(dtype=np.int64) - 1
        if (pos < 0).any() or (pos >= self.max_legs).any():
            raise ValueError("seq_pos outside 1..max_legs")
        for j, col in enumerate(LEG_NUMBERS):
            values = legs[col].to_numpy(dtype="float64")
            low, high = self.clip[col]
            scaled = (np.clip(values, low, high) - self.mean[col]) / self.std[col]
            numbers[row, pos, j] = np.where(np.isnan(values), 0.0, scaled)
        for j, col in enumerate(LEG_NULLABLE, start=len(LEG_NUMBERS)):
            numbers[row, pos, j] = legs[col].notna().to_numpy(dtype=np.float32)
        codes[row, pos, 0] = self._codes(legs["leg_status"], self.statuses)
        codes[row, pos, 1] = self._codes(legs["origin"], self.airports)
        codes[row, pos, 2] = self._codes(legs["dest"], self.airports)
        count = np.bincount(row, minlength=len(keys))
        lengths += count.astype(np.int8)
        return int(len(row))

    def arrays(self, flight_keys, legs: pd.DataFrame):
        keys = pd.Index(np.asarray(flight_keys, dtype=object))
        out = self.empty(len(keys))
        self.fill(keys, legs, *out)
        return out
