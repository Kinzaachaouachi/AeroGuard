"""Read-only inference for the recovered NB04 three-input hazard checkpoint.

Architecture and preprocessing follow the original NB03/NB04 notebook cells.
Heavy optional dependencies are imported only after the capability is enabled
and the first multimodal request arrives.
"""
from __future__ import annotations

import json
import os
import threading
import codecs
import importlib.metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OBJECTIVE2_ASSETS = ROOT / "assets" / "models" / "objective2"
MODEL_ASSETS = OBJECTIVE2_ASSETS / "multimodal"
DATA = ROOT / "data" / "objective2"
HAZARD_VOCABULARY = OBJECTIVE2_ASSETS / "hazard_tfidf" / "hazard_vocabulary.csv"
NB03 = MODEL_ASSETS / "nb03"
NB04 = MODEL_ASSETS / "nb04"
CHECKPOINT = NB04 / "hazard_multimodal_fusion" / "best_model.pt"
TOKENIZER_DIR = MODEL_ASSETS / "tokenizer" / "deberta-v3-base-18c2fb3"
MODEL_NAME = "microsoft/deberta-v3-base"
# The original notebook did not pin a revision. This compatible tokenizer and
# config commit is pinned here so future downloads are repeatable.
HF_REVISION = "18c2fb39529815cff961bc54ba5461ade1dcefea"
MAX_LENGTH = 256
MAX_SEQUENCE_LENGTH = 9

NUMERIC_COLUMNS = [
    "event_year", "event_month", "ev_time", "sky_nonceil_ht", "sky_ceil_ht",
    "vis_sm", "wx_temp", "wx_dew_pt", "wind_dir_deg", "wind_vel_kts",
    "gust_kts", "altimeter", "apt_dist", "apt_elev", "aircraft_count",
    "cert_max_gr_wt_max", "total_seats_max", "num_eng_max", "aircraft_age_mean",
]
CATEGORICAL_COLUMNS = [
    "ev_country", "ev_state", "ev_dow", "light_cond", "sky_cond_nonceil",
    "sky_cond_ceil", "wx_cond_basic", "acft_category_first", "far_part_first",
    "homebuilt_first", "fixed_retractable_first", "type_fly_first",
    "ifr_equipped_cert_first", "unmanned_first", "multiple_aircraft",
]
EVENT_COLUMNS = [
    "event_year", "event_month", "ev_dow", "ev_time", "ev_country", "ev_state",
    "light_cond", "sky_cond_nonceil", "sky_nonceil_ht", "sky_ceil_ht",
    "sky_cond_ceil", "vis_sm", "wx_temp", "wx_dew_pt", "wind_dir_deg",
    "wind_vel_kts", "gust_kts", "altimeter", "wx_cond_basic", "apt_dist",
    "apt_elev", "aircraft_count", "multiple_aircraft",
]
AIRCRAFT_COLUMNS = [
    "acft_category", "acft_make", "acft_model", "far_part", "homebuilt",
    "cert_max_gr_wt", "total_seats", "num_eng", "fixed_retractable", "acft_year",
    "aircraft_age", "type_fly", "oper_sched", "oper_pax_cargo", "ifr_equipped_cert",
    "unmanned", "rwy_len", "rwy_width",
]
AIRCRAFT_NUMERIC = [
    "cert_max_gr_wt", "total_seats", "num_eng", "acft_year", "aircraft_age",
    "rwy_len", "rwy_width",
]
AIRCRAFT_AGGREGATE_FEATURES = [
    "acft_category_first", "far_part_first", "homebuilt_first", "fixed_retractable_first",
    "type_fly_first", "oper_sched_first", "oper_pax_cargo_first", "ifr_equipped_cert_first",
    "unmanned_first", "cert_max_gr_wt_mean", "cert_max_gr_wt_max", "total_seats_mean",
    "total_seats_max", "num_eng_mean", "num_eng_max", "acft_year_mean",
    "aircraft_age_mean", "aircraft_age_max", "rwy_len_mean", "rwy_width_mean",
]
SEQUENCE_COLUMNS = {"codes": "Occurrence_Code", "phases": "phase_no", "eventsoes": "eventsoe_no"}


class MultimodalUnavailable(RuntimeError):
    pass


def enabled() -> bool:
    return os.getenv("AERO_MULTIMODAL_ENABLED", "false").strip().casefold() in {"1", "true", "yes", "on"}


def capability_status(predictor=None) -> dict[str, Any]:
    assets = [CHECKPOINT, NB03 / "tabular_preprocessing.joblib", NB03 / "tabular_features.npz", NB03 / "narrative_tokens.npz", NB03 / "occurrence_sequences.csv", DATA / "master_events.csv", DATA / "aircraft_cleaned.csv", DATA / "narratives_cleaned.csv", HAZARD_VOCABULARY, *[TOKENIZER_DIR / name for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json", "spm.model", "tokenizer.json", "source_revision.json")]]
    def asset_label(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    missing_assets = [asset_label(path) for path in assets if not path.is_file()]
    package_versions = {}
    for package in ("torch", "transformers", "sentencepiece", "protobuf", "scikit-learn"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    expected = {"torch": "2.6.0+cpu", "transformers": "4.46.3", "sentencepiece": "0.2.3", "protobuf": "7.36.1", "scikit-learn": "1.6.1"}
    bad_versions = [f"{name}={package_versions[name]} (required {version})" for name, version in expected.items() if package_versions[name] is None or (name == "torch" and package_versions[name] not in {"2.6.0", "2.6.0+cpu"}) or (name != "torch" and package_versions[name] != version)]
    assets_ready = enabled() and not missing_assets and not bad_versions
    reasons = []
    if not enabled():
        reasons.append("Set AERO_MULTIMODAL_ENABLED=true to enable this opt-in analysis method.")
    if missing_assets:
        reasons.append("Required assets are missing: " + ", ".join(missing_assets))
    if bad_versions:
        reasons.append("Required package versions are unavailable: " + "; ".join(bad_versions))
    if assets_ready:
        try:
            import torch
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(TOKENIZER_DIR, local_files_only=True)
            if getattr(config, "hidden_size", None) != 768:
                raise RuntimeError("Pinned tokenizer configuration has an incompatible hidden size.")
        except Exception as exc:
            assets_ready = False
            reasons.append(f"Local multimodal initialization check failed ({type(exc).__name__}).")
    model_status = "initialized" if predictor is not None and predictor._loaded else "failed" if predictor is not None and predictor._load_error else "not_initialized"
    if predictor is not None and predictor._load_error:
        reasons.append("Model initialization failed: " + predictor._load_error)
    if not enabled():
        status = "disabled"
    elif not assets_ready:
        status = "unavailable"
    elif model_status == "initialized":
        status = "initialized"
    elif model_status == "failed":
        status = "unavailable"
    else:
        status = "assets_ready"
    return {
        "enabled": enabled(),
        "status": status,
        "ready": status == "initialized",
        "assets_ready": assets_ready,
        "model_status": model_status,
        "checkpoint": asset_label(CHECKPOINT),
        "reason": "; ".join(reasons) or None,
        "tokenizer": MODEL_NAME,
        "tokenizer_revision": HF_REVISION,
        "package_versions": package_versions,
    }


def _torch_architecture():
    try:
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except Exception as exc:
        raise MultimodalUnavailable(
            "Multimodal analysis dependencies are unavailable. Install the optional packages listed in multimodal-requirements.txt."
        ) from exc

    class FTTransformerEncoder(nn.Module):
        def __init__(self, num_numeric, category_cardinalities, d_model=128, n_heads=4, n_layers=2, dropout=0.1):
            super().__init__()
            self.num_numeric = num_numeric
            self.num_categories = len(category_cardinalities)
            self.d_model = d_model
            self.numeric_weight = nn.Parameter(torch.randn(num_numeric, d_model) * 0.02)
            self.numeric_bias = nn.Parameter(torch.zeros(num_numeric, d_model))
            self.category_embeddings = nn.ModuleList([nn.Embedding(cardinality, d_model) for cardinality in category_cardinalities])
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x_num, x_cat):
            numeric = x_num.unsqueeze(-1) * self.numeric_weight.unsqueeze(0) + self.numeric_bias.unsqueeze(0)
            categorical = torch.stack([embedding(x_cat[:, i]) for i, embedding in enumerate(self.category_embeddings)], dim=1)
            cls = self.cls_token.expand(x_num.size(0), -1, -1)
            return self.norm(self.transformer(torch.cat([cls, numeric, categorical], dim=1))[:, 0])

    class NarrativeEncoder(nn.Module):
        def __init__(self, deberta, hidden_size=768, output_size=128, dropout=0.1):
            super().__init__()
            self.deberta = deberta
            self.projection = nn.Sequential(nn.Linear(hidden_size, output_size), nn.LayerNorm(output_size), nn.GELU(), nn.Dropout(dropout))
            self.missing_embedding = nn.Parameter(torch.zeros(1, output_size))

        def forward(self, input_ids, attention_mask, narrative_mask):
            token_embeddings = self.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
            pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            representation = self.projection(pooled)
            return torch.where(narrative_mask.unsqueeze(-1) == 0, self.missing_embedding.expand_as(representation), representation)

    class OccurrenceSequenceEncoder(nn.Module):
        def __init__(self, vocab_sizes, embedding_dim=32, output_dim=128):
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(size + 1, embedding_dim, padding_idx=0) for size in vocab_sizes])
            self.gru = nn.GRU(input_size=embedding_dim * 3 + 1, hidden_size=128, batch_first=True, bidirectional=True)
            self.projection = nn.Sequential(nn.Linear(256 + 4, output_dim), nn.ReLU(), nn.Dropout(0.2))

        def forward(self, codes, phases, eventsoes, defining, lengths, summary):
            x = torch.cat([self.embeddings[0](codes), self.embeddings[1](phases), self.embeddings[2](eventsoes), defining.unsqueeze(-1)], dim=-1)
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.gru(packed)
            vector = torch.cat([hidden[-2], hidden[-1]], dim=1)
            return self.projection(torch.cat([vector, summary], dim=1))

    class MultimodalHazardFusion(nn.Module):
        def __init__(self, tabular_encoder, narrative_encoder, sequence_encoder):
            super().__init__()
            self.tabular_encoder = tabular_encoder
            self.narrative_encoder = narrative_encoder
            self.sequence_encoder = sequence_encoder
            self.fusion = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2))
            self.hazard_head = nn.Linear(128, 26)

        def forward(self, x_num, x_cat, input_ids, attention_mask, narrative_mask, codes, phases, eventsoes, defining, lengths, summary):
            tab = self.tabular_encoder(x_num, x_cat)
            narrative = self.narrative_encoder(input_ids, attention_mask, narrative_mask)
            sequence = self.sequence_encoder(codes, phases, eventsoes, defining, lengths, summary)
            return self.hazard_head(self.fusion(torch.cat([tab, narrative, sequence], dim=1)))

    return torch, AutoConfig, AutoModel, AutoTokenizer, FTTransformerEncoder, NarrativeEncoder, OccurrenceSequenceEncoder, MultimodalHazardFusion


class MultimodalPredictor:
    def __init__(self, data_dir: Path, hazard_vocabulary: Path = HAZARD_VOCABULARY):
        self.data_dir = data_dir
        self.hazard_vocabulary = Path(hazard_vocabulary)
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error = None

    def _load(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            required = [CHECKPOINT, NB03 / "tabular_preprocessing.joblib", NB03 / "tabular_features.npz", NB03 / "narrative_tokens.npz", NB03 / "occurrence_sequences.csv", self.data_dir / "master_events.csv", self.data_dir / "aircraft_cleaned.csv", self.data_dir / "narratives_cleaned.csv", self.hazard_vocabulary]
            missing = [str(p) for p in required if not p.is_file()]
            if missing:
                raise MultimodalUnavailable("Required multimodal inference assets are missing: " + ", ".join(missing))
            try:
                self.torch, AutoConfig, AutoModel, AutoTokenizer, FT, Narrative, Sequence, Fusion = _torch_architecture()
                self.preprocessing = joblib.load(NB03 / "tabular_preprocessing.joblib")
                self.numeric_features = list(self.preprocessing["numeric_features"])
                self.categorical_features = list(self.preprocessing["categorical_features"])
                self.category_maps = self.preprocessing["category_maps"]
                if self.numeric_features != NUMERIC_COLUMNS or self.categorical_features != CATEGORICAL_COLUMNS:
                    raise MultimodalUnavailable("Recovered preprocessing feature order does not match the notebook source.")
                cards = list(self.preprocessing["category_cardinalities"])
                if len(cards) != 15:
                    raise MultimodalUnavailable("Recovered category cardinalities do not match the 15-input encoder.")
                if any(len(self.category_maps[col]) + 1 != cards[index] for index, col in enumerate(CATEGORICAL_COLUMNS)):
                    raise MultimodalUnavailable("Recovered category mappings do not agree with the recorded embedding cardinalities.")

                # This archive is a recovered local artifact from the user's notebook;
                # its train_ids are object-dtype strings as originally saved by NumPy.
                with np.load(NB03 / "tabular_features.npz", allow_pickle=True) as arrays:
                    train_ids = set(arrays["train_ids"].astype(str))
                with np.load(NB03 / "narrative_tokens.npz", allow_pickle=False) as arrays:
                    self.saved_token_ids = arrays["ev_id"].astype(str)
                    self.saved_input_ids = arrays["input_ids"]
                    self.saved_attention_mask = arrays["attention_mask"]
                    self.saved_narrative_mask = arrays["narrative_mask"]
                self.saved_token_index = {event_id: i for i, event_id in enumerate(self.saved_token_ids)}
                self.sequence_df = pd.read_csv(NB03 / "occurrence_sequences.csv", low_memory=False)
                self.sequence_df = self.sequence_df.sort_values(["ev_id", "Occurrence_No"]).copy()
                self.sequence_df["ev_id"] = self.sequence_df["ev_id"].astype(str)
                self.sequence_groups = {key: group for key, group in self.sequence_df.groupby("ev_id", sort=False)}
                self.sequence_vocabs = {}
                for name, column in SEQUENCE_COLUMNS.items():
                    values = self.sequence_df.loc[self.sequence_df.ev_id.isin(train_ids), column].fillna("MISSING").astype(str)
                    self.sequence_vocabs[name] = {value: index + 1 for index, value in enumerate(sorted(values.unique()))}
                vocab_sizes = [len(self.sequence_vocabs[name]) for name in ("codes", "phases", "eventsoes")]
                if vocab_sizes != [1257, 48, 96]:
                    raise MultimodalUnavailable(f"Recovered train sequence vocabulary sizes {vocab_sizes} do not match the checkpoint embeddings [1258, 49, 97].")

                tokenizer_files = ["config.json", "tokenizer_config.json", "special_tokens_map.json", "spm.model", "tokenizer.json", "source_revision.json"]
                absent_tokenizer = [name for name in tokenizer_files if not (TOKENIZER_DIR / name).is_file()]
                if absent_tokenizer:
                    raise MultimodalUnavailable("Pinned tokenizer assets are missing: " + ", ".join(absent_tokenizer) + ". Retrieve revision " + HF_REVISION + " into " + str(TOKENIZER_DIR) + ".")
                tokenizer_provenance = json.loads((TOKENIZER_DIR / "source_revision.json").read_text(encoding="utf-8"))
                if tokenizer_provenance.get("repository") != MODEL_NAME or tokenizer_provenance.get("revision") != HF_REVISION:
                    raise MultimodalUnavailable("Saved tokenizer provenance does not match the pinned DeBERTa repository and revision.")
                config = AutoConfig.from_pretrained(TOKENIZER_DIR, local_files_only=True)
                tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
                if getattr(config, "hidden_size", None) != 768:
                    raise MultimodalUnavailable("Pinned DeBERTa configuration has an incompatible hidden size.")
                tab = FT(27, cards)
                text = Narrative(AutoModel.from_config(config))
                seq = Sequence(vocab_sizes=vocab_sizes)
                self.network = Fusion(tab, text, seq)
                # The archive's state_dict is plain tensors. Its recorded selection
                # score/history also contains NumPy float64 scalars; explicitly
                # allow only the NumPy scalar reconstruction primitives and UTF-8
                # byte decoder while retaining PyTorch's restricted unpickler.
                safe_globals = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, codecs.encode]
                with self.torch.serialization.safe_globals(safe_globals):
                    checkpoint = self.torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
                state = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
                if not isinstance(state, dict):
                    raise MultimodalUnavailable("Checkpoint does not contain the expected model_state_dict.")
                self.network.load_state_dict(state, strict=True)
                del checkpoint, state
                self.network.eval()
                self.tokenizer = tokenizer
                self.device = self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
                self.network.to(self.device)
                self.hazards = pd.read_csv(self.hazard_vocabulary).sort_values("class_id", kind="stable")
                if self.hazards.class_id.astype(int).tolist() != list(range(26)):
                    raise MultimodalUnavailable("Hazard vocabulary must contain class IDs 0 through 25 in checkpoint order.")
                self.events = pd.read_csv(self.data_dir / "master_events.csv", low_memory=False)
                self.aircraft = pd.read_csv(self.data_dir / "aircraft_cleaned.csv", low_memory=False)
                self.narratives = pd.read_csv(self.data_dir / "narratives_cleaned.csv", low_memory=False)
                self._loaded = True
            except MultimodalUnavailable as exc:
                self._load_error = str(exc)
                raise
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: check assets and installed optional dependencies."
                raise MultimodalUnavailable(f"Multimodal assets could not be loaded ({type(exc).__name__}). Check the recovery files, tokenizer access, and installed optional dependencies.") from exc

    def _tabular(self, event_id: str):
        event_rows = self.events[self.events.ev_id.astype(str) == str(event_id)]
        if event_rows.empty:
            raise MultimodalUnavailable("The event row required for structured inference is unavailable.")
        event = event_rows.iloc[0]
        event_frame = event_rows[["ev_id"] + [c for c in EVENT_COLUMNS if c in event_rows]].copy()
        missing = [c for c in EVENT_COLUMNS if c not in event_frame]
        if missing:
            raise MultimodalUnavailable("Required event feature columns are unavailable: " + ", ".join(missing))
        ac = self.aircraft[self.aircraft.ev_id.astype(str) == str(event_id)].copy()
        ac_counts = self.aircraft.groupby("ev_id").size()
        if not ac.empty:
            absent = [c for c in AIRCRAFT_COLUMNS if c not in ac]
            if absent:
                raise MultimodalUnavailable("Required aircraft feature columns are unavailable: " + ", ".join(absent))
            selected = ac[["ev_id", "Aircraft_Key"] + AIRCRAFT_COLUMNS].copy()
            for col in AIRCRAFT_NUMERIC:
                selected[col] = pd.to_numeric(selected[col], errors="coerce")
            cat_cols = [c for c in AIRCRAFT_COLUMNS if c not in AIRCRAFT_NUMERIC]
            agg = selected.groupby("ev_id").agg({**{c: "first" for c in cat_cols}, **{c: ["mean", "max"] for c in AIRCRAFT_NUMERIC}})
            agg.columns = [f"{col}_{stat}" if stat else col for col, stat in agg.columns.to_flat_index()]
            aircraft_agg = agg.reset_index()
            aircraft_agg["aircraft_count"] = ac_counts.reindex(aircraft_agg.ev_id).values
            aircraft_agg["multiple_aircraft"] = aircraft_agg.aircraft_count > 1
            row = event_frame.merge(aircraft_agg[["ev_id"] + AIRCRAFT_AGGREGATE_FEATURES], on="ev_id", how="left", validate="one_to_one")
        else:
            row = event_frame.copy()
            row["cert_max_gr_wt_max"] = np.nan
            row["total_seats_max"] = np.nan
            row["num_eng_max"] = np.nan
            row["aircraft_age_mean"] = np.nan
            row["acft_category_first"] = np.nan
            row["far_part_first"] = np.nan
            row["homebuilt_first"] = np.nan
            row["fixed_retractable_first"] = np.nan
            row["type_fly_first"] = np.nan
            row["ifr_equipped_cert_first"] = np.nan
            row["unmanned_first"] = np.nan
        for col in NUMERIC_COLUMNS:
            row[col] = pd.to_numeric(row[col], errors="coerce")
        numeric = self.preprocessing["numeric_scaler"].transform(self.preprocessing["numeric_imputer"].transform(row[NUMERIC_COLUMNS]))
        cat_values = row[CATEGORICAL_COLUMNS].copy()
        for col in CATEGORICAL_COLUMNS:
            cat_values[col] = cat_values[col].fillna("UNKNOWN").astype(str)
        encoded = np.column_stack([cat_values[col].map(self.category_maps[col]).fillna(0).to_numpy(dtype=np.int64) for col in CATEGORICAL_COLUMNS])
        if numeric.shape != (1, 27) or encoded.shape != (1, 15):
            raise MultimodalUnavailable(f"Structured preprocessing produced invalid dimensions {numeric.shape} and {encoded.shape}.")
        return numeric.astype(np.float32), encoded, event, len(ac)

    def _sequence(self, event_id: str):
        group = self.sequence_groups.get(str(event_id))
        arrays = {name: np.zeros((1, MAX_SEQUENCE_LENGTH), dtype=np.int64) for name in SEQUENCE_COLUMNS}
        defining = np.zeros((1, MAX_SEQUENCE_LENGTH), dtype=np.float32)
        summary = np.zeros((1, 4), dtype=np.float32)
        length = np.zeros(1, dtype=np.int64)
        if group is None:
            return arrays, defining, length, summary, {"status": "missing", "record_count": 0, "records_used": []}
        group = group.head(MAX_SEQUENCE_LENGTH)
        n = len(group)
        length[0] = max(n, 1)
        for name, column in SEQUENCE_COLUMNS.items():
            mapped = group[column].fillna("MISSING").astype(str).map(self.sequence_vocabs[name]).fillna(0).astype(np.int64).to_numpy()
            arrays[name][0, :n] = mapped
        defining_values = group["Defining_ev"].fillna(0).astype(str).str.upper()
        defining[0, :n] = defining_values.isin(["1", "T", "TRUE", "Y"]).astype(float)
        summary[0] = [n, group["Occurrence_Code"].nunique(), group["phase_no"].nunique(), defining[0].sum()]
        records = []
        for row in group[["Occurrence_No", "Occurrence_Code", "phase_no", "eventsoe_no", "Defining_ev"]].to_dict("records"):
            records.append({key: self._json_value(value) for key, value in row.items()})
        return arrays, defining, length, summary, {"status": "available", "record_count": int(n), "truncated": len(self.sequence_groups.get(str(event_id), [])) > MAX_SEQUENCE_LENGTH, "records_used": records, "source": "assets/models/objective2/multimodal/nb03/occurrence_sequences.csv"}

    @staticmethod
    def _json_value(value):
        if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
            return None
        return value.item() if hasattr(value, "item") else value

    def predict_event(self, event_id: str, text: str):
        if not enabled():
            raise MultimodalUnavailable("Multimodal analysis is disabled. Set AERO_MULTIMODAL_ENABLED=true and restart the backend.")
        self._load()
        numeric, categorical, event, aircraft_count = self._tabular(event_id)
        narrative = str(text or "")
        tokens = self.tokenizer(narrative, max_length=MAX_LENGTH, padding="max_length", truncation=True, return_tensors="np")
        if tuple(tokens["input_ids"].shape) != (1, MAX_LENGTH):
            raise MultimodalUnavailable("Pinned tokenizer did not produce a 256-token input.")
        narrative_present = bool(narrative.strip())
        saved_index = self.saved_token_index.get(str(event_id))
        if saved_index is None:
            raise MultimodalUnavailable("No saved NB03 narrative token row exists for this historical event.")
        if not np.array_equal(tokens["input_ids"][0], self.saved_input_ids[saved_index]) or not np.array_equal(tokens["attention_mask"][0], self.saved_attention_mask[saved_index]) or int(narrative_present) != int(self.saved_narrative_mask[saved_index]):
            raise MultimodalUnavailable("The supplied factual narrative does not reproduce its saved NB03 token row under the pinned tokenizer. Inference is withheld because source text/token alignment is uncertain.")
        # Use the saved NB03 inputs after confirming the current source text maps
        # to them. This preserves the exact arrays used during training.
        tokens["input_ids"][0] = self.saved_input_ids[saved_index]
        tokens["attention_mask"][0] = self.saved_attention_mask[saved_index]
        seq, defining, lengths, summary, seq_status = self._sequence(event_id)
        t = self.torch
        values = [
            t.as_tensor(numeric, dtype=t.float32, device=self.device),
            t.as_tensor(categorical, dtype=t.long, device=self.device),
            t.as_tensor(tokens["input_ids"], dtype=t.long, device=self.device),
            t.as_tensor(tokens["attention_mask"], dtype=t.long, device=self.device),
            t.as_tensor([int(narrative_present)], dtype=t.bool, device=self.device),
            t.as_tensor(seq["codes"], dtype=t.long, device=self.device),
            t.as_tensor(seq["phases"], dtype=t.long, device=self.device),
            t.as_tensor(seq["eventsoes"], dtype=t.long, device=self.device),
            t.as_tensor(defining, dtype=t.float32, device=self.device),
            t.as_tensor(lengths, dtype=t.long, device=self.device),
            t.as_tensor(summary, dtype=t.float32, device=self.device),
        ]
        try:
            with t.inference_mode():
                probabilities = t.sigmoid(self.network(*values))[0].float().cpu().numpy()
        except Exception as exc:
            raise MultimodalUnavailable(f"Multimodal inference failed ({type(exc).__name__}).") from exc
        if probabilities.shape != (26,) or not np.isfinite(probabilities).all():
            raise MultimodalUnavailable("The inference result is not a finite 26-category probability vector.")
        labels = self.hazards.copy()
        labels["probability"] = probabilities
        labels = labels.sort_values(["probability", "class_id"], ascending=[False, True], kind="stable")
        predictions = [{"rank": rank, "class_id": int(row.class_id), "hazard_key": row.hazard_key, "hazard_name": row.hazard_name, "probability": float(row.probability)} for rank, row in enumerate(labels.itertuples(index=False), 1)]
        event_fields = [{"field": column, "value": self._json_value(event.get(column))} for column in EVENT_COLUMNS]
        aggregate_fields = [{"field": column, "value": self._json_value(self._tabular_row_value(event_id, column))} for column in AIRCRAFT_AGGREGATE_FEATURES if self._tabular_row_value(event_id, column) is not None]
        return {
            "hazard_predictions": predictions,
            "hazard_method": "multimodal_nb04",
            "analysis_method": "Multimodal Analysis",
            "modalities": {
                "narrative": {"status": "available" if narrative_present else "missing", "source": "narratives_cleaned.csv · narr_accf", "token_limit": MAX_LENGTH},
                "structured": {"status": "available" if aircraft_count else "partial", "source": "master_events.csv + aircraft_cleaned.csv", "aircraft_rows": int(aircraft_count), "feature_dimensions": {"numeric": 27, "categorical": 15}},
                "occurrence_sequence": seq_status,
            },
            "source_information": {"event_id": str(event_id), "event_fields": event_fields, "aircraft_feature_values": aggregate_fields, "aircraft_rows": int(aircraft_count), "occurrence_records": seq_status.get("records_used", []), "sequence_records_used": seq_status["record_count"], "narrative_source": "narratives_cleaned.csv · narr_accf" if narrative_present else "No non-empty factual narrative rows", "device": str(self.device), "tokenizer_revision": HF_REVISION},
            "interpretation": "Predicted probabilities are uncalibrated analytical estimates, not confirmed causes or official NTSB findings.",
        }

    def _tabular_row_value(self, event_id: str, column: str):
        # Keep displayed source values aligned with the same event/aircraft
        # aggregation performed in _tabular without returning transformed values.
        ac = self.aircraft[self.aircraft.ev_id.astype(str) == str(event_id)]
        if ac.empty:
            return None
        if column.endswith("_first"):
            source = column[:-6]
            return self._json_value(ac[source].iloc[0]) if source in ac else None
        base = column.rsplit("_", 1)[0]
        if base not in ac:
            return None
        values = pd.to_numeric(ac[base], errors="coerce").dropna()
        if values.empty:
            return None
        if column.endswith("_mean"):
            return float(values.mean())
        if column.endswith("_max"):
            return float(values.max())
        return None
