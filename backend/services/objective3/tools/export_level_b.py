"""Objective 3 - Level B export: frozen model files + full-precision inputs for real inference.

One-off, READ-ONLY export against the owner's frozen research artifacts under
C:\\data\\flight-delay (phase4_freeze.json, main_2024_2025 XGBoost, p4_cross_attention_s2026_v2
fusion). Nothing under C:\\data\\flight-delay or the research repo is ever modified. Writes only
into AeroGuard's own folders:
  - assets/models/objective3/level_b/   frozen model files (.ubj, fusion state_dict .pt) +
                                         preprocessing.json + manifest.json (sha256 of
                                         everything copied + the original source hashes)
  - data/objective3/level_b/            full-precision inputs/predictions for the bundled
                                         flights (xgboost matrix for all flights; fusion
                                         tabular/rotation/text/radar inputs for a stated subset)

Run with the RESEARCH REPO's OWN .venv (read-only use of its installed packages: pandas,
pyarrow, xgboost, torch -- AeroGuard's own .venv has no pyarrow):

    "C:\\Users\\abidi\\Desktop\\here we go\\expr\\multimodal-flight-delay-propagation\\.venv\\Scripts\\python.exe" ^
        backend\\services\\objective3\\tools\\export_level_b.py

No code from the research repo's `src/` package is imported: every small utility needed (the
float16-embedding-cache read, SHA-1 text keys) is reimplemented inline below from the same
public file formats the research code documents (src/models/embed.py, src/models/units.py --
read, not imported), the same choice export_bundle.py made for Level A.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

DEFAULT_DATA_DIR = Path(r"C:\data\flight-delay")
AEROGUARD_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_ASSETS = AEROGUARD_ROOT / "assets" / "models" / "objective3" / "level_b"
DEFAULT_OUT_DATA = AEROGUARD_ROOT / "data" / "objective3" / "level_b"
LEVEL_A_DATA = AEROGUARD_ROOT / "data" / "objective3"

XGB_RUN = "main_2024_2025"
FUSION_RUN = "p4_cross_attention_s2026_v2"
RADAR_ENCODER = "resnet18"
TEXT_FORM = "decoded"


def say(msg: str) -> None:
    print(f"[export_level_b] {msg}", file=sys.stderr)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha1(text: str) -> str:
    """src/models/units.py::text_sha, reimplemented (SHA-1 of the text, hex)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# ---- reading the owner's frozen embedding caches (reimplemented, no src/ import) -----------------

def read_embedding_cache(path: Path, key_col: str) -> tuple[np.ndarray, np.ndarray]:
    """(keys, (n, dim) float16 embeddings) of one cache file written by
    src/models/embed.py::write_embeddings (FixedSizeBinaryArray column 'emb', metadata
    emb_dim). Read-only re-implementation of embed.read_embeddings."""
    table = pq.read_table(str(path))
    dim = int(table.schema.metadata[b"emb_dim"])
    keys = table.column(key_col).to_numpy(zero_copy_only=False)
    emb_col = table.column("emb").combine_chunks()
    raw = np.frombuffer(emb_col.buffers()[1], dtype=np.float16, count=len(keys) * dim)
    return keys, raw.reshape(len(keys), dim)


def load_gold_months(data_dir: Path, months: list[str]) -> pd.DataFrame:
    frames = []
    for m in months:
        frames.append(pd.read_parquet(data_dir / "gold" / f"gold_{m}.parquet"))
    return pd.concat(frames, ignore_index=True)


# ---- XGBoost: full-precision feature matrix + frozen model copies --------------------------------

def export_xgboost(data_dir: Path, gold: pd.DataFrame, out_assets: Path, out_data: Path) -> dict:
    main_inputs = json.loads((data_dir / "results" / XGB_RUN / "inputs.json")
                             .read_text(encoding="utf-8"))
    categories = main_inputs["categories"]
    delay_features = main_inputs["features_per_model"]["delay"]
    late15_features = main_inputs["features_per_model"]["late15"]
    assert [f for f in delay_features if f != "x_dest"] == late15_features

    say("writing full-precision XGBoost feature matrix (all bundled flights, repr floats, "
        "no rounding)...")
    x = gold[delay_features].copy()
    x.insert(0, "id_flight_key", gold["id_flight_key"].to_numpy())
    out_data.mkdir(parents=True, exist_ok=True)
    x.to_csv(out_data / "xgboost_features_full_precision.csv", index=False)  # default: repr floats

    say("copying frozen XGBoost .ubj models (delay, late15, next_delay)...")
    xgb_dir = out_assets / "xgb"
    xgb_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in ("delay", "late15", "next_delay"):
        src = data_dir / "results" / XGB_RUN / "models" / f"{name}.ubj"
        dst = xgb_dir / f"{name}.ubj"
        dst.write_bytes(src.read_bytes())
        copied[name] = {"path": f"xgb/{name}.ubj", "bytes": dst.stat().st_size,
                        "sha256": sha256(dst), "source_path": str(src),
                        "source_sha256": sha256(src)}
    (out_assets / "xgb_preprocessing.json").write_text(json.dumps({
        "categories": categories, "features_per_model": main_inputs["features_per_model"]},
        indent=2), encoding="utf-8")
    return {"categories": categories, "features_per_model": main_inputs["features_per_model"],
            "copied_files": copied, "n_flights_full_precision": len(x)}


# ---- predictions at full precision ----------------------------------------------------------------

def export_full_precision_predictions(data_dir: Path, flight_keys: list[str],
                                      out_data: Path) -> int:
    say("loading full-precision test predictions (xgboost, fusion, production) and the "
        "next-leg xgboost predictions...")
    xgb_p = pd.read_parquet(data_dir / "results" / XGB_RUN / "test" / "predictions.parquet")
    xgb_next = pd.read_parquet(data_dir / "results" / XGB_RUN / "test" / "next_predictions.parquet")
    fusion_p = pd.read_parquet(data_dir / "results" / FUSION_RUN / "test" / "predictions.parquet")
    avg_p = pd.read_parquet(data_dir / "results" / "p4_average_xgb_cross_attention_s2026_v2"
                            / "test" / "predictions.parquet")

    keys = set(flight_keys)
    xgb_p = xgb_p[xgb_p["id_flight_key"].isin(keys)][
        ["id_flight_key", "pred_xgb_delay", "pred_xgb_late15"]]
    xgb_next = xgb_next[xgb_next["id_flight_key"].isin(keys)][["id_flight_key", "pred_next_xgb"]]
    fusion_p = fusion_p[fusion_p["id_flight_key"].isin(keys)][
        ["id_flight_key", "pred_delay", "pred_late15", "pred_next_delay"]].rename(columns={
            "pred_delay": "pred_fusion_delay", "pred_late15": "pred_fusion_late15",
            "pred_next_delay": "pred_fusion_next_delay"})
    avg_p = avg_p[avg_p["id_flight_key"].isin(keys)][
        ["id_flight_key", "pred_delay", "pred_late15", "pred_next_delay"]].rename(columns={
            "pred_delay": "pred_production_delay", "pred_late15": "pred_production_late15",
            "pred_next_delay": "pred_production_next_delay"})

    out = pd.DataFrame({"id_flight_key": flight_keys})
    out = out.merge(xgb_p, on="id_flight_key", how="left")
    out = out.merge(xgb_next, on="id_flight_key", how="left")
    out = out.merge(fusion_p, on="id_flight_key", how="left")
    out = out.merge(avg_p, on="id_flight_key", how="left")
    out.to_csv(out_data / "predictions_full_precision.csv", index=False)  # default: repr floats
    return len(out)


# ---- fusion: preprocessing JSON + frozen state_dict -----------------------------------------------

def export_fusion_preprocessing(data_dir: Path, out_assets: Path) -> dict:
    fusion_dir = data_dir / "results" / FUSION_RUN
    settings = json.loads((fusion_dir / "settings.json").read_text(encoding="utf-8"))
    inputs = json.loads((fusion_dir / "inputs.json").read_text(encoding="utf-8"))

    say("re-saving the fusion state_dict (plain tensors, weights_only-loadable, torch 2.6 "
        "compatible) ...")
    if torch is None:
        raise SystemExit("torch is required to re-save the fusion weights")
    state = torch.load(fusion_dir / "model.pt", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(hasattr(v, "numpy") for v in state.values()):
        raise ValueError("model.pt is not a plain state_dict of tensors; refusing to re-save")
    fusion_out_dir = out_assets / "fusion"
    fusion_out_dir.mkdir(parents=True, exist_ok=True)
    out_pt = fusion_out_dir / "model_state_dict.pt"
    torch.save(state, out_pt)
    # round-trip check: the re-saved file must load back to bit-identical tensors
    reloaded = torch.load(out_pt, map_location="cpu", weights_only=True)
    for k in state:
        if not torch.equal(state[k], reloaded[k]):
            raise ValueError(f"re-saved state_dict tensor {k!r} does not round-trip exactly")

    preprocessing = {
        "arch": settings["arch"], "modalities": settings["modalities"],
        "no_destination": settings["no_destination"],
        "drop_sources": settings.get("drop_sources") or [],
        "params": settings["params"], "constants": settings["constants"],
        "tabular_features": inputs["features"], "dropped_constant_features": inputs["dropped_constant"],
        "tabular_prep": inputs["prep"],
        "sequence": inputs["sequence"],
        "slots": inputs["slots"],
        "text_form": inputs["text_form"], "text_encoder": inputs["text_encoder"],
        "radar_encoder": inputs["radar_encoder"],
    }
    (out_assets / "fusion_preprocessing.json").write_text(
        json.dumps(preprocessing, indent=2), encoding="utf-8")
    return {"path": "fusion/model_state_dict.pt", "bytes": out_pt.stat().st_size,
            "sha256": sha256(out_pt), "source_path": str(fusion_dir / "model.pt"),
            "source_sha256": sha256(fusion_dir / "model.pt")}


# ---- fusion: deduplicated text / radar embeddings for the bundled flights ------------------------

def export_fusion_embeddings(data_dir: Path, flight_keys: list[str], months: list[str],
                             out_data: Path) -> dict:
    say("reading flight_units.parquet (test_months) for the bundled flights' slot unit keys...")
    fu = pq.read_table(data_dir / "phase3" / "test_months" / "units" / "flight_units.parquet"
                      ).to_pandas()
    fu = fu.set_index("id_flight_key")
    missing = [k for k in flight_keys if k not in fu.index]
    if missing:
        raise ValueError(f"{len(missing)} bundled flights have no row in flight_units.parquet "
                         f"(first: {missing[:3]})")
    fu = fu.loc[flight_keys]

    say("reading metar_units.parquet / taf_units.parquet (test_months) for unit_key -> decoded "
        "text ...")
    metar_units = pq.read_table(
        data_dir / "phase3" / "test_months" / "units" / "metar_units.parquet",
        columns=["unit_key", "decoded"]).to_pandas().drop_duplicates("unit_key").set_index(
        "unit_key")["decoded"]
    taf_units = pq.read_table(
        data_dir / "phase3" / "test_months" / "units" / "taf_units.parquet",
        columns=["unit_key", "decoded"]).to_pandas().drop_duplicates("unit_key").set_index(
        "unit_key")["decoded"]

    def dedup_text_table(unit_cols: list[str], units_map: pd.Series, cache_file: Path,
                         label: str) -> tuple[np.ndarray, dict]:
        used = pd.concat([fu[c] for c in unit_cols]).dropna().unique().tolist()
        used = sorted(str(u) for u in used)
        say(f"{label}: {len(used)} distinct units across {len(unit_cols)} slot column(s)")
        texts = []
        for u in used:
            if u not in units_map.index:
                raise ValueError(f"{label} unit {u!r} has no row in *_units.parquet")
            texts.append(str(units_map.loc[u]))
        shas = [text_sha1(t) for t in texts]
        keys, emb = read_embedding_cache(cache_file, "text_sha")
        row_of_sha = {k: i for i, k in enumerate(keys)}
        missing_sha = [s for s in shas if s not in row_of_sha]
        if missing_sha:
            raise ValueError(f"{label}: {len(missing_sha)} decoded texts have no cached "
                             f"embedding (first sha: {missing_sha[0]})")
        idx = np.array([row_of_sha[s] for s in shas], dtype=np.int64)
        uniq_emb = emb[idx]
        unit_to_row = {u: i for i, u in enumerate(used)}
        return uniq_emb, unit_to_row

    # The global phase3/cache/text/minilm caches only hold train+validation texts; the
    # test-month texts (needed for these bundled flights) are cached separately under
    # phase3/test_months/cache/text/minilm/ (same file format, built by the Phase 4 part-3
    # test-month embedding step). Try the test_months cache first, fall back to the global one.
    def cache_path(unit_type: str) -> Path:
        test_path = (data_dir / "phase3" / "test_months" / "cache" / "text" / "minilm"
                    / f"{unit_type}_{TEXT_FORM}.parquet")
        return test_path if test_path.exists() else (
            data_dir / "phase3" / "cache" / "text" / "minilm" / f"{unit_type}_{TEXT_FORM}.parquet")

    say("joining origin+dest METAR units to the decoded-text MiniLM cache (test-months) ...")
    metar_emb, metar_row_of = dedup_text_table(
        ["o_metar", "d_metar"], metar_units, cache_path("metar"), "metar")
    say("joining origin+dest TAF units to the decoded-text MiniLM cache (test-months) ...")
    taf_emb, taf_row_of = dedup_text_table(
        ["o_taf", "d_taf"], taf_units, cache_path("taf"), "taf")

    say("joining origin+dest radar units to the test-months ResNet18 cache (by month)...")
    radar_used = pd.concat([fu["o_radar"], fu["d_radar"]]).dropna().unique().tolist()
    radar_used_set = set(str(u) for u in radar_used)
    radar_row_of: dict[str, int] = {}
    radar_rows: list[np.ndarray] = []
    radar_dir = data_dir / "phase3" / "test_months" / "cache" / "radar" / RADAR_ENCODER
    for month in months:
        part = radar_dir / f"part_{month}.parquet"
        if not part.exists():
            continue
        keys, emb = read_embedding_cache(part, "unit_key")
        for k, row in zip(keys, emb):
            k = str(k)
            if k in radar_used_set and k not in radar_row_of:
                radar_row_of[k] = len(radar_rows)
                radar_rows.append(row)
    missing_radar = radar_used_set - set(radar_row_of)
    if missing_radar:
        raise ValueError(f"{len(missing_radar)} radar units have no cached embedding in any "
                         f"of {months} (first: {sorted(missing_radar)[:3]})")
    radar_emb = np.stack(radar_rows) if radar_rows else np.zeros((0, 512), dtype=np.float16)
    say(f"radar: {len(radar_row_of)} distinct units")

    np.save(out_data / "emb_metar.npy", np.ascontiguousarray(metar_emb, dtype=np.float16))
    np.save(out_data / "emb_taf.npy", np.ascontiguousarray(taf_emb, dtype=np.float16))
    np.save(out_data / "emb_radar.npy", np.ascontiguousarray(radar_emb, dtype=np.float16))

    def idx_for(col: str, mapping: dict) -> np.ndarray:
        return np.array([mapping.get(str(v), -1) if pd.notna(v) else -1 for v in fu[col]],
                        dtype=np.int32)

    slot_index = {
        "o_metar": idx_for("o_metar", metar_row_of), "d_metar": idx_for("d_metar", metar_row_of),
        "o_taf": idx_for("o_taf", taf_row_of), "d_taf": idx_for("d_taf", taf_row_of),
        "o_radar": idx_for("o_radar", radar_row_of), "d_radar": idx_for("d_radar", radar_row_of),
    }
    np.savez(out_data / "slot_index.npz",
            flight_key=np.array(flight_keys, dtype=object),
            **slot_index)
    return {
        "n_flights": len(flight_keys),
        "metar_unique": int(metar_emb.shape[0]), "metar_dim": int(metar_emb.shape[1]),
        "taf_unique": int(taf_emb.shape[0]), "taf_dim": int(taf_emb.shape[1]),
        "radar_unique": int(radar_emb.shape[0]),
        "radar_dim": int(radar_emb.shape[1]) if radar_emb.shape[0] else None,
        "present_share": {c: float((fu[c].notna()).mean()) for c in
                          ("o_metar", "d_metar", "o_taf", "d_taf", "o_radar", "d_radar")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-assets", type=Path, default=DEFAULT_OUT_ASSETS)
    ap.add_argument("--out-data", type=Path, default=DEFAULT_OUT_DATA)
    args = ap.parse_args()

    data_dir: Path = args.data_dir
    out_assets: Path = args.out_assets
    out_data: Path = args.out_data
    out_assets.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    say("reading Level-A flights.csv for the bundled flight key list (read-only, not modified)...")
    flights_a = pd.read_csv(LEVEL_A_DATA / "flights.csv")
    flight_keys = flights_a["id_flight_key"].tolist()
    dates = flights_a["id_date"].astype(str).str.slice(0, 10)
    months = sorted({d[:7].replace("-", "_") for d in dates})
    say(f"{len(flight_keys)} bundled flights across months {months}")

    say("loading fresh Gold rows at full precision for those months...")
    gold = load_gold_months(data_dir, months)
    gold = gold[gold["id_flight_key"].isin(set(flight_keys))].reset_index(drop=True)
    gold = gold.set_index("id_flight_key", drop=False).loc[flight_keys].reset_index(drop=True)
    assert len(gold) == len(flight_keys), (len(gold), len(flight_keys))

    xgb_info = export_xgboost(data_dir, gold, out_assets, out_data)
    n_pred = export_full_precision_predictions(data_dir, flight_keys, out_data)
    fusion_file_info = export_fusion_preprocessing(data_dir, out_assets)
    fusion_emb_info = export_fusion_embeddings(data_dir, flight_keys, months, out_data)

    say("loading phase4_freeze.json for the original source hashes...")
    freeze = json.loads((data_dir / "results" / "phase4_freeze.json").read_text(encoding="utf-8"))
    freeze_files = {f"{e['run']}/{name}": rec["sha256"]
                    for e in freeze["models"] if e["run"] in (XGB_RUN, FUSION_RUN)
                    for name, rec in e["files"].items()}

    manifest = {
        "generated_by": "backend/services/objective3/tools/export_level_b.py",
        "source_runs": {"xgboost": XGB_RUN, "fusion": FUSION_RUN},
        "n_flights_xgboost_full_precision": xgb_info["n_flights_full_precision"],
        "n_flights_predictions_full_precision": n_pred,
        "fusion_embeddings": fusion_emb_info,
        "copied_files": {**xgb_info["copied_files"],
                        "fusion_model_state_dict": fusion_file_info},
        "phase4_freeze_source_sha256": freeze_files,
    }
    all_files = [out_assets / "xgb" / f"{n}.ubj" for n in ("delay", "late15", "next_delay")]
    all_files += [out_assets / "fusion" / "model_state_dict.pt"]
    size_bundle = sum(p.stat().st_size for p in all_files)
    for p in sorted(out_data.glob("*")):
        if p.is_file():
            size_bundle += p.stat().st_size
    manifest["total_bytes"] = size_bundle
    (out_assets / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    say(f"done. assets={out_assets} data={out_data}")
    say(f"total level_b size (models + full-precision data, excl. manifest/preprocessing json): "
        f"{size_bundle / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
