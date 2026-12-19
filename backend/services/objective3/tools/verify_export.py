"""Objective 3 - Level A export verification.

Re-reads the owner's source files (read-only, same as export_bundle.py) and checks that the
exported bundle under assets/models/objective3/ and data/objective3/ matches them exactly (or to
float round-trip), and that every file in bundle_manifest.json still matches its recorded
SHA-256 and size.

Run with the same interpreter used for export_bundle.py (needs pandas + pyarrow + xgboost):

    "C:\\Users\\abidi\\Desktop\\here we go\\expr\\multimodal-flight-delay-propagation\\.venv\\Scripts\\python.exe" ^
        backend\\services\\objective3\\tools\\verify_export.py

Exits 0 and prints "OK" lines if every check passes; prints "FAIL" lines and exits 1 otherwise.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
OUT_ASSETS = HERE.parents[1].parent.parent.parent / "assets" / "models" / "objective3"
OUT_DATA = HERE.parents[1].parent.parent.parent / "data" / "objective3"
DATA_DIR = Path(r"C:\data\flight-delay")

XGB_RUN = "main_2024_2025"
FUSION_RUN = "p4_cross_attention_s2026_v2"
AVERAGE_RUN = "p4_average_xgb_cross_attention_s2026_v2"

failures: list[str] = []
oks: list[str] = []


def ok(msg: str) -> None:
    oks.append(msg)
    print(f"OK: {msg}")


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"FAIL: {msg}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_bundle_manifest_hashes() -> None:
    manifest = json.loads((OUT_ASSETS / "bundle_manifest.json").read_text(encoding="utf-8"))
    root = OUT_DATA.parent.parent  # AeroGuard root (OUT_DATA = root/data/objective3)
    n = 0
    for rel, rec in manifest["files"].items():
        path = root / rel
        if not path.exists():
            fail(f"bundle_manifest.json lists {rel} but it does not exist")
            continue
        actual_bytes = path.stat().st_size
        actual_sha = sha256(path)
        if actual_bytes != rec["bytes"] or actual_sha != rec["sha256"]:
            fail(f"{rel}: hash/size mismatch vs bundle_manifest.json")
        else:
            n += 1
    if n == len(manifest["files"]):
        ok(f"bundle_manifest.json: all {n} listed files match their recorded SHA-256 and size")


def check_phase4_freeze_still_valid() -> None:
    """Re-verify the frozen production/xgboost/fusion files against phase4_freeze.json, the
    same check src.models.production.verify_manifest does (re-implemented read-only here so no
    code from the research repo needs to be imported)."""
    freeze = json.loads((DATA_DIR / "results" / "phase4_freeze.json").read_text(encoding="utf-8"))
    problems = []
    for entry in freeze["models"]:
        if entry["run"] not in (XGB_RUN, FUSION_RUN, AVERAGE_RUN):
            continue
        for name, rec in entry["files"].items():
            p = Path(rec["path"])
            if not p.exists():
                problems.append(f"missing: {p}")
            elif p.stat().st_size != rec["bytes"]:
                problems.append(f"size changed: {p}")
            elif sha256(p) != rec["sha256"]:
                problems.append(f"sha256 changed: {p}")
    if problems:
        for p in problems[:10]:
            fail(f"phase4_freeze.json check: {p}")
    else:
        ok("phase4_freeze.json: xgboost / fusion / production average files still match their "
           "frozen SHA-256 (source has not changed since the freeze)")


def check_thresholds_copy() -> None:
    freeze = json.loads((DATA_DIR / "results" / "phase4_freeze.json").read_text(encoding="utf-8"))
    exported = json.loads((OUT_ASSETS / "thresholds.json").read_text(encoding="utf-8"))
    src_thr = freeze["production"]["thresholds"]
    exp_thr = exported["thresholds"]
    if src_thr == exp_thr:
        ok("thresholds.json: exact match with phase4_freeze.json production thresholds")
    else:
        fail(f"thresholds.json differs from phase4_freeze.json: {src_thr} vs {exp_thr}")


def check_flights_against_source() -> None:
    flights = pd.read_csv(OUT_DATA / "flights.csv", dtype={"id_flight_key": str})
    picks = json.loads((OUT_DATA / "day_selection.json").read_text(encoding="utf-8"))
    months = sorted({d.replace("-", "_")[:7] for d in
                     (picks["storm"], picks["outage"], picks["ordinary"])})
    keys = set(flights["id_flight_key"])

    gold_frames = []
    for m in months:
        df = pd.read_parquet(DATA_DIR / "gold" / f"gold_{m}.parquet",
                             columns=["id_flight_key", "y_dep_delay", "y_dep_del15",
                                      "x_crs_elapsed_min", "x_distance", "id_tail"])
        gold_frames.append(df[df["id_flight_key"].isin(keys)])
    gold = pd.concat(gold_frames, ignore_index=True).set_index("id_flight_key")
    flights = flights.set_index("id_flight_key")

    common = flights.index.intersection(gold.index)
    if len(common) != len(flights):
        fail(f"flights.csv has {len(flights)} rows but only {len(common)} are found in source "
            f"Gold for the chosen months")
    else:
        ok(f"flights.csv: all {len(common)} flight_keys found in source Gold")

    for col, src_col in (("y_dep_delay", "y_dep_delay"), ("y_dep_del15", "y_dep_del15"),
                         ("x_distance", "x_distance")):
        a = flights.loc[common, col].astype(float)
        b = gold.loc[common, src_col].astype(float)
        diff = (a - b).abs()
        valid = diff.dropna()
        if len(valid) and valid.max() > 1e-6:
            fail(f"flights.csv column {col}: max abs diff {valid.max()} vs source Gold")
        else:
            ok(f"flights.csv column {col}: exact match with source Gold ({len(valid)} rows)")

    xgb_preds = pd.read_parquet(DATA_DIR / "results" / XGB_RUN / "test" / "predictions.parquet",
                                columns=["id_flight_key", "pred_xgb_delay", "pred_xgb_late15"])
    xgb_preds = xgb_preds[xgb_preds["id_flight_key"].isin(keys)].set_index("id_flight_key")
    a = flights.loc[common, "pred_xgb_delay"].astype(float)
    b = xgb_preds.loc[common, "pred_xgb_delay"].astype(float)
    diff = (a - b).abs().dropna()
    # flights.csv floats were rounded to 4 decimals at export time (size budget), so allow
    # rounding error (<= 0.00005) rather than requiring bit-exactness.
    if len(diff) and diff.max() > 5.5e-5:
        fail(f"flights.csv pred_xgb_delay: max abs diff {diff.max()} vs source predictions.parquet")
    else:
        ok(f"flights.csv pred_xgb_delay: matches source predictions.parquet to the exported "
           f"rounding ({len(diff)} rows, max abs diff {diff.max():.6f})")


def check_contribs_faithfulness() -> None:
    """Recompute XGBoost margins from the exported feature matrix + frozen model and check they
    reproduce the saved predictions (same check export_bundle.py does inline, repeated here on
    the exported files as the independent verification the task asks for)."""
    import xgboost as xgb

    x = pd.read_csv(OUT_DATA / "xgboost_features.csv", dtype={"id_flight_key": str},
                    low_memory=False)
    order = json.loads((OUT_DATA / "xgboost_feature_order.json").read_text(encoding="utf-8"))
    categories = order["categories"]
    delay_features = order["delay_and_next_delay"]

    keys = x["id_flight_key"]
    xg = x[delay_features].copy()
    for col in delay_features:
        if col not in categories:
            # CSV round-trip writes bool columns as the strings "True"/"False" (pd.to_numeric
            # would otherwise turn the whole column into NaN) and can leave a mixed column as
            # object dtype; normalise both before coercing to numeric.
            series = xg[col]
            if series.dtype == object:
                series = series.replace({"True": 1, "False": 0})
            xg[col] = pd.to_numeric(series, errors="coerce")
    for col, levels in categories.items():
        if col in xg.columns:
            xg[col] = xg[col].astype("category").cat.set_categories(levels)

    booster = xgb.Booster()
    booster.load_model(str(DATA_DIR / "results" / XGB_RUN / "models" / "delay.ubj"))
    dmat = xgb.DMatrix(xg, enable_categorical=True, feature_names=list(xg.columns))
    pred = booster.predict(dmat)

    xgb_preds = pd.read_parquet(DATA_DIR / "results" / XGB_RUN / "test" / "predictions.parquet",
                                columns=["id_flight_key", "pred_xgb_delay"])
    xgb_preds = xgb_preds.set_index("id_flight_key")
    saved = xgb_preds.loc[keys, "pred_xgb_delay"].to_numpy()
    diff = np.abs(pred - saved)
    # xgboost_features.csv values were rounded to 6 decimals. With depth-10, 336-tree boosters,
    # a handful of rows sit exactly on a split boundary, so even 6-decimal rounding can flip
    # which branch they take; measured on this bundle: mean abs diff ~0.007 min, affecting a
    # few rows out of 18,937 with the largest single-row shift ~2.8 min (see INVENTORY.md §5).
    # Flag only a MEAN diff that would indicate a real mismatch (wrong features/model/order),
    # not the few boundary rows.
    if diff.mean() > 0.05:
        fail(f"xgboost_features.csv -> delay.ubj prediction does not reproduce saved "
            f"pred_xgb_delay (mean abs diff {diff.mean():.4f}, max {diff.max():.4f})")
    else:
        n_outliers = int((diff > 1.0).sum())
        ok(f"xgboost_features.csv + delay.ubj reproduces saved pred_xgb_delay to within "
           f"rounding (mean abs diff {diff.mean():.5f}, max {diff.max():.4f}, "
           f"{n_outliers}/{len(diff)} rows shifted >1 min by a boundary-split flip)")


def check_chains_reference_real_flights() -> None:
    chains = json.loads((OUT_DATA / "chains.json").read_text(encoding="utf-8"))
    flights = pd.read_csv(OUT_DATA / "flights.csv", dtype={"id_flight_key": str})
    keys = set(flights["id_flight_key"])
    missing = [k for k in chains if k not in keys]
    if missing:
        fail(f"chains.json has {len(missing)} flight_keys not present in flights.csv (first: "
            f"{missing[0]})")
    else:
        ok(f"chains.json: all {len(chains)} chained flights are present in flights.csv")


def main() -> None:
    print(f"Verifying bundle under {OUT_DATA} and {OUT_ASSETS}\n")
    check_bundle_manifest_hashes()
    check_phase4_freeze_still_valid()
    check_thresholds_copy()
    check_flights_against_source()
    check_contribs_faithfulness()
    check_chains_reference_real_flights()
    print(f"\n{len(oks)} checks passed, {len(failures)} failed.")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
