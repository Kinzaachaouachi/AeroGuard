"""Objective 3 - Level A export bundle builder.

One-off, read-only export: reads the owner's frozen research artifacts under C:\\data\\flight-delay
(and the phase4 freeze manifest produced by the research repo) and writes a small, self-contained
bundle into AeroGuard's own folders:
  - assets/models/objective3/   model-side metadata (thresholds, manifest hash copy, bundle manifest)
  - data/objective3/            replay data (flights, features, contribs, chains, weather, README)

NOTHING under C:\\data\\flight-delay or the research repo is ever modified. This script only reads
parquet/json files with pandas + xgboost and writes new files under AeroGuard's objective3 folders.

Run this with a Python that has pandas + pyarrow + xgboost installed. AeroGuard's own .venv does not
have pyarrow (parquet reader), so by default this was run with the RESEARCH REPO'S OWN .venv
(read-only use of its installed packages -- no code from the research repo's `src/` package is
imported, so nothing is written there and no __pycache__ is created):

    "C:\\Users\\abidi\\Desktop\\here we go\\expr\\multimodal-flight-delay-propagation\\.venv\\Scripts\\python.exe" ^
        backend\\services\\objective3\\tools\\export_bundle.py

Usage:
    python export_bundle.py [--data-dir PATH] [--research-repo PATH] [--out-assets PATH] [--out-data PATH]
                             [--storm-date YYYY-MM-DD] [--outage-date YYYY-MM-DD] [--ordinary-date YYYY-MM-DD]

Dates are auto-selected from the real test-month data unless overridden (see `pick_days`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

HUBS = ["ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "CLT", "LAS", "PHX", "SEA"]
# Gold months actually on disk that fall in the frozen test window (2026-03 .. 2026-10 per
# phase4_freeze.json); as of this export only 2026-03 .. 2026-08 are built.
TEST_MONTHS = ["2026_03", "2026_04", "2026_05", "2026_06", "2026_07", "2026_08"]

DEFAULT_DATA_DIR = Path(r"C:\data\flight-delay")
DEFAULT_RESEARCH_REPO = Path(
    r"C:\Users\abidi\Desktop\here we go\expr\multimodal-flight-delay-propagation"
)
DEFAULT_OUT_ASSETS = Path(__file__).resolve().parents[1].parent.parent.parent / "assets" / "models" / "objective3"
DEFAULT_OUT_DATA = Path(__file__).resolve().parents[1].parent.parent.parent / "data" / "objective3"

XGB_RUN = "main_2024_2025"
FUSION_RUN = "p4_cross_attention_s2026_v2"
AVERAGE_RUN = "p4_average_xgb_cross_attention_s2026_v2"

DAY_STATS_COLUMNS = [
    "id_flight_key", "id_date", "id_origin", "label_ok",
    "y_dep_del15", "aux_origin_storm_day", "x_o_radar_n_frames",
]

# Gold columns we pull for every bundled flight (identifiers, the full x_ input set, labels,
# analysis columns useful for a human explanation, and the ts_ "known at" timestamps).
FLIGHT_COLUMNS_EXTRA = [
    "id_flight_key", "id_date", "id_airline", "id_flight_number", "id_origin", "id_dest",
    "id_tail", "id_sched_dep_utc", "id_sched_arr_utc", "id_t_pred", "id_split",
    "id_prev_flight_key",
    "y_dep_delay", "y_dep_del15", "y_next_dep_delay", "y_next_dep_del15",
    "label_ok", "next_label_ok", "aux_next_flight_key",
    "aux_origin_storm_day", "aux_event_day", "aux_cancelled", "aux_diverted",
    "aux_o_radar_status_lag0", "aux_d_radar_status_lag0",
    "x_crs_elapsed_min", "x_distance", "x_dep_hour_local", "x_has_prev", "x_buffer_min",
    "x_prev_status", "x_prev_dep_delay", "x_prev_arr_delay", "x_chain_leg_number",
    "x_chain_hours",
]

WEATHER_COLUMNS = [
    "id_flight_key",
    "x_o_metar_age_min", "x_o_metar_wind_kt", "x_o_metar_gust_kt", "x_o_metar_vis_sm",
    "x_o_metar_ceiling_ft", "x_o_metar_ts_weather", "x_o_metar_ts_remarks", "x_o_metar_precip",
    "x_o_taf_age_h", "x_o_taf_kind", "x_o_taf_wind_kt", "x_o_taf_gust_kt", "x_o_taf_vis_sm",
    "x_o_taf_ceiling_ft", "x_o_taf_ts", "x_o_taf_ts_max_prob", "x_o_taf_precip",
    "x_o_radar_share_ge20", "x_o_radar_share_ge40", "x_o_radar_max_dbz_near",
    "x_o_radar_trend_ge40", "x_o_radar_n_frames",
    "x_d_metar_ok", "x_d_metar_age_min", "x_d_metar_wind_kt", "x_d_metar_gust_kt",
    "x_d_metar_vis_sm", "x_d_metar_ceiling_ft", "x_d_metar_ts_weather", "x_d_metar_ts_remarks",
    "x_d_metar_precip",
    "x_d_taf_covered", "x_d_taf_age_h", "x_d_taf_kind", "x_d_taf_wind_kt", "x_d_taf_gust_kt",
    "x_d_taf_vis_sm", "x_d_taf_ceiling_ft", "x_d_taf_ts", "x_d_taf_ts_max_prob", "x_d_taf_precip",
    "x_d_radar_share_ge20", "x_d_radar_share_ge40", "x_d_radar_max_dbz_near",
    "x_d_radar_trend_ge40", "x_d_radar_n_frames",
    "aux_o_radar_status_lag0", "aux_o_radar_status_lag1", "aux_o_radar_status_lag2",
    "aux_d_radar_status_lag0", "aux_d_radar_status_lag1", "aux_d_radar_status_lag2",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def say(msg: str) -> None:
    print(f"[export_bundle] {msg}", file=sys.stderr)


# ---- loading source data ------------------------------------------------------------------------

def load_gold_months(data_dir: Path, months: list[str], columns: list[str] | None) -> pd.DataFrame:
    frames = []
    for m in months:
        p = data_dir / "gold" / f"gold_{m}.parquet"
        frames.append(pd.read_parquet(p, columns=columns))
    return pd.concat(frames, ignore_index=True)


def day_stats(data_dir: Path) -> pd.DataFrame:
    """Per-day aggregates over hub-origin, label_ok test-month flights: flight count, late
    rate, storm-day share and origin-radar-missing share. Used to pick the 3 replay days."""
    df = load_gold_months(data_dir, TEST_MONTHS, DAY_STATS_COLUMNS)
    df = df[df["label_ok"] & df["id_origin"].isin(HUBS)]
    g = df.groupby("id_date").agg(
        n_flights=("y_dep_del15", "size"),
        late_rate=("y_dep_del15", "mean"),
        storm_share=("aux_origin_storm_day", "mean"),
        radar_missing_share=("x_o_radar_n_frames", lambda s: float((s == 0).mean())),
    ).reset_index().sort_values("id_date").reset_index(drop=True)
    g["id_date"] = g["id_date"].astype(str).str.slice(0, 10)
    return g


def pick_days(stats: pd.DataFrame, overrides: dict) -> dict:
    """Pick (storm, outage, ordinary) dates from real per-day numbers, with a short, data-backed
    justification for each. `overrides` may fix any of the three via CLI args."""
    median_late = stats["late_rate"].median()
    summer = stats[(stats["id_date"] >= "2026-06-01") & (stats["id_date"] <= "2026-08-31")]
    storm_row = summer.sort_values(["storm_share", "late_rate"], ascending=False).iloc[0]
    storm_date = overrides.get("storm") or storm_row["id_date"]

    gap_window = stats[(stats["id_date"] >= "2026-04-01") & (stats["id_date"] <= "2026-04-03")]
    outage_row = gap_window.sort_values("radar_missing_share", ascending=False).iloc[0]
    outage_date = overrides.get("outage") or outage_row["id_date"]

    stats2 = stats.copy()
    stats2["dist_to_median"] = (stats2["late_rate"] - median_late).abs()
    ordinary_row = stats2.sort_values("dist_to_median").iloc[0]
    ordinary_date = overrides.get("ordinary") or ordinary_row["id_date"]

    def row_for(date):
        r = stats.loc[stats["id_date"] == date]
        return r.iloc[0] if len(r) else None

    sr, orow, ordrow = row_for(storm_date), row_for(outage_date), row_for(ordinary_date)
    justification = {
        "storm_day": {
            "date": str(storm_date),
            "reason": (
                f"summer day (Jun-Aug 2026) with the highest origin-storm-flight share among "
                f"test months: {float(sr['storm_share']):.1%} of hub departures flew on an "
                f"origin METAR thunderstorm day (aux_origin_storm_day), with a late(>=15min) "
                f"rate of {float(sr['late_rate']):.1%} vs a {median_late:.1%} test-period median "
                f"across {int(sr['n_flights'])} hub-origin flights."
            ),
        },
        "outage_day": {
            "date": str(outage_date),
            "reason": (
                f"day inside the documented April 2026 radar gap (19 hourly national radar "
                f"images missing on the IEM server, 2026-04-01 20:00 -> 04-02 14:00 UTC, "
                f"docs/results.md section 'The April 2026 radar gap'); on this date "
                f"{float(orow['radar_missing_share']):.1%} of hub-origin flights have "
                f"x_o_radar_n_frames == 0 (no usable origin radar frame) out of "
                f"{int(orow['n_flights'])} flights."
            ),
        },
        "ordinary_day": {
            "date": str(ordinary_date),
            "reason": (
                f"test-month day whose late(>=15min) rate ({float(ordrow['late_rate']):.1%}) is "
                f"closest to the test-period median ({median_late:.1%}) across "
                f"{int(ordrow['n_flights'])} hub-origin flights, with a storm-day share of "
                f"{float(ordrow['storm_share']):.1%} (near-typical, non-storm, non-outage day)."
            ),
        },
        "test_period_median_late_rate": float(median_late),
    }
    return {"storm": str(storm_date), "outage": str(outage_date), "ordinary": str(ordinary_date),
            "justification": justification}


def months_for_dates(dates: list[str]) -> list[str]:
    return sorted({d.replace("-", "_")[:7] for d in dates})


def load_predictions(data_dir: Path, run: str, subdir: str = "test") -> pd.DataFrame:
    return pd.read_parquet(data_dir / "results" / run / subdir / "predictions.parquet")


def load_next_predictions(data_dir: Path, run: str, subdir: str = "test") -> pd.DataFrame:
    return pd.read_parquet(data_dir / "results" / run / subdir / "next_predictions.parquet")


# ---- XGBoost feature matrix + contribs -----------------------------------------------------------

def apply_categories(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    out = df.copy()
    for col, levels in categories.items():
        if col in out.columns:
            out[col] = out[col].astype("category").cat.set_categories(levels)
    return out


def build_feature_matrix(gold_rows: pd.DataFrame, feature_list: list[str],
                         categories: dict) -> pd.DataFrame:
    x = gold_rows[feature_list].copy()
    cat_cols = [c for c in feature_list if c in categories]
    x = apply_categories(x, {c: categories[c] for c in cat_cols})
    return x


def xgb_contribs(booster_path: Path, x: pd.DataFrame, top_n: int = 5) -> tuple[np.ndarray, list]:
    """pred_contribs=True for every row of `x`; returns (margin_predictions, [top_n contribs])."""
    booster = xgb.Booster()
    booster.load_model(str(booster_path))
    dmat = xgb.DMatrix(x, enable_categorical=True, feature_names=list(x.columns))
    contribs = booster.predict(dmat, pred_contribs=True)  # (n, n_features + 1), last col = bias
    margins = contribs.sum(axis=1)
    feature_names = list(x.columns) + ["bias"]
    top = []
    for row in contribs:
        order = np.argsort(-np.abs(row))[:top_n]
        top.append([{"feature": feature_names[i], "contrib": round(float(row[i]), 4)} for i in order])
    return margins, top


# ---- chains ---------------------------------------------------------------------------------------

def load_rotation_legs(data_dir: Path, months: list[str], flight_keys: set[str]) -> pd.DataFrame:
    frames = []
    for m in months:
        p = data_dir / "phase3" / "test_months" / "units" / "rotation_legs_parts" / f"rotation_legs_{m}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df = df[df["id_flight_key"].isin(flight_keys)]
        if len(df):
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_chains(legs: pd.DataFrame) -> dict:
    """{flight_key: [ordered earlier-leg dicts, oldest first]} from the rotation_legs cache."""
    out: dict[str, list] = {}
    if len(legs) == 0:
        return out
    legs = legs.sort_values(["id_flight_key", "seq_pos"])
    for key, grp in legs.groupby("id_flight_key"):
        rows = []
        for _, r in grp.iterrows():
            rows.append({
                "seq_pos": int(r["seq_pos"]),
                "leg_flight_key": r["leg_flight_key"],
                "leg_status": r["leg_status"],
                "origin": r["origin"],
                "dest": r["dest"],
                "dep_delay_min": None if pd.isna(r["dep_delay"]) else round(float(r["dep_delay"]), 2),
                "arr_delay_min": None if pd.isna(r["arr_delay"]) else round(float(r["arr_delay"]), 2),
                "known_min_delay": None if pd.isna(r["known_min_delay"]) else round(float(r["known_min_delay"]), 2),
                "ground_after_min": None if pd.isna(r["ground_after_min"]) else round(float(r["ground_after_min"]), 2),
                "sched_duration_min": None if pd.isna(r["sched_duration_min"]) else round(float(r["sched_duration_min"]), 2),
                "hours_before_t_pred": None if pd.isna(r["hours_before_t_pred"]) else round(float(r["hours_before_t_pred"]), 3),
            })
        out[key] = rows
    return out


# ---- main ------------------------------------------------------------------------------------------

def to_jsonable(v):
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    if v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--research-repo", type=Path, default=DEFAULT_RESEARCH_REPO)
    ap.add_argument("--out-assets", type=Path, default=DEFAULT_OUT_ASSETS)
    ap.add_argument("--out-data", type=Path, default=DEFAULT_OUT_DATA)
    ap.add_argument("--storm-date", default=None)
    ap.add_argument("--outage-date", default=None)
    ap.add_argument("--ordinary-date", default=None)
    ap.add_argument("--top-contribs", type=int, default=3)
    args = ap.parse_args()

    if xgb is None:
        raise SystemExit("xgboost is required to run this export (pred_contribs); install it in "
                         "the interpreter you run this script with.")

    data_dir: Path = args.data_dir
    out_assets: Path = args.out_assets
    out_data: Path = args.out_data
    out_assets.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    say("computing per-day statistics over the test months (2026-03 .. 2026-08, hub origins)...")
    stats = day_stats(data_dir)
    picks = pick_days(stats, {"storm": args.storm_date, "outage": args.outage_date,
                              "ordinary": args.ordinary_date})
    say(f"chosen dates: storm={picks['storm']} outage={picks['outage']} ordinary={picks['ordinary']}")

    chosen_dates = [picks["storm"], picks["outage"], picks["ordinary"]]
    day_label = {picks["storm"]: "summer_storm", picks["outage"]: "radar_outage",
                picks["ordinary"]: "ordinary"}
    months = months_for_dates(chosen_dates)

    say(f"loading Gold rows for months {months}...")
    gold = load_gold_months(data_dir, months, None)
    gold_date_str = gold["id_date"].astype(str).str.slice(0, 10)
    gold = gold[gold_date_str.isin(chosen_dates) & gold["id_origin"].isin(HUBS)
               & gold["label_ok"]].reset_index(drop=True)
    say(f"{len(gold)} hub-origin, label_ok flights across the 3 chosen days")
    flight_keys = set(gold["id_flight_key"])

    say("loading saved predictions (xgboost, fusion, production average) for the test months...")
    xgb_preds = load_predictions(data_dir, XGB_RUN)
    fusion_preds = load_predictions(data_dir, FUSION_RUN)
    avg_preds = load_predictions(data_dir, AVERAGE_RUN)
    xgb_next = load_next_predictions(data_dir, XGB_RUN)

    xgb_preds = xgb_preds[xgb_preds["id_flight_key"].isin(flight_keys)]
    fusion_preds = fusion_preds[fusion_preds["id_flight_key"].isin(flight_keys)]
    avg_preds = avg_preds[avg_preds["id_flight_key"].isin(flight_keys)]
    xgb_next = xgb_next[xgb_next["id_flight_key"].isin(flight_keys)]

    flights = gold[FLIGHT_COLUMNS_EXTRA].copy()
    flights["day_type"] = flights["id_date"].astype(str).str.slice(0, 10).map(day_label)

    flights = flights.merge(
        xgb_preds[["id_flight_key", "pred_xgb_delay", "pred_xgb_late15"]],
        on="id_flight_key", how="left")
    flights = flights.merge(
        xgb_next[["id_flight_key", "pred_next_xgb"]], on="id_flight_key", how="left")
    flights = flights.merge(
        fusion_preds[["id_flight_key", "pred_delay", "pred_late15", "pred_next_delay"]]
        .rename(columns={"pred_delay": "pred_fusion_delay", "pred_late15": "pred_fusion_late15",
                         "pred_next_delay": "pred_fusion_next_delay"}),
        on="id_flight_key", how="left")
    flights = flights.merge(
        avg_preds[["id_flight_key", "pred_delay", "pred_late15", "pred_next_delay"]]
        .rename(columns={"pred_delay": "pred_production_delay",
                         "pred_late15": "pred_production_late15",
                         "pred_next_delay": "pred_production_next_delay"}),
        on="id_flight_key", how="left")

    say("loading the phase4 freeze manifest (thresholds, hashes)...")
    freeze = json.loads((data_dir / "results" / "phase4_freeze.json").read_text(encoding="utf-8"))
    production_entry = freeze["production"]
    thresholds = production_entry["thresholds"]

    def late15_tier(p: float) -> str:
        if p is None or (isinstance(p, float) and np.isnan(p)):
            return "unknown"
        if p >= thresholds["best_f1"]:
            return "red"
        if p >= thresholds["cheapest_cost"]:
            return "orange"
        return "green"

    flights["alert_tier_production"] = flights["pred_production_late15"].map(late15_tier)

    say("loading the XGBoost input feature list and training-fitted category levels "
        "(from main_2024_2025/inputs.json, already saved by the owner's training run)...")
    main_inputs = json.loads((data_dir / "results" / XGB_RUN / "inputs.json")
                             .read_text(encoding="utf-8"))
    categories = main_inputs["categories"]
    delay_features = main_inputs["features_per_model"]["delay"]
    late15_features = main_inputs["features_per_model"]["late15"]

    say("building the XGBoost feature matrices (delay + late15) for the bundled flights...")
    x_delay = build_feature_matrix(gold, delay_features, categories)
    x_late15 = build_feature_matrix(gold, late15_features, categories)

    say("computing XGBoost pred_contribs (top reasons) with the frozen .ubj models...")
    delay_model_path = data_dir / "results" / XGB_RUN / "models" / "delay.ubj"
    late15_model_path = data_dir / "results" / XGB_RUN / "models" / "late15.ubj"
    delay_margin, delay_top = xgb_contribs(delay_model_path, x_delay, args.top_contribs)
    late15_margin, late15_top = xgb_contribs(late15_model_path, x_late15, args.top_contribs)
    late15_prob = 1.0 / (1.0 + np.exp(-late15_margin))

    # faithfulness check: contribs sum (+ sigmoid for late15) must reproduce the saved predictions
    check = gold[["id_flight_key"]].copy()
    check["recomputed_delay"] = delay_margin
    check["recomputed_late15"] = late15_prob
    check = check.merge(xgb_preds[["id_flight_key", "pred_xgb_delay", "pred_xgb_late15"]],
                        on="id_flight_key", how="left")
    delay_diff = (check["recomputed_delay"] - check["pred_xgb_delay"]).abs()
    late15_diff = (check["recomputed_late15"] - check["pred_xgb_late15"]).abs()
    say(f"contribs faithfulness check: max |delay diff| = {delay_diff.max():.6f}, "
        f"max |late15 diff| = {late15_diff.max():.6f} (should be ~0)")
    if delay_diff.max() > 0.05 or late15_diff.max() > 0.01:
        say("WARNING: recomputed predictions do not match the saved ones closely -- "
            "pred_contribs may not be faithful; see INVENTORY.md")

    contribs_out = {}
    for i, key in enumerate(gold["id_flight_key"].tolist()):
        contribs_out[key] = {"delay_min": delay_top[i], "late15": late15_top[i]}

    say("loading the aircraft rotation chains (earlier legs) for the bundled flights...")
    legs = load_rotation_legs(data_dir, months, flight_keys)
    chains = build_chains(legs)

    # ---- write outputs -----------------------------------------------------------------------

    say("writing data/objective3/flights.csv ...")
    flights_out = flights.copy()
    for col in flights_out.columns:
        if flights_out[col].dtype.kind == "M":
            flights_out[col] = flights_out[col].astype(str)
        elif flights_out[col].dtype.kind == "f":
            flights_out[col] = flights_out[col].round(4)
    flights_out.to_csv(out_data / "flights.csv", index=False, float_format="%.4f")

    # late15_features is exactly delay_features minus "x_dest" (checked against
    # main_2024_2025/inputs.json at every export): one feature-matrix CSV covers both models,
    # which halves the exported size. xgboost_feature_order.json records both orders explicitly.
    assert [f for f in delay_features if f != "x_dest"] == late15_features, (
        "late15 feature list is no longer delay_features minus x_dest -- "
        "export both matrices separately")
    say("writing data/objective3/xgboost_features.csv (delay-model feature order; drop "
        "x_dest for the late15 model) ...")
    # 6 decimals here (not 4, like the other CSVs): this matrix feeds XGBoost's own deep trees
    # (depth 10, 336-390 trees) again at verification/Level-B time, and 4-decimal rounding was
    # observed to flip a handful of borderline split decisions (measured: 4/18937 rows moved by
    # more than 2 minutes, mean abs shift 0.007 min -- see INVENTORY.md); 6 decimals removes
    # that risk at a modest size cost.
    x_delay_out = x_delay.copy()
    for col in x_delay_out.columns:
        if x_delay_out[col].dtype.kind == "f":
            x_delay_out[col] = x_delay_out[col].round(6)
    x_delay_out.insert(0, "id_flight_key", gold["id_flight_key"].values)
    x_delay_out.to_csv(out_data / "xgboost_features.csv", index=False, float_format="%.6f")

    (out_data / "xgboost_feature_order.json").write_text(json.dumps({
        "delay_and_next_delay": delay_features, "late15": late15_features,
        "note": "xgboost_features.csv is in delay_and_next_delay order (82 columns); drop the "
                "x_dest column to get the late15 model's 81-column matrix.",
        "categories": categories,
    }, indent=2), encoding="utf-8")

    say("writing data/objective3/xgboost_contribs.json ...")
    (out_data / "xgboost_contribs.json").write_text(json.dumps(contribs_out, indent=2),
                                                     encoding="utf-8")

    say("writing data/objective3/weather_readable.csv ...")
    weather = gold[WEATHER_COLUMNS].copy()
    for col in weather.columns:
        if weather[col].dtype.kind == "M":
            weather[col] = weather[col].astype(str)
        elif weather[col].dtype.kind == "f":
            weather[col] = weather[col].round(3)
    weather.to_csv(out_data / "weather_readable.csv", index=False, float_format="%.3f")

    say("writing data/objective3/chains.json ...")
    (out_data / "chains.json").write_text(json.dumps(chains, indent=2, default=to_jsonable),
                                          encoding="utf-8")

    say("writing data/objective3/day_selection.json ...")
    (out_data / "day_selection.json").write_text(json.dumps(picks, indent=2), encoding="utf-8")

    say("writing assets/models/objective3/thresholds.json ...")
    threshold_doc = {
        "production_run": production_entry["run"],
        "thresholds": thresholds,
        "semantics": {
            "best_f1": "P(delay>=15min) threshold that maximizes F1 on the validation months "
                      "(Jan-Feb 2026); used as the RED cutoff.",
            "cheapest_cost": "P(delay>=15min) threshold that minimizes the stated cost metric "
                            "(cost_missed_delay=1.0, cost_false_alarm=0.2) on validation; used "
                            "as the ORANGE cutoff.",
            "tiers": "green: score < cheapest_cost. orange: cheapest_cost <= score < best_f1. "
                    "red: score >= best_f1. (Tier mapping is this export's own choice: the "
                    "source freezes two thresholds, not three colors; README.md project_plan.md "
                    "line 75 names the 3-color scheme without giving exact cutoffs.)",
            "ece": "expected calibration error on validation.",
            "precision/recall/f1/cost_per_1000": "computed at the cheapest_cost threshold.",
        },
        "costs": freeze["costs"],
    }
    (out_assets / "thresholds.json").write_text(json.dumps(threshold_doc, indent=2),
                                                encoding="utf-8")

    say("writing assets/models/objective3/manifest_hashes.json (copy of the frozen hashes)...")
    manifest_copy = {
        "source": str(data_dir / "results" / "phase4_freeze.json"),
        "created": freeze["created"],
        "fusion_rule_sha256": freeze["fusion_rule_sha256"],
        "production": {k: v for k, v in production_entry.items() if k != "files"},
        "relevant_models": [
            {"run": e["run"], "model": e["model"], "files": e["files"], "thresholds": e["thresholds"]}
            for e in freeze["models"] if e["run"] in (XGB_RUN, FUSION_RUN, AVERAGE_RUN)
        ],
    }
    (out_assets / "manifest_hashes.json").write_text(json.dumps(manifest_copy, indent=2),
                                                      encoding="utf-8")

    # bundle manifest: sha256 + size of every exported file (written last, hashing everything above)
    say("writing bundle manifest (sha256 of every exported file)...")
    exported = []
    for folder, label in ((out_data, "data/objective3"), (out_assets, "assets/models/objective3")):
        for p in sorted(folder.glob("*")):
            if p.is_file() and p.name != "bundle_manifest.json" and p.name != "README.md":
                exported.append((label + "/" + p.name, p))
    # README.md is written by a separate step (write_readme) before the manifest is finalized;
    # include it too if present.
    readme_path = out_data / "README.md"
    bundle_manifest = {
        "generated_by": "backend/services/objective3/tools/export_bundle.py",
        "chosen_dates": picks,
        "files": {
            rel: {"bytes": p.stat().st_size, "sha256": sha256(p)} for rel, p in exported
        },
    }
    total_bytes = sum(v["bytes"] for v in bundle_manifest["files"].values())
    bundle_manifest["total_bytes_before_readme"] = total_bytes
    (out_assets / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, indent=2),
                                                      encoding="utf-8")

    say(f"done. {len(exported)} files exported, {total_bytes / 1e6:.2f} MB (excl. README).")
    say(f"flights: {len(flights)}, feature rows: {len(x_delay)}, chains: {len(chains)}")


if __name__ == "__main__":
    main()
