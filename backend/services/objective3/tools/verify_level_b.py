"""Objective 3 - Level B verification: independent sanity pass after export_level_b.py.

Run with AeroGuard's own .venv (xgboost 3.2.0, torch 2.6.0+cpu - the real runtime engine):

    .venv\\Scripts\\python.exe backend\\services\\objective3\\tools\\verify_level_b.py [--n-per-day 200]

Checks (prints PASS/FAIL for each, exit code 1 if any fails):
1. every file assets/models/objective3/level_b/manifest.json lists exists and matches its
   recorded SHA-256; the 3 XGBoost .ubj copies are byte-identical to their recorded source hash.
2. the fusion state_dict loads under torch 2.6 (weights_only=True) with the exact shapes the
   architecture in inference/architecture.py expects.
3. `engine_status()` reports available=True without loading anything.
4. a stratified sample (--n-per-day per replay day) recomputes within tolerance (see
   tests/objective3/test_level_b.py's docstring for why the bar is a percentage, not 100%, for
   the fusion/production minutes heads) - prints max/mean abs diff per output and the wall time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

ASSETS = ROOT / "assets" / "models" / "objective3" / "level_b"
DATA = ROOT / "data" / "objective3" / "level_b"
LEVEL_A_DATA = ROOT / "data" / "objective3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_manifest() -> bool:
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    ok = True
    for name, rec in manifest["copied_files"].items():
        path = ASSETS / rec["path"]
        if not path.exists():
            print(f"FAIL: {name}: {path} missing")
            ok = False
            continue
        got = sha256(path)
        if got != rec["sha256"]:
            print(f"FAIL: {name}: sha256 {got} != manifest {rec['sha256']}")
            ok = False
    for name in ("delay", "late15", "next_delay"):
        rec = manifest["copied_files"][name]
        if rec["sha256"] != rec["source_sha256"]:
            print(f"FAIL: {name}.ubj copy differs from its frozen source")
            ok = False
    if ok:
        print(f"PASS: manifest.json - {len(manifest['copied_files'])} files, all hashes match "
             "(xgboost .ubj byte-identical to source)")
    return ok


def check_status() -> bool:
    from backend.services.objective3.inference import engine, engine_status

    engine._SINGLETON[0] = None
    status = engine_status()
    ok = status["available"] and not status["loaded"] and engine._SINGLETON[0] is None
    print(("PASS" if ok else "FAIL") + f": engine_status() = {status} (engine not constructed)")
    return ok


def check_fusion_load() -> bool:
    from backend.services.objective3.inference import get_engine

    try:
        eng = get_engine()
        eng._ensure_loaded()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: fusion/xgboost load raised {exc!r}")
        return False
    n_params = sum(p.numel() for p in eng._net.parameters())
    print(f"PASS: fusion net loaded under torch 2.6 CPU, {n_params:,} parameters "
         f"(settings.json recorded 962,423 at training time)")
    return True


def check_reproduction(n_per_day: int) -> bool:
    from backend.services.objective3.inference import get_engine

    flights = pd.read_csv(LEVEL_A_DATA / "flights.csv")
    rng = np.random.default_rng(0)
    keys = []
    for _, group in flights.groupby("day_type"):
        idx = rng.choice(len(group), size=min(n_per_day, len(group)), replace=False)
        keys += group.iloc[idx]["id_flight_key"].tolist()
    eng = get_engine()
    t0 = time.time()
    out = eng.predict(keys)
    elapsed = time.time() - t0
    frozen = pd.read_csv(DATA / "predictions_full_precision.csv").set_index("id_flight_key")

    rows = []
    for model, cols in (("xgboost", ("pred_xgb_delay", "pred_xgb_late15", "pred_next_xgb")),
                        ("fusion", ("pred_fusion_delay", "pred_fusion_late15",
                                   "pred_fusion_next_delay")),
                        ("production", ("pred_production_delay", "pred_production_late15",
                                        "pred_production_next_delay"))):
        for out_key, col in zip(("delay_min", "p_late15", "next_delay_min"), cols):
            diffs = np.array([abs(out[k][model][out_key] - frozen.loc[k, col]) for k in keys
                             if pd.notna(frozen.loc[k, col])])
            tol = 1e-4 if out_key == "p_late15" else 1e-3
            hit_rate = float((diffs < tol).mean()) if len(diffs) else float("nan")
            rows.append({"model": model, "output": out_key, "n": len(diffs),
                        "max_abs_diff": float(diffs.max()) if len(diffs) else float("nan"),
                        "mean_abs_diff": float(diffs.mean()) if len(diffs) else float("nan"),
                        "within_tol": hit_rate})
    print(f"\nrecomputed {len(keys)} flights in {elapsed:.2f} s "
         f"({elapsed / max(len(keys), 1) * 1000:.1f} ms/flight):")
    ok = True
    for r in rows:
        bar = 1.0 if r["model"] == "xgboost" else 0.90 if r["output"] != "p_late15" else 0.99
        passed = r["within_tol"] >= bar
        ok = ok and passed
        print(f"  {'PASS' if passed else 'FAIL'}: {r['model']:<10} {r['output']:<14} n={r['n']:5d} "
             f"max={r['max_abs_diff']:.3e} mean={r['mean_abs_diff']:.3e} "
             f"within_tol={r['within_tol']:.1%} (bar {bar:.0%})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-day", type=int, default=200)
    args = ap.parse_args()

    if not (ASSETS / "manifest.json").exists():
        print("Level B assets not found under assets/models/objective3/level_b/ - run "
             "export_level_b.py first (Level A still works without them).")
        raise SystemExit(0)

    results = [check_manifest(), check_status(), check_fusion_load(),
              check_reproduction(args.n_per_day)]
    print(f"\n{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
