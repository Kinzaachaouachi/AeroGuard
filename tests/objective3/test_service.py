"""Objective3Service: tiering vs the frozen export, and bundle integrity
against its own manifest. No network, no API key required."""

from __future__ import annotations

import hashlib
import json

from backend.services.objective3 import config
from backend.services.objective3.service import Objective3Service


def test_tier_mapping_is_exact_when_level_b_full_precision_is_available():
    """Tier authority: when Level B's unrounded `predictions_full_precision.csv` is
    present (it is, in this checkout -- it ships with every Level-B export and covers
    every bundled flight), tiers are recomputed from THAT exact probability against
    `thresholds.json`, which is exactly the unrounded value the original export script
    used to assign `alert_tier_production` -- so the two must match for ALL bundled
    flights, with zero exceptions. (Previously, tiers were recomputed from
    `flights.csv`'s `pred_production_late15`, which is rounded to 4 decimals for the
    CSV export; that rounding could flip a tier for a flight whose probability landed
    within rounding distance of a cutoff -- 4 of 18,937 flights, a documented, bounded
    artifact of the Level-A-only path. Using the full-precision Level-B export removes
    that artifact entirely.)
    """

    service = Objective3Service()
    service.ensure_loaded()
    assert service.tier_source == "full_precision"
    assert service.tier_mismatch_count == 0
    assert bool(
        (service.flights["alert_tier_computed"] == service.flights["alert_tier_production"]).all()
    )


def test_tier_mapping_falls_back_to_exported_column_without_level_b(monkeypatch):
    """Without a Level-B full-precision export, the exported `alert_tier_production`
    column is used directly as the tier (no recomputation, no rounding artifact
    possible, by construction)."""

    from backend.services.objective3 import config

    monkeypatch.setattr(config, "LEVEL_B_FULL_PRECISION_CSV", config.DATA_DIR / "does-not-exist.csv")
    service = Objective3Service()
    service.ensure_loaded()
    assert service.tier_source == "exported"
    assert service.tier_mismatch_count == 0
    assert bool(
        (service.flights["alert_tier_computed"] == service.flights["alert_tier_production"]).all()
    )


def test_threshold_pair_matches_thresholds_json():
    service = Objective3Service()
    service.ensure_loaded()
    with config.THRESHOLDS_JSON.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    pair = service.threshold_pair()
    assert pair["orange"] == round(raw["thresholds"]["cheapest_cost"], 4)
    assert pair["red"] == round(raw["thresholds"]["best_f1"], 4)


def test_bundle_manifest_files_match_sha256_and_size():
    with config.BUNDLE_MANIFEST_JSON.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    files = manifest["files"]
    assert files, "bundle_manifest.json has no files entries"
    for relative_path, meta in files.items():
        absolute_path = config.ROOT / relative_path
        assert absolute_path.is_file(), f"manifest file missing on disk: {relative_path}"
        assert absolute_path.stat().st_size == meta["bytes"], f"size mismatch: {relative_path}"
        digest = hashlib.sha256()
        with absolute_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        assert digest.hexdigest() == meta["sha256"], f"sha256 mismatch: {relative_path}"


def test_feature_label_fallback_is_readable_for_every_known_feature():
    from backend.services.objective3.service import feature_label

    with config.FEATURE_ORDER_JSON.open(encoding="utf-8") as handle:
        feature_order = json.load(handle)

    names = set(feature_order["delay_and_next_delay"]) | set(feature_order["late15"])
    assert names, "no feature names found in xgboost_feature_order.json"
    for name in names:
        label = feature_label(name)
        assert isinstance(label, str) and label
        assert "_" not in label  # prettified, not a raw column name
