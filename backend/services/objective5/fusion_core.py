"""Reproduction des calculs de fusion du notebook fusion.ipynb."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score


N_SNAP = 5
TARGET_RECALL = 0.95
EPSILON = 1e-6


@dataclass(frozen=True)
class FusionCalibration:
    image_weight: float
    slope: float
    intercept: float
    threshold: float
    validation_pr_auc: float


def _validate_probabilities(values, name):
    probabilities = np.asarray(values, dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"{name} doit contenir des probabilités finies entre 0 et 1.")
    return probabilities


def validate_score_frames(image_scores, sensor_scores):
    required = (
        (image_scores, {"split", "label", "p_img"}, "img_scores.csv"),
        (sensor_scores, {"split", "motor_id", "y", "p_ts"}, "ts_scores.csv"),
    )
    for frame, columns, filename in required:
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(f"{filename} : colonnes manquantes : {', '.join(sorted(missing))}.")
        if frame.empty:
            raise ValueError(f"{filename} ne contient aucune ligne.")

    image_scores = image_scores.copy()
    sensor_scores = sensor_scores.copy()
    image_scores["label"] = _validate_labels(image_scores["label"], "img_scores.csv / label")
    sensor_scores["y"] = _validate_labels(sensor_scores["y"], "ts_scores.csv / y")
    image_scores["p_img"] = _validate_probabilities(image_scores["p_img"], "img_scores.csv / p_img")
    sensor_scores["p_ts"] = _validate_probabilities(sensor_scores["p_ts"], "ts_scores.csv / p_ts")
    if sensor_scores["motor_id"].isna().any():
        raise ValueError("ts_scores.csv / motor_id ne doit pas contenir de valeurs manquantes.")
    if not image_scores["split"].isin(["val", "test"]).all():
        raise ValueError("img_scores.csv / split doit contenir uniquement « val » et/ou « test ».")
    if not sensor_scores["split"].isin(["val", "test"]).all():
        raise ValueError("ts_scores.csv / split doit contenir uniquement « val » et/ou « test ».")
    if "val" not in set(image_scores["split"]) or "val" not in set(sensor_scores["split"]):
        raise ValueError("Les deux fichiers doivent contenir des lignes du split « val ».")
    return image_scores, sensor_scores


def _validate_labels(values, name):
    labels = np.asarray(values)
    if not np.isfinite(labels.astype(float)).all() or not np.isin(labels.astype(float), [0, 1]).all():
        raise ValueError(f"{name} doit contenir uniquement les classes 0 (normal) et 1 (anomalie).")
    return labels.astype(int)


def pair_scores(image_scores, sensor_scores, split, rng):
    """Associe aléatoirement des scores image et capteurs de même classe."""
    sensors = sensor_scores[sensor_scores["split"] == split]
    images = image_scores[image_scores["split"] == split].reset_index(drop=True)
    if sensors.empty or images.empty:
        raise ValueError(f"Les deux CSV doivent contenir des données pour le split « {split} ».")

    sampled = []
    for _, group in sensors.groupby("motor_id"):
        indices = np.sort(rng.choice(len(group), min(N_SNAP, len(group)), replace=False))
        sampled.append(group.iloc[indices])
    paired = pd.concat(sampled, ignore_index=True)

    image_labels = images["label"].to_numpy()
    choices = np.empty(len(paired), dtype=int)
    for label in (0, 1):
        rows = np.flatnonzero(paired["y"].to_numpy() == label)
        pool = np.flatnonzero(image_labels == label)
        if len(rows) and not len(pool):
            raise ValueError(f"Aucun score image de classe {label} dans le split « {split} ».")
        if len(rows):
            choices[rows] = rng.choice(pool, len(rows), replace=True)

    paired["p_img"] = images["p_img"].to_numpy()[choices]
    return paired


def _logit_probability(probability):
    return logit(np.clip(np.asarray(probability, dtype=float), EPSILON, 1 - EPSILON))


def _choose_threshold(labels, probabilities):
    unique = np.unique(probabilities)
    candidates = (unique[:-1] + unique[1:]) / 2
    if not len(candidates):
        raise ValueError("Impossible de calibrer le seuil : les scores de validation sont identiques.")

    predictions = probabilities[:, None] >= candidates[None, :]
    recall = predictions[labels == 1].mean(axis=0)
    specificity = (~predictions[labels == 0]).mean(axis=0)
    scores = np.where(recall >= TARGET_RECALL, specificity, -1.0)
    if scores.max() < 0:
        scores = recall
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    return float(candidates[best[len(best) // 2]])


def _fused_logit(image_probability, sensor_probability, image_weight):
    return (
        image_weight * _logit_probability(image_probability)
        + (1 - image_weight) * _logit_probability(sensor_probability)
    )


def calibrate_fusion(validation_pairs):
    labels = validation_pairs["y"].to_numpy(dtype=int)
    if len(np.unique(labels)) != 2:
        raise ValueError("Le split « val » doit contenir des exemples normaux et anormaux.")

    image_probabilities = validation_pairs["p_img"].to_numpy(dtype=float)
    sensor_probabilities = validation_pairs["p_ts"].to_numpy(dtype=float)
    scores = {
        float(weight): average_precision_score(
            labels,
            weight * _logit_probability(image_probabilities)
            + (1 - weight) * _logit_probability(sensor_probabilities),
        )
        for weight in np.round(np.arange(0, 1.0001, 0.05), 2)
    }
    image_weight = max(
        scores, key=lambda weight: (round(scores[weight], 4), -abs(weight - 0.5))
    )

    logits = _fused_logit(image_probabilities, sensor_probabilities, image_weight)
    mean = logits.mean()
    standard_deviation = logits.std() or 1.0
    model = LogisticRegression(C=1.0, max_iter=1000).fit(
        ((logits - mean) / standard_deviation).reshape(-1, 1), labels
    )
    slope = float(model.coef_[0, 0] / standard_deviation)
    intercept = float(model.intercept_[0] - slope * mean)
    validation_probabilities = expit(slope * logits + intercept)
    threshold = _choose_threshold(labels, validation_probabilities)

    return FusionCalibration(
        image_weight=float(image_weight),
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        validation_pr_auc=float(average_precision_score(labels, validation_probabilities)),
    )


def predict_fusion(image_probability, sensor_probability, calibration):
    image_probability = _validate_probabilities(image_probability, "p_img")
    sensor_probability = _validate_probabilities(sensor_probability, "p_ts")
    if image_probability.shape != sensor_probability.shape:
        raise ValueError("p_img et p_ts doivent avoir la même taille.")
    logits = _fused_logit(image_probability, sensor_probability, calibration.image_weight)
    return expit(calibration.slope * logits + calibration.intercept)


def evaluate_pairs(paired_scores, calibration):
    probabilities = predict_fusion(
        paired_scores["p_img"].to_numpy(),
        paired_scores["p_ts"].to_numpy(),
        calibration,
    )
    labels = paired_scores["y"].to_numpy(dtype=int)
    predictions = probabilities >= calibration.threshold
    metrics = {
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(recall_score(labels, predictions, pos_label=0, zero_division=0)),
    }
    results = paired_scores.copy()
    results["p_fusion"] = probabilities
    results["decision"] = np.where(predictions, "Anomalie", "Normal")
    return metrics, results
