"""Inference helpers for the image and sensor models exported by the notebooks."""

from io import BytesIO, StringIO
from pathlib import Path
from threading import RLock

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.special import expit, logit

from .fusion_core import EPSILON

_KERAS_LOAD_LOCK = RLock()


def parse_sensor_csv(source):
    """Parse uploaded or pasted sensor CSV and normalize a UTF-8 BOM in its header."""
    if isinstance(source, bytes):
        source = source.decode("utf-8-sig")
    else:
        source = source.lstrip("\ufeff")

    data = pd.read_csv(StringIO(source), sep=None, engine="python")
    data.columns = data.columns.str.strip().str.lstrip("\ufeff")
    return data


def _find_artifact(root, filename):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Le dossier des modèles n'existe pas : {root}")
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Fichier manquant dans {root} : {filename}")
    if len(matches) > 1:
        locations = ", ".join(str(path) for path in matches)
        raise FileExistsError(f"Plusieurs fichiers {filename} trouvés : {locations}")
    return matches[0]


def _load_keras_model(path, keras):
    dense = keras.layers.Dense
    had_own_from_config = "from_config" in dense.__dict__
    original_descriptor = dense.__dict__.get("from_config")
    original_from_config = dense.from_config

    def compatible_from_config(cls, config):
        config = dict(config)
        quantization_config = config.pop("quantization_config", None)
        if quantization_config is not None:
            raise ValueError(
                "Ce modèle Dense est quantifié; il faut la même version de Keras "
                "que celle utilisée lors de son entraînement."
            )
        return original_from_config.__func__(cls, config)

    with _KERAS_LOAD_LOCK:
        dense.from_config = classmethod(compatible_from_config)
        try:
            return keras.models.load_model(path, compile=False)
        finally:
            if had_own_from_config:
                dense.from_config = original_descriptor
            else:
                del dense.from_config


def load_fusion_scores(image_root, sensor_root):
    image_scores = pd.read_csv(_find_artifact(image_root, "img_scores.csv"))
    sensor_scores = pd.read_csv(_find_artifact(sensor_root, "ts_scores.csv"))
    return image_scores, sensor_scores


def load_sensor_bundle(root):
    config = joblib.load(_find_artifact(root, "preprocessing.joblib"))
    best = config["best"]
    keras_models = {}
    if best == "Ensemble_mean":
        required_models = config["ens_members"]
    elif best == "Stacking":
        required_models = config["stack_members"]
    elif best in ("GBM", "Baseline_Linéaire"):
        required_models = []
    else:
        required_models = [best]

    if any(name != "GBM" for name in required_models):
        try:
            from tensorflow import keras
        except ImportError as error:
            raise RuntimeError(
                "TensorFlow est nécessaire pour charger les modèles capteurs .keras. "
                "Installez une version compatible ou exécutez l'application dans "
                "l'environnement où les notebooks ont été entraînés."
            ) from error

        for name in required_models:
            if name == "GBM":
                continue
            keras_models[name] = [
                _load_keras_model(
                    _find_artifact(root, f"model_{name}_s{index}.keras"),
                    keras,
                )
                for index in range(int(config["n_seeds"]))
            ]
    return config, keras_models


def _clean_sensor_data(raw, config):
    settings = list(config["settings"])
    sensors = list(config["sensors"])
    required = {"motor_id", "time_cycle", *settings, *sensors}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(
            "Colonnes capteurs manquantes : " + ", ".join(sorted(missing))
        )

    data = raw.copy()
    numeric = ["motor_id", "time_cycle"] + settings + sensors
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data[numeric] = data[numeric].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["motor_id", "time_cycle"])
    data = data.drop_duplicates(subset=["motor_id", "time_cycle"])
    data = data.sort_values(["motor_id", "time_cycle"]).reset_index(drop=True)
    data[settings + sensors] = (
        data.groupby("motor_id", sort=False)[settings + sensors].ffill()
    )
    if data.empty:
        raise ValueError("Aucune ligne valide : vérifiez motor_id et time_cycle.")
    if data["motor_id"].nunique() != 1:
        raise ValueError("Saisissez les mesures d'un seul moteur à la fois.")
    return data


def prepare_sensor_sequence(raw, config):
    """Apply the saved notebook preprocessing to a single motor's raw cycle table."""
    data = _clean_sensor_data(raw, config)
    seq_len = int(config["seq_len"])
    if len(data) < seq_len:
        raise ValueError(
            f"Le modèle exige au moins {seq_len} cycles valides ; "
            f"{len(data)} seulement ont été fournis."
        )

    settings = list(config["settings"])
    sensors = list(config["sensors"])
    useful = list(config["useful"])
    top = list(config["top"])
    context = ["time_cycle"] + settings
    data[settings + sensors] = data[settings + sensors].fillna(
        config["train_median"]
    )

    regimes = config["kmeans"].predict(data[settings])
    means = config["mean_r"].loc[regimes, useful].to_numpy()
    deviations = config["std_r"].loc[regimes, useful].to_numpy()
    normalized = (
        data[useful].to_numpy(dtype=float) - means
    ) / deviations
    data[useful] = np.clip(normalized, -8, 8)
    data[context] = (data[context] - config["ctx_mean"]) / config["ctx_std"]

    grouped = data.groupby("motor_id", sort=False)[top]
    means_10 = grouped.rolling(10, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
    std_10 = grouped.rolling(10, min_periods=1).std().reset_index(level=0, drop=True).sort_index().fillna(0)
    means_5 = grouped.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
    means_20 = grouped.rolling(20, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()

    counts = data.groupby("motor_id", sort=False).cumcount()
    cumulative = grouped.cumsum().div(counts + 1, axis=0)
    baseline = cumulative.where(counts < 5, axis=0)
    baseline = baseline.groupby(data["motor_id"], sort=False).ffill()
    ewm = grouped.ewm(span=15, adjust=False).mean().reset_index(level=0, drop=True).sort_index()

    slopes = {}
    values = data[top].to_numpy(dtype=float)
    for window in (10, 30):
        time_axis = np.arange(window, dtype=float) - (window - 1) / 2
        denominator = (time_axis**2).sum()
        slope = np.zeros_like(values)
        for index in range(len(values)):
            start = max(0, index - window + 1)
            samples = values[start:index + 1]
            if len(samples) < window:
                pad = np.repeat(samples[:1], window - len(samples), axis=0)
                samples = np.vstack([pad, samples])
            slope[index] = samples.T @ time_axis / denominator
        slopes[window] = pd.DataFrame(
            slope,
            columns=[f"{name}_slope{window}" for name in top],
        )

    features = pd.concat(
        [
            data,
            means_10.add_suffix("_mean"),
            std_10.add_suffix("_std"),
            (data[top] - baseline).add_suffix("_delta"),
            (means_5 - means_20).add_suffix("_trend"),
            ewm.add_suffix("_ewm"),
            slopes[10],
            slopes[30],
        ],
        axis=1,
    )
    feature_names = list(config["features"])
    missing_features = set(feature_names) - set(features.columns)
    if missing_features:
        raise ValueError(
            "Prétraitement incomplet ; variables manquantes : "
            + ", ".join(sorted(missing_features))
        )

    sequence = features[feature_names].to_numpy(dtype=np.float32)[-seq_len:]
    if not np.isfinite(sequence).all():
        raise ValueError(
            "Les mesures contiennent des valeurs manquantes persistantes ; "
            "vérifiez les colonnes et les cycles saisis."
        )
    return sequence[None, ...]


def _predict_base(name, sequence, config, keras_models):
    rul_cap = float(config["rul_cap"])
    if name == "GBM":
        classifier = config["gbm_clf"]
        regressor = config["gbm_reg"]
        feature_table = pd.DataFrame(
            sequence[:, -1],
            columns=list(config["features"]),
        )
        anomaly_probability = float(classifier.predict_proba(feature_table)[0, 1])
        rul_estimate = float(np.clip(regressor.predict(feature_table)[0], 0, rul_cap))
        return anomaly_probability, rul_estimate

    if name == "Baseline_Linéaire":
        feature_vector = sequence[:, -1]
        anomaly_probability = float(config["logreg"].predict_proba(feature_vector)[0, 1])
        rul_estimate = float(np.clip(config["ridge"].predict(feature_vector)[0], 0, rul_cap))
        return anomaly_probability, rul_estimate

    predictions = []
    for model in keras_models[name]:
        output = model.predict(sequence, verbose=0)
        if isinstance(output, dict):
            anomaly = output["anomaly"]
            rul = output["rul"]
        else:
            output_by_name = dict(zip(model.output_names, output))
            anomaly = output_by_name["anomaly"]
            rul = output_by_name["rul"]
        predictions.append(
            (
                float(np.asarray(anomaly).reshape(-1)[0]),
                float(np.clip(np.asarray(rul).reshape(-1)[0] * rul_cap, 0, rul_cap)),
            )
        )
    return (
        float(np.mean([item[0] for item in predictions])),
        float(np.mean([item[1] for item in predictions])),
    )


def _stack_features(predictions, rul_cap):
    probabilities = np.clip([item[0] for item in predictions], EPSILON, 1 - EPSILON)
    logits = np.log(probabilities / (1 - probabilities))
    rul = np.asarray([item[1] for item in predictions], dtype=float) / rul_cap
    return np.concatenate([logits, rul])[None, :]


def predict_sensor_motor(raw, config, keras_models):
    sequence = prepare_sensor_sequence(raw, config)
    best = config["best"]

    if best == "Ensemble_mean":
        member_results = [
            _predict_base(name, sequence, config, keras_models)
            for name in config["ens_members"]
        ]
        anomaly_probability = float(np.mean([item[0] for item in member_results]))
        rul_estimate = float(np.mean([item[1] for item in member_results]))
    elif best == "Stacking":
        base_results = [
            _predict_base(name, sequence, config, keras_models)
            for name in config["stack_members"]
        ]
        stack = _stack_features(base_results, float(config["rul_cap"]))
        anomaly_probability = float(config["meta_clf"].predict_proba(stack)[0, 1])
        rul_estimate = float(
            np.clip(config["meta_reg"].predict(stack)[0], 0, config["rul_cap"])
        )
    else:
        anomaly_probability, rul_estimate = _predict_base(
            best, sequence, config, keras_models
        )

    threshold = float(config["threshold"])
    if anomaly_probability >= threshold or rul_estimate <= 30:
        status = "CRITICAL ANOMALY"
    elif rul_estimate <= float(config["early_threshold"]):
        status = "EARLY DEGRADATION"
    else:
        status = "NORMAL"

    return {
        "probability": anomaly_probability,
        "rul": rul_estimate,
        "threshold": threshold,
        "status": status,
        "model": best,
    }


def load_image_bundle(root):
    config = joblib.load(_find_artifact(root, "configuration.joblib"))
    final = config["final"]
    try:
        from tensorflow import keras
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow est nécessaire pour charger les modèles image .keras. "
            "Installez une version compatible ou exécutez l'application dans "
            "l'environnement où les notebooks ont été entraînés."
        ) from error

    classifiers = {
        name: _load_keras_model(
            _find_artifact(root, f"{name}.keras"),
            keras,
        )
        for name in final["members"]
    }
    return config, classifiers, keras


def _preprocess_image_batch(name, batch, keras):
    preprocess = {
        "DenseNet121": keras.applications.densenet.preprocess_input,
        "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    }.get(name)
    return preprocess(batch.copy()) if preprocess else batch


def predict_image(image_bytes, config, classifiers, keras):
    image_size = int(config["img_size"])
    final = config["final"]
    with Image.open(BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.pad(
            image,
            (image_size, image_size),
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
        )
    pixels = np.asarray(image, dtype=np.uint8)
    views = (
        [pixels, pixels[:, ::-1], pixels[::-1], pixels[::-1, ::-1]]
        if final["tta"]
        else [pixels]
    )
    batch = np.stack(views).astype(np.float32)
    calibrated = []
    for name, model in classifiers.items():
        model_input = _preprocess_image_batch(name, batch, keras)
        raw_probability = np.asarray(model.predict(model_input, verbose=0), dtype=float).ravel()
        slope, intercept = final["platt"][name]
        calibrated.append(
            float(expit(slope * logit(np.clip(raw_probability, EPSILON, 1 - EPSILON))
                        + intercept).mean())
        )

    return {
        "probability": float(np.mean(calibrated)),
        "threshold": float(final["threshold"]),
        "visible": bool(np.mean(calibrated) >= float(final["threshold"])),
        "model": final["name"],
    }


def _clean_binary_mask(mask, minimum_area):
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] >= minimum_area * mask.size:
            cleaned[labels == component] = 1
    return cleaned


def _build_anomaly_mask(image, cam_maps):
    import cv2

    if not cam_maps:
        raise ValueError("Aucun class activation map n'a été fourni.")
    if any(cam.shape != image.shape[:2] for cam in cam_maps):
        raise ValueError("Les cartes d'activation doivent avoir la taille de l'image.")

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    background = cv2.GaussianBlur(
        lab,
        (0, 0),
        25 * image.shape[0] / 224,
    ).astype(np.float32)
    distance = np.linalg.norm(lab.astype(np.float32) - background, axis=2)
    valid = (image.sum(axis=2) > 0).astype(np.uint8)
    valid = cv2.morphologyEx(
        valid,
        cv2.MORPH_CLOSE,
        np.ones((15, 15), np.uint8),
    )
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8)) > 0
    if valid.sum() < 100:
        return np.zeros(image.shape[:2], dtype=np.uint8)

    threshold = max(float(distance[valid].mean() + 3 * distance[valid].std()), 12)
    saliency = ((distance > threshold) & valid).astype(np.uint8)
    saliency = cv2.morphologyEx(
        saliency,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )
    saliency = _clean_binary_mask(saliency, 0.0005)

    agreed_cam = np.minimum.reduce(cam_maps)
    localized = saliency & (agreed_cam >= 0.25)
    return _clean_binary_mask(localized, 0.0005)


def segment_image(image_bytes, config, classifiers, keras):
    """Localize the defect using notebook-style CAM and saliency contours."""
    import cv2

    image_size = int(config["img_size"])
    with Image.open(BytesIO(image_bytes)) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
        padded = ImageOps.pad(
            original,
            (image_size, image_size),
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
        )

    pixels = np.asarray(padded, dtype=np.uint8)
    cam_maps = []
    for name in config["final"]["members"]:
        model = classifiers[name]
        backbone = next(
            (layer for layer in model.layers if isinstance(layer, keras.Model)),
            None,
        )
        if backbone is None or not model.layers[-1].get_weights():
            raise ValueError(f"Impossible de calculer la carte CAM du modèle {name}.")

        weights = model.layers[-1].get_weights()[0][:, 0].astype(np.float32)
        extractor = keras.Model(backbone.input, backbone.output)
        model_input = _preprocess_image_batch(
            name,
            pixels[None].astype(np.float32),
            keras,
        )
        features = np.asarray(extractor.predict(model_input, verbose=0))[0].astype(
            np.float32
        )
        if features.shape[-1] != weights.shape[0]:
            raise ValueError(f"Les poids CAM ne correspondent pas au modèle {name}.")
        cam = np.maximum(np.tensordot(features, weights, axes=([-1], [0])), 0)
        cam = cv2.resize(
            cam,
            (image_size, image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        cam_maximum = float(cam.max())
        cam_maps.append(cam / max(cam_maximum, 1e-8))

    mask = _build_anomaly_mask(pixels, cam_maps)
    contained_width, contained_height = ImageOps.contain(
        original, (image_size, image_size)
    ).size
    left = round((image_size - contained_width) * 0.5)
    top = round((image_size - contained_height) * 0.5)
    cropped_mask = mask[top:top + contained_height, left:left + contained_width]
    mask_image = Image.fromarray(cropped_mask * 255).resize(
        original.size,
        Image.Resampling.NEAREST,
    )
    mask_original = np.asarray(mask_image) > 0

    contours, _ = cv2.findContours(
        mask_original.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contour_array = np.asarray(original).copy()
    thickness = max(2, round(min(original.size) / 300))
    cv2.drawContours(
        contour_array,
        contours,
        -1,
        (255, 0, 0),
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )
    return {
        "original": original,
        "overlay": Image.fromarray(contour_array),
        "zones": len(contours),
    }
