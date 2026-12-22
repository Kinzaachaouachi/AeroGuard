from __future__ import annotations

import base64
from io import BytesIO
import importlib.util
import threading
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .fusion_core import (
    FusionCalibration,
    calibrate_fusion,
    pair_scores,
    predict_fusion,
    validate_score_frames,
)
from .model_inference import (
    load_fusion_scores,
    load_image_bundle,
    load_sensor_bundle,
    parse_sensor_csv,
    predict_image,
    predict_sensor_motor,
    segment_image,
)


class Objective5Unavailable(RuntimeError):
    pass


class Objective5InputError(ValueError):
    pass


class Objective5Service:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._image_bundle: tuple[Any, Any, Any] | None = None
        self._sensor_bundle: tuple[Any, Any] | None = None
        self._calibration: FusionCalibration | None = None

    def status(self) -> dict[str, Any]:
        assets = []
        for name, path in (*config.IMAGE_ASSETS, *config.SENSOR_ASSETS):
            present = config.is_real_file(path)
            assets.append({
                "name": name,
                "path": config.relative_path(path),
                "present": present,
                "bytes": path.stat().st_size if present else None,
            })
        missing_assets = [asset["name"] for asset in assets if not asset["present"]]
        dependencies = {
            name: importlib.util.find_spec(name) is not None
            for name in ("tensorflow", "keras", "dill", "lightgbm")
        }
        missing_dependencies = [
            name for name, available in dependencies.items() if not available
        ]
        return {
            "module": "objective5",
            "ready": not missing_assets and not missing_dependencies,
            "assets_ready": not missing_assets,
            "loaded": {
                "image": self._image_bundle is not None,
                "sensor": self._sensor_bundle is not None,
                "fusion": self._calibration is not None,
            },
            "assets": assets,
            "missing": missing_assets + missing_dependencies,
            "dependencies": dependencies,
        }

    def _load_image(self) -> tuple[Any, Any, Any]:
        if self._image_bundle is not None:
            return self._image_bundle
        with self._lock:
            if self._image_bundle is None:
                try:
                    self._image_bundle = load_image_bundle(config.IMAGE_DIR)
                except (FileNotFoundError, FileExistsError, ImportError, RuntimeError) as exc:
                    raise Objective5Unavailable(str(exc)) from exc
        return self._image_bundle

    def _load_sensor(self) -> tuple[Any, Any]:
        if self._sensor_bundle is not None:
            return self._sensor_bundle
        with self._lock:
            if self._sensor_bundle is None:
                try:
                    self._sensor_bundle = load_sensor_bundle(config.SENSOR_DIR)
                except (FileNotFoundError, FileExistsError, ImportError, RuntimeError) as exc:
                    raise Objective5Unavailable(str(exc)) from exc
        return self._sensor_bundle

    def _load_calibration(self) -> FusionCalibration:
        if self._calibration is not None:
            return self._calibration
        with self._lock:
            if self._calibration is None:
                try:
                    image_scores, sensor_scores = load_fusion_scores(
                        config.IMAGE_DIR, config.SENSOR_DIR
                    )
                    image_scores, sensor_scores = validate_score_frames(
                        image_scores, sensor_scores
                    )
                    validation_pairs = pair_scores(
                        image_scores,
                        sensor_scores,
                        "val",
                        np.random.default_rng(42),
                    )
                    self._calibration = calibrate_fusion(validation_pairs)
                except (FileNotFoundError, FileExistsError, OSError, ValueError) as exc:
                    raise Objective5Unavailable(
                        f"Could not load Objective 5 fusion calibration: {exc}"
                    ) from exc
        return self._calibration

    def analyze(
        self,
        image_bytes: bytes | None = None,
        sensor_csv: str | bytes | None = None,
    ) -> dict[str, Any]:
        if image_bytes is None and sensor_csv is None:
            raise Objective5InputError("Provide an inspection image, sensor CSV, or both.")

        image_result = None
        sensor_result = None
        image_config = image_models = keras = None

        if image_bytes is not None:
            image_config, image_models, keras = self._load_image()
            image_result = predict_image(
                image_bytes, image_config, image_models, keras
            )

        if sensor_csv is not None:
            try:
                sensor_data = parse_sensor_csv(sensor_csv)
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                raise Objective5InputError(f"Could not parse the sensor CSV: {exc}") from exc
            sensor_config, sensor_models = self._load_sensor()
            try:
                sensor_result = predict_sensor_motor(
                    sensor_data, sensor_config, sensor_models
                )
            except (KeyError, ValueError) as exc:
                raise Objective5InputError(str(exc)) from exc

        calibration = None
        if image_result is not None and sensor_result is not None:
            calibration = self._load_calibration()
            probability = float(
                predict_fusion(
                    image_result["probability"],
                    sensor_result["probability"],
                    calibration,
                )
            )
            threshold = calibration.threshold
            status = "ANOMALY" if probability >= threshold else "NORMAL"
            workflow = "multimodal"
        elif image_result is not None:
            probability = image_result["probability"]
            threshold = image_result["threshold"]
            status = "ANOMALY" if image_result["visible"] else "NORMAL"
            workflow = "image"
        else:
            probability = sensor_result["probability"]
            threshold = sensor_result["threshold"]
            status = sensor_result["status"]
            workflow = "sensor"

        image_payload = None
        if image_result is not None:
            image_payload = {
                "probability": image_result["probability"],
                "threshold": image_result["threshold"],
                "anomaly": image_result["visible"],
                "model": image_result["model"],
                "contour_png_base64": None,
                "contour_zones": None,
                "contour_error": None,
            }
            if image_result["visible"]:
                try:
                    segmentation = segment_image(
                        image_bytes, image_config, image_models, keras
                    )
                except (ImportError, ValueError) as exc:
                    image_payload["contour_error"] = str(exc)
                else:
                    output = BytesIO()
                    segmentation["overlay"].save(output, format="PNG")
                    image_payload["contour_png_base64"] = base64.b64encode(
                        output.getvalue()
                    ).decode("ascii")
                    image_payload["contour_zones"] = segmentation["zones"]

        sensor_payload = None
        if sensor_result is not None:
            sensor_payload = {
                "probability": sensor_result["probability"],
                "threshold": sensor_result["threshold"],
                "remaining_life_cycles": sensor_result["rul"],
                "status": sensor_result["status"],
                "model": sensor_result["model"],
            }

        fusion_payload = None
        if calibration is not None:
            fusion_payload = {
                "probability": probability,
                "threshold": threshold,
                "image_weight": calibration.image_weight,
                "validation_pr_auc": calibration.validation_pr_auc,
                "status": status,
            }

        if status in {"ANOMALY", "CRITICAL ANOMALY"}:
            summary = f"Anomaly indication from {workflow} analysis."
        elif status == "EARLY DEGRADATION":
            summary = (
                "Early degradation indication from sensor analysis; "
                f"estimated remaining useful life: {sensor_result['rul']:.1f} cycles."
            )
        else:
            summary = f"No anomaly indication from {workflow} analysis."

        return {
            "workflow": workflow,
            "status": status,
            "summary": summary,
            "probability": float(probability),
            "threshold": float(threshold),
            "image": image_payload,
            "sensor": sensor_payload,
            "fusion": fusion_payload,
            "disclaimer": (
                "Research prototype estimates only. Outputs are not certified "
                "maintenance diagnoses or airworthiness determinations."
            ),
        }


_service = Objective5Service()


def get_objective5_service() -> Objective5Service:
    return _service
