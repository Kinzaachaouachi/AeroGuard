# Objective 5 backend — Engine Health Assistant

Objective 5 reuses the supplied sensor, image, and calibrated-fusion inference
code. It does not retrain models or substitute simulated predictions.

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /api/objective5/status` | Reports model assets, required packages, and lazy-loaded model state without deserializing assets. |
| `POST /api/objective5/analyze` | Accepts an image, a sensor CSV/pasted CSV text, or both as multipart form data. |

Multipart field names are `image`, `sensor_csv` (file), and `sensor_text`
(pasted CSV text). Use at most one sensor field. The response includes
`workflow`, overall `status`/`probability`/`threshold`, optional `image`,
`sensor`, and `fusion` objects, and a research disclaimer.

`/analyze` returns the image anomaly probability and optional CAM/saliency contour,
sensor anomaly probability and remaining-life estimate, and calibrated fused
probability when both modalities are provided. Invalid inputs return 422/415;
missing model assets or runtime dependencies return 503.

Sensor CSVs require `motor_id`, `time_cycle`, three `operational_setting_*`
columns, and the 21 `sensor_*` columns expected by the saved preprocessing.
Provide one engine with at least 40 valid cycles. Image uploads are limited to
20 MB and 30 megapixels; sensor input is limited to 10 MB.

## Model loading and paths

`config.py` resolves all paths from the repository. Models are loaded lazily and
cached the first time their workflow is requested. The image workflow uses
`configuration.joblib`, `ConvNeXtTiny.keras`, and `EfficientNetB0.keras`;
the supplied U-Net file is not used by the source inference pipeline. The
sensor workflow uses `preprocessing.joblib` and the saved ensemble member files.
Multimodal fusion uses `img_scores.csv` and `ts_scores.csv` for the supplied
validation calibration, with the original fixed random seed.

Runtime assets belong in `assets/models/objective5/`. Input datasets and
demonstration fixtures belong in `data/objective5/`. Do not copy notebook
archives, training outputs, or the large source ZIP archives into runtime
directories.

## Runtime requirements

The root `requirements.txt` includes `objective5-requirements.txt`. For the
supported Windows CPU setup this adds TensorFlow Intel 2.18, Keras 3.12.4,
LightGBM, and dill. NumPy and protobuf pins are adjusted to versions accepted
by TensorFlow; the complete existing backend test suite must pass after the
dependency update.

All model outputs are experimental research estimates, not certified
maintenance diagnoses or airworthiness determinations.

The router is registered in `backend/main.py`. This module follows the
ownership and integration guidance in
`docs/integration/student-module-contract.md`.
