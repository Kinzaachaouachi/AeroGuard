from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = ROOT / "assets" / "models" / "objective5"
IMAGE_DIR = ASSETS_DIR / "imgmoteurs"
SENSOR_DIR = ASSETS_DIR / "texte"

IMAGE_ASSETS: list[tuple[str, Path]] = [
    ("image configuration", IMAGE_DIR / "configuration.joblib"),
    ("image validation scores", IMAGE_DIR / "img_scores.csv"),
    ("ConvNeXtTiny classifier", IMAGE_DIR / "models" / "ConvNeXtTiny.keras"),
    ("EfficientNetB0 classifier", IMAGE_DIR / "models" / "EfficientNetB0.keras"),
]

SENSOR_ASSETS: list[tuple[str, Path]] = [
    ("sensor preprocessing", SENSOR_DIR / "preprocessing.joblib"),
    ("sensor validation scores", SENSOR_DIR / "ts_scores.csv"),
    *[
        (f"{family} sensor ensemble", SENSOR_DIR / f"model_{family}_s{seed}.keras")
        for family in ("BiLSTM", "CNN1D", "LSTM", "Transformer")
        for seed in range(3)
    ],
]

_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def is_real_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return not handle.read(len(_LFS_POINTER_PREFIX)).startswith(_LFS_POINTER_PREFIX)


def relative_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return os.fspath(path)
