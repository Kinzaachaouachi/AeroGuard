
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class EarlyFusionMLP(nn.Module):

    def __init__(self, input_dim, dropout):

        super().__init__()

        self.network = nn.Sequential(
            nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        return self.network(x).squeeze(-1)


class AeroGuardPredictor:

    def __init__(self, package_dir=None):

        self.root = (
            Path(package_dir)
            if package_dir is not None
            else Path(__file__).resolve().parent
        )

        def read_json(filename):
            return json.loads(
                (self.root / filename).read_text()
            )

        self.contract = read_json(
            "inference_contract.json"
        )

        self.registry = read_json(
            "feature_registry.json"
        )

        self.metadata = read_json(
            "D1_metadata.json"
        )

        self.residual_metadata = read_json(
            "residual_metadata.json"
        )

        self.preprocessors = joblib.load(
            self.root / "modality_preprocessors.joblib"
        )

        self.model = EarlyFusionMLP(
            self.metadata["input_dimensions"][0],
            self.metadata["configuration"]["dropout"]
        )

        state = torch.load(
            self.root / "D1_model.pt",
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(state)
        self.model.eval()

        self.corrector = None

    def prepare_features(self, df, columns):

        missing = [
            c for c in columns if c not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        X = df[columns].copy()

        categorical = self.registry[
            "categorical_features"
        ]

        for col in columns:

            if col in categorical:

                X[col] = X[col].astype(object)

                X[col] = X[col].where(
                    X[col].notna(), np.nan
                )

            else:

                X[col] = pd.to_numeric(
                    X[col], errors="raise"
                ).replace(
                    [np.inf, -np.inf], np.nan
                )

        return X

    def transform_tabular(self, df):

        blocks = []

        for modality in ["aviation", "weather"]:

            columns = self.registry[
                f"{modality}_features"
            ]

            X = self.prepare_features(df, columns)

            transformed = (
                self.preprocessors[modality]
                .transform(X)
                .astype(np.float32)
            )

            blocks.append(transformed)

        X = np.concatenate(blocks, axis=1)

        if not np.isfinite(X).all():
            raise ValueError("Non-finite transformed values")

        return X

    def predict(self, df, mode="primary"):

        if mode not in ["primary", "residual"]:
            raise ValueError(
                "Mode must be primary or residual"
            )

        if len(df) == 0:
            return np.array([], dtype=float)

        X = self.transform_tabular(df)

        with torch.inference_mode():

            predictions = self.model(
                torch.from_numpy(X)
            ).numpy()

        predictions = np.maximum(
            0,
            predictions * self.metadata["target_scale"]
        )

        # D1 ne nécessite aucun embedding satellite.
        if mode == "primary":
            return predictions

        # R2 : mode expérimental facultatif.
        if self.corrector is None:

            self.corrector = joblib.load(
                self.root /
                "R2_residual_corrector.joblib"
            )

        satellite_columns = self.residual_metadata[
            "residual_corrector_features"
        ]

        X_sat = self.prepare_features(
            df, satellite_columns
        ).to_numpy(dtype=np.float32)

        if not np.isfinite(X_sat).all():
            raise ValueError(
                "Invalid satellite embeddings"
            )

        corrections = self.corrector.predict(X_sat)

        return np.maximum(
            0, predictions + corrections
        )
