import unittest

import numpy as np
import pandas as pd

from backend.services.objective5.model_inference import (
    _build_anomaly_mask,
    parse_sensor_csv,
    prepare_sensor_sequence,
)


class FixedRegimeModel:
    def predict(self, values):
        return np.zeros(len(values), dtype=int)


class SensorPreprocessingTests(unittest.TestCase):
    def test_parses_uploaded_csv_with_utf8_bom_in_header(self):
        csv_bytes = (
            "\ufeffmotor_id,time_cycle,operational_setting_1\n1,1,0.2\n"
        ).encode("utf-8")

        data = parse_sensor_csv(csv_bytes)

        self.assertIn("motor_id", data.columns)
        self.assertEqual(data.loc[0, "motor_id"], 1)

    def test_builds_last_40_cycle_sequence_using_saved_feature_order(self):
        settings = ["operational_setting_1"]
        sensors = ["sensor_1", "sensor_2"]
        top = sensors
        suffixes = ["mean", "std", "delta", "trend", "ewm", "slope10", "slope30"]
        features = (
            ["time_cycle"] + settings + top + [
                f"sensor_{sensor}_{suffix}"
                for sensor in (1, 2)
                for suffix in suffixes
            ]
        )
        config = {
            "settings": settings,
            "sensors": sensors,
            "useful": sensors,
            "top": top,
            "features": features,
            "seq_len": 40,
            "kmeans": FixedRegimeModel(),
            "mean_r": pd.DataFrame(
                {"sensor_1": [0.0], "sensor_2": [0.0]},
                index=[0],
            ),
            "std_r": pd.DataFrame(
                {"sensor_1": [1.0], "sensor_2": [1.0]},
                index=[0],
            ),
            "train_median": pd.Series(
                {
                    "operational_setting_1": 0.0,
                    "sensor_1": 0.0,
                    "sensor_2": 0.0,
                }
            ),
            "ctx_mean": pd.Series({"time_cycle": 0.0, "operational_setting_1": 0.0}),
            "ctx_std": pd.Series({"time_cycle": 1.0, "operational_setting_1": 1.0}),
        }
        raw = pd.DataFrame(
            {
                "motor_id": [7] * 42,
                "time_cycle": np.arange(1, 43),
                "operational_setting_1": np.linspace(0.1, 0.2, 42),
                "sensor_1": np.linspace(10, 20, 42),
                "sensor_2": np.linspace(20, 30, 42),
            }
        )

        sequence = prepare_sensor_sequence(raw, config)

        self.assertEqual(sequence.shape, (1, 40, len(features)))
        self.assertTrue(np.isfinite(sequence).all())

    def test_rejects_fewer_than_40_valid_cycles(self):
        config = {
            "settings": ["operational_setting_1"],
            "sensors": ["sensor_1"],
            "seq_len": 40,
        }
        raw = pd.DataFrame(
            {
                "motor_id": [7] * 39,
                "time_cycle": np.arange(1, 40),
                "operational_setting_1": [0.1] * 39,
                "sensor_1": [1.0] * 39,
            }
        )

        with self.assertRaisesRegex(ValueError, "au moins 40 cycles"):
            prepare_sensor_sequence(raw, config)


class ImageSegmentationTests(unittest.TestCase):
    def test_cam_consensus_keeps_the_salient_defect_not_the_whole_object(self):
        image = np.full((384, 384, 3), 100, dtype=np.uint8)
        image[75:310, 80:305] = 210
        image[174:193, 177:207] = 25
        activation = np.zeros((384, 384), dtype=np.float32)
        activation[166:200, 169:215] = 0.8

        mask = _build_anomaly_mask(image, [activation, activation])

        self.assertGreater(mask[183, 190], 0)
        self.assertEqual(mask[130, 130], 0)
        self.assertLess(mask.mean(), 0.01)


if __name__ == "__main__":
    unittest.main()
