import unittest

import numpy as np
import pandas as pd

from backend.services.objective5.fusion_core import (
    calibrate_fusion,
    pair_scores,
    predict_fusion,
    validate_score_frames,
)


class FusionCoreTests(unittest.TestCase):
    def setUp(self):
        self.images = pd.DataFrame(
            {
                "split": ["val"] * 8 + ["test"] * 4,
                "label": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1],
                "p_img": [0.02, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.98, 0.1, 0.2, 0.8, 0.9],
            }
        )
        self.sensors = pd.DataFrame(
            {
                "split": ["val"] * 8 + ["test"] * 4,
                "motor_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
                "y": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1],
                "p_ts": [0.01, 0.08, 0.12, 0.2, 0.8, 0.9, 0.85, 0.99, 0.1, 0.2, 0.8, 0.9],
            }
        )

    def test_pairing_preserves_class_and_samples_at_most_five_per_motor(self):
        images, sensors = validate_score_frames(self.images, self.sensors)
        pairs = pair_scores(images, sensors, "val", np.random.default_rng(42))
        self.assertTrue((pairs["y"].to_numpy() == pairs["p_img"].map(
            dict(zip(images["p_img"], images["label"]))
        ).to_numpy()).all())
        self.assertLessEqual(pairs.groupby("motor_id").size().max(), 5)

    def test_calibration_produces_valid_probabilities_and_threshold(self):
        images, sensors = validate_score_frames(self.images, self.sensors)
        validation = pair_scores(images, sensors, "val", np.random.default_rng(42))
        calibration = calibrate_fusion(validation)
        result = predict_fusion([0.05, 0.95], [0.05, 0.95], calibration)
        self.assertTrue(np.all((result >= 0) & (result <= 1)))
        self.assertGreater(result[1], result[0])
        self.assertGreaterEqual(calibration.threshold, 0)
        self.assertLessEqual(calibration.threshold, 1)

    def test_invalid_probability_is_rejected(self):
        images = self.images.copy()
        images.loc[0, "p_img"] = 1.2
        with self.assertRaisesRegex(ValueError, "entre 0 et 1"):
            validate_score_frames(images, self.sensors)


if __name__ == "__main__":
    unittest.main()
