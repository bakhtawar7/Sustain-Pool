import unittest

import numpy as np

from src.data.mask_qc import mask_passes_qc, qc_features


class MaskQualityTests(unittest.TestCase):
    def test_features_measure_component_and_depth_without_labels(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[1:9, 3:7] = True
        mask[4, 4] = False
        depth = np.ones((10, 10), dtype=float)
        depth[mask] = np.linspace(1.0, 1.2, mask.sum())
        confidence = np.ones((10, 10), dtype=float)

        features = qc_features(mask, depth, confidence)

        self.assertEqual(features["height_fraction"], 0.8)
        self.assertEqual(features["width_fraction"], 0.4)
        self.assertEqual(features["components"], 1)
        self.assertGreater(features["depth_cv"], 0)

    def test_qc_reports_failed_distribution_rules(self):
        thresholds = {
            "height_fraction": {"min": 0.5, "max": 1.0},
            "width_fraction": {"min": 0.1, "max": 0.8},
            "area_fraction": {"min": 0.02, "max": 0.4},
            "depth_cv": {"max": 0.2},
            "components": {"max": 1},
        }
        features = {
            "height_fraction": 0.3,
            "width_fraction": 0.9,
            "area_fraction": 0.5,
            "depth_cv": 0.3,
            "components": 2,
        }

        passed, failed = mask_passes_qc(features, thresholds)

        self.assertFalse(passed)
        self.assertEqual(
            failed,
            [
                "height_fraction_below_min",
                "width_fraction_above_max",
                "area_fraction_above_max",
                "depth_cv_above_max",
                "components_above_max",
            ],
        )


if __name__ == "__main__":
    unittest.main()
