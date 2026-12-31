import unittest

import numpy as np

from src.data.mask_inference import select_sam_mask
from src.models.model_a_v3 import extract_v3_features


class FakePredictor:
    def __init__(self, masks, scores):
        self.masks = masks
        self.scores = scores
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return self.masks, self.scores, None


def _thresholds():
    return {
        "height_fraction": {"min": 0.5, "max": 1.0},
        "width_fraction": {"min": 0.1, "max": 0.4},
        "area_fraction": {"min": 0.05, "max": 0.4},
        "depth_cv": {"max": 0.2},
        "components": {"max": 1},
    }


class MaskInferenceTests(unittest.TestCase):
    def test_selection_prefers_highest_scoring_qc_passing_mask(self):
        image = np.zeros((360, 480, 3), dtype=np.uint8)
        narrow = np.zeros((360, 480), dtype=bool)
        narrow[:, 190:290] = True
        too_wide = np.zeros_like(narrow)
        too_wide[:, 90:390] = True
        depth = np.full((120, 160), 10, dtype=np.float32)
        confidence = np.ones_like(depth)
        predictor = FakePredictor(
            np.stack([narrow, too_wide]),
            np.asarray([0.6, 0.99]),
        )

        selected = select_sam_mask(
            predictor,
            image,
            depth,
            confidence,
            0.5,
            _thresholds(),
        )

        self.assertTrue(selected["passed"])
        self.assertFalse(selected["unreliable"])
        self.assertEqual(selected["score"], 0.6)
        self.assertTrue(selected["mask"].any())
        self.assertLess(selected["features"]["width_fraction"], 0.4)
        self.assertTrue(predictor.kwargs["multimask_output"])
        self.assertEqual(predictor.kwargs["point_coords"].shape, (3, 2))
        self.assertEqual(predictor.kwargs["box"].shape, (4,))

    def test_click_prompt_is_one_positive_point_without_automatic_box(self):
        image = np.zeros((360, 480, 3), dtype=np.uint8)
        mask = np.zeros((360, 480), dtype=bool)
        mask[:, 190:290] = True
        depth = np.full((120, 160), 10, dtype=np.float32)
        confidence = np.ones_like(depth)
        predictor = FakePredictor(mask[None, ...], np.asarray([0.8]))

        select_sam_mask(
            predictor,
            image,
            depth,
            confidence,
            0.5,
            _thresholds(),
            click_xy=(240, 180),
        )

        self.assertEqual(
            predictor.kwargs["point_coords"].tolist(),
            [[240.0, 180.0]],
        )
        self.assertEqual(predictor.kwargs["point_labels"].tolist(), [1])
        self.assertIsNone(predictor.kwargs["box"])

    def test_no_confident_depth_returns_an_unreliable_empty_mask(self):
        image = np.zeros((360, 480, 3), dtype=np.uint8)
        mask = np.zeros((360, 480), dtype=bool)
        mask[:, 190:290] = True
        depth = np.zeros((120, 160), dtype=np.float32)
        confidence = np.zeros_like(depth)
        predictor = FakePredictor(mask[None, ...], np.asarray([0.8]))

        selected = select_sam_mask(
            predictor,
            image,
            depth,
            confidence,
            0.5,
            _thresholds(),
        )

        self.assertTrue(selected["unreliable"])
        self.assertFalse(selected["passed"])
        self.assertFalse(selected["mask"].any())
        self.assertIn("depth_cv_above_max", selected["failed"])

    def test_v3_width_is_normalized_to_training_image_resolution(self):
        depth = np.full((120, 160), 10, dtype=np.float32)
        confidence = np.ones_like(depth)
        features = []
        for height, width, left, right in (
            (360, 480, 190, 290),
            (720, 960, 380, 580),
        ):
            mask = np.zeros((height, width), dtype=bool)
            mask[:, left:right] = True
            features.append(
                extract_v3_features(mask, depth, confidence, 0.5)
            )

        self.assertEqual(features[0]["width_pixels"], 100.0)
        self.assertEqual(features[1]["width_pixels"], 100.0)
        self.assertEqual(features[0]["width_depth_product"], 1000.0)
        self.assertEqual(features[1]["width_depth_product"], 1000.0)


if __name__ == "__main__":
    unittest.main()
