import unittest

from demo.app import (
    _click_coordinates,
    _format_reliability,
    _math_text,
    _measurement_stats,
    _reliability,
    _validate_training_gallery_ids,
)


class DemoHelperTests(unittest.TestCase):
    def setUp(self):
        self.settings = {"p50": 0.10, "p80": 0.20, "p90": 0.30}

    def test_reliable_status_uses_training_cv_ranges_in_plain_words(self):
        text = _format_reliability([], self.settings, "automatic")

        self.assertIn("Not flagged by the checks", text)
        self.assertIn("half of such estimates are within about 10.0 percent", text)
        self.assertIn("8 in 10 within 20.0 percent", text)
        self.assertIn("1 in 10 can be off by more than 30.0 percent", text)

    def test_qc_failures_are_red_and_large_frame_rule_has_specific_message(self):
        text, light = _reliability(["area_fraction_above_max"])
        _, single_rule_light = _reliability(["height_fraction_below_min"])

        self.assertEqual(light, "red")
        self.assertEqual(single_rule_light, "red")
        self.assertIn(
            "The trunk fills much of the frame; step back and retake the photo.",
            text,
        )
        self.assertNotIn("Amber", text)
        self.assertNotIn("percent", _format_reliability(
            ["area_fraction_above_max"], self.settings, "automatic"
        ))

    def test_assisted_range_is_explicitly_not_calibrated_for_assisted_masks(self):
        text = _format_reliability([], self.settings, "assisted")

        self.assertIn("not calibrated for an assisted mask", text)

    def test_math_panel_keeps_ratio_from_inference_json_unrounded(self):
        ratio = 0.32293178027911584
        features = {
            "measured_width_pixels": 50.0,
            "width_pixels": 50.0,
            "median_depth": 2.0,
            "width_depth_product": 100.0,
        }

        text = _math_text(features, ratio * 100.0, {"ratio": ratio})

        self.assertIn("0.32293178027911584", text)
        self.assertIn("32.293 cm", text)

    def test_gallery_ids_must_match_training_split_manifest_and_files(self):
        _validate_training_gallery_ids({1, 2}, {1, 2}, {1, 2}, expected=2)

        with self.assertRaisesRegex(ValueError, "training-only"):
            _validate_training_gallery_ids({1, 2}, {1, 2}, {1, 2, 3}, expected=2)

    def test_tape_measure_summary_uses_absolute_errors(self):
        mae, median_ae = _measurement_stats([
            {"error_cm": -1.0},
            {"error_cm": 1.0},
            {"error_cm": 9.0},
        ])

        self.assertAlmostEqual(mae, 11.0 / 3.0)
        self.assertEqual(median_ae, 1.0)

    def test_click_coordinates_are_checked_against_image_size(self):
        self.assertEqual(_click_coordinates((20, 40), (100, 200, 3)), (20.0, 40.0))
        with self.assertRaisesRegex(ValueError, "outside the image"):
            _click_coordinates((200, 40), (100, 200, 3))


if __name__ == "__main__":
    unittest.main()
