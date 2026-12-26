import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.models.model_a import geometry_features, trunk_width_pixels


class ModelAGeometryTests(unittest.TestCase):
    def test_width_uses_largest_component_and_central_rows(self):
        mask = np.zeros((20, 30), dtype=bool)
        mask[2:18, 10:18] = True
        mask[4:16, 11:17] = True
        mask[8:11, 23:27] = True
        self.assertEqual(trunk_width_pixels(mask), 8.0)

    def test_empty_mask_is_reported_as_unusable(self):
        with self.assertRaisesRegex(ValueError, "empty_or_invalid_mask"):
            trunk_width_pixels(np.zeros((10, 10), dtype=bool))

    def test_depth_median_excludes_low_confidence_and_zero_values(self):
        with tempfile.TemporaryDirectory() as directory:
            mask_path = Path(directory) / "mask.png"
            depth_path = Path(directory) / "depth.txt"
            Image.fromarray(np.full((6, 6), 255, dtype=np.uint8)).save(mask_path)
            rows = np.array(
                [
                    [0, 0, 1.0, 1.0],
                    [1, 0, 2.0, 0.4],
                    [0, 1, 3.0, 1.0],
                    [1, 1, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            np.savetxt(depth_path, rows, delimiter=",")
            features = geometry_features(
                mask_path,
                depth_path,
                image_width=6,
                image_height=6,
                depth_width=2,
                depth_height=2,
                low_confidence_below=0.5,
            )
        self.assertEqual(features["width_pixels"], 6.0)
        self.assertEqual(features["median_depth"], 2.0)
        self.assertEqual(features["valid_depth_points"], 2)


if __name__ == "__main__":
    unittest.main()
