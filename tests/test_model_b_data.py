import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.model_b import RGBDepthDataset


class ModelBDataTests(unittest.TestCase):
    def test_fixed_four_channel_input_does_not_use_condition_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rgb").mkdir()
            (root / "depthtxt").mkdir()
            Image.fromarray(np.full((6, 6, 3), 128, dtype=np.uint8)).save(
                root / "rgb" / "1.jpg"
            )
            np.savetxt(
                root / "depthtxt" / "1",
                np.array(
                    [
                        [0, 0, 1.0, 1.0],
                        [1, 0, 2.0, 1.0],
                        [0, 1, 3.0, 1.0],
                        [1, 1, 4.0, 1.0],
                    ]
                ),
                delimiter=",",
            )
            config = {
                "paths": {"dataset_root": str(root)},
                "dataset": {
                    "image_dir": "rgb",
                    "image_extension": ".jpg",
                    "depth_dir": "depthtxt",
                    "expected_image_width": 6,
                    "expected_image_height": 6,
                    "depth_width": 2,
                    "depth_height": 2,
                },
                "depth": {"low_confidence_below": 0.5},
                "model_b": {"image_width": 4, "image_height": 4},
                "columns": {"conditions": ["Site", "Country", "Lighting"]},
            }
            record = {
                "sample_id": 1,
                "dbh": 12.0,
                "site": "not_an_input",
                "Country": "not_an_input",
                "Lighting": "not_an_input",
            }
            dataset = RGBDepthDataset([record], config, depth_scale=4.0)
            inputs, target = dataset[0]

        self.assertEqual(tuple(inputs.shape), (4, 4, 4))
        self.assertTrue(torch.isfinite(inputs).all())
        self.assertGreaterEqual(float(inputs[3].min()), 0.0)
        self.assertLessEqual(float(inputs[3].max()), 1.0)
        self.assertEqual(float(target), 12.0)


if __name__ == "__main__":
    unittest.main()
