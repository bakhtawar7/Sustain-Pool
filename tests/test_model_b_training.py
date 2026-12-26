import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.models.model_b import _run_scenario


class ModelBTrainingTests(unittest.TestCase):
    def test_two_fold_training_returns_oof_predictions_for_each_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rgb").mkdir()
            (root / "depthtxt").mkdir()
            records_by_id = {}
            split_by_id = {}
            for sample_id, site, fold, dbh in (
                (1, "Site A", 1, 5.0),
                (2, "Site A", 1, 6.0),
                (3, "Site B", 2, 7.0),
                (4, "Site B", 2, 8.0),
            ):
                Image.fromarray(
                    np.full((48, 48, 3), sample_id * 20, dtype=np.uint8)
                ).save(root / "rgb" / f"{sample_id}.jpg")
                np.savetxt(
                    root / "depthtxt" / str(sample_id),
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
                records_by_id[sample_id] = {
                    "sample_id": sample_id,
                    "site": site,
                    "country": "training",
                    "dbh": dbh,
                    "Lighting": "normal",
                    "Site": site,
                    "Country": "training",
                }
                split_by_id[sample_id] = {
                    "split": "train",
                    "fold": str(fold),
                }

            config = {
                "paths": {"dataset_root": str(root)},
                "dataset": {
                    "image_dir": "rgb",
                    "image_extension": ".jpg",
                    "depth_dir": "depthtxt",
                    "expected_image_width": 48,
                    "expected_image_height": 48,
                    "depth_width": 2,
                    "depth_height": 2,
                },
                "depth": {"low_confidence_below": 0.5},
                "model_b": {
                    "image_width": 32,
                    "image_height": 32,
                    "batch_size": 2,
                    "stage1_epochs": 1,
                    "stage2_epochs": 1,
                    "seed": 42,
                },
                "baseline": {"excluded_sample_ids": []},
                "split": {"seed": 42},
                "columns": {
                    "conditions": ["Lighting", "Site", "Country"],
                },
                "dbh_bands": [
                    {"name": "<10", "min": 0, "max": 10},
                    {"name": ">=10", "min": 10, "max": None},
                ],
            }
            run_config = {
                "name": "smoke",
                "backbone": "resnet50",
                "target": "log",
                "head_learning_rate": 0.001,
                "backbone_learning_rate": 0.00001,
                "weight_decay": 0.0001,
            }
            predictions, metrics = _run_scenario(
                records_by_id,
                split_by_id,
                config,
                run_config,
                "with_sample_345",
                "cpu",
            )

        self.assertEqual(set(predictions), {1, 2})
        self.assertEqual(set(predictions[1]), {1, 2, 3, 4})
        self.assertEqual(set(predictions[2]), {1, 2, 3, 4})
        self.assertEqual(len(metrics[1]), 2)
        self.assertEqual(len(metrics[2]), 2)


if __name__ == "__main__":
    unittest.main()
