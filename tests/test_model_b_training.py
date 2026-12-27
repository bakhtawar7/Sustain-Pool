import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch.nn as nn
from PIL import Image
from unittest.mock import patch

from src.models.model_b import _run_scenario


class TinyRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(4, 2, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(2, 1)

    def forward(self, inputs):
        features = self.pool(self.features(inputs)).flatten(1)
        return self.head(features)


def _tiny_model(_backbone):
    model = TinyRegressor()
    return model, model.head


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
            progress_document = {
                "run": run_config,
                "model_b": config["model_b"],
                "test_set_evaluated": False,
                "scenarios": {},
            }
            progress_path = root / "progress.json"
            with patch("src.models.model_b._build_model", side_effect=_tiny_model):
                predictions, metrics = _run_scenario(
                    records_by_id,
                    split_by_id,
                    config,
                    run_config,
                    "with_sample_345",
                    "cpu",
                    progress_document,
                    progress_path,
                )

            self.assertEqual(progress_document["completed_fold_count"], 2)
            self.assertEqual(progress_document["completed_epoch_count"], 4)
            self.assertTrue(progress_path.is_file())
            with patch(
                "src.models.model_b._build_model",
                side_effect=AssertionError("Completed folds should be resumed."),
            ):
                resumed_predictions, resumed_metrics = _run_scenario(
                    records_by_id,
                    split_by_id,
                    config,
                    run_config,
                    "with_sample_345",
                    "cpu",
                    progress_document,
                    progress_path,
                )

        self.assertEqual(set(predictions), {1, 2})
        self.assertEqual(set(predictions[1]), {1, 2, 3, 4})
        self.assertEqual(set(predictions[2]), {1, 2, 3, 4})
        self.assertEqual(len(metrics[1]), 2)
        self.assertEqual(len(metrics[2]), 2)
        self.assertEqual(resumed_predictions, predictions)
        self.assertEqual(resumed_metrics, metrics)


if __name__ == "__main__":
    unittest.main()
