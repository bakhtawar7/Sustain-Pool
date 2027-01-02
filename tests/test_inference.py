import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from src.inference import compute_features, load_final_model_config, load_sample, predict


class SharedInferenceTests(unittest.TestCase):
    def test_load_sample_reads_rgb_and_depth_grid(self):
        image = np.zeros((360, 480, 3), dtype=np.uint8)
        depth = np.full((120, 160), 2.0, dtype=np.float32)
        confidence = np.ones_like(depth)

        sample = load_sample(image, (depth, confidence))

        self.assertEqual(sample["image"].shape, (360, 480, 3))
        self.assertEqual(sample["depth"].shape, (120, 160))
        self.assertEqual(sample["confidence"].shape, (120, 160))

    def test_compute_features_uses_v3_evaluation_features(self):
        mask = np.zeros((360, 480), dtype=bool)
        mask[:, 190:290] = True
        depth = np.full((120, 160), 2.0, dtype=np.float32)
        confidence = np.ones_like(depth)

        features = compute_features(mask, depth, confidence)

        self.assertEqual(features["width_pixels"], 100.0)
        self.assertEqual(features["median_depth"], 2.0)
        self.assertEqual(features["width_depth_product"], 200.0)

    def test_compute_features_returns_none_without_confident_depth(self):
        mask = np.zeros((360, 480), dtype=bool)
        mask[30:330, 200:260] = True
        depth = np.full((120, 160), 2.0, dtype=np.float32)
        confidence = np.zeros_like(depth)

        self.assertIsNone(compute_features(mask, depth, confidence))

    def test_missing_final_model_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing.yaml"
            with self.assertRaisesRegex(FileNotFoundError, "Part B must select"):
                load_final_model_config(missing)

    def test_final_model_ratio_is_used_by_shared_predictor(self):
        config = {
            "selected_model": "Model A v3 ratio median",
            "model": {"ratio_median": 0.25},
        }
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "final_model.yaml"
            config_path.write_text(
                yaml.safe_dump(config),
                encoding="utf-8",
            )
            result = predict(
                "Model A v3 ratio median",
                {"width_depth_product": 80.0},
                final_model_path=config_path,
            )

        self.assertEqual(result["prediction_cm"], 20.0)
        self.assertFalse(result["placeholder"])

    def test_final_model_loads_hash_verified_external_ratio(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifact_path = Path(temporary) / "fit.json"
            artifact_path.write_text(
                json.dumps({
                    "model": "Model A v3 ratio median",
                    "mask_version": "masks_v3",
                    "training_samples": 293,
                    "ratio_median": 0.25,
                }),
                encoding="utf-8",
            )
            config = {
                "selected_model": "Model A v3 ratio median",
                "model": {
                    "mask_version": "masks_v3",
                    "training_samples": 293,
                    "fit_artifact": {
                        "path": str(artifact_path),
                        "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
                    },
                },
            }
            config_path = Path(temporary) / "final_model.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            result = predict(
                "Model A v3 ratio median",
                {"width_depth_product": 80.0},
                final_model_path=config_path,
            )

        self.assertEqual(result["prediction_cm"], 20.0)
        self.assertEqual(result["fitted_constant"], 0.25)

    def test_final_model_rejects_fit_artifact_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            artifact_path = Path(temporary) / "fit.json"
            artifact_path.write_text(
                json.dumps({
                    "model": "Model A v3 ratio median",
                    "mask_version": "masks_v3",
                    "training_samples": 293,
                    "ratio_median": 0.25,
                }),
                encoding="utf-8",
            )
            config = {
                "selected_model": "Model A v3 ratio median",
                "model": {
                    "mask_version": "masks_v3",
                    "training_samples": 293,
                    "fit_artifact": {
                        "path": str(artifact_path),
                        "sha256": "0" * 64,
                    },
                },
            }
            config_path = Path(temporary) / "final_model.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                predict(
                    "Model A v3 ratio median",
                    {"width_depth_product": 80.0},
                    final_model_path=config_path,
                )


if __name__ == "__main__":
    unittest.main()
