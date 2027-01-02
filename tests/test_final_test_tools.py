import contextlib
import io
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from scripts.evaluate_final_test import evaluate_predictions
from scripts.evaluate_final_test import run as run_evaluator
from scripts.run_final_test import (
    _prepare_log,
    _write_fsynced_line,
    header_differences,
    read_prediction_log,
    read_sample_list,
    run,
)


class FinalTestRunnerTests(unittest.TestCase):
    def test_sample_manifest_rejects_label_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "samples.csv"
            manifest.write_text(
                "Index,image_path,depth_path,GT_D\n1,1.jpg,1.txt,12.3\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "exactly these columns"):
                read_sample_list(manifest)

    def test_resume_preserves_original_date_and_rejects_header_changes(self):
        stored = {
            "record_type": "header",
            "git_head": "abc",
            "final_model_sha256": "same",
            "date": "2027-01-01",
        }
        current = {**stored, "date": "2027-01-02"}
        self.assertEqual(header_differences(stored, current), {})

        changed = {**current, "final_model_sha256": "different"}
        self.assertEqual(
            header_differences(stored, changed)["final_model_sha256"],
            {"logged": "same", "current": "different"},
        )

    def test_header_mismatch_does_not_rewrite_log(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "predictions.jsonl"
            header = {"record_type": "header", "git_head": "abc", "date": "2027-01-02"}
            _write_fsynced_line(log_path, header, create=True)
            before = log_path.read_bytes()

            with self.assertRaisesRegex(RuntimeError, "header does not match"):
                _prepare_log(
                    log_path,
                    {**header, "git_head": "changed"},
                    {1},
                )
            self.assertEqual(log_path.read_bytes(), before)

    def test_read_log_rejects_duplicate_samples(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "predictions.jsonl"
            _write_fsynced_line(
                log_path,
                {"record_type": "header", "date": "2027-01-02"},
                create=True,
            )
            record = {"record_type": "prediction", "Index": 1}
            _write_fsynced_line(log_path, record)
            _write_fsynced_line(log_path, record)
            with self.assertRaisesRegex(ValueError, "duplicate Index"):
                read_prediction_log(log_path)

    def test_unconfirmed_test_dry_run_only_lists_manifest_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "test_samples.csv"
            manifest.write_text(
                "Index,image_path,depth_path\n901,missing.jpg,missing.depth\n",
                encoding="utf-8",
            )
            args = Namespace(
                split="test",
                samples=manifest,
                dry_run=True,
                config="unused.yaml",
                output="unused",
                device="cpu",
            )
            output = io.StringIO()
            with patch("scripts.run_final_test.PROJECT_ROOT", root):
                with contextlib.redirect_stdout(output):
                    result = run(args)
            self.assertEqual(result, 2)
            self.assertIn("REFUSED", output.getvalue())
            self.assertIn("Index=901", output.getvalue())
            self.assertFalse((root / "missing.jpg").exists())

    def test_evaluator_refuses_test_labels_without_freeze_marker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            args = Namespace(
                split="test",
                predictions=root / "missing.jsonl",
                output=root / "unused.json",
            )
            with patch("scripts.evaluate_final_test.PROJECT_ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "CONFIRM_FREEZE"):
                    run_evaluator(args)


class FinalTestEvaluatorTests(unittest.TestCase):
    def test_scenarios_include_range_shares_baseline_and_qc_groups(self):
        predictions = [
            {
                "Index": 1,
                "predicted_dbh_cm": 11.0,
                "qc_flags": {"unreliable": False},
            },
            {
                "Index": 2,
                "predicted_dbh_cm": 27.0,
                "qc_flags": {"unreliable": True},
            },
            {
                "Index": 3,
                "predicted_dbh_cm": 101.0,
                "qc_flags": {"unreliable": False},
            },
        ]
        labels = [
            {"sample_id": 1, "dbh": 10.0, "site": "A", "Lighting": "dim"},
            {"sample_id": 2, "dbh": 30.0, "site": "A", "Lighting": "bright"},
            {"sample_id": 3, "dbh": 101.0, "site": "B", "Lighting": "bright"},
        ]
        training_labels = [{"dbh": 20.0}, {"dbh": 40.0}]
        dataset_config = {
            "columns": {"conditions": ["Lighting"]},
            "final_comparison_dbh_bands": [
                {"name": "<20", "min": None, "max": 20},
                {"name": "20-<50", "min": 20, "max": 50},
                {"name": "50-100", "min": 50, "max": 100, "max_inclusive": True},
                {"name": ">100", "min": 100, "min_inclusive": False, "max": None},
            ],
        }
        result = evaluate_predictions(
            predictions,
            labels,
            training_labels,
            dataset_config,
            {
                "relative_absolute_error": {
                    "p50": 0.10,
                    "p80": 0.20,
                    "p90": 0.30,
                }
            },
        )

        included = result["scenarios"]["including_sample_345"]
        self.assertEqual(included["model"]["overall"]["n"], 3)
        self.assertEqual(included["model"]["reliable"]["overall"]["n"], 2)
        self.assertEqual(included["model"]["unreliable"]["overall"]["n"], 1)
        self.assertEqual(included["mean_dbh_baseline"]["training_mean_dbh_cm"], 30.0)
        self.assertEqual(
            included["model"]["relative_error_range_shares"]["within_p50"], 1.0
        )
        self.assertEqual(
            included["model"]["relative_error_range_shares"]["within_p90"], 1.0
        )
        self.assertFalse(included["sample_345_included"])
        details = result["sample_details"]
        self.assertEqual([row["Index"] for row in details], [1, 2, 3])
        self.assertEqual(details[0]["absolute_error_cm"], 1.0)
        self.assertEqual(details[0]["occlusion_level"], None)
        self.assertEqual(details[0]["dbh_band"], "<20")
        self.assertEqual(details[0]["conditions"]["Lighting"], "dim")
        self.assertFalse(details[0]["qc_flags"]["unreliable"])


if __name__ == "__main__":
    unittest.main()
