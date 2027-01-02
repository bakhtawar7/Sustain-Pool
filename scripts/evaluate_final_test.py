"""Label-using evaluator for prediction logs produced by run_final_test.py."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_final_test import read_prediction_log
from src.data.greenlens import load_config, read_label_records
from src.evaluate import _dbh_band, report_metrics
from src.inference import load_error_ranges


def _metrics_for_rows(
    rows: list[dict],
    labels_by_id: dict,
    bands: list[dict],
    predictions_by_id: dict[int, float] | None = None,
) -> dict | None:
    if not rows:
        return None
    labels = [labels_by_id[row["Index"]] for row in rows]
    truth = [label["dbh"] for label in labels]
    predictions = (
        [float(row["predicted_dbh_cm"]) for row in rows]
        if predictions_by_id is None
        else [predictions_by_id[row["Index"]] for row in rows]
    )
    conditions = [
        {name: label.get(name) for name in labels[0]["conditions"]}
        for label in labels
    ]
    return report_metrics(
        truth,
        predictions,
        conditions,
        bands,
        site_labels=[str(label["site"]) for label in labels],
    )


def _range_shares(
    rows: list[dict],
    labels_by_id: dict,
    p50: float,
    p80: float,
    p90: float,
) -> dict:
    if not rows:
        return {
            "n": 0,
            "within_p50": None,
            "within_p80": None,
            "within_p90": None,
        }
    relative_errors = [
        abs(float(row["predicted_dbh_cm"]) - labels_by_id[row["Index"]]["dbh"])
        / abs(labels_by_id[row["Index"]]["dbh"])
        for row in rows
    ]
    return {
        "n": len(rows),
        "within_p50": sum(error <= p50 for error in relative_errors) / len(rows),
        "within_p80": sum(error <= p80 for error in relative_errors) / len(rows),
        "within_p90": sum(error <= p90 for error in relative_errors) / len(rows),
    }


def _metrics_with_ranges(
    rows: list[dict],
    labels_by_id: dict,
    bands: list[dict],
    p50: float,
    p80: float,
    p90: float,
) -> dict | None:
    metrics = _metrics_for_rows(rows, labels_by_id, bands)
    if metrics is not None:
        metrics["relative_error_range_shares"] = _range_shares(
            rows, labels_by_id, p50, p80, p90
        )
    return metrics


def evaluate_predictions(
    prediction_records: list[dict],
    labels: list[dict],
    training_labels: list[dict],
    dataset_config: dict,
    error_ranges: dict,
) -> dict:
    labels_by_id = {record["sample_id"]: record for record in labels}
    if len(labels_by_id) != len(labels):
        raise ValueError("Label records contain duplicate sample IDs.")
    prediction_ids = {record["Index"] for record in prediction_records}
    if len(prediction_ids) != len(prediction_records):
        raise ValueError("Prediction records contain duplicate Index values.")
    if prediction_ids != set(labels_by_id):
        missing = sorted(prediction_ids - set(labels_by_id))
        unexpected = sorted(set(labels_by_id) - prediction_ids)
        raise ValueError(
            f"Prediction/label IDs do not match; missing labels={missing}, "
            f"extra labels={unexpected}."
        )
    for row in prediction_records:
        qc_flags = row.get("qc_flags")
        if (
            not isinstance(qc_flags, dict)
            or not isinstance(qc_flags.get("unreliable"), bool)
        ):
            raise ValueError(
                f"Prediction record Index={row['Index']} has invalid QC flags."
            )
    for label in labels:
        if label["dbh"] is None or not math.isfinite(float(label["dbh"])):
            raise ValueError(f"Missing or invalid DBH label for Index={label['sample_id']}.")
        label["dbh"] = float(label["dbh"])
        label["conditions"] = {
            name: label.get(name)
            for name in dataset_config["columns"]["conditions"]
        }
    if not training_labels:
        raise ValueError("Training-site labels are required for the mean-DBH baseline.")
    training_dbh = [float(record["dbh"]) for record in training_labels]
    if any(not math.isfinite(value) or value == 0 for value in training_dbh):
        raise ValueError("Training-site DBH labels must be finite and non-zero.")
    training_mean = sum(training_dbh) / len(training_dbh)
    ranges = error_ranges.get("relative_absolute_error", {})
    p50 = float(ranges["p50"])
    p80 = float(ranges["p80"])
    p90 = float(ranges["p90"])
    if not (0 <= p50 <= p80 <= p90):
        raise ValueError("Configured p50/p80/p90 relative error ranges are invalid.")
    bands = dataset_config["final_comparison_dbh_bands"]

    results = {}
    for scenario, exclude_345 in (
        ("including_sample_345", False),
        ("excluding_sample_345", True),
    ):
        rows = [
            row for row in prediction_records
            if not (exclude_345 and row["Index"] == 345)
        ]
        actual_labels = [labels_by_id[row["Index"]] for row in rows]
        actual = [label["dbh"] for label in actual_labels]
        reliable_rows = [
            row for row in rows if not row["qc_flags"]["unreliable"]
        ]
        unreliable_rows = [
            row for row in rows if row["qc_flags"]["unreliable"]
        ]
        baseline_predictions = {
            row["Index"]: training_mean for row in rows
        }
        results[scenario] = {
            "n": len(rows),
            "sample_345_included": any(row["Index"] == 345 for row in rows),
            "model": {
                **(
                    _metrics_with_ranges(
                        rows, labels_by_id, bands, p50, p80, p90
                    )
                    or {}
                ),
                "reliable": _metrics_with_ranges(
                    reliable_rows, labels_by_id, bands, p50, p80, p90
                ),
                "unreliable": _metrics_with_ranges(
                    unreliable_rows, labels_by_id, bands, p50, p80, p90
                ),
            },
            "mean_dbh_baseline": {
                "training_mean_dbh_cm": training_mean,
                "metrics": _metrics_for_rows(
                    rows, labels_by_id, bands, baseline_predictions
                ),
                "reliable": _metrics_for_rows(
                    reliable_rows,
                    labels_by_id,
                    bands,
                    baseline_predictions,
                ),
                "unreliable": _metrics_for_rows(
                    unreliable_rows,
                    labels_by_id,
                    bands,
                    baseline_predictions,
                ),
            },
        }
    sample_details = []
    for row in sorted(prediction_records, key=lambda item: item["Index"]):
        label = labels_by_id[row["Index"]]
        truth = float(label["dbh"])
        prediction = float(row["predicted_dbh_cm"])
        sample_details.append(
            {
                "Index": row["Index"],
                "site": str(label["site"]),
                "true_dbh_cm": truth,
                "predicted_dbh_cm": prediction,
                "absolute_error_cm": abs(prediction - truth),
                "absolute_relative_error": abs(prediction - truth) / abs(truth),
                "mask_width_px": row.get("mask_width_px"),
                "median_depth": row.get("median_depth"),
                "occlusion_level": label["conditions"].get("Occlusion_level"),
                "dbh_band": _dbh_band(truth, bands),
                "conditions": label["conditions"],
                "qc_flags": row["qc_flags"],
                "qc_reasons": row.get("qc_reasons", []),
            }
        )
    return {
        "prediction_count": len(prediction_records),
        "training_samples_for_baseline": len(training_dbh),
        "sample_345_in_prediction_log": 345 in prediction_ids,
        "error_range_label": error_ranges.get("label"),
        "relative_error_ranges": {"p50": p50, "p80": p80, "p90": p90},
        "scenarios": results,
        "sample_details": sample_details,
    }


def run(args: argparse.Namespace) -> int:
    if args.split == "test" and not (PROJECT_ROOT / "CONFIRM_FREEZE").is_file():
        raise RuntimeError(
            "Refusing to read test labels: CONFIRM_FREEZE is missing from the repository root."
        )
    header, predictions = read_prediction_log(args.predictions)
    if header.get("split") != args.split:
        raise ValueError(
            f"Prediction log split is {header.get('split')!r}, not {args.split!r}."
        )
    expected_indices = header.get("sample_indices")
    if (
        not isinstance(expected_indices, list)
        or any(isinstance(index, bool) or not isinstance(index, int) for index in expected_indices)
        or len(expected_indices) != len(set(expected_indices))
        or set(expected_indices) != {row["Index"] for row in predictions}
    ):
        raise ValueError(
            "Prediction log is incomplete or does not match its planned sample indices."
        )
    if args.split == "test" and not predictions:
        raise ValueError("Test prediction log contains no completed samples.")

    config = load_config()
    prediction_ids = {record["Index"] for record in predictions}
    labels = read_label_records(
        config,
        include_holdout=args.split == "test",
        sample_ids=prediction_ids,
    )
    training_labels = read_label_records(config)
    if args.split == "test" and any(
        label["site"] != config["split"]["holdout_site"] for label in labels
    ):
        raise ValueError("Test prediction IDs include labels outside the held-out site.")
    if args.split == "train" and any(
        label["site"] == config["split"]["holdout_site"] for label in labels
    ):
        raise ValueError("Training evaluation unexpectedly includes the held-out site.")
    error_ranges = load_error_ranges()
    result = evaluate_predictions(
        predictions,
        labels,
        training_labels,
        config,
        error_ranges,
    )
    result["split"] = args.split
    result["prediction_log"] = str(Path(args.predictions).resolve())
    result["prediction_log_header"] = header
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
