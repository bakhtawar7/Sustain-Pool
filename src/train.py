"""Run the site-grouped mean baseline or configured Model B sweep."""

import argparse
import csv
import json

from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
)
from src.evaluate import report_metrics


def read_split_rows(config: dict) -> list[dict]:
    path = resolve_path(config, "split_file")
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found; run src.data.splits first: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _score_scenario(records: list[dict], split_rows: list[dict], config: dict, excluded: set[int]):
    training_rows = {
        int(row["sample_id"]): row
        for row in split_rows
        if row["split"] == "train" and int(row["sample_id"]) not in excluded
    }
    label_by_id = {
        record["sample_id"]: record
        for record in records
        if record["sample_id"] in training_rows and record["dbh"] is not None
    }
    if set(label_by_id) != set(training_rows):
        raise ValueError("Training labels and split assignments do not match.")

    fold_ids = sorted({int(row["fold"]) for row in training_rows.values()})
    out_of_fold_truth = []
    out_of_fold_predictions = []
    out_of_fold_conditions = []
    out_of_fold_sites = []
    out_of_fold_rows = []
    fold_results = []
    for fold_id in fold_ids:
        validation_ids = [
            sample_id
            for sample_id, row in training_rows.items()
            if int(row["fold"]) == fold_id
        ]
        train_ids = [
            sample_id
            for sample_id, row in training_rows.items()
            if int(row["fold"]) != fold_id
        ]
        mean_dbh = sum(label_by_id[sample_id]["dbh"] for sample_id in train_ids) / len(train_ids)
        validation = [label_by_id[sample_id] for sample_id in validation_ids]
        truth = [record["dbh"] for record in validation]
        predictions = [mean_dbh] * len(validation)
        conditions = [
            {
                name: record.get(name)
                for name in config["columns"]["conditions"]
            }
            for record in validation
        ]
        fold_results.append(
            {
                "fold": fold_id,
                "validation_site": validation[0]["site"],
                "training_samples": len(train_ids),
                "validation_samples": len(validation),
                "training_mean_dbh_cm": mean_dbh,
                "metrics": report_metrics(
                    truth,
                    predictions,
                    conditions,
                    config["dbh_bands"],
                    site_labels=[record["site"] for record in validation],
                ),
            }
        )
        out_of_fold_truth.extend(truth)
        out_of_fold_predictions.extend(predictions)
        out_of_fold_conditions.extend(conditions)
        out_of_fold_sites.extend(record["site"] for record in validation)
        out_of_fold_rows.extend(
            {
                "sample_id": record["sample_id"],
                "site": record["site"],
                "fold": fold_id,
                "true_dbh_cm": record["dbh"],
                "prediction_dbh_cm": prediction,
            }
            for record, prediction in zip(validation, predictions)
        )

    return {
        "excluded_sample_ids": sorted(excluded),
        "folds": fold_results,
        "predictions": out_of_fold_rows,
        "out_of_fold_metrics": report_metrics(
            out_of_fold_truth,
            out_of_fold_predictions,
            out_of_fold_conditions,
            config["dbh_bands"],
            site_labels=out_of_fold_sites,
        ),
    }


def run_baseline(config: dict) -> dict:
    split_rows = read_split_rows(config)
    training_ids = {
        int(row["sample_id"]) for row in split_rows if row["split"] == "train"
    }
    records = read_label_records(config, sample_ids=training_ids)
    if any(record["dbh"] is None for record in records):
        raise ValueError("A training sample is missing its DBH label.")

    excluded_ids = set(config["baseline"]["excluded_sample_ids"])
    if not excluded_ids.issubset(training_ids):
        raise ValueError("Configured sensitivity-analysis sample is not in training.")
    return {
        "baseline": "training-fold mean DBH",
        "cross_validation": "leave-one-site-out over the four non-holdout sites",
        "test_set_evaluated": False,
        "with_sample_345": _score_scenario(records, split_rows, config, set()),
        "without_sample_345": _score_scenario(records, split_rows, config, excluded_ids),
    }


def write_report(metrics: dict, path, title: str = "Day 1 mean-DBH baseline") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        "Leave-one-site-out cross-validation on the four non-holdout sites only. "
        "The held-out test site was not evaluated.",
        "",
        "| Analysis | Samples | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in [
        ("Including sample 345", "with_sample_345"),
        ("Excluding sample 345", "without_sample_345"),
    ]:
        overall = metrics[key]["out_of_fold_metrics"]["overall"]
        lines.append(
            f"| {label} | {overall['n']} | {overall['mae_cm']:.3f} | "
            f"{overall['rmse_cm']:.3f} | {overall['mape_percent']:.2f} | "
            f"{overall['within_10_percent'] * 100:.2f}% | "
            f"{overall['bias_cm']:.3f} | "
            f"{overall['error_std_cm']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Per-site validation folds",
            "",
            "| Analysis | Validation site | Samples | Training-fold mean (cm) | MAE (cm) | RMSE (cm) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for label, key in [
        ("Including sample 345", "with_sample_345"),
        ("Excluding sample 345", "without_sample_345"),
    ]:
        for fold in metrics[key]["folds"]:
            overall = fold["metrics"]["overall"]
            lines.append(
                f"| {label} | {fold['validation_site']} | {overall['n']} | "
                f"{fold['training_mean_dbh_cm']:.3f} | {overall['mae_cm']:.3f} | "
                f"{overall['rmse_cm']:.3f} |"
            )
    lines.extend(
        [
            "",
            "Sample 345 is retained in the primary analysis and removed only for the "
            "sensitivity analysis. Metrics are out-of-fold; no test-site labels or images "
            "were used.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument(
        "--output-dir",
        help="Write metrics.json and report.md under this project-relative directory.",
    )
    parser.add_argument(
        "--model-b",
        action="store_true",
        help="Run the configured four-channel CNN sweep instead of the mean baseline.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.model_b:
        from src.models.model_b import run_sweep

        run_sweep(config, args.output_dir)
        return
    metrics = run_baseline(config)
    output_dir = (
        resolve_project_path(args.output_dir) if args.output_dir else None
    )
    metrics_path = (
        output_dir / "metrics.json"
        if output_dir
        else resolve_path(config, "metrics_file")
    )
    report_path = (
        output_dir / "report.md"
        if output_dir
        else resolve_path(config, "baseline_report")
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    for key in ("with_sample_345", "without_sample_345"):
        predictions = metrics[key].pop("predictions")
        predictions_path = metrics_path.parent / f"predictions_{key}.csv"
        with predictions_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "sample_id",
                    "site",
                    "fold",
                    "true_dbh_cm",
                    "prediction_dbh_cm",
                ],
            )
            writer.writeheader()
            writer.writerows(predictions)
        metrics[key]["prediction_file"] = predictions_path.name
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    title = "Day 2 mean-DBH baseline" if output_dir else "Day 1 mean-DBH baseline"
    write_report(metrics, report_path, title)
    print(f"Saved CV-only baseline metrics to {metrics_path}")


if __name__ == "__main__":
    main()
