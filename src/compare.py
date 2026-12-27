"""Compare site-grouped CV predictions without loading the held-out test site."""

import argparse
import csv
import json

from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.evaluate import report_metrics


def _read_predictions(path, prediction_column):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        predictions = {}
        metadata = {}
        for row in rows:
            sample_id = int(row["sample_id"])
            value = row.get(prediction_column)
            if value is None or value == "":
                continue
            if sample_id in predictions:
                raise ValueError(f"Duplicate prediction for sample {sample_id} in {path}")
            predictions[sample_id] = float(value)
            metadata[sample_id] = row
    return predictions, metadata


def _score(predictions, sample_ids, records_by_id, config):
    records = [records_by_id[sample_id] for sample_id in sample_ids]
    return report_metrics(
        [record["dbh"] for record in records],
        [predictions[sample_id] for sample_id in sample_ids],
        [
            {
                name: record.get(name)
                for name in config["columns"]["conditions"]
            }
            for record in records
        ],
        config["dbh_bands"],
        site_labels=[record["site"] for record in records],
    )


def _comparison_table(metrics_by_model):
    lines = [
        "| Candidate | N | MAE (cm) | RMSE (cm) | MAPE (%) | Within 10% | Bias (cm) | Error SD (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in metrics_by_model.items():
        overall = metrics["overall"]
        lines.append(
            f"| {name} | {overall['n']} | {overall['mae_cm']:.3f} | "
            f"{overall['rmse_cm']:.3f} | {overall['mape_percent']:.2f} | "
            f"{overall['within_10_percent'] * 100:.2f}% | "
            f"{overall['bias_cm']:.3f} | {overall['error_std_cm']:.3f} |"
        )
    return lines


def _write_day2_report(scenarios, output_dir, report_path):
    lines = [
        "# Day 2 results",
        "",
        "## Summary",
        "",
        "The models were evaluated using leave-one-site-out cross-validation on "
        "the four non-holdout sites. RGB images and depth maps are the only model "
        "inputs; site, country, and condition labels are used only for grouping "
        "errors. Model B used fixed 224x168 inputs (ImageNet normalization for "
        "RGB and per-training-fold scaling for depth), photometric augmentation "
        "and aligned horizontal flips, and a frozen-head stage followed by full "
        "fine-tuning. Runs used CPU because CUDA was unavailable. The Lu Xi "
        "River Ecological Region test site has not been used.",
        "",
        "Comparisons use the same intersection of valid out-of-fold samples for "
        "all candidates in each sample-345 scenario. Candidate selection uses "
        "CV MAE, with CV RMSE as the tie-breaker.",
    ]
    model_b_summary = json.loads(
        resolve_project_path(
            "experiments/day2_modelB/sweep_summary.json"
        ).read_text(encoding="utf-8")
    )
    lines.extend(
        [
            "",
            "## Model B sweep",
            "",
            "| Run | Backbone | Target | Selected epoch | CV MAE (cm) | CV RMSE (cm) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for run_name, result in model_b_summary["runs"].items():
        overall = result["scenarios"]["with_sample_345"]["metrics"]["overall"]
        lines.append(
            f"| {run_name} | {result['backbone']} | {result['run']['target']} | "
            f"{result['global_epoch_count']} | {overall['mae_cm']:.3f} | "
            f"{overall['rmse_cm']:.3f} |"
        )
    for scenario, title in (
        ("with_sample_345", "Including sample 345"),
        ("without_sample_345", "Excluding sample 345"),
    ):
        details = scenarios[scenario]
        candidate = details["best_candidate_by_mae_then_rmse"]
        selected_metrics = details["models"][candidate]
        overall = selected_metrics["overall"]
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                f"The selected candidate is **{candidate}** on "
                f"{details['sample_count']} common out-of-fold samples. Its CV "
                f"MAE is {overall['mae_cm']:.3f} cm and RMSE is "
                f"{overall['rmse_cm']:.3f} cm. The best Model A regressor is "
                f"{details['best_model_a']}; the best Model B run is "
                f"{details['best_model_b']}.",
                "",
                "Gradient boosting has the lowest MAE. The A/B average has a "
                "lower RMSE, but a higher MAE, so the MAE-first selection favors "
                "gradient boosting. Errors remain largest for the >=50 cm DBH "
                "band and non-cylindrical trunks; the sparsely represented "
                "occlusion-level-3 group is also difficult. The largest misses "
                "include very large trunks underestimated and small trunks "
                "overestimated.",
                "",
                "### Comparison",
                "",
                *_comparison_table(details["models"]),
                "",
                "### Selected-candidate error groups",
                "",
                "| Group | Category | N | MAE (cm) | RMSE (cm) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for band, metrics in selected_metrics["by_dbh_band"].items():
            if metrics is not None:
                lines.append(
                    f"| DBH band | {band} | {metrics['n']} | "
                    f"{metrics['mae_cm']:.3f} | {metrics['rmse_cm']:.3f} |"
                )
        for condition, categories in selected_metrics["by_condition"].items():
            for category, metrics in categories.items():
                lines.append(
                    f"| {condition} | {category} | {metrics['n']} | "
                    f"{metrics['mae_cm']:.3f} | {metrics['rmse_cm']:.3f} |"
                )

        lines.extend(
            [
                "",
                "### Comparison by held-out training site",
                "",
                "| Candidate | Held-out site | N | MAE (cm) | RMSE (cm) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for model_name, metrics in details["models"].items():
            for site, site_metrics in metrics["by_site"].items():
                lines.append(
                    f"| {model_name} | {site} | {site_metrics['n']} | "
                    f"{site_metrics['mae_cm']:.3f} | "
                    f"{site_metrics['rmse_cm']:.3f} |"
                )

        prediction_path = output_dir / details["predictions_file"]
        with prediction_path.open(newline="", encoding="utf-8") as stream:
            prediction_rows = list(csv.DictReader(stream))
        worst = sorted(
            prediction_rows,
            key=lambda row: float(row["absolute_error_cm"]),
            reverse=True,
        )[:10]
        lines.extend(
            [
                "",
                "### Ten largest absolute errors",
                "",
                "| Sample | Held-out training site | True DBH (cm) | Selected prediction (cm) | "
                "Absolute error (cm) | Image path |",
                "|---:|---|---:|---:|---:|---|",
            ]
        )
        for row in worst:
            lines.append(
                f"| {row['sample_id']} | {row['site']} | "
                f"{float(row['true_dbh_cm']):.3f} | "
                f"{float(row['selected_prediction']):.3f} | "
                f"{float(row['absolute_error_cm']):.3f} | "
                f"`{row['image_path']}` |"
            )

    lines.extend(
        [
            "",
            "## Interpretation and next steps",
            "",
            "The results are cross-validation estimates across a small number of "
            "sites. In particular, the Model B epoch count is selected by averaging "
            "the fold validation errors, so its reported score is mildly optimistic. "
            "Some ResNet-50 log-target sweep runs had extremely large intermediate "
            "epoch errors, indicating unstable training; the global epoch was selected "
            "from the observed fold metrics. No result here is a test-site score.",
            "",
            "For Day 3, lock the model and preprocessing based on these training-site "
            "results, then evaluate the held-out test site once. Preserve the site "
            "boundary and record the selected model, global epoch count, and all "
            "preprocessing choices before opening that test set.",
            "",
            "The complete comparison includes overall and per-held-out-site metrics "
            "in `experiments/day2_comparison/comparison.md`. The error-analysis "
            "notebook is `notebooks/02_error_analysis.ipynb`.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _build_scenario(config, scenario, output_dir, model_b_runs):
    baseline_dir = resolve_project_path("experiments/day2_baseline")
    baseline_metrics_path = baseline_dir / "metrics.json"
    baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    baseline_file = baseline_metrics[scenario]["prediction_file"]
    baseline, _ = _read_predictions(
        baseline_dir / baseline_file, "prediction_dbh_cm"
    )

    model_a_dir = resolve_project_path("experiments/day2_modelA")
    linear, _ = _read_predictions(
        model_a_dir / f"predictions_{scenario}.csv", "linear_prediction"
    )
    boosting, _ = _read_predictions(
        model_a_dir / f"predictions_{scenario}.csv", "boosting_prediction"
    )

    model_b_predictions = {}
    for run_name, run_result in model_b_runs.items():
        prediction_file = run_result["scenarios"][scenario]["predictions"]
        model_b_predictions[run_name], _ = _read_predictions(
            resolve_project_path("experiments/day2_modelB")
            / run_name
            / prediction_file,
            "prediction_dbh_cm",
        )

    prediction_sets = [baseline, linear, boosting, *model_b_predictions.values()]
    common_ids = sorted(set.intersection(*(set(predictions) for predictions in prediction_sets)))
    if not common_ids:
        raise ValueError(
            f"No shared out-of-fold samples with usable features for {scenario}."
        )
    records = read_label_records(config, sample_ids=set(common_ids))
    records_by_id = {record["sample_id"]: record for record in records}
    if set(records_by_id) != set(common_ids):
        raise ValueError(f"Training labels do not match predictions for {scenario}.")

    baseline_metrics = _score(baseline, common_ids, records_by_id, config)
    linear_metrics = _score(linear, common_ids, records_by_id, config)
    boosting_metrics = _score(boosting, common_ids, records_by_id, config)
    model_b_metrics = {
        run_name: _score(predictions, common_ids, records_by_id, config)
        for run_name, predictions in model_b_predictions.items()
    }
    best_model_b = min(
        model_b_metrics,
        key=lambda name: (
            model_b_metrics[name]["overall"]["mae_cm"],
            model_b_metrics[name]["overall"]["rmse_cm"],
        ),
    )
    best_model_a = min(
        ("linear", "boosting"),
        key=lambda name: (
            (linear_metrics if name == "linear" else boosting_metrics)["overall"][
                "mae_cm"
            ],
            (linear_metrics if name == "linear" else boosting_metrics)["overall"][
                "rmse_cm"
            ],
        ),
    )
    best_a_predictions = linear if best_model_a == "linear" else boosting
    best_b_prediction = model_b_predictions[best_model_b]
    ensemble = {
        sample_id: (best_a_predictions[sample_id] + best_b_prediction[sample_id]) / 2
        for sample_id in common_ids
    }
    metrics_by_model = {
        "Mean DBH baseline": baseline_metrics,
        "Model A linear": linear_metrics,
        "Model A gradient boosting": boosting_metrics,
        f"Best Model B ({best_model_b})": model_b_metrics[best_model_b],
        "Average (best A + best B)": _score(
            ensemble, common_ids, records_by_id, config
        ),
    }
    candidate_predictions = {
        "Mean DBH baseline": baseline,
        "Model A linear": linear,
        "Model A gradient boosting": boosting,
        f"Best Model B ({best_model_b})": best_b_prediction,
        "Average (best A + best B)": ensemble,
    }
    best_candidate = min(
        metrics_by_model,
        key=lambda name: (
            metrics_by_model[name]["overall"]["mae_cm"],
            metrics_by_model[name]["overall"]["rmse_cm"],
        ),
    )

    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        fold_by_id = {
            int(row["sample_id"]): row["fold"]
            for row in csv.DictReader(stream)
            if row["split"] == "train"
        }
    prediction_path = output_dir / f"predictions_{scenario}.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "sample_id",
            "site",
            "fold",
            "true_dbh_cm",
            "mean_baseline_prediction",
            "model_a_linear_prediction",
            "model_a_boosting_prediction",
            "best_model_b_prediction",
            "ensemble_prediction",
            "selected_candidate",
            "selected_prediction",
            "signed_error_cm",
            "absolute_error_cm",
            *config["columns"]["conditions"],
            "image_path",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for sample_id in common_ids:
            record = records_by_id[sample_id]
            chosen_prediction = candidate_predictions[best_candidate][sample_id]
            image_path, _ = sample_paths(config, sample_id)
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "site": record["site"],
                    "fold": fold_by_id[sample_id],
                    "true_dbh_cm": record["dbh"],
                    "mean_baseline_prediction": baseline[sample_id],
                    "model_a_linear_prediction": linear[sample_id],
                    "model_a_boosting_prediction": boosting[sample_id],
                    "best_model_b_prediction": best_b_prediction[sample_id],
                    "ensemble_prediction": ensemble[sample_id],
                    "selected_candidate": best_candidate,
                    "selected_prediction": chosen_prediction,
                    "signed_error_cm": chosen_prediction - record["dbh"],
                    "absolute_error_cm": abs(chosen_prediction - record["dbh"]),
                    **{
                        name: record.get(name)
                        for name in config["columns"]["conditions"]
                    },
                    "image_path": str(image_path),
                }
            )

    return {
        "sample_count": len(common_ids),
        "models": metrics_by_model,
        "best_model_a": best_model_a,
        "best_model_b": best_model_b,
        "best_candidate_by_mae_then_rmse": best_candidate,
        "predictions_file": prediction_path.name,
    }


def compare_models(config=None, output_dir=None):
    config = config or load_config()
    model_b_summary_path = resolve_project_path(
        "experiments/day2_modelB/sweep_summary.json"
    )
    model_b_summary = json.loads(
        model_b_summary_path.read_text(encoding="utf-8")
    )
    if model_b_summary.get("test_set_evaluated") is not False:
        raise ValueError("Model B results do not attest to CV-only test isolation.")
    model_b_runs = model_b_summary["runs"]
    output_dir = (
        resolve_project_path(output_dir)
        if output_dir
        else resolve_project_path("experiments/day2_comparison")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = {
        scenario: _build_scenario(config, scenario, output_dir, model_b_runs)
        for scenario in ("with_sample_345", "without_sample_345")
    }

    lines = [
        "# Site-grouped CV model comparison",
        "",
        "All candidates are compared on the intersection of valid out-of-fold "
        "sample IDs for that sample-345 scenario. Site, country, and condition "
        "labels are used only for stratified error reporting. The Lu Xi test site "
        "has not been used.",
    ]
    for scenario, title in (
        ("with_sample_345", "Including sample 345"),
        ("without_sample_345", "Excluding sample 345"),
    ):
        details = scenarios[scenario]
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                f"Common out-of-fold samples: {details['sample_count']}. "
                f"Best Model A: {details['best_model_a']}; "
                f"best Model B: {details['best_model_b']}.",
                "",
                * _comparison_table(details["models"]),
                "",
                f"Best candidate by CV MAE, then RMSE: "
                f"{details['best_candidate_by_mae_then_rmse']}.",
                "",
                "### By held-out training site",
                "",
                "| Candidate | Held-out site | N | MAE (cm) | RMSE (cm) | MAPE (%) | "
                "Within 10% | Bias (cm) | Error SD (cm) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name, metrics in details["models"].items():
            for site, site_metrics in metrics["by_site"].items():
                lines.append(
                    f"| {model_name} | {site} | {site_metrics['n']} | "
                    f"{site_metrics['mae_cm']:.3f} | {site_metrics['rmse_cm']:.3f} | "
                    f"{site_metrics['mape_percent']:.2f} | "
                    f"{site_metrics['within_10_percent'] * 100:.2f}% | "
                    f"{site_metrics['bias_cm']:.3f} | "
                    f"{site_metrics['error_std_cm']:.3f} |"
                )
    report_path = output_dir / "comparison.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "comparison.json").write_text(
        json.dumps(
            {
                "test_set_evaluated": False,
                "selection_rule": "minimum CV MAE, then RMSE",
                "scenarios": scenarios,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    _write_day2_report(
        scenarios,
        output_dir,
        resolve_project_path("reports/day2_results.md"),
    )
    print(f"Saved CV-only comparison to {report_path}")
    return scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    compare_models(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
