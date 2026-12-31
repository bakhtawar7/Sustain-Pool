"""Training-site-only learning curves for ratio median and v1 gradient boosting."""

import argparse
import csv
import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
)
from src.evaluate import calculate_metrics


FRACTIONS = (0.25, 0.50, 0.75, 1.00)
SEEDS = tuple(range(10))


def _read_training_split(config):
    with resolve_path(config, "split_file").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    training = {int(row["sample_id"]): row for row in rows if row["split"] == "train"}
    test_ids = {int(row["sample_id"]) for row in rows if row["split"] == "test"}
    if len(training) != 293 or len(test_ids) != 85:
        raise ValueError("Unexpected training/holdout counts.")
    return training


def _read_v1_features(config):
    path = resolve_project_path("experiments/day2_modelA") / "predictions_with_sample_345.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        int(row["sample_id"]): {
            "width": float(row["width_pixels"]),
            "depth": float(row["median_depth"]),
            "product": float(row["width_depth_product"]),
        }
        for row in rows
        if row.get("feature_status") == "ok"
    }


def _read_v2_features():
    path = resolve_project_path("experiments/day2_fix/mask_v2_features.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        int(row["sample_id"]): {
            "width": float(row["width_pixels"]),
            "depth": float(row["median_depth"]),
            "product": float(row["width_depth_product"]),
        }
        for row in rows
    }


def _subset_count(count, fraction):
    if fraction == 1.0:
        return count
    return int(round(count * fraction))


def _metric_summary(ids, predictions, records):
    truth = [records[sample_id]["dbh"] for sample_id in ids]
    pred = [predictions[sample_id] for sample_id in ids]
    overall = calculate_metrics(truth, pred)
    by_site = {}
    for site in sorted({records[sample_id]["site"] for sample_id in ids}):
        site_ids = [
            sample_id for sample_id in ids
            if records[sample_id]["site"] == site
        ]
        by_site[site] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in site_ids],
            [predictions[sample_id] for sample_id in site_ids],
        )
    return overall, by_site


def _spread(results):
    values = np.asarray(results, dtype=float)
    return {
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "spread_sd": float(values.std(ddof=0)),
    }


def _gb_matrix(ids, features):
    return np.asarray([
        [
            features[sample_id]["width"],
            features[sample_id]["depth"],
            features[sample_id]["product"],
        ]
        for sample_id in ids
    ])


def run(config=None):
    config = config or load_config()
    split = _read_training_split(config)
    training_ids = set(split)
    records = {
        record["sample_id"]: record
        for record in read_label_records(config, sample_ids=training_ids)
    }
    if set(records) != training_ids:
        raise ValueError("Training split IDs do not match labels.")

    v1_features = _read_v1_features(config)
    v2_features = _read_v2_features()
    if set(v1_features) != training_ids or set(v2_features) != training_ids:
        raise ValueError("V1 or v2 feature IDs do not match training split.")

    output_dir = resolve_project_path("experiments/day2_learning_curve")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for scenario, excluded in (
        ("with_sample_345", set()),
        ("without_sample_345", {345}),
    ):
        scenario_ids = sorted(training_ids - excluded)
        scenario_results = {}

        for model_name, features in (
            ("ratio_median_v2", v2_features),
            ("v1_gradient_boosting", v1_features),
        ):
            fraction_records = {}
            seed_prediction_rows = []

            for fraction in FRACTIONS:
                seed_metrics = []
                fold_sample_counts = []

                for seed in SEEDS:
                    rng = random.Random(seed)
                    predictions = {}
                    seed_fold_counts = []

                    for heldout_fold in sorted({
                        int(split[sample_id]["fold"]) for sample_id in scenario_ids
                    }):
                        train_ids = [
                            sample_id for sample_id in scenario_ids
                            if int(split[sample_id]["fold"]) != heldout_fold
                        ]
                        val_ids = [
                            sample_id for sample_id in scenario_ids
                            if int(split[sample_id]["fold"]) == heldout_fold
                        ]
                        subset_count = _subset_count(len(train_ids), fraction)
                        subset_ids = rng.sample(train_ids, k=subset_count)
                        seed_fold_counts.append(subset_count)

                        if model_name == "ratio_median_v2":
                            ratios = [
                                records[sample_id]["dbh"]
                                / features[sample_id]["product"]
                                for sample_id in subset_ids
                            ]
                            ratio = float(np.median(ratios))
                            for sample_id in val_ids:
                                predictions[sample_id] = (
                                    ratio * features[sample_id]["product"]
                                )
                        else:
                            model = GradientBoostingRegressor(
                                random_state=config["split"]["seed"]
                            )
                            model.fit(
                                _gb_matrix(subset_ids, features),
                                np.asarray([
                                    records[sample_id]["dbh"]
                                    for sample_id in subset_ids
                                ]),
                            )
                            for sample_id, prediction in zip(
                                val_ids,
                                model.predict(_gb_matrix(val_ids, features)),
                            ):
                                predictions[sample_id] = float(prediction)

                    if set(predictions) != set(scenario_ids):
                        raise ValueError(
                            "Learning curve predictions do not cover the held-out folds."
                        )
                    overall, by_site = _metric_summary(
                        scenario_ids, predictions, records
                    )
                    seed_metrics.append({
                        "seed": seed,
                        "overall": overall,
                        "by_site": by_site,
                        "training_counts": [
                            {
                                "fold": int(fold),
                                "training_samples": int(count),
                            }
                            for fold, count in zip(
                                sorted({
                                    int(split[sample_id]["fold"])
                                    for sample_id in scenario_ids
                                }),
                                seed_fold_counts,
                            )
                        ],
                    })
                    fold_sample_counts.append(seed_fold_counts)

                overall_mae = [_["overall"]["mae_cm"] for _ in seed_metrics]
                overall_rmse = [_["overall"]["rmse_cm"] for _ in seed_metrics]
                overall_med = [
                    _["overall"]["median_absolute_error_cm"] for _ in seed_metrics
                ]

                site_summary = {}
                for site in sorted({records[sample_id]["site"] for sample_id in scenario_ids}):
                    site_summary[site] = {
                        "MAE": _spread([
                            seed["by_site"][site]["mae_cm"]
                            for seed in seed_metrics
                        ]),
                        "RMSE": _spread([
                            seed["by_site"][site]["rmse_cm"]
                            for seed in seed_metrics
                        ]),
                        "median_absolute_error_cm": _spread([
                            seed["by_site"][site]["median_absolute_error_cm"]
                            for seed in seed_metrics
                        ]),
                        "n": sum(
                            1 for sample_id in scenario_ids
                            if records[sample_id]["site"] == site
                        ),
                    }

                mean_fold_counts = np.mean(fold_sample_counts, axis=0)
                fraction_records[str(fraction)] = {
                    "fraction": fraction,
                    "mean_training_samples_per_fold": [
                        {
                            "fold": int(fold),
                            "mean_samples": float(mean_fold_counts[index]),
                        }
                        for index, fold in enumerate(sorted({
                            int(split[sample_id]["fold"])
                            for sample_id in scenario_ids
                        }))
                    ],
                    "mean_training_samples": float(mean_fold_counts.mean()),
                    "overall": {
                        "MAE": _spread(overall_mae),
                        "RMSE": _spread(overall_rmse),
                        "median_absolute_error_cm": _spread(overall_med),
                        "n": len(scenario_ids),
                    },
                    "by_site": site_summary,
                    "seed_metrics": seed_metrics,
                }

                for seed_record in seed_metrics:
                    seed_prediction_rows.append({
                        "model": model_name,
                        "scenario": scenario,
                        "fraction": fraction,
                        "seed": seed_record["seed"],
                        "overall_mae_cm": seed_record["overall"]["mae_cm"],
                        "overall_rmse_cm": seed_record["overall"]["rmse_cm"],
                        "overall_median_absolute_error_cm":
                            seed_record["overall"]["median_absolute_error_cm"],
                    })

            scenario_results[model_name] = fraction_records
            with (output_dir / f"{model_name}_{scenario}_seed_metrics.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=list(seed_prediction_rows[0]),
                )
                writer.writeheader()
                writer.writerows(seed_prediction_rows)

        all_results[scenario] = scenario_results

    (output_dir / "learning_curve_metrics.json").write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    figures_dir = resolve_project_path("reports/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    metric_names = (
        ("MAE", "MAE (cm)"),
        ("RMSE", "RMSE (cm)"),
        ("median_absolute_error_cm", "Median absolute error (cm)"),
    )
    for scenario, scenario_title in (
        ("with_sample_345", "Including sample 345"),
        ("without_sample_345", "Excluding sample 345"),
    ):
        for model_name, color in (
            ("ratio_median_v2", "#2563eb"),
            ("v1_gradient_boosting", "#dc2626"),
        ):
            fractions = all_results[scenario][model_name]
            x_values = [
                fractions[str(fraction)]["mean_training_samples"]
                for fraction in FRACTIONS
            ]
            for axis, (metric_key, axis_title) in zip(axes, metric_names):
                summary = [
                    fractions[str(fraction)]["overall"][metric_key]
                    for fraction in FRACTIONS
                ]
                means = [item["mean"] for item in summary]
                spreads = [item["spread_sd"] for item in summary]
                axis.errorbar(
                    x_values,
                    means,
                    yerr=spreads,
                    marker="o",
                    capsize=4,
                    color=color,
                    alpha=0.85 if scenario == "with_sample_345" else 0.55,
                    linestyle="-",
                    label=f"{model_name} - {scenario_title}",
                )
    for axis, (_, axis_title) in zip(axes, metric_names):
        axis.set_xlabel("Mean training samples per fold")
        axis.set_ylabel(axis_title)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    figure.savefig(figures_dir / "learning_curve_errors.png", dpi=150)
    plt.close(figure)

    print(
        f"Saved learning curves for 293/292 training samples to {output_dir}; "
        f"10 seeds x 4 fractions x 4 held-out folds."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
