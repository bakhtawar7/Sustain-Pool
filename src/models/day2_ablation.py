"""Day 2 ablation, scale consistency, abstention, and few-shot calibration."""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingRegressor

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.evaluate import calculate_metrics


def _training_split(config):
    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    training = {int(row["sample_id"]): row for row in rows if row["split"] == "train"}
    test_ids = {int(row["sample_id"]) for row in rows if row["split"] == "test"}
    if len(training) != 293 or len(test_ids) != 85:
        raise ValueError("Unexpected training/holdout counts.")
    return training


def _read_v1_predictions(config, scenario):
    path = resolve_project_path("experiments/day2_modelA") / f"predictions_{scenario}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        int(row["sample_id"]): {
            "boosting": float(row["boosting_prediction"]),
            "width": float(row["width_pixels"]),
            "depth": float(row["median_depth"]),
            "product": float(row["width_depth_product"]),
        }
        for row in rows
        if row.get("boosting_prediction")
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
            "height": float(row["mask_height_pixels"]),
            "area": float(row["area_fraction"]),
        }
        for row in rows
    }


def _band(dbh):
    if dbh < 20:
        return "<20"
    if dbh < 50:
        return "20-<50"
    if dbh <= 100:
        return "50-100"
    return ">100"


def _metrics(ids, predictions, records):
    truth = [records[sample_id]["dbh"] for sample_id in ids]
    pred = [predictions[sample_id] for sample_id in ids]
    result = {
        "overall": calculate_metrics(truth, pred),
        "by_site": {},
        "by_dbh_band": {},
    }
    for site in sorted({records[sample_id]["site"] for sample_id in ids}):
        site_ids = [sample_id for sample_id in ids if records[sample_id]["site"] == site]
        result["by_site"][site] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in site_ids],
            [predictions[sample_id] for sample_id in site_ids],
        )
    for band in ("<20", "20-<50", "50-100", ">100"):
        band_ids = [sample_id for sample_id in ids if _band(records[sample_id]["dbh"]) == band]
        result["by_dbh_band"][band] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in band_ids],
            [predictions[sample_id] for sample_id in band_ids],
        ) if band_ids else None
    return result


def _ratio_median_loso(selected_ids, split, records, features):
    predictions = {}
    for fold in sorted({int(split[sample_id]["fold"]) for sample_id in selected_ids}):
        train_ids = [
            sample_id for sample_id in selected_ids
            if int(split[sample_id]["fold"]) != fold
        ]
        val_ids = [
            sample_id for sample_id in selected_ids
            if int(split[sample_id]["fold"]) == fold
        ]
        ratios = [
            records[sample_id]["dbh"] / features[sample_id]["product"]
            for sample_id in train_ids
        ]
        ratio = float(np.median(ratios))
        for sample_id in val_ids:
            predictions[sample_id] = ratio * features[sample_id]["product"]
    return predictions


def _gb_v2_loso(selected_ids, split, records, features, seed):
    predictions = {}
    for fold in sorted({int(split[sample_id]["fold"]) for sample_id in selected_ids}):
        train_ids = [
            sample_id for sample_id in selected_ids
            if int(split[sample_id]["fold"]) != fold
        ]
        val_ids = [
            sample_id for sample_id in selected_ids
            if int(split[sample_id]["fold"]) == fold
        ]
        matrix = lambda ids: np.asarray([
            [
                features[sample_id]["width"],
                features[sample_id]["depth"],
                features[sample_id]["product"],
            ]
            for sample_id in ids
        ])
        model = GradientBoostingRegressor(random_state=seed)
        model.fit(
            matrix(train_ids),
            np.asarray([records[sample_id]["dbh"] for sample_id in train_ids]),
        )
        for sample_id, prediction in zip(val_ids, model.predict(matrix(val_ids))):
            predictions[sample_id] = float(prediction)
    return predictions


def _flag_status(config, training_ids):
    summary_path = resolve_project_path("experiments/day2_fix/mask_v2_summary.csv")
    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    flagged_masks = {
        int(row["sample_id"]) for row in rows
        if row["flagged"].lower() == "true"
    }

    ds = config["dataset"]
    cutoff = config["depth"]["low_confidence_below"]
    masks_dir = resolve_path(config, "processed_dir") / "masks_v2"
    confidence_flags = set()
    confidence_fraction = {}
    for sample_id in sorted(training_ids):
        _, depth_path = sample_paths(config, sample_id)
        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        mask = np.asarray(
            Image.open(masks_dir / f"{sample_id}.png").convert("L")
        ) > 0
        small_mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (ds["depth_width"], ds["depth_height"]),
                Image.Resampling.NEAREST,
            )
        ) > 0
        in_mask = confidence[small_mask]
        fraction = float(np.mean(in_mask < cutoff)) if in_mask.size else 1.0
        confidence_fraction[sample_id] = fraction
        if fraction > 0.30:
            confidence_flags.add(sample_id)
    unreliable = flagged_masks | confidence_flags
    return unreliable, flagged_masks, confidence_flags, confidence_fraction


def _few_shot(config, selected_ids, split, records, features):
    seed_count = 20
    n_values = (1, 3, 5)
    result = {}
    for site in sorted({records[sample_id]["site"] for sample_id in selected_ids}):
        site_ids = [
            sample_id for sample_id in selected_ids
            if records[sample_id]["site"] == site
        ]
        result[site] = {}
        for n in n_values:
            if len(site_ids) <= n:
                result[site][str(n)] = None
                continue
            seed_maes = []
            for seed in range(seed_count):
                rng = random.Random(seed)
                calibration = rng.sample(site_ids, k=n)
                calibration_set = set(calibration)
                ratios = [
                    records[sample_id]["dbh"] / features[sample_id]["product"]
                    for sample_id in calibration
                ]
                ratio = float(np.median(ratios))
                score_ids = [sample_id for sample_id in site_ids if sample_id not in calibration_set]
                absolute_errors = [
                    abs(
                        ratio * features[sample_id]["product"]
                        - records[sample_id]["dbh"]
                    )
                    for sample_id in score_ids
                ]
                seed_maes.append(float(np.mean(absolute_errors)))
            result[site][str(n)] = {
                "mean_mae": float(np.mean(seed_maes)),
                "min_mae": float(np.min(seed_maes)),
                "max_mae": float(np.max(seed_maes)),
                "spread_standard_deviation": float(np.std(seed_maes, ddof=0)),
            }
    return result


def _write_scatter(config, records, features, unreliable, output_path):
    site_names = sorted({record["site"] for record in records.values()})
    figure, axes = plt.subplots(
        2, 2, figsize=(12, 9), constrained_layout=True
    )
    axes = axes.ravel()
    for axis, site in zip(axes, site_names):
        ids = [
            sample_id for sample_id, record in records.items()
            if record["site"] == site
        ]
        reliable = [sample_id for sample_id in ids if sample_id not in unreliable]
        bad = [sample_id for sample_id in ids if sample_id in unreliable]
        axis.scatter(
            [features[sample_id]["product"] for sample_id in reliable],
            [records[sample_id]["dbh"] for sample_id in reliable],
            s=20,
            color="#2563eb",
            alpha=0.75,
            label="not flagged",
        )
        if bad:
            axis.scatter(
                [features[sample_id]["product"] for sample_id in bad],
                [records[sample_id]["dbh"] for sample_id in bad],
                s=35,
                color="#dc2626",
                alpha=0.9,
                label="flagged",
            )
        axis.set(title=site, xlabel="width x median depth", ylabel="DBH (cm)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def run(config=None):
    config = config or load_config()
    split = _training_split(config)
    training_ids = set(split)
    records_list = read_label_records(config, sample_ids=training_ids)
    records = {row["sample_id"]: row for row in records_list}
    if set(records) != training_ids:
        raise ValueError("Training IDs do not match labels.")

    v2_features = _read_v2_features()
    if set(v2_features) != training_ids:
        raise ValueError("V2 feature IDs do not match the training split.")

    output_dir = resolve_project_path("experiments/day2_ablation")
    output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = {}
    scale_results = {}
    abstention_results = {}
    few_shot_results = {}
    unreliable, flagged_masks, confidence_flags, confidence_fraction = _flag_status(
        config, training_ids
    )

    for scenario, excluded in (
        ("with_sample_345", set()),
        ("without_sample_345", {345}),
    ):
        selected_ids = sorted(training_ids - excluded)
        v1 = _read_v1_predictions(config, scenario)
        v1_selected = [sample_id for sample_id in selected_ids if sample_id in v1]

        v1_ratio = _ratio_median_loso(
            v1_selected, split, records,
            {
                sample_id: {
                    "product": v1[sample_id]["product"]
                }
                for sample_id in v1_selected
            },
        )
        v2_ratio = _ratio_median_loso(
            selected_ids, split, records, v2_features
        )
        v2_gb = _gb_v2_loso(
            selected_ids, split, records, v2_features, config["split"]["seed"]
        )
        v1_gb = {sample_id: v1[sample_id]["boosting"] for sample_id in v1_selected}

        all_predictions = {
            "v1_mask_v1_gradient_boosting": v1_gb,
            "v1_mask_ratio_median": v1_ratio,
            "v2_mask_v2_gradient_boosting": v2_gb,
            "v2_mask_ratio_median": v2_ratio,
        }
        common_ids = sorted(set.intersection(
            *(set(predictions) for predictions in all_predictions.values())
        ))
        scenario_models = {}
        for name, predictions in all_predictions.items():
            if set(predictions) < set(common_ids):
                raise ValueError(f"Incomplete predictions for {name}.")
            scenario_models[name] = _metrics(common_ids, predictions, records)

            # Fixed abstention metrics, rules applied before reading errors.
            reliable_ids = [sample_id for sample_id in common_ids if sample_id not in unreliable]
            bad_ids = [sample_id for sample_id in common_ids if sample_id in unreliable]
            scenario_models[name]["abstention"] = {
                "non_flagged": _metrics(reliable_ids, predictions, records),
                "flagged": _metrics(bad_ids, predictions, records),
            }

        # Save OOF predictions for reproducibility.
        prediction_rows = []
        for sample_id in common_ids:
            row = {
                "sample_id": sample_id,
                "site": records[sample_id]["site"],
                "fold": split[sample_id]["fold"],
                "true_dbh_cm": records[sample_id]["dbh"],
                "abstention_flagged": sample_id in unreliable,
                "v2_confidence_below_fraction": confidence_fraction[sample_id],
            }
            for name, predictions in all_predictions.items():
                row[name] = predictions[sample_id]
            prediction_rows.append(row)
        with (output_dir / f"ablation_predictions_{scenario}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]))
            writer.writeheader()
            writer.writerows(prediction_rows)

        scenarios[scenario] = {
            "n": len(common_ids),
            "models": scenario_models,
        }

        scale_rows = []
        for site in sorted({records[sample_id]["site"] for sample_id in selected_ids}):
            site_ids = [
                sample_id for sample_id in selected_ids
                if records[sample_id]["site"] == site
            ]
            ratios = np.asarray([
                records[sample_id]["dbh"] / v2_features[sample_id]["product"]
                for sample_id in site_ids
            ])
            median = float(np.median(ratios))
            q1, q3 = np.percentile(ratios, [25, 75])
            below = float(np.mean(ratios < 0.5 * median))
            above = float(np.mean(ratios > 2.0 * median))

            ratio_predictions = v2_ratio
            site_bias = float(np.mean([
                ratio_predictions[sample_id] - records[sample_id]["dbh"]
                for sample_id in site_ids
            ]))
            scale_rows.append({
                "site": site,
                "n": len(site_ids),
                "median_r": median,
                "q1_r": float(q1),
                "q3_r": float(q3),
                "iqr_r": float(q3 - q1),
                "share_below_0.5x_median": below,
                "share_above_2x_median": above,
                "ratio_median_cv_bias_cm": site_bias,
            })
        scale_results[scenario] = scale_rows
        few_shot_results[scenario] = _few_shot(
            config, selected_ids, split, records, v2_features
        )

    # Abstention counts do not vary by sample-345 scenario; both are reported.
    abstention_rows = []
    for site in sorted({record["site"] for record in records.values()}):
        site_ids = [
            sample_id for sample_id, record in records.items()
            if record["site"] == site
        ]
        abstention_rows.append({
            "site": site,
            "n": len(site_ids),
            "flagged_mask_rule": sum(sample_id in flagged_masks for sample_id in site_ids),
            "low_confidence_rule": sum(sample_id in confidence_flags for sample_id in site_ids),
            "combined_flagged": sum(sample_id in unreliable for sample_id in site_ids),
            "non_flagged": sum(sample_id not in unreliable for sample_id in site_ids),
        })
    abstention_results = abstention_rows

    figures_dir = resolve_project_path("reports/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    scatter_path = figures_dir / "day2_ablation_product_dbh_by_site.png"
    _write_scatter(
        config,
        records,
        v2_features,
        unreliable,
        scatter_path,
    )

    (output_dir / "ablation_metrics.json").write_text(
        json.dumps(scenarios, indent=2),
        encoding="utf-8",
    )
    (output_dir / "scale_consistency.json").write_text(
        json.dumps(scale_results, indent=2),
        encoding="utf-8",
    )
    (output_dir / "abstention_counts.json").write_text(
        json.dumps(abstention_results, indent=2),
        encoding="utf-8",
    )
    (output_dir / "few_shot_calibration.json").write_text(
        json.dumps(few_shot_results, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved ablation outputs to {output_dir}; "
        f"{len(unreliable)} of {len(training_ids)} training samples were abstention-flagged."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
