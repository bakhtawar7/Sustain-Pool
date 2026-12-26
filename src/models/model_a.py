"""Train geometry-feature DBH regressors with site-grouped CV."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
)
from src.evaluate import report_metrics


def _read_training_splits(config):
    split_path = resolve_path(config, "split_file")
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with split_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(row["split"] not in {"train", "test"} for row in rows):
        raise ValueError(f"Unexpected split assignment in {split_path}")
    return {
        int(row["sample_id"]): row
        for row in rows
        if row["split"] == "train"
    }


def trunk_width_pixels(mask):
    """Measure median row width of the largest component's central half."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("empty_or_invalid_mask")

    import cv2

    count, components, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        raise ValueError("empty_or_invalid_mask")
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    y_min = int(stats[largest_label, cv2.CC_STAT_TOP])
    component_height = int(stats[largest_label, cv2.CC_STAT_HEIGHT])
    y_max = y_min + component_height - 1
    extent = y_max - y_min + 1
    central_start = y_min + int(np.ceil(extent * 0.25))
    central_stop = y_min + int(np.floor(extent * 0.75))
    row_widths = []
    for y_value in range(central_start, central_stop + 1):
        x_values = np.flatnonzero(components[y_value] == largest_label)
        if x_values.size:
            row_widths.append(int(x_values.max() - x_values.min() + 1))
    if not row_widths:
        raise ValueError("mask_has_no_rows_in_central_half")
    return float(np.median(row_widths))


def geometry_features(
    mask_path,
    depth_path,
    *,
    image_width,
    image_height,
    depth_width,
    depth_height,
    low_confidence_below,
):
    """Return trunk width, valid median depth, and their product."""
    with Image.open(mask_path) as source:
        mask_image = source.convert("L")
        if mask_image.size != (image_width, image_height):
            raise ValueError(f"unexpected_mask_size:{mask_image.size}")
        mask = np.asarray(mask_image) > 0
    width = trunk_width_pixels(mask)

    depth, confidence = load_depth_file(
        depth_path, width=depth_width, height=depth_height
    )
    small_mask = np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (depth_width, depth_height), Image.Resampling.NEAREST
        )
    ) > 0
    valid = (
        small_mask
        & (confidence >= low_confidence_below)
        & (depth > 0)
    )
    if not valid.any():
        raise ValueError("no_valid_depth_inside_mask")
    median_depth = float(np.median(depth[valid]))
    return {
        "width_pixels": width,
        "median_depth": median_depth,
        "width_depth_product": width * median_depth,
        "valid_depth_points": int(valid.sum()),
    }


def _plot_predictions(rows, model_name, output_path):
    valid_rows = [row for row in rows if row.get(f"{model_name}_prediction") is not None]
    if not valid_rows:
        return
    truth = [row["true_dbh_cm"] for row in valid_rows]
    prediction = [row[f"{model_name}_prediction"] for row in valid_rows]
    maximum = max(max(truth), max(prediction))
    minimum_prediction = min(prediction)
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(truth, prediction, alpha=0.65, edgecolors="none")
    axis.plot([0, maximum], [0, maximum], linestyle="--", color="black")
    axis.set(
        xlabel="True DBH (cm)",
        ylabel="Predicted DBH (cm)",
        title=f"Model A: {model_name.replace('_', ' ')}",
        xlim=(0, maximum * 1.03),
        ylim=(min(0, minimum_prediction * 1.03), maximum * 1.03),
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _run_scenario(
    records,
    split_by_id,
    config,
    features_by_id,
    feature_errors,
    excluded_ids,
    output_dir,
    suffix,
):
    records_by_id = {record["sample_id"]: record for record in records}
    selected_ids = set(split_by_id) - excluded_ids
    eligible = selected_ids & set(features_by_id) & set(records_by_id)
    prediction_rows = []
    for sample_id in sorted(selected_ids & set(records_by_id)):
        record = records_by_id[sample_id]
        features = features_by_id.get(sample_id)
        prediction_rows.append(
            {
                "sample_id": sample_id,
                "site": record["site"],
                "fold": int(split_by_id[sample_id]["fold"]),
                "true_dbh_cm": record["dbh"],
                "width_pixels": features["width_pixels"] if features else None,
                "median_depth": features["median_depth"] if features else None,
                "width_depth_product": (
                    features["width_depth_product"] if features else None
                ),
                "feature_status": "ok" if features else feature_errors[sample_id],
                "linear_prediction": None,
                "boosting_prediction": None,
            }
        )

    out_of_fold = {"linear": [], "boosting": []}
    row_by_id = {row["sample_id"]: row for row in prediction_rows}
    for fold in sorted({int(split["fold"]) for split in split_by_id.values()}):
        train_ids = [
            sample_id
            for sample_id in sorted(eligible)
            if int(split_by_id[sample_id]["fold"]) != fold
        ]
        validation_ids = [
            sample_id
            for sample_id in sorted(eligible)
            if int(split_by_id[sample_id]["fold"]) == fold
        ]
        if not train_ids or not validation_ids:
            raise ValueError(f"Fold {fold} has no usable training or validation features.")

        train_records = [records_by_id[sample_id] for sample_id in train_ids]
        train_target = np.asarray([record["dbh"] for record in train_records])
        linear = LinearRegression()
        linear.fit(
            np.asarray(
                [[features_by_id[sample_id]["width_depth_product"]] for sample_id in train_ids]
            ),
            train_target,
        )
        boosting = GradientBoostingRegressor(
            random_state=config["split"]["seed"]
        )
        boosting.fit(
            np.asarray(
                [
                    [
                        features_by_id[sample_id]["width_pixels"],
                        features_by_id[sample_id]["median_depth"],
                        features_by_id[sample_id]["width_depth_product"],
                    ]
                    for sample_id in train_ids
                ]
            ),
            train_target,
        )

        for model_name, model, matrix in (
            (
                "linear",
                linear,
                np.asarray(
                    [
                        [features_by_id[sample_id]["width_depth_product"]]
                        for sample_id in validation_ids
                    ]
                ),
            ),
            (
                "boosting",
                boosting,
                np.asarray(
                    [
                        [
                            features_by_id[sample_id]["width_pixels"],
                            features_by_id[sample_id]["median_depth"],
                            features_by_id[sample_id]["width_depth_product"],
                        ]
                        for sample_id in validation_ids
                    ]
                ),
            ),
        ):
            predictions = model.predict(matrix)
            for sample_id, prediction in zip(validation_ids, predictions):
                row_by_id[sample_id][f"{model_name}_prediction"] = float(prediction)
            out_of_fold[model_name].extend(
                (sample_id, float(prediction))
                for sample_id, prediction in zip(validation_ids, predictions)
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"predictions_{suffix}.csv"
    fields = list(prediction_rows[0]) if prediction_rows else []
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)

    results = {
        "test_set_evaluated": False,
        "excluded_sample_ids": sorted(excluded_ids),
        "unusable_feature_samples": len(selected_ids - eligible),
        "unusable_feature_reasons": {
            sample_id: feature_errors.get(sample_id, "missing_feature")
            for sample_id in sorted(selected_ids - eligible)
        },
        "models": {},
    }
    for model_name in ("linear", "boosting"):
        indexed_predictions = dict(out_of_fold[model_name])
        valid_ids = sorted(indexed_predictions)
        truth_records = [records_by_id[sample_id] for sample_id in valid_ids]
        results["models"][model_name] = {
            "metrics": report_metrics(
                [record["dbh"] for record in truth_records],
                [indexed_predictions[sample_id] for sample_id in valid_ids],
                [
                    {
                        name: record.get(name)
                        for name in config["columns"]["conditions"]
                    }
                    for record in truth_records
                ],
                config["dbh_bands"],
                site_labels=[record["site"] for record in truth_records],
            ),
            "valid_prediction_count": len(valid_ids),
        }
        _plot_predictions(
            prediction_rows,
            model_name,
            output_dir / f"predicted_vs_true_{model_name}_{suffix}.png",
        )
    (output_dir / f"metrics_{suffix}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )
    return results


def run_model_a(config=None, output_dir=None):
    config = config or load_config()
    split_by_id = _read_training_splits(config)
    records = read_label_records(config, sample_ids=set(split_by_id))
    if set(split_by_id) != {record["sample_id"] for record in records}:
        raise ValueError("Training split IDs and available training labels do not match.")

    processed_dir = resolve_path(config, "processed_dir")
    masks_dir = processed_dir / "masks"
    root = resolve_path(config, "dataset_root")
    features_by_id = {}
    feature_errors = {}
    dataset_config = config["dataset"]
    for record in records:
        sample_id = record["sample_id"]
        try:
            features_by_id[sample_id] = geometry_features(
                masks_dir / f"{sample_id}.png",
                root / dataset_config["depth_dir"] / str(sample_id),
                image_width=dataset_config["expected_image_width"],
                image_height=dataset_config["expected_image_height"],
                depth_width=dataset_config["depth_width"],
                depth_height=dataset_config["depth_height"],
                low_confidence_below=config["depth"]["low_confidence_below"],
            )
        except (OSError, ValueError) as error:
            feature_errors[sample_id] = str(error)

    output_dir = (
        resolve_project_path(output_dir)
        if output_dir
        else resolve_project_path("experiments/day2_modelA")
    )
    excluded_ids = set(config["baseline"]["excluded_sample_ids"])
    if not excluded_ids.issubset(split_by_id):
        raise ValueError("Configured sensitivity sample is not in training.")
    results = {}
    for scenario, excluded in (
        ("with_sample_345", set()),
        ("without_sample_345", excluded_ids),
    ):
        results[scenario] = _run_scenario(
            records,
            split_by_id,
            config,
            features_by_id,
            feature_errors,
            excluded,
            output_dir,
            scenario,
        )
    summary = {
        "cross_validation": "leave-one-site-out over four non-holdout sites",
        "test_set_evaluated": False,
        "features": ["width_pixels", "median_depth", "width_depth_product"],
        "confidence_below_excluded": config["depth"]["low_confidence_below"],
        "feature_errors": {
            str(sample_id): reason for sample_id, reason in sorted(feature_errors.items())
        },
        "unusable_training_samples": len(feature_errors),
        "scenarios": results,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"Saved Model A predictions and CV metrics to {output_dir}; "
        f"{len(feature_errors)} training samples had unusable mask/depth features."
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    run_model_a(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
