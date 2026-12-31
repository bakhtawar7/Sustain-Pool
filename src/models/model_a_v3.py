"""Fully automatic Model A ratio-median CV using masks_v3."""

import argparse
import csv
import json

import cv2
import numpy as np
from PIL import Image
import yaml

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
    with resolve_path(config, "split_file").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    training = {int(row["sample_id"]): row for row in rows if row["split"] == "train"}
    test_ids = {int(row["sample_id"]) for row in rows if row["split"] == "test"}
    if len(training) != 293 or len(test_ids) != 85:
        raise ValueError("Unexpected split counts.")
    return training


def trunk_width_measurement(mask):
    """Return the median mid-trunk width and representative row."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return None, None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    top = int(stats[largest, cv2.CC_STAT_TOP])
    height = int(stats[largest, cv2.CC_STAT_HEIGHT])
    component = labels == largest
    start = top + int(np.ceil(height * 0.25))
    stop = top + int(np.floor(height * 0.75))
    widths = []
    rows = []
    for y_value in range(start, stop + 1):
        xs = np.flatnonzero(component[y_value])
        if xs.size:
            widths.append(float(xs.max() - xs.min() + 1))
            rows.append(y_value)
    if not widths:
        return None, None
    median_width = float(np.median(widths))
    representative = int(np.argmin(np.abs(np.asarray(widths) - median_width)))
    return median_width, rows[representative]


def extract_v3_features(
    mask,
    depth,
    confidence,
    cutoff,
    reference_width=480,
):
    """Extract v3 features, normalizing image width to the training resolution."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or depth.shape != confidence.shape:
        raise ValueError("Mask must be 2D and depth/confidence maps must align.")
    measured_width, measurement_row = trunk_width_measurement(mask)
    if measured_width is None:
        return None

    small_mask = np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (depth.shape[1], depth.shape[0]),
            Image.Resampling.NEAREST,
        )
    ) > 0
    valid = small_mask & (confidence >= cutoff) & (depth > 0)
    if not valid.any():
        return None

    median_depth = float(np.median(depth[valid]))
    width_pixels = measured_width * reference_width / mask.shape[1]
    product = float(width_pixels * median_depth)
    if not np.isfinite(product) or product <= 0:
        return None
    return {
        "width_pixels": float(width_pixels),
        "measured_width_pixels": float(measured_width),
        "measurement_row_pixels": int(measurement_row),
        "median_depth": median_depth,
        "width_depth_product": product,
        "area_fraction": float(mask.sum()) / float(mask.size),
    }


def predict_ratio_median(features, ratio):
    """Predict DBH with the Model A v3 median-ratio rule."""
    if features is None:
        raise ValueError("Cannot predict from unusable v3 features.")
    prediction = float(ratio) * float(features["width_depth_product"])
    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("The v3 ratio model produced a non-positive estimate.")
    return prediction


def _v3_features(config, training_ids):
    masks_dir = resolve_path(config, "processed_dir") / "masks_v3"
    ds = config["dataset"]
    cutoff = config["depth"]["low_confidence_below"]
    features = {}
    for sample_id in sorted(training_ids):
        mask_path = masks_dir / f"{sample_id}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing v3 mask: {mask_path}")
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        _, depth_path = sample_paths(config, sample_id)
        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        extracted = extract_v3_features(
            mask,
            depth,
            confidence,
            cutoff,
            reference_width=ds["expected_image_width"],
        )
        if extracted is None:
            features[sample_id] = None
            continue
        features[sample_id] = extracted
    return features


def _band(dbh):
    if dbh < 20:
        return "<20"
    if dbh < 50:
        return "20-<50"
    if dbh <= 100:
        return "50-100"
    return ">100"


def _metrics(ids, predictions, records):
    if not ids:
        return None

    truth = [records[sample_id]["dbh"] for sample_id in ids]
    pred = [predictions[sample_id] for sample_id in ids]
    result = {
        "overall": calculate_metrics(truth, pred),
        "by_site": {},
        "by_dbh_band": {},
    }
    for site in sorted({records[sample_id]["site"] for sample_id in ids}):
        site_ids = [
            sample_id for sample_id in ids
            if records[sample_id]["site"] == site
        ]
        result["by_site"][site] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in site_ids],
            [predictions[sample_id] for sample_id in site_ids],
        ) if site_ids else None
    for band in ("<20", "20-<50", "50-100", ">100"):
        band_ids = [
            sample_id for sample_id in ids
            if _band(records[sample_id]["dbh"]) == band
        ]
        result["by_dbh_band"][band] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in band_ids],
            [predictions[sample_id] for sample_id in band_ids],
        ) if band_ids else None
    return result


def run(config=None):
    config = config or load_config()
    ds = config["dataset"]
    split = _training_split(config)
    training_ids = set(split)
    records = {
        record["sample_id"]: record
        for record in read_label_records(config, sample_ids=training_ids)
    }
    if set(records) != training_ids:
        raise ValueError("Training split IDs do not match labels.")
    features = _v3_features(config, training_ids)
    usable_ids = sorted(
        sample_id for sample_id in training_ids
        if features[sample_id] is not None
    )
    if len(usable_ids) != len(training_ids):
        missing = sorted(training_ids - set(usable_ids))
        raise ValueError(
            f"V3 features are unusable for {len(missing)} training samples: {missing}"
        )

    summary_path = resolve_project_path(
        "experiments/day2_mask_v3/masks_v3_counts.json"
    )
    if not summary_path.is_file():
        raise FileNotFoundError("Run masks_v3 generation before Model A v3.")
    v3_counts = json.loads(summary_path.read_text(encoding="utf-8"))
    unreliable_ids = set(v3_counts["unreliable_ids"])
    if not unreliable_ids.issubset(training_ids):
        raise ValueError("Unreliable mask IDs are outside training split.")

    output_dir = resolve_project_path("experiments/day2_mask_v3")
    scenarios = {}
    all_training_cv_predictions = None
    for scenario, excluded in (
        ("with_sample_345", set()),
        ("without_sample_345", {345}),
    ):
        selected_ids = sorted(set(usable_ids) - excluded)
        predictions = {}
        for heldout_fold in sorted({
            int(split[sample_id]["fold"]) for sample_id in selected_ids
        }):
            train_ids = [
                sample_id for sample_id in selected_ids
                if int(split[sample_id]["fold"]) != heldout_fold
            ]
            val_ids = [
                sample_id for sample_id in selected_ids
                if int(split[sample_id]["fold"]) == heldout_fold
            ]
            ratios = [
                records[sample_id]["dbh"]
                / features[sample_id]["width_depth_product"]
                for sample_id in train_ids
            ]
            ratio = float(np.median(ratios))
            for sample_id in val_ids:
                predictions[sample_id] = predict_ratio_median(
                    features[sample_id], ratio
                )
        if set(predictions) != set(selected_ids):
            raise ValueError("Incomplete masks_v3 CV predictions.")
        if scenario == "with_sample_345":
            all_training_cv_predictions = predictions.copy()

        reliable_ids = [
            sample_id for sample_id in selected_ids
            if sample_id not in unreliable_ids
        ]
        unreliable_selected = [
            sample_id for sample_id in selected_ids
            if sample_id in unreliable_ids
        ]
        scenarios[scenario] = {
            "n": len(selected_ids),
            "unreliable_count": len(unreliable_selected),
            "unreliable_share": len(unreliable_selected) / len(selected_ids),
            "overall": _metrics(selected_ids, predictions, records),
            "reliable": _metrics(reliable_ids, predictions, records),
            "unreliable": _metrics(unreliable_selected, predictions, records),
        }

        rows = []
        for sample_id in selected_ids:
            rows.append({
                "sample_id": sample_id,
                "site": records[sample_id]["site"],
                "fold": split[sample_id]["fold"],
                "true_dbh_cm": records[sample_id]["dbh"],
                "prediction_dbh_cm": predictions[sample_id],
                "unreliable": sample_id in unreliable_ids,
                "v3_width_pixels": features[sample_id]["width_pixels"],
                "v3_median_depth": features[sample_id]["median_depth"],
                "v3_width_depth_product": features[sample_id]["width_depth_product"],
            })
        with (output_dir / f"model_a_v3_predictions_{scenario}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    (output_dir / "model_a_v3_metrics.json").write_text(
        json.dumps(scenarios, indent=2),
        encoding="utf-8",
    )

    deployment_ratios = [
        records[sample_id]["dbh"]
        / features[sample_id]["width_depth_product"]
        for sample_id in usable_ids
    ]
    deployment_ratio = float(np.median(deployment_ratios))
    (output_dir / "model_a_v3_inference.json").write_text(
        json.dumps({
            "model": "Model A v3 ratio median",
            "mask_version": "masks_v3",
            "training_samples": len(usable_ids),
            "reference_image_width_px": ds["expected_image_width"],
            "ratio_median": deployment_ratio,
        }, indent=2),
        encoding="utf-8",
    )

    if all_training_cv_predictions is None:
        raise RuntimeError("Model A v3 did not produce full training CV predictions.")
    relative_errors = [
        abs(
            all_training_cv_predictions[sample_id]
            - records[sample_id]["dbh"]
        ) / abs(records[sample_id]["dbh"])
        for sample_id in sorted(all_training_cv_predictions)
    ]
    p50, p80 = np.quantile(relative_errors, [0.50, 0.80])
    error_ranges = {
        "model": "Model A v3 ratio median",
        "mask_version": "masks_v3",
        "evaluation": "leave_one_site_out_cross_validation",
        "training_sites_only": True,
        "relative_absolute_error": {
            "p50": float(p50),
            "p80": float(p80),
        },
    }
    error_ranges_path = resolve_project_path("configs/error_ranges.yaml")
    with error_ranges_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(error_ranges, stream, sort_keys=False)

    print(
        f"Saved masks_v3 ratio-median CV metrics to {output_dir}; "
        f"{len(usable_ids)} usable masks."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
