"""Train and compare Model A variants using repaired v2 masks."""

import argparse
import csv
import json
import random

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.evaluate import calculate_metrics


def _read_split(config):
    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    training = {int(row["sample_id"]): row for row in rows if row["split"] == "train"}
    test_ids = {int(row["sample_id"]) for row in rows if row["split"] == "test"}
    if len(training) != 293 or len(test_ids) != 85:
        raise ValueError("Unexpected split counts.")
    return training


def _largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == largest
    top = int(stats[largest, cv2.CC_STAT_TOP])
    height = int(stats[largest, cv2.CC_STAT_HEIGHT])
    left = int(stats[largest, cv2.CC_STAT_LEFT])
    width = int(stats[largest, cv2.CC_STAT_WIDTH])
    return component, top, height, left, width


def _trunk_width(mask):
    largest = _largest_component(mask)
    if largest is None:
        return None
    component, top, height, _, _ = largest
    bottom = top + height - 1
    start = top + int(np.ceil(height * 0.25))
    stop = top + int(np.floor(height * 0.75))
    widths = []
    for y_value in range(start, stop + 1):
        xs = np.flatnonzero(component[y_value])
        if xs.size:
            widths.append(float(xs.max() - xs.min() + 1))
    return float(np.median(widths)) if widths else None


def _v2_features(config, training_ids):
    features = {}
    root = resolve_path(config, "dataset_root")
    masks_dir = resolve_path(config, "processed_dir") / "masks_v2"
    ds = config["dataset"]
    cutoff = config["depth"]["low_confidence_below"]
    for sample_id in sorted(training_ids):
        mask_path = masks_dir / f"{sample_id}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing v2 mask: {mask_path}")
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        largest = _largest_component(mask)
        if largest is None:
            features[sample_id] = None
            continue
        component, _, mask_height, _, mask_bbox_width = largest
        width = _trunk_width(mask)
        _, depth_path = sample_paths(config, sample_id)
        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        small_mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (ds["depth_width"], ds["depth_height"]),
                Image.Resampling.NEAREST,
            )
        ) > 0
        valid = small_mask & (confidence >= cutoff) & (depth > 0)
        if width is None or not valid.any():
            features[sample_id] = None
            continue
        median_depth = float(np.median(depth[valid]))
        product = width * median_depth
        if not np.isfinite(product) or product <= 0:
            features[sample_id] = None
            continue
        features[sample_id] = {
            "width_pixels": float(width),
            "median_depth": median_depth,
            "width_depth_product": float(product),
            "mask_height_pixels": float(mask_height),
            "area_fraction": float(mask.sum()) / float(mask.size),
            "mask_bbox_width_pixels": float(mask_bbox_width),
        }
    return features


def _no_intercept_fit(ids, records, features):
    x = np.asarray([features[sample_id]["width_depth_product"] for sample_id in ids])
    y = np.asarray([records[sample_id]["dbh"] for sample_id in ids])
    k = float(np.dot(x, y) / np.dot(x, x))
    residual = y - k * x
    r2 = float(1 - np.dot(residual, residual) /
               np.dot(y - y.mean(), y - y.mean()))
    return k, r2, len(ids)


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
    overall = calculate_metrics(truth, pred)
    sites = {}
    for site in sorted({records[sample_id]["site"] for sample_id in ids}):
        site_ids = [sample_id for sample_id in ids if records[sample_id]["site"] == site]
        sites[site] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in site_ids],
            [predictions[sample_id] for sample_id in site_ids],
        )
    bands = {}
    for name in ("<20", "20-<50", "50-100", ">100"):
        band_ids = [sample_id for sample_id in ids if _band(records[sample_id]["dbh"]) == name]
        bands[name] = calculate_metrics(
            [records[sample_id]["dbh"] for sample_id in band_ids],
            [predictions[sample_id] for sample_id in band_ids],
        ) if band_ids else None
    return {"overall": overall, "by_site": sites, "by_dbh_band": bands}


def _read_v1_predictions(config, scenario):
    path = resolve_project_path("experiments/day2_modelA") / f"predictions_{scenario}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        int(row["sample_id"]): float(row["boosting_prediction"])
        for row in rows
        if row.get("boosting_prediction")
    }


def _read_baseline(scenario):
    path = resolve_project_path("experiments/day2_baseline") / f"predictions_{scenario}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        int(row["sample_id"]): float(row["prediction_dbh_cm"])
        for row in rows
        if row.get("prediction_dbh_cm")
    }


def _write_site_depth_check(config, usable_ids, records, features):
    rng = random.Random(config["split"]["seed"])
    selected = {}
    for site in ("Qingcheng Mountain", "Lumphini Park"):
        candidates = [
            sample_id for sample_id in usable_ids
            if records[sample_id]["site"] == site
        ]
        selected[site] = rng.sample(candidates, k=10)

    ds = config["dataset"]
    cutoff = config["depth"]["low_confidence_below"]
    masks_dir = resolve_path(config, "processed_dir") / "masks_v2"
    rows = []
    for site, sample_ids in selected.items():
        for sample_id in sample_ids:
            _, depth_path = sample_paths(config, sample_id)
            depth, confidence = load_depth_file(
                depth_path,
                width=ds["depth_width"],
                height=ds["depth_height"],
            )
            mask = np.asarray(
                Image.open(masks_dir / f"{sample_id}.png").convert("L")
            ) > 0
            finite_depth = depth[np.isfinite(depth)]
            confidence_values = confidence[np.isfinite(confidence)]
            rows.append({
                "site": site,
                "sample_id": sample_id,
                "depth_min": float(np.min(finite_depth)),
                "depth_median": float(np.median(finite_depth)),
                "depth_max": float(np.max(finite_depth)),
                "confidence_p25": float(np.percentile(confidence_values, 25)),
                "confidence_median": float(np.median(confidence_values)),
                "confidence_p75": float(np.percentile(confidence_values, 75)),
                "confidence_fraction_below_0.5": float(np.mean(confidence_values < cutoff)),
                "v2_mask_width_pixels": features[sample_id]["width_pixels"],
                "v2_trunk_area_fraction": features[sample_id]["area_fraction"],
            })

    output_dir = resolve_project_path("experiments/day2_fix")
    with (output_dir / "qingcheng_lumphini_depth_check.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run(config=None):
    config = config or load_config()
    split = _read_split(config)
    training_ids = set(split)
    records_list = read_label_records(config, sample_ids=training_ids)
    records = {row["sample_id"]: row for row in records_list}
    if set(records) != training_ids:
        raise ValueError("Training split IDs do not match training labels.")
    features = _v2_features(config, training_ids)
    usable_ids = sorted(
        sample_id for sample_id in training_ids if features[sample_id] is not None
    )
    if len(usable_ids) != len(training_ids):
        raise ValueError(
            f"Only {len(usable_ids)} of {len(training_ids)} v2 masks have usable features."
        )

    output_dir = resolve_project_path("experiments/day2_fix")
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_rows = []
    for sample_id in usable_ids:
        row = {
            "sample_id": sample_id,
            "site": records[sample_id]["site"],
            "true_dbh_cm": records[sample_id]["dbh"],
            "fold": split[sample_id]["fold"],
            **features[sample_id],
        }
        feature_rows.append(row)
    with (output_dir / "mask_v2_features.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(feature_rows[0]))
        writer.writeheader()
        writer.writerows(feature_rows)

    _write_site_depth_check(config, usable_ids, records, features)

    no_intercept = {}
    scenarios = {}
    for scenario, excluded in (
        ("with_sample_345", set()),
        ("without_sample_345", {345}),
    ):
        selected_ids = sorted(set(usable_ids) - excluded)
        site_fits = {}
        for site in sorted({records[sample_id]["site"] for sample_id in selected_ids}):
            site_ids = [
                sample_id for sample_id in selected_ids
                if records[sample_id]["site"] == site
            ]
            k, r2, n = _no_intercept_fit(site_ids, records, features)
            site_fits[site] = {"k": k, "centered_r2": r2, "n": n}
        no_intercept[scenario] = site_fits

        predictions = {
            "mean_baseline": {},
            "v1_gradient_boosting": _read_v1_predictions(config, scenario),
            "ratio_median": {},
            "ratio_ridge": {},
            "ratio_gradient_boosting": {},
            "log_linear_ridge": {},
        }
        for fold in sorted({int(split[sample_id]["fold"]) for sample_id in selected_ids}):
            train_ids = [
                sample_id for sample_id in selected_ids
                if int(split[sample_id]["fold"]) != fold
            ]
            val_ids = [
                sample_id for sample_id in selected_ids
                if int(split[sample_id]["fold"]) == fold
            ]
            baseline_mean = float(np.mean([
                records[sample_id]["dbh"] for sample_id in train_ids
            ]))
            for sample_id in val_ids:
                predictions["mean_baseline"][sample_id] = baseline_mean

            ratios = np.asarray([
                records[sample_id]["dbh"] / features[sample_id]["width_depth_product"]
                for sample_id in train_ids
            ])
            median_ratio = float(np.median(ratios))
            for sample_id in val_ids:
                predictions["ratio_median"][sample_id] = (
                    median_ratio * features[sample_id]["width_depth_product"]
                )

            def ratio_features(ids):
                return np.asarray([
                    [
                        features[sample_id]["width_pixels"],
                        features[sample_id]["median_depth"],
                        features[sample_id]["mask_height_pixels"],
                        features[sample_id]["area_fraction"],
                    ]
                    for sample_id in ids
                ])

            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            ridge.fit(ratio_features(train_ids), ratios)
            for sample_id, ratio in zip(val_ids, ridge.predict(ratio_features(val_ids))):
                predictions["ratio_ridge"][sample_id] = (
                    float(ratio) * features[sample_id]["width_depth_product"]
                )

            ratio_gb = GradientBoostingRegressor(random_state=config["split"]["seed"])
            ratio_gb.fit(ratio_features(train_ids), ratios)
            for sample_id, ratio in zip(val_ids, ratio_gb.predict(ratio_features(val_ids))):
                predictions["ratio_gradient_boosting"][sample_id] = (
                    float(ratio) * features[sample_id]["width_depth_product"]
                )

            log_ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            log_ridge.fit(
                np.log(np.asarray([
                    features[sample_id]["width_depth_product"] for sample_id in train_ids
                ])).reshape(-1, 1),
                np.log(np.asarray([
                    records[sample_id]["dbh"] for sample_id in train_ids
                ])),
            )
            for sample_id, log_prediction in zip(
                val_ids,
                log_ridge.predict(
                    np.log(np.asarray([
                        features[sample_id]["width_depth_product"] for sample_id in val_ids
                    ])).reshape(-1, 1)
                ),
            ):
                predictions["log_linear_ridge"][sample_id] = float(np.exp(log_prediction))

        common_ids = sorted(set.intersection(
            *(set(model_predictions) for model_predictions in predictions.values())
        ))
        common_ids = [sample_id for sample_id in common_ids if sample_id in selected_ids]
        if not common_ids:
            raise ValueError(f"No common v1/v2 predictions for {scenario}.")
        model_metrics = {
            name: _metrics(common_ids, model_predictions, records)
            for name, model_predictions in predictions.items()
            if set(model_predictions) >= set(common_ids)
        }

        prediction_rows = []
        for sample_id in common_ids:
            row = {
                "sample_id": sample_id,
                "site": records[sample_id]["site"],
                "fold": split[sample_id]["fold"],
                "true_dbh_cm": records[sample_id]["dbh"],
            }
            for name, model_predictions in predictions.items():
                row[name] = model_predictions[sample_id]
            row["v2_width_pixels"] = features[sample_id]["width_pixels"]
            row["v2_median_depth"] = features[sample_id]["median_depth"]
            row["v2_width_depth_product"] = features[sample_id]["width_depth_product"]
            prediction_rows.append(row)
        with (output_dir / f"predictions_{scenario}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]))
            writer.writeheader()
            writer.writerows(prediction_rows)
        scenarios[scenario] = {
            "n": len(common_ids),
            "models": model_metrics,
        }

    (output_dir / "no_intercept_fits.json").write_text(
        json.dumps(no_intercept, indent=2), encoding="utf-8"
    )
    (output_dir / "model_a_v2_metrics.json").write_text(
        json.dumps(scenarios, indent=2), encoding="utf-8"
    )
    print(
        f"Saved v2 Model A CV outputs to {output_dir}; "
        f"{len(usable_ids)} training masks had usable features."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
