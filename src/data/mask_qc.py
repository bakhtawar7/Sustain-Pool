"""Label-free quality checks for a mask."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    resolve_path,
    resolve_project_path,
    sample_paths,
)


def load_mask_qc_config():
    path = resolve_project_path("configs/mask_qc.yaml")
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def qc_features(mask, depth=None, confidence=None, cutoff=0.5):
    """Return label-free dimensions and depth consistency features."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D array.")
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    components = max(0, count - 1)
    if components:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        component_width = int(stats[largest, cv2.CC_STAT_WIDTH])
        component_height = int(stats[largest, cv2.CC_STAT_HEIGHT])
    else:
        component_width = 0
        component_height = 0

    depth_cv = None
    if (
        depth is not None
        and confidence is not None
        and depth.shape == mask.shape
        and confidence.shape == mask.shape
    ):
        valid = mask & (confidence >= cutoff) & (depth > 0)
        values = depth[valid]
        if values.size and float(np.mean(values)) != 0:
            depth_cv = float(np.std(values) / np.mean(values))
        else:
            depth_cv = float("inf")

    return {
        "height_fraction": component_height / height,
        "area_fraction": float(mask.sum()) / mask.size,
        "width_fraction": component_width / width,
        "depth_cv": depth_cv,
        "components": components,
    }


def mask_passes_qc(features, thresholds):
    failed = []
    for name in ("height_fraction", "width_fraction", "area_fraction"):
        limits = thresholds[name]
        value = features[name]
        if value < limits["min"]:
            failed.append(f"{name}_below_min")
        if value > limits["max"]:
            failed.append(f"{name}_above_max")
    if features["depth_cv"] is None or features["depth_cv"] > thresholds["depth_cv"]["max"]:
        failed.append("depth_cv_above_max")
    if features["components"] > thresholds["components"]["max"]:
        failed.append("components_above_max")
    return not failed, failed


def evaluate_training_v2(config=None):
    config = config or load_config()
    thresholds = load_mask_qc_config()
    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        ids = {
            int(row["sample_id"])
            for row in csv.DictReader(stream)
            if row["split"] == "train"
        }
    ds = config["dataset"]
    masks_dir = resolve_path(config, "processed_dir") / "masks_v2"
    rows = []
    for sample_id in sorted(ids):
        with Image.open(masks_dir / f"{sample_id}.png") as source:
            mask_480 = np.asarray(source.convert("L")) > 0
        small_mask = np.asarray(
            Image.fromarray(mask_480.astype(np.uint8) * 255).resize(
                (ds["depth_width"], ds["depth_height"]),
                Image.Resampling.NEAREST,
            )
        ) > 0
        _, depth_path = sample_paths(config, sample_id)
        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        features = qc_features(
            mask_480,
            depth,
            confidence,
            config["depth"]["low_confidence_below"],
        )
        features["depth_cv"] = float(
            np.std(depth[small_mask & (confidence >= 0.5) & (depth > 0)])
            / np.mean(depth[small_mask & (confidence >= 0.5) & (depth > 0)])
        ) if np.any(small_mask & (confidence >= 0.5) & (depth > 0)) else float("inf")
        passed, failed = mask_passes_qc(features, thresholds)
        rows.append({
            "sample_id": sample_id,
            "passes_qc": passed,
            "failed_rules": ";".join(failed),
            **features,
        })

    output_dir = resolve_project_path("experiments/day2_mask_v3")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "v2_qc_features.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "v2_qc_counts.json").write_text(
        json.dumps({
            "training_masks": len(rows),
            "passes_qc": sum(row["passes_qc"] for row in rows),
            "fails_qc": sum(not row["passes_qc"] for row in rows),
            "failed_ids": [
                row["sample_id"] for row in rows if not row["passes_qc"]
            ],
        }, indent=2),
        encoding="utf-8",
    )
    return rows
