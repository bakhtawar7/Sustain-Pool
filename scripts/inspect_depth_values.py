"""Summarize depth and confidence values from training sites only."""

import argparse
import csv
import json

import numpy as np

from src.data.depth import load_depth_file
from src.data.greenlens import load_config, resolve_path, sample_paths


def inspect_training_depth(config=None):
    config = config or load_config()
    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        sample_ids = [
            int(row["sample_id"])
            for row in csv.DictReader(stream)
            if row["split"] == "train"
        ]
    if not sample_ids:
        raise ValueError("No training IDs are available in the site split.")

    depths = []
    confidences = []
    dataset = config["dataset"]
    for sample_id in sample_ids:
        _, depth_path = sample_paths(config, sample_id)
        depth, confidence = load_depth_file(
            depth_path,
            width=dataset["depth_width"],
            height=dataset["depth_height"],
        )
        depths.append(depth.reshape(-1))
        confidences.append(confidence.reshape(-1))

    all_depth = np.concatenate(depths)
    all_confidence = np.concatenate(confidences)
    threshold = config["depth"]["low_confidence_below"]
    result = {
        "training_samples": len(sample_ids),
        "depth_entries": int(all_depth.size),
        "depth_unit": config["depth"]["physical_unit"],
        "depth_min": float(all_depth.min()),
        "depth_max": float(all_depth.max()),
        "depth_percentiles_1_5_50_95_99": [
            float(value) for value in np.percentile(all_depth, [1, 5, 50, 95, 99])
        ],
        "zero_depth_entries": int(np.count_nonzero(all_depth == 0)),
        "nonpositive_depth_entries": int(np.count_nonzero(all_depth <= 0)),
        "confidence_min": float(all_confidence.min()),
        "confidence_max": float(all_confidence.max()),
        "confidence_percentiles_1_5_50_95_99": [
            float(value)
            for value in np.percentile(all_confidence, [1, 5, 50, 95, 99])
        ],
        "confidence_levels": [
            {"value": float(value), "count": int(count)}
            for value, count in zip(*np.unique(all_confidence, return_counts=True))
        ],
        "low_confidence_threshold": threshold,
        "entries_below_low_confidence_threshold": int(
            np.count_nonzero(all_confidence < threshold)
        ),
        "test_set_evaluated": False,
    }
    output = resolve_path(config, "depth_report")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"Training-only depth inspection: depth {result['depth_min']} to "
        f"{result['depth_max']} ({result['depth_unit']}); confidence "
        f"{result['confidence_min']} to {result['confidence_max']}; "
        f"{result['zero_depth_entries']} zero-depth entries; "
        f"{result['entries_below_low_confidence_threshold']} below "
        f"{threshold}. Saved {output}"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    inspect_training_depth(load_config(args.config))


if __name__ == "__main__":
    main()
