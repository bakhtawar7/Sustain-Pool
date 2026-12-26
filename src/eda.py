"""Training-site exploratory plots for the GreenLens dataset."""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data.greenlens import load_config, read_label_records, resolve_path, sample_paths
from src.data.depth import load_depth_file


def _depth_map(path, width, height):
    depth, _ = load_depth_file(path, width=width, height=height)
    return depth


def run_eda(config=None):
    config = config or load_config()
    records = read_label_records(config)
    if not records:
        raise ValueError("No non-holdout samples are available for EDA.")
    figures_dir = resolve_path(config, "figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)
    dbh = [record["dbh"] for record in records if record["dbh"] is not None]

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(dbh, bins=25, color="forestgreen", edgecolor="white")
    axis.set(title="Training-site DBH distribution", xlabel="DBH (cm)", ylabel="Samples")
    fig.tight_layout()
    fig.savefig(figures_dir / "dbh_distribution.png", dpi=150)
    plt.close(fig)

    condition_fields = config["columns"]["conditions"]
    fig, axes = plt.subplots(
        len(condition_fields), 1, figsize=(10, 2.6 * len(condition_fields))
    )
    for axis, field in zip(axes, condition_fields):
        counts = Counter(str(record[field]) for record in records if record.get(field) is not None)
        categories = sorted(counts)
        axis.bar(categories, [counts[value] for value in categories], color="steelblue")
        axis.set(title=field, ylabel="Samples")
        axis.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(figures_dir / "condition_counts.png", dpi=150)
    plt.close(fig)

    examples_by_site = {}
    for record in sorted(records, key=lambda row: row["sample_id"]):
        examples_by_site.setdefault(record["site"], record)
    examples = list(examples_by_site.values())[:4]
    fig, axes = plt.subplots(len(examples), 2, figsize=(10, 3.5 * len(examples)))
    if len(examples) == 1:
        axes = np.asarray([axes])
    for axis_row, record in zip(axes, examples):
        image_path, depth_path = sample_paths(config, record["sample_id"])
        with Image.open(image_path) as image:
            axis_row[0].imshow(image.convert("RGB"))
        axis_row[0].set_title(
                f"ID {record['sample_id']} | {record['site']} | DBH {record['dbh']:g} cm"
        )
        axis_row[0].axis("off")
        axis_row[1].imshow(
            _depth_map(
                depth_path,
                config["dataset"]["depth_width"],
                config["dataset"]["depth_height"],
            ),
            cmap="viridis",
        )
        axis_row[1].set_title("Depth map")
        axis_row[1].axis("off")
    fig.tight_layout()
    fig.savefig(figures_dir / "sample_image_depth.png", dpi=150)
    plt.close(fig)

    summary = {
        "training_samples": len(records),
        "dbh_at_least_50_cm": sum(value >= 50 for value in dbh),
        "dbh_at_least_100_cm": sum(value >= 100 for value in dbh),
        "figures": [
            "dbh_distribution.png",
            "condition_counts.png",
            "sample_image_depth.png",
        ],
    }
    print(
        f"Training-only EDA: {summary['training_samples']} samples; "
        f"{summary['dbh_at_least_50_cm']} have DBH >=50 cm and "
        f"{summary['dbh_at_least_100_cm']} have DBH >=100 cm."
    )
    print(f"Saved figures to {figures_dir}")
    return summary
