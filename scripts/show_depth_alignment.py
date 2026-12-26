"""Save five training-only RGB/depth alignment overlays."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    sample_paths,
)


def _select_examples(records):
    by_site = {}
    for record in sorted(records, key=lambda item: item["sample_id"]):
        by_site.setdefault(record["site"], record)
    examples = list(by_site.values())
    if not examples:
        raise ValueError("No training-site samples are available for the overlay.")
    extra = next(
        (
            record
            for record in sorted(records, key=lambda item: item["sample_id"])
            if record["site"] == examples[0]["site"]
            and record["sample_id"] != examples[0]["sample_id"]
        ),
        None,
    )
    if extra is None or len(examples) < 4:
        raise ValueError("At least five samples across four training sites are required.")
    return examples[:4] + [extra]


def save_depth_alignment(config=None):
    config = config or load_config()
    records = read_label_records(config)
    examples = _select_examples(records)
    image_width = config["dataset"]["expected_image_width"]
    image_height = config["dataset"]["expected_image_height"]
    depth_width = config["dataset"]["depth_width"]
    depth_height = config["dataset"]["depth_height"]
    scale_x = image_width / depth_width
    scale_y = image_height / depth_height
    if scale_x != 3 or scale_y != 3:
        raise ValueError(
            f"Expected a 3x grid scale, got {scale_x:g}x{scale_y:g}."
        )

    examples_with_arrays = []
    for record in examples:
        image_path, depth_path = sample_paths(config, record["sample_id"])
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"))
        if image.shape != (image_height, image_width, 3):
            raise ValueError(f"Unexpected RGB dimensions for {image_path}: {image.shape}")
        depth, _ = load_depth_file(depth_path, width=depth_width, height=depth_height)
        examples_with_arrays.append((record["sample_id"], image, depth))

    depth_min = min(float(depth.min()) for _, _, depth in examples_with_arrays)
    depth_max = max(float(depth.max()) for _, _, depth in examples_with_arrays)
    normalization = Normalize(vmin=depth_min, vmax=depth_max)
    figure, axes = plt.subplots(
        5, 2, figsize=(12, 16), constrained_layout=True
    )
    for axes_row, (sample_id, image, depth) in zip(axes, examples_with_arrays):
        axes_row[0].imshow(image)
        axes_row[0].set_title(f"RGB image | ID {sample_id}")
        axes_row[0].axis("off")

        axes_row[1].imshow(image)
        overlay = axes_row[1].imshow(
            depth,
            extent=(0, image_width, image_height, 0),
            interpolation="nearest",
            cmap="turbo",
            norm=normalization,
            alpha=0.55,
        )
        axes_row[1].set_title(f"Depth overlay | ID {sample_id} | 3x grid")
        axes_row[1].axis("off")

    figure.colorbar(
        ScalarMappable(norm=normalization, cmap=overlay.cmap),
        ax=axes[:, 1],
        label="Depth (raw; unit not documented)",
        fraction=0.025,
        pad=0.02,
    )
    figure.suptitle(
        "Training-site depth alignment: nearest-neighbor 3x overlay",
        y=0.995,
    )
    output = resolve_path(config, "figures_dir") / "depth_alignment_5.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(
        f"Saved five training-only depth overlays for sample IDs "
        f"{[sample_id for sample_id, _, _ in examples_with_arrays]} to {output}"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    save_depth_alignment(load_config(args.config))


if __name__ == "__main__":
    main()
