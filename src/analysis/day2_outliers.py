"""Diagnose v2 geometry ratios without fitting or evaluating models."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
    sample_paths,
)


def _training_ids(config):
    with resolve_path(config, "split_file").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    ids = {int(row["sample_id"]) for row in rows if row["split"] == "train"}
    test_ids = {int(row["sample_id"]) for row in rows if row["split"] == "test"}
    if len(ids) != 293 or len(test_ids) != 85:
        raise ValueError("Unexpected training/holdout counts.")
    return ids


def _read_features():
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


def _read_flagged_masks():
    path = resolve_project_path("experiments/day2_fix/mask_v2_summary.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        int(row["sample_id"]): row["flagged"].lower() == "true"
        for row in rows
    }


def _depth_overlay(rgb, depth, confidence, cutoff):
    valid = (confidence >= cutoff) & (depth > 0)
    if not valid.any():
        return rgb
    low, high = np.percentile(depth[valid], [2, 98])
    if high <= low:
        high = low + 1e-6
    scaled = np.clip((depth - low) / (high - low), 0, 1)
    color_grid = (cm.viridis(scaled)[:, :, :3] * 255).astype(np.uint8)
    height, width = rgb.shape[:2]
    color = np.asarray(
        Image.fromarray(color_grid).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    )
    valid_resized = np.asarray(
        Image.fromarray(valid.astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST
        )
    ) > 0
    overlay = rgb.copy()
    overlay[valid_resized] = (
        0.52 * overlay[valid_resized] + 0.48 * color[valid_resized]
    ).astype(np.uint8)
    return overlay


def _write_contact_sheets(rows, output_dir, title):
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_width, panel_height = 300, 225
    for start in range(0, len(rows), 10):
        chunk = rows[start:start + 10]
        sheet = Image.new(
            "RGB",
            (3 * panel_width, len(chunk) * (panel_height + 32)),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(chunk):
            rgb = np.asarray(
                Image.open(record["image_path"]).convert("RGB")
            )
            mask = np.asarray(
                Image.open(record["mask_path"]).convert("L")
            ) > 0
            red = np.zeros_like(rgb)
            red[:, :, 0] = 255
            mask_overlay = rgb.copy()
            mask_overlay[mask] = (
                0.62 * mask_overlay[mask] + 0.38 * red[mask]
            ).astype(np.uint8)
            y0 = index * (panel_height + 32)
            for panel_index, panel in enumerate(
                (rgb, mask_overlay, record["depth_overlay"])
            ):
                panel_image = Image.fromarray(panel)
                panel_image.thumbnail((panel_width, panel_height))
                sheet.paste(panel_image, (panel_index * panel_width, y0))
            draw.text(
                (4, y0 + panel_height),
                (
                    f"Index {record['Index']} | r={record['r']:.4f} | "
                    f"true={record['true_dbh_cm']:.1f} cm | "
                    f"mask_flag={'yes' if record['earlier_mask_flagged'] else 'no'}"
                ),
                fill="black",
            )
        sheet.save(output_dir / f"{title}_{start // 10 + 1:02d}.png")


def run(config=None):
    config = config or load_config()
    training_ids = _training_ids(config)
    records = {
        record["sample_id"]: record
        for record in read_label_records(config, sample_ids=training_ids)
    }
    if set(records) != training_ids:
        raise ValueError("Training split IDs do not match labels.")

    features = _read_features()
    if set(features) != training_ids:
        raise ValueError("V2 feature IDs do not match training split.")
    mask_flags = _read_flagged_masks()
    if set(mask_flags) != training_ids:
        raise ValueError("Mask flag IDs do not match training split.")

    ds = config["dataset"]
    cutoff = config["depth"]["low_confidence_below"]
    masks_dir = resolve_path(config, "processed_dir") / "masks_v2"
    outliers = []
    low_confidence_fraction = {}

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
        fraction = (
            float(np.mean(in_mask < cutoff)) if in_mask.size else 1.0
        )
        low_confidence_fraction[sample_id] = fraction

        row = {
            "Index": sample_id,
            "Site": records[sample_id]["site"],
            "true_dbh_cm": records[sample_id]["dbh"],
            "mask_width_pixels": features[sample_id]["width"],
            "median_depth": features[sample_id]["depth"],
            "product": features[sample_id]["product"],
            "r": records[sample_id]["dbh"]
            / features[sample_id]["product"],
            "occlusion_level": records[sample_id]["Occlusion_level"],
            "low_confidence_fraction": fraction,
            "earlier_mask_flagged": mask_flags[sample_id],
        }
        outliers.append(row)

    pooled_ratios = np.asarray([row["r"] for row in outliers])
    pooled_median = float(np.median(pooled_ratios))
    site_summary = []
    too_small = []
    too_large = []

    for site in sorted({record["site"] for record in records.values()}):
        site_rows = [row for row in outliers if row["Site"] == site]
        ratios = np.asarray([row["r"] for row in site_rows])
        median_r = float(np.median(ratios))
        q1, q3 = np.percentile(ratios, [25, 75])

        small = [row for row in site_rows if row["r"] < 0.5 * median_r]
        large = [row for row in site_rows if row["r"] > 2.0 * median_r]
        too_small.extend(small)
        too_large.extend(large)

        for row in small + large:
            row["outlier_type"] = "too_small" if row in small else "too_large"

        small_not_flagged = sum(
            not row["earlier_mask_flagged"] for row in small
        )
        large_not_flagged = sum(
            not row["earlier_mask_flagged"] for row in large
        )
        site_summary.append({
            "site": site,
            "n": len(site_rows),
            "median_r": median_r,
            "q1_r": float(q1),
            "q3_r": float(q3),
            "iqr_r": float(q3 - q1),
            "r_too_small_count": len(small),
            "r_too_large_count": len(large),
            "outlier_count": len(small) + len(large),
            "outliers_not_caught_by_mask_flag":
                small_not_flagged + large_not_flagged,
            "too_small_not_caught": small_not_flagged,
            "too_large_not_caught": large_not_flagged,
            "pooled_median_difference":
                median_r - pooled_median,
            "pooled_median_relative_difference":
                (median_r - pooled_median) / pooled_median,
        })

    output_dir = resolve_project_path("experiments/day2_outliers")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "outlier_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "Index", "Site", "true_dbh_cm", "mask_width_pixels",
                "median_depth", "product", "r", "occlusion_level",
                "low_confidence_fraction", "earlier_mask_flagged",
                "outlier_type",
            ],
        )
        writer.writeheader()
        writer.writerows(sorted(
            too_small + too_large,
            key=lambda row: (row["Site"], row["Index"]),
        ))

    (output_dir / "outlier_site_summary.json").write_text(
        json.dumps({
            "pooled_median_r": pooled_median,
            "sites": site_summary,
        }, indent=2),
        encoding="utf-8",
    )

    figures_dir = resolve_project_path("reports/figures/day2_outliers")
    for group_name, group_rows in (
        ("r_too_small", too_small),
        ("r_too_large", too_large),
    ):
        sheets_rows = []
        for row in sorted(group_rows, key=lambda item: (item["Site"], item["Index"])):
            sample_id = row["Index"]
            image_path, depth_path = sample_paths(config, sample_id)
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            depth, confidence = load_depth_file(
                depth_path,
                width=ds["depth_width"],
                height=ds["depth_height"],
            )
            sheet_row = dict(row)
            sheet_row["image_path"] = image_path
            sheet_row["mask_path"] = masks_dir / f"{sample_id}.png"
            sheet_row["depth_overlay"] = _depth_overlay(
                rgb, depth, confidence, cutoff
            )
            sheets_rows.append(sheet_row)
        if sheets_rows:
            _write_contact_sheets(
                sheets_rows,
                figures_dir,
                group_name,
            )

    print(
        f"Found {len(too_small)} r-too-small and {len(too_large)} r-too-large "
        f"outliers across {len(training_ids)} training samples."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
