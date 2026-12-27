"""Repair existing training-only SAM masks on the 160x120 depth grid."""

import argparse
import csv
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    read_label_records,
    resolve_path,
    resolve_project_path,
    sample_paths,
)


def _training_ids(config):
    split_path = resolve_path(config, "split_file")
    with split_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = {
        int(row["sample_id"])
        for row in rows
        if row["split"] == "train"
    }
    if len(ids) != 293:
        raise ValueError(f"Expected 293 training samples, found {len(ids)}.")
    if any(int(row["sample_id"]) in ids and row["split"] == "test"
           for row in rows if row["split"] == "test"):
        raise ValueError("Training split overlaps the held-out test split.")
    return ids


def _largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def repair_mask(v1_mask, depth, confidence, low_confidence_below=0.5):
    """Apply depth filtering, largest-component cleanup, and hole filling."""
    grid_mask = np.asarray(
        Image.fromarray(v1_mask.astype(np.uint8) * 255).resize(
            (160, 120), Image.Resampling.NEAREST
        )
    ) > 0
    valid = grid_mask & (confidence >= low_confidence_below) & (depth > 0)
    if not valid.any():
        return np.zeros_like(grid_mask, dtype=bool), {"median_depth": None}

    median_depth = float(np.median(depth[valid]))
    kept = grid_mask & (confidence >= low_confidence_below) & (
        depth > 0
    ) & (depth >= 0.75 * median_depth) & (depth <= 1.25 * median_depth)
    kept = _largest_component(kept)
    if kept.any():
        inverse = (~kept).astype(np.uint8)
        kept = cv2.bitwise_not(cv2.bitwise_not(kept.astype(np.uint8))).astype(bool)
        _, inverse_labels = cv2.connectedComponents(inverse, connectivity=8)
        # cv2 floodFill fills the background exterior; remaining regions are holes.
        filled = kept.astype(np.uint8)
        flood = np.zeros((122, 162), dtype=np.uint8)
        cv2.copyMakeBorder(filled, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        temp = cv2.copyMakeBorder(filled, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cv2.floodFill(temp, None, (0, 0), 1)
        filled_holes = np.where(temp[1:-1, 1:-1] == 0, 1, filled)
        kept = filled_holes.astype(bool)
    return kept, {"median_depth": median_depth}


def _mask_features(mask):
    if not mask.any():
        return 0.0, 0, 0.0, 0.0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left = int(stats[largest, cv2.CC_STAT_LEFT])
    top = int(stats[largest, cv2.CC_STAT_TOP])
    width = int(stats[largest, cv2.CC_STAT_WIDTH])
    height = int(stats[largest, cv2.CC_STAT_HEIGHT])
    return float(width), height, float(mask.sum()) / mask.size, mask


def _depth_overlay(rgb, depth, confidence, cutoff):
    height, width = rgb.shape[:2]
    valid = (confidence >= cutoff) & (depth > 0)
    if valid.any():
        low, high = np.percentile(depth[valid], [2, 98])
        if high <= low:
            high = low + 1e-6
        scaled = np.clip((depth - low) / (high - low), 0, 1)
        color = (cm.viridis(scaled)[:, :, :3] * 255).astype(np.uint8)
        color = np.asarray(
            Image.fromarray(color).resize((width, height), Image.Resampling.BILINEAR)
        )
        depth_resized = np.asarray(
            Image.fromarray(depth.astype(np.float32)).resize(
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
    return rgb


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
            image_path = record["image_path"]
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            mask = record["mask"]
            mask_rgb = Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
            )
            red = np.zeros_like(rgb)
            red[:, :, 0] = 255
            alpha = np.asarray(mask_rgb) > 0
            overlay = rgb.copy()
            overlay[alpha] = (0.62 * overlay[alpha] + 0.38 * red[alpha]).astype(np.uint8)
            depth_overlay = record["depth_overlay"]
            panels = [rgb, overlay, depth_overlay]
            y0 = index * (panel_height + 32)
            for panel_index, panel in enumerate(panels):
                panel_image = Image.fromarray(panel)
                panel_image.thumbnail((panel_width, panel_height))
                x = panel_index * panel_width
                y = y0
                sheet.paste(panel_image, (x, y))
            draw.text(
                (4, y0 + panel_height),
                f"Index {record['sample_id']} - RGB | mask | depth - {record['reason']}",
                fill="black",
            )
        sheet.save(output_dir / f"{title}_{start // 10 + 1:02d}.png")


def run(config=None):
    config = config or load_config()
    ids = _training_ids(config)
    records = read_label_records(config, sample_ids=ids)
    if {row["sample_id"] for row in records} != ids:
        raise ValueError("Training split IDs and label IDs do not match.")

    masks_v1 = resolve_path(config, "processed_dir") / "masks"
    masks_v2 = resolve_path(config, "processed_dir") / "masks_v2"
    masks_v2.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    flagged_rows = []
    unflagged_ids = []

    for record in records:
        sample_id = record["sample_id"]
        image_path, depth_path = sample_paths(config, sample_id)
        v1_path = masks_v1 / f"{sample_id}.png"
        if not v1_path.is_file():
            raise FileNotFoundError(f"Missing v1 mask: {v1_path}")
        v1_mask = np.asarray(Image.open(v1_path).convert("L")) > 0
        depth, confidence = load_depth_file(
            depth_path,
            width=config["dataset"]["depth_width"],
            height=config["dataset"]["depth_height"],
        )
        v2_grid, details = repair_mask(
            v1_mask,
            depth,
            confidence,
            config["depth"]["low_confidence_below"],
        )
        v2_480 = np.asarray(
            Image.fromarray(v2_grid.astype(np.uint8) * 255).resize(
                (config["dataset"]["expected_image_width"],
                 config["dataset"]["expected_image_height"]),
                Image.Resampling.NEAREST,
            )
        ) > 0
        Image.fromarray(v2_480.astype(np.uint8) * 255).save(
            masks_v2 / f"{sample_id}.png"
        )
        changed = not np.array_equal(v1_mask, v2_480)
        width, height, area_fraction, component = _mask_features(v2_480)
        touches_left = bool(v2_480[:, 0].any())
        touches_right = bool(v2_480[:, -1].any())
        flagged = (touches_left and touches_right) or (
            width > 0.85 * config["dataset"]["expected_image_width"]
        )
        reason = []
        if touches_left and touches_right:
            reason.append("both-borders")
        if width > 0.85 * config["dataset"]["expected_image_width"]:
            reason.append("width>85pct")
        summary_rows.append({
            "sample_id": sample_id,
            "changed": changed,
            "flagged": flagged,
            "mask_width_pixels": width,
            "mask_height_pixels": height,
            "area_fraction": area_fraction,
            "median_depth": details["median_depth"],
            "reason": ";".join(reason) if reason else "none",
        })
        if flagged:
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            small_confidence = confidence
            flagged_record = {
                "sample_id": sample_id,
                "image_path": image_path,
                "mask": v2_480,
                "depth_overlay": _depth_overlay(
                    rgb, depth, small_confidence, config["depth"]["low_confidence_below"]
                ),
                "reason": ";".join(reason),
            }
            flagged_rows.append(flagged_record)
        else:
            unflagged_ids.append(sample_id)

    summary_path = resolve_project_path("experiments/day2_fix")
    summary_path.mkdir(parents=True, exist_ok=True)
    with (summary_path / "mask_v2_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    rng = random.Random(config["split"]["seed"])
    random_ids = rng.sample(unflagged_ids, k=min(20, len(unflagged_ids)))
    random_set = set(random_ids)
    records_by_id = {row["sample_id"]: row for row in records}
    random_rows = []
    for sample_id in random_ids:
        image_path, depth_path = sample_paths(config, sample_id)
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        v2_mask = np.asarray(
            Image.open(masks_v2 / f"{sample_id}.png").convert("L")
        ) > 0
        depth, confidence = load_depth_file(
            depth_path,
            width=config["dataset"]["depth_width"],
            height=config["dataset"]["depth_height"],
        )
        random_rows.append({
            "sample_id": sample_id,
            "image_path": image_path,
            "mask": v2_mask,
            "depth_overlay": _depth_overlay(
                rgb, depth, confidence, config["depth"]["low_confidence_below"]
            ),
            "reason": "random-unflagged",
        })

    figures = resolve_project_path("reports/figures")
    flagged_dir = figures / "day2_fix_masks_flagged"
    random_dir = figures / "day2_fix_masks_random20"
    _write_contact_sheets(flagged_rows, flagged_dir, "flagged")
    _write_contact_sheets(random_rows, random_dir, "random20")

    (summary_path / "mask_v2_counts.json").write_text(
        __import__("json").dumps({
            "training_masks": len(summary_rows),
            "changed": sum(row["changed"] for row in summary_rows),
            "flagged": sum(row["flagged"] for row in summary_rows),
            "random_unflagged": len(random_ids),
            "flagged_ids": [row["sample_id"] for row in summary_rows if row["flagged"]],
            "random_unflagged_ids": random_ids,
        }, indent=2),
        encoding="utf-8",
    )
    print(
        f"Created {len(summary_rows)} v2 training masks in {masks_v2}; "
        f"{sum(row['changed'] for row in summary_rows)} changed; "
        f"{sum(row['flagged'] for row in summary_rows)} flagged."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
