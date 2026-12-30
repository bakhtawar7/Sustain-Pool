"""Generate automatic masks_v3 from three-point SAM prompts and box prompts."""

import argparse
import csv
import json
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
from segment_anything import SamPredictor, sam_model_registry

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.data.mask_qc import load_mask_qc_config, mask_passes_qc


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


def _largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def _fill_holes(mask):
    temp = cv2.copyMakeBorder(
        mask.astype(np.uint8),
        1, 1, 1, 1,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    cv2.floodFill(temp, None, (0, 0), 1)
    filled = np.where(temp[1:-1, 1:-1] == 0, 1, mask.astype(np.uint8))
    return filled.astype(bool)


def _depth_cleanup(mask_480, depth, confidence, cutoff):
    grid_mask = np.asarray(
        Image.fromarray(mask_480.astype(np.uint8) * 255).resize(
            (160, 120), Image.Resampling.NEAREST
        )
    ) > 0
    valid = grid_mask & (confidence >= cutoff) & (depth > 0)
    if not valid.any():
        return np.zeros((360, 480), dtype=bool), {"median_depth": None}
    median_depth = float(np.median(depth[valid]))
    kept = (
        grid_mask
        & (confidence >= cutoff)
        & (depth > 0)
        & (depth >= 0.75 * median_depth)
        & (depth <= 1.25 * median_depth)
    )
    kept = _largest_component(kept)
    if kept.any():
        kept = _fill_holes(kept)
    mask_480 = np.asarray(
        Image.fromarray(kept.astype(np.uint8) * 255).resize(
            (480, 360), Image.Resampling.NEAREST
        )
    ) > 0
    return mask_480, {"median_depth": median_depth}


def _qc_features(mask_480, mask_160, depth, confidence, cutoff):
    height, width = mask_480.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_480.astype(np.uint8), connectivity=8
    )
    components = max(0, count - 1)
    if components:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        component_width = int(stats[largest, cv2.CC_STAT_WIDTH])
        component_height = int(stats[largest, cv2.CC_STAT_HEIGHT])
    else:
        component_width = 0
        component_height = 0
    valid = mask_160 & (confidence >= cutoff) & (depth > 0)
    values = depth[valid]
    depth_cv = (
        float(np.std(values) / np.mean(values))
        if values.size and float(np.mean(values)) != 0
        else float("inf")
    )
    return {
        "height_fraction": component_height / height,
        "area_fraction": float(mask_480.sum()) / mask_480.size,
        "width_fraction": component_width / width,
        "depth_cv": depth_cv,
        "components": components,
    }


def _depth_overlay(rgb, depth, confidence, cutoff):
    valid = (confidence >= cutoff) & (depth > 0)
    if not valid.any():
        return rgb
    low, high = np.percentile(depth[valid], [2, 98])
    if high <= low:
        high = low + 1e-6
    scaled = np.clip((depth - low) / (high - low), 0, 1)
    grid = (cm.viridis(scaled)[:, :, :3] * 255).astype(np.uint8)
    height, width = rgb.shape[:2]
    color = np.asarray(
        Image.fromarray(grid).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    )
    valid_image = np.asarray(
        Image.fromarray(valid.astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST
        )
    ) > 0
    overlay = rgb.copy()
    overlay[valid_image] = (
        0.52 * overlay[valid_image] + 0.48 * color[valid_image]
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
            overlay = rgb.copy()
            overlay[mask] = (
                0.62 * overlay[mask] + 0.38 * red[mask]
            ).astype(np.uint8)
            y0 = index * (panel_height + 32)
            for panel_index, panel in enumerate(
                (rgb, overlay, record["depth_overlay"])
            ):
                panel_image = Image.fromarray(panel)
                panel_image.thumbnail((panel_width, panel_height))
                sheet.paste(panel_image, (panel_index * panel_width, y0))
            draw.text(
                (4, y0 + panel_height),
                f"Index {record['sample_id']} - RGB | mask | depth",
                fill="black",
            )
        sheet.save(output_dir / f"{title}_{start // 10 + 1:02d}.png")


def run(config=None):
    config = config or load_config()
    checkpoint = resolve_project_path(config["masks"]["checkpoint"])
    expected_size = config["masks"]["checkpoint_size_bytes"]
    if not checkpoint.is_file() or checkpoint.stat().st_size != expected_size:
        actual = checkpoint.stat().st_size if checkpoint.is_file() else 0
        raise FileNotFoundError(
            f"SAM checkpoint missing or incomplete: {checkpoint} "
            f"(actual {actual}, expected {expected_size})."
        )

    ids = _training_ids(config)
    masks_v2_dir = resolve_path(config, "processed_dir") / "masks_v2"
    masks_v3_dir = resolve_path(config, "processed_dir") / "masks_v3"
    masks_v3_dir.mkdir(parents=True, exist_ok=True)

    ds = config["dataset"]
    cutoff = config["depth"]["low_confidence_below"]
    thresholds = load_mask_qc_config()

    model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device)
    model.eval()
    predictor = SamPredictor(model)

    summary_rows = []
    unreliable_rows = []
    reliable_ids = []
    for sample_id in sorted(ids):
        image_path, depth_path = sample_paths(config, sample_id)
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"))
        height, width = image.shape[:2]
        point_coords = np.asarray([
            [width * 0.50, height * 0.40],
            [width * 0.50, height * 0.50],
            [width * 0.50, height * 0.60],
        ], dtype=np.float32)
        point_labels = np.asarray([1, 1, 1], dtype=np.int32)
        box = np.asarray([
            width * 0.30,
            0,
            width * 0.70,
            height,
        ], dtype=np.float32)

        predictor.set_image(image)
        candidate_masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            multimask_output=True,
        )

        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        cleaned_candidates = []
        passing_candidates = []
        for candidate, score in zip(candidate_masks, scores):
            mask_480, details = _depth_cleanup(
                candidate.astype(bool),
                depth,
                confidence,
                cutoff,
            )
            mask_160 = np.asarray(
                Image.fromarray(mask_480.astype(np.uint8) * 255).resize(
                    (160, 120), Image.Resampling.NEAREST
                )
            ) > 0
            features = _qc_features(
                mask_480,
                mask_160,
                depth,
                confidence,
                cutoff,
            )
            passed, failed = mask_passes_qc(features, thresholds)
            cleaned_candidates.append({
                "mask": mask_480,
                "score": float(score),
                "features": features,
                "passed": passed,
                "failed": failed,
            })
            if passed:
                passing_candidates.append(cleaned_candidates[-1])

        if passing_candidates:
            selected = max(passing_candidates, key=lambda item: item["score"])
            unreliable = False
        else:
            selected = max(cleaned_candidates, key=lambda item: item["score"])
            unreliable = True

        mask_480 = selected["mask"]
        Image.fromarray(mask_480.astype(np.uint8) * 255).save(
            masks_v3_dir / f"{sample_id}.png"
        )
        v2_mask = np.asarray(
            Image.open(masks_v2_dir / f"{sample_id}.png").convert("L")
        ) > 0
        changed = not np.array_equal(mask_480, v2_mask)
        summary_rows.append({
            "sample_id": sample_id,
            "changed_from_v2": changed,
            "unreliable": unreliable,
            "sam_score": selected["score"],
            "passed_qc": selected["passed"],
            **selected["features"],
        })
        if unreliable:
            unreliable_rows.append({
                "sample_id": sample_id,
                "image_path": image_path,
                "mask_path": masks_v3_dir / f"{sample_id}.png",
                "depth_overlay": _depth_overlay(
                    image, depth, confidence, cutoff
                ),
            })

    output_dir = resolve_project_path("experiments/day2_mask_v3")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "masks_v3_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    (output_dir / "masks_v3_counts.json").write_text(
        json.dumps({
            "training_masks": len(summary_rows),
            "changed_from_v2": sum(row["changed_from_v2"] for row in summary_rows),
            "unreliable": sum(row["unreliable"] for row in summary_rows),
            "unreliable_ids": [
                row["sample_id"] for row in summary_rows if row["unreliable"]
            ],
        }, indent=2),
        encoding="utf-8",
    )

    random_ids = random.Random(config["split"]["seed"]).sample(
        [
            row["sample_id"] for row in summary_rows
            if not row["unreliable"]
        ],
        k=20,
    )
    random_set = set(random_ids)
    random_rows = []
    for sample_id in random_ids:
        image_path, depth_path = sample_paths(config, sample_id)
        image = np.asarray(Image.open(image_path).convert("RGB"))
        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        random_rows.append({
            "sample_id": sample_id,
            "image_path": image_path,
            "mask_path": masks_v3_dir / f"{sample_id}.png",
            "depth_overlay": _depth_overlay(
                image, depth, confidence, cutoff
            ),
        })

    figures_dir = resolve_project_path("reports/figures")
    _write_contact_sheets(
        unreliable_rows,
        figures_dir / "day2_mask_v3_unreliable",
        "unreliable",
    )
    _write_contact_sheets(
        random_rows,
        figures_dir / "day2_mask_v3_random20",
        "random20",
    )
    print(
        f"Created {len(summary_rows)} masks_v3; "
        f"{sum(row['changed_from_v2'] for row in summary_rows)} changed; "
        f"{sum(row['unreliable'] for row in summary_rows)} unreliable."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
