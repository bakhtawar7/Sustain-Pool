"""Generate automatic masks_v3 from three-point SAM prompts and box prompts."""

import argparse
import csv
import json
import random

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
from src.data.mask_inference import (
    candidate_qc_features,
    select_sam_mask,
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

    missing_ids = [
        sample_id for sample_id in ids
        if not (masks_v3_dir / f"{sample_id}.png").is_file()
    ]
    predictor = None
    if missing_ids:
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
        depth, confidence = load_depth_file(
            depth_path,
            width=ds["depth_width"],
            height=ds["depth_height"],
        )
        mask_path = masks_v3_dir / f"{sample_id}.png"
        if mask_path.is_file():
            mask_480 = np.asarray(Image.open(mask_path).convert("L")) > 0
            if mask_480.shape != image.shape[:2]:
                raise ValueError(f"Existing v3 mask has the wrong size: {mask_path}")
            features = candidate_qc_features(
                mask_480, depth, confidence, cutoff
            )
            passed, failed = mask_passes_qc(features, thresholds)
            selected = {
                "mask": mask_480,
                "score": None,
                "features": features,
                "passed": passed,
                "failed": failed,
                "unreliable": not passed,
            }
        else:
            if predictor is None:
                raise RuntimeError("SAM predictor was not initialized for a missing mask.")
            predictor.set_image(image)
            selected = select_sam_mask(
                predictor,
                image,
                depth,
                confidence,
                cutoff,
                thresholds,
            )
            mask_480 = selected["mask"]
            Image.fromarray(mask_480.astype(np.uint8) * 255).save(mask_path)
        unreliable = selected["unreliable"]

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
                "mask_path": mask_path,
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
