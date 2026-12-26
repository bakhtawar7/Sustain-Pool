"""Generate training-site trunk masks with a point-prompted SAM predictor."""

import argparse
import csv

import numpy as np
from PIL import Image, ImageDraw

from src.data.greenlens import (
    load_config,
    resolve_project_path,
    read_label_records,
    resolve_path,
    sample_paths,
)


def _prompt_path(config):
    return resolve_project_path(config["masks"]["prompt_overrides"])


def _training_ids(config):
    split_path = resolve_path(config, "split_file")
    if not split_path.is_file():
        raise FileNotFoundError(f"Run src.data.splits before making masks: {split_path}")
    with split_path.open(newline="", encoding="utf-8") as stream:
        return {
            int(row["sample_id"])
            for row in csv.DictReader(stream)
            if row["split"] == "train"
        }


def write_prompt_template(config):
    path = _prompt_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    center_x = (config["dataset"]["expected_image_width"] - 1) / 2
    center_y = (config["dataset"]["expected_image_height"] - 1) / 2
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "x", "y"])
        for sample_id in sorted(_training_ids(config)):
            writer.writerow([sample_id, center_x, center_y])
    print(f"Saved training-only prompt points to {path}; edit x/y to override per image.")
    return path


def read_prompt_overrides(config, allowed_ids):
    path = _prompt_path(config)
    if not path.is_file():
        return {}
    overrides = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sample_id = int(row["sample_id"])
            if sample_id not in allowed_ids:
                raise ValueError(
                    f"Prompt overrides may only reference training samples; "
                    f"sample {sample_id} is not in a training fold."
                )
            if sample_id in overrides:
                raise ValueError(f"Duplicate point prompt for sample {sample_id}.")
            if row.get("x", "").strip() == "" or row.get("y", "").strip() == "":
                continue
            overrides[sample_id] = (float(row["x"]), float(row["y"]))
    return overrides


def _write_contact_sheets(rows, masks_dir, figures_dir, per_sheet):
    figures_dir.mkdir(parents=True, exist_ok=True)
    columns = 4
    cell_width, cell_height = 240, 200
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start : start + per_sheet]
        sheet_number = start // per_sheet + 1
        row_count = (len(chunk) + columns - 1) // columns
        sheet = Image.new(
            "RGB", (columns * cell_width, row_count * cell_height), "white"
        )
        draw = ImageDraw.Draw(sheet)
        for offset, record in enumerate(chunk):
            image_path, _ = sample_paths(record["config"], record["sample_id"])
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            image.thumbnail((cell_width, cell_height - 24))
            mask = Image.open(masks_dir / f"{record['sample_id']}.png").convert("L")
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
            overlay = Image.new("RGB", image.size, (255, 40, 30))
            overlay.putalpha(mask.point(lambda value: 110 if value > 0 else 0))
            rgba = image.convert("RGBA")
            rgba.alpha_composite(overlay)
            cell = rgba.convert("RGB")
            x = (offset % columns) * cell_width
            y = (offset // columns) * cell_height
            sheet.paste(cell, (x, y))
            draw.text((x + 4, y + cell_height - 20), f"ID {record['sample_id']}", fill="black")
        sheet.save(figures_dir / f"mask_review_{sheet_number:02d}.png")


def generate_masks(config):
    checkpoint = resolve_project_path(config["masks"]["checkpoint"])
    expected_size = config["masks"]["checkpoint_size_bytes"]
    if not checkpoint.is_file() or checkpoint.stat().st_size != expected_size:
        actual_size = checkpoint.stat().st_size if checkpoint.is_file() else 0
        raise FileNotFoundError(
            f"SAM checkpoint is missing or incomplete: {checkpoint} "
            f"({actual_size} bytes; expected {expected_size}). No checkpoint is "
            "downloaded automatically."
        )
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as error:
        raise ImportError(
            "PyTorch and Segment Anything must be installed before generating masks."
        ) from error

    model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device)
    model.eval()
    predictor = SamPredictor(model)
    sample_ids = _training_ids(config)
    records = read_label_records(config, sample_ids=sample_ids)
    record_ids = {record["sample_id"] for record in records}
    if record_ids != sample_ids or len(records) != len(record_ids):
        raise ValueError("Training split and label rows do not match for mask generation.")
    overrides = read_prompt_overrides(config, sample_ids)
    masks_dir = resolve_path(config, "processed_dir") / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    review_rows = []
    for record in records:
        image_path, _ = sample_paths(config, record["sample_id"])
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"))
        height, width = image.shape[:2]
        point = overrides.get(
            record["sample_id"], ((width - 1) / 2, (height - 1) / 2)
        )
        x, y = point
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError(
                f"Prompt point {(x, y)} is outside sample {record['sample_id']} "
                f"image bounds {width}x{height}."
            )
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(
            point_coords=np.asarray([[x, y]], dtype=np.float32),
            point_labels=np.asarray([1], dtype=np.int32),
            multimask_output=True,
        )
        mask = masks[int(np.argmax(scores))]
        Image.fromarray(mask.astype(np.uint8) * 255).save(
            masks_dir / f"{record['sample_id']}.png"
        )
        review_rows.append({"sample_id": record["sample_id"], "config": config})

    figures_dir = resolve_path(config, "figures_dir")
    _write_contact_sheets(
        review_rows,
        masks_dir,
        figures_dir,
        config["masks"]["review_images_per_sheet"],
    )
    print(
        f"Generated {len(review_rows)} training-site masks in {masks_dir}. "
        f"Review the contact sheets in {figures_dir}; masks are not auto-rated."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument(
        "--write-prompt-template",
        action="store_true",
        help="Write one default center prompt per training image and exit.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.write_prompt_template:
        write_prompt_template(config)
    else:
        generate_masks(config)


if __name__ == "__main__":
    main()
