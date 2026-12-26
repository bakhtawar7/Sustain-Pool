"""Inspect the GreenLens files and labels without evaluating a model."""

import argparse
import math
from collections import Counter
from PIL.ExifTags import TAGS

from PIL import Image
from openpyxl import load_workbook

from src.data.greenlens import (
    dataset_root,
    load_config,
    read_label_records,
    read_sample_groups,
    sample_paths,
)


def _file_inventory(root):
    counts = Counter()
    for path in root.rglob("*"):
        if path.is_file():
            counts[path.suffix.lower() or "<no extension>"] += 1
    return counts


def _camera_metadata(config, records):
    root = dataset_root(config)
    workbook_path = root / config["paths"]["label_workbook"]
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        summary = workbook["Summary"]
        metadata_text = " ".join(
            str(value)
            for row in summary.iter_rows(values_only=True)
            for value in row
            if value is not None
        ).lower()
        headers = next(
            workbook[config["dataset"]["label_sheet"]].iter_rows(
                min_row=1, max_row=1, values_only=True
            )
        )
        metadata_text += " " + " ".join(str(value) for value in headers if value is not None).lower()
        keywords = (
            "focal",
            "intrinsic",
            "field of view",
            "fov",
            "camera matrix",
            "image size",
            "width",
            "height",
            "resolution",
        )
        workbook_matches = [word for word in keywords if word in metadata_text]
    finally:
        workbook.close()

    exif_fields = Counter()
    for record in records:
        image_path, _ = sample_paths(config, record["sample_id"])
        with Image.open(image_path) as image:
            for tag_id, value in image.getexif().items():
                exif_fields[TAGS.get(tag_id, str(tag_id))] += 1
            for name in image.info:
                exif_fields[f"image-info:{name}"] += 1
    return workbook_matches, exif_fields


def inspect_dataset(config):
    root = dataset_root(config)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    groups = read_sample_groups(config)
    records = read_label_records(config)
    by_id = {record["sample_id"]: record for record in records}
    group_ids = {record["sample_id"] for record in groups}
    inspected_ids = {
        record["sample_id"]
        for record in groups
        if record["site"] != config["split"]["holdout_site"]
    }
    image_dir = root / config["dataset"]["image_dir"]
    depth_dir = root / config["dataset"]["depth_dir"]
    image_ids = {
        int(path.stem)
        for path in image_dir.glob(f"*{config['dataset']['image_extension']}")
        if path.stem.isdigit()
    }
    depth_ids = {int(path.name) for path in depth_dir.iterdir() if path.is_file() and path.name.isdigit()}
    missing_image = sorted(group_ids - image_ids)
    missing_depth = sorted(group_ids - depth_ids)
    orphan_image = sorted(image_ids - group_ids)
    orphan_depth = sorted(depth_ids - group_ids)
    missing_labels = sorted((image_ids & inspected_ids) - set(by_id))
    duplicate_ids = len(groups) - len(group_ids)

    print(f"Dataset root: {root}")
    print("Files by extension:")
    for extension, count in sorted(_file_inventory(root).items()):
        print(f"  {extension}: {count}")
    expected_samples = config["dataset"]["expected_samples"]
    print(
        f"Label rows: {len(groups)}; paired images: {len(image_ids)}; "
        f"paired depth files: {len(depth_ids)}"
    )
    print(
        f"Expected {expected_samples} label rows: "
        f"{'yes' if len(groups) == expected_samples else 'no'}"
    )
    for field in ("country", "site"):
        print(
            f"Samples by {field}: "
            f"{dict(sorted(Counter(row[field] for row in groups).items()))}"
        )
    print(
        f"Missing images: {missing_image}; missing depth files: {missing_depth}; "
        f"orphan images: {orphan_image}; orphan depth files: {orphan_depth}; "
        f"missing labels: {missing_labels}; duplicate IDs: {duplicate_ids}"
    )
    print(f"Labels inspected: {len(records)}")
    print(
        f"Configured holdout site {config['split']['holdout_site']!r} was excluded "
        "from label, image-content, and depth-value checks."
    )

    condition_fields = config["columns"]["conditions"]
    missing_values = {
        config["columns"]["dbh"]: sum(record["dbh"] is None for record in records),
        **{
            field: sum(record.get(field) is None for record in records)
            for field in condition_fields
        },
    }
    dbh_values = [record["dbh"] for record in records if record["dbh"] is not None]
    lower = config["dataset"]["documented_dbh_min_cm"]
    upper = config["dataset"]["documented_dbh_max_cm"]
    outside = [
        (record["sample_id"], record["dbh"])
        for record in records
        if record["dbh"] is not None and not lower <= record["dbh"] <= upper
    ]
    print(f"Missing label values: {missing_values}")
    print(
        f"DBH range inspected: {min(dbh_values):g} to {max(dbh_values):g} cm; "
        f"outside documented {lower:g} to {upper:g} cm range: {outside}"
    )

    print("First five image/depth/label links:")
    for record in sorted(records, key=lambda item: item["sample_id"])[:5]:
        image_path, depth_path = sample_paths(config, record["sample_id"])
        labels = {
            config["columns"]["dbh"]: record["dbh"],
            **{field: record.get(field) for field in condition_fields},
        }
        print(
            f"  {image_path.relative_to(root)} <-> {depth_path.relative_to(root)} "
            f"<-> Index {record['sample_id']}: {labels}"
        )

    image_sizes = Counter()
    image_errors = []
    depth_rows = 0
    malformed_depth = []
    incomplete_depth = []
    depth_width = config["dataset"]["depth_width"]
    depth_height = config["dataset"]["depth_height"]
    for record in records:
        image_path, depth_path = sample_paths(config, record["sample_id"])
        try:
            with Image.open(image_path) as image:
                image_sizes[image.size] += 1
        except OSError:
            image_errors.append(record["sample_id"])
        point_count = 0
        coordinates = set()
        try:
            with depth_path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    values = line.rstrip("\r\n").split(",")
                    if len(values) != 4 or any(value == "" for value in values):
                        malformed_depth.append((record["sample_id"], line_number))
                        continue
                    try:
                        numbers = [float(value) for value in values]
                    except ValueError:
                        malformed_depth.append((record["sample_id"], line_number))
                        continue
                    if not all(math.isfinite(value) for value in numbers):
                        malformed_depth.append((record["sample_id"], line_number))
                        continue
                    x, y = numbers[:2]
                    if (
                        not x.is_integer()
                        or not y.is_integer()
                        or not 0 <= x < depth_width
                        or not 0 <= y < depth_height
                    ):
                        malformed_depth.append((record["sample_id"], line_number))
                        continue
                    coordinates.add((int(x), int(y)))
                    point_count += 1
                    depth_rows += 1
        except OSError:
            malformed_depth.append((record["sample_id"], "unreadable"))
        if (
            point_count != depth_width * depth_height
            or len(coordinates) != depth_width * depth_height
        ):
            incomplete_depth.append(
                (record["sample_id"], point_count, len(coordinates))
            )
    print(f"Image dimensions: {dict(image_sizes)}; image decode errors: {image_errors}")
    print(
        f"Depth rows checked: {depth_rows}; malformed/missing values: "
        f"{len(malformed_depth)} (examples: {malformed_depth[:10]}); "
        f"incomplete/duplicate maps: {len(incomplete_depth)} "
        f"(examples: {incomplete_depth[:10]})"
    )

    tree_id_column = config["columns"].get("tree_id")
    if tree_id_column:
        print(f"Tree identity column configured: {tree_id_column}")
    else:
        print("No tree ID is present. Site grouping is conservative but cannot prove "
              "that repeated photos of one tree do not cross folds.")
    workbook_matches, exif_fields = _camera_metadata(config, records)
    print(f"Camera-intrinsics keywords in workbook summary: {workbook_matches or 'none'}")
    print(f"EXIF fields found in inspected images: {dict(exif_fields) or 'none'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    inspect_dataset(load_config(args.config))


if __name__ == "__main__":
    main()
