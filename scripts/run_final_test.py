"""Predict-only runner for reproducible, resumable DBH inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from time import perf_counter

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.greenlens import load_config, resolve_project_path
from src.inference import (
    compute_features,
    get_mask,
    load_final_model_config,
    load_sample,
    predict,
)


LOG_NAME = "predictions.jsonl"
SAMPLE_FIELDS = ("Index", "image_path", "depth_path")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _assert_inference_tree_committed() -> None:
    status = _git(
        "status", "--porcelain", "--untracked-files=all", "--",
        "src", "configs", "scripts",
    )
    if status:
        raise RuntimeError(
            "Refusing inference while src/, configs/ or scripts/ has "
            f"uncommitted changes:\n{status}"
        )


def _working_tree_is_clean(output_dir: Path) -> bool:
    arguments = ["status", "--porcelain", "--untracked-files=all"]
    try:
        output_relative = output_dir.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        pass
    else:
        if output_relative == Path("."):
            raise ValueError("Output folder cannot be the repository root.")
        output_pathspec = output_relative.as_posix()
        arguments.extend([
            "--",
            ".",
            f":(exclude){output_pathspec}",
            f":(exclude){output_pathspec}/**",
        ])
    return not _git(*arguments)


def _resolve_from_root(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def read_sample_list(path: str | Path) -> list[dict]:
    sample_path = _resolve_from_root(path).resolve()
    with sample_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SAMPLE_FIELDS:
            raise ValueError(
                "Sample CSV must contain exactly these columns, in order: "
                "Index,image_path,depth_path. Labels and site metadata are not accepted."
            )
        samples = []
        seen = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                sample_id = int(row["Index"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid Index on sample-list line {line_number}."
                ) from error
            if sample_id in seen:
                raise ValueError(f"Duplicate Index {sample_id} in sample list.")
            seen.add(sample_id)
            image_value = (row["image_path"] or "").strip()
            depth_value = (row["depth_path"] or "").strip()
            if not image_value or not depth_value:
                raise ValueError(
                    f"Image and depth paths are required on line {line_number}."
                )
            samples.append({
                "Index": sample_id,
                "image_path": _resolve_from_root(image_value),
                "depth_path": _resolve_from_root(depth_value),
            })
    if not samples:
        raise ValueError("Sample list is empty.")
    return samples


def validate_sample_split(samples: list[dict], split: str) -> None:
    dataset_config = load_config()
    split_path = resolve_project_path(dataset_config["paths"]["split_file"])
    membership = {}
    with split_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"sample_id", "split"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Split manifest has no sample_id/split columns: {split_path}")
        for row in reader:
            try:
                sample_id = int(row["sample_id"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid sample ID in split manifest: {split_path}") from error
            membership[sample_id] = row["split"]
    outside = sum(membership.get(sample["Index"]) != split for sample in samples)
    if outside:
        raise ValueError(
            f"{outside} sample-list Index value(s) are not assigned to split={split!r}."
        )


def build_header(
    split: str,
    sample_list_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    device: str,
    torch_threads: int,
    sample_ids: list[int],
) -> dict:
    config_file = _resolve_from_root(config_path).resolve()
    sample_file = _resolve_from_root(sample_list_path).resolve()
    output_path = _resolve_from_root(output_dir).resolve()
    model_config = load_final_model_config(config_file)
    model_name = model_config.get("selected_model")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("final_model.yaml must define selected_model.")
    ratio_result = predict(
        model_name,
        {"width_depth_product": 1.0},
        model_config=model_config,
    )
    checkpoint = resolve_project_path(model_config["sam"]["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint is missing: {checkpoint}")
    return {
        "record_type": "header",
        "git_head": _git("rev-parse", "HEAD"),
        "working_tree_clean": _working_tree_is_clean(output_path),
        "working_tree_clean_scope": "repository excluding output_directory",
        "final_model_sha256": _sha256_file(config_file),
        "sam_checkpoint_sha256": _sha256_file(checkpoint),
        "ratio_constant": ratio_result["fitted_constant"],
        "seed": int(model_config["model"]["seed"]),
        "date": date.today().isoformat(),
        "split": split,
        "sample_indices": sorted(sample_ids),
        "sample_list_sha256": _sha256_file(sample_file),
        "output_directory": str(output_path),
        "device": device,
        "torch_threads": torch_threads,
        "mask_mode": "automatic",
    }


def header_differences(stored: dict, current: dict) -> dict:
    """Compare all run identity fields, retaining the original run date on resume."""
    expected = dict(current)
    stored_date = stored.get("date")
    if isinstance(stored_date, str):
        try:
            date.fromisoformat(stored_date)
        except ValueError:
            pass
        else:
            expected["date"] = stored_date
    keys = set(stored) | set(expected)
    return {
        key: {"logged": stored.get(key), "current": expected.get(key)}
        for key in sorted(keys)
        if stored.get(key) != expected.get(key)
    }


def read_prediction_log(path: str | Path) -> tuple[dict, list[dict]]:
    log_path = Path(path)
    with log_path.open(encoding="utf-8") as stream:
        header_line = stream.readline()
        if not header_line.endswith("\n"):
            raise ValueError("Prediction log has an incomplete header.")
        try:
            header = json.loads(header_line)
        except json.JSONDecodeError as error:
            raise ValueError("Prediction log header is invalid JSON.") from error
        if not isinstance(header, dict) or header.get("record_type") != "header":
            raise ValueError("Prediction log must begin with a JSON header.")
        records = []
        seen = set()
        for line_number, line in enumerate(stream, start=2):
            if not line.endswith("\n"):
                raise ValueError(
                    f"Prediction log has an incomplete line {line_number}; "
                    "refusing to rewrite or truncate it."
                )
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on prediction-log line {line_number}."
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"Prediction-log line {line_number} must contain a JSON object."
                )
            if record.get("record_type") != "prediction":
                raise ValueError(
                    f"Unexpected record type on prediction-log line {line_number}."
                )
            sample_id = record.get("Index")
            if isinstance(sample_id, bool) or not isinstance(sample_id, int):
                raise ValueError(
                    f"Prediction-log line {line_number} has an invalid Index."
                )
            if sample_id in seen:
                raise ValueError(
                    f"Prediction log contains duplicate Index {sample_id}."
                )
            seen.add(sample_id)
            records.append(record)
    return header, records


def _write_fsynced_line(path: Path, record: dict, *, create: bool = False) -> None:
    payload = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    flags = os.O_WRONLY | os.O_APPEND
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o666)
    try:
        remaining = memoryview(payload)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("Could not append a complete prediction-log line.")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _prepare_log(
    log_path: Path,
    current_header: dict,
    sample_ids: set[int],
) -> set[int]:
    if not log_path.exists():
        _write_fsynced_line(log_path, current_header, create=True)
        return set()

    stored_header, records = read_prediction_log(log_path)
    differences = header_differences(stored_header, current_header)
    if differences:
        raise RuntimeError(
            "Prediction-log header does not match the current run state:\n"
            + json.dumps(differences, indent=2, sort_keys=True)
        )
    logged_ids = {record["Index"] for record in records}
    unexpected_ids = logged_ids - sample_ids
    if unexpected_ids:
        raise RuntimeError(
            "Prediction log contains Index values absent from the sample list: "
            f"{sorted(unexpected_ids)}"
        )
    return logged_ids


def _check_test_gate(split: str) -> bool:
    marker = PROJECT_ROOT / "CONFIRM_FREEZE"
    return split != "test" or marker.is_file()


def run(args: argparse.Namespace) -> int:
    sample_list_path = _resolve_from_root(args.samples)
    if args.split == "test" and not _check_test_gate(args.split):
        if not args.dry_run:
            raise RuntimeError(
                "Refusing the test split: create CONFIRM_FREEZE in the repository "
                "root only after explicitly confirming the freeze."
            )
        samples = read_sample_list(sample_list_path)
        print("REFUSED: test split requires CONFIRM_FREEZE; dry run did not open images or labels.")
        for sample in samples:
            print(
                f"would process Index={sample['Index']} "
                f"image={sample['image_path']} depth={sample['depth_path']}"
            )
        return 2

    samples = read_sample_list(sample_list_path)
    if args.dry_run:
        validate_sample_split(samples, args.split)
        print(
            f"Dry run: split={args.split}; samples={len(samples)}; "
            "no image, depth, mask, or label files were opened."
        )
        for sample in samples:
            print(
                f"would process Index={sample['Index']} "
                f"image={sample['image_path']} depth={sample['depth_path']}"
            )
        return 0

    if args.split == "test" and not _check_test_gate(args.split):
        raise RuntimeError("Refusing the test split: CONFIRM_FREEZE is missing.")
    validate_sample_split(samples, args.split)
    _assert_inference_tree_committed()

    if args.torch_threads < 1:
        raise ValueError("--torch-threads must be positive.")
    import torch

    torch.set_num_threads(args.torch_threads)
    config_path = _resolve_from_root(args.config)
    model_config = load_final_model_config(config_path)
    dataset_config = load_config()
    output_dir = _resolve_from_root(args.output)
    for protected_dir in ("src", "configs", "scripts"):
        protected_path = PROJECT_ROOT / protected_dir
        if output_dir.resolve().is_relative_to(protected_path.resolve()):
            raise ValueError(
                f"Output folder cannot be inside protected {protected_dir}/."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / LOG_NAME
    header = build_header(
        args.split,
        sample_list_path,
        config_path,
        output_dir,
        args.device,
        torch.get_num_threads(),
        [sample["Index"] for sample in samples],
    )
    logged_ids = _prepare_log(
        log_path,
        header,
        {sample["Index"] for sample in samples},
    )
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        sample_id = sample["Index"]
        if sample_id in logged_ids:
            print(f"Skipping already logged Index={sample_id}.")
            continue

        started = perf_counter()
        loaded = load_sample(
            sample["image_path"],
            sample["depth_path"],
            config=dataset_config,
        )
        selected = get_mask(
            loaded["image"],
            loaded["depth"],
            loaded["confidence"],
            config=dataset_config,
            device=args.device,
        )
        features = compute_features(
            selected["mask"],
            loaded["depth"],
            loaded["confidence"],
            config=dataset_config,
        )
        if features is None:
            raise ValueError(
                f"Index={sample_id} has no usable width/depth features; "
                "no prediction was logged."
            )
        prediction = predict(
            model_config["selected_model"],
            features,
            model_config=model_config,
        )
        seconds_taken = perf_counter() - started
        record = {
            "record_type": "prediction",
            "Index": sample_id,
            "mask_width_px": features["width_pixels"],
            "median_depth": features["median_depth"],
            "product": features["width_depth_product"],
            "qc_flags": {
                "passed": bool(selected["passed"]),
                "unreliable": bool(selected["unreliable"]),
            },
            "qc_reasons": list(selected["failed"]),
            "predicted_dbh_cm": prediction["prediction_cm"],
            "seconds_taken": seconds_taken,
        }
        mask_path = mask_dir / f"{sample_id}.png"
        Image.fromarray(selected["mask"].astype("uint8") * 255).save(mask_path)
        _write_fsynced_line(log_path, record)
        logged_ids.add(sample_id)
        print(
            f"Logged Index={sample_id}; estimate={record['predicted_dbh_cm']:.6f} cm; "
            f"elapsed={seconds_taken:.2f}s",
            flush=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument(
        "--samples",
        required=True,
        help="CSV with exactly Index,image_path,depth_path; paths are repo-relative or absolute.",
    )
    parser.add_argument("--config", default="configs/final_model.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List sample paths only; do not open images, depth, masks, or labels.",
    )
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
