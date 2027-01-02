"""Measure SAM, feature, and ratio stages on training-site images."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.greenlens import (
    load_config,
    resolve_path,
    resolve_project_path,
    sample_paths,
)
from src.inference import compute_features, get_mask, load_final_model_config, load_sample, predict


def _training_image_ids(config: dict) -> list[int]:
    """Use the verified training-only v3 mask directory, never the split table."""
    masks_dir = resolve_path(config, "processed_dir") / "masks_v3"
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Training-only masks are missing: {masks_dir}")
    mask_files = list(masks_dir.glob("*.png"))
    invalid_names = [path.name for path in mask_files if not path.stem.isdecimal()]
    if invalid_names:
        raise ValueError(f"Unexpected non-numeric training mask names: {invalid_names}")

    ids = sorted(int(path.stem) for path in mask_files)
    expected = (
        config["dataset"]["expected_samples"]
        - config["split"]["expected_holdout_samples"]
    )
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(
            f"Expected {expected} training-only masks in {masks_dir}; found {len(ids)}."
        )
    return ids


def _run_mask_stage(
    sample_id: int,
    config: dict,
) -> dict[str, float]:
    image_path, depth_path = sample_paths(config, sample_id)
    if not image_path.is_file() or not depth_path.is_file():
        raise FileNotFoundError(
            f"Training sample {sample_id} is missing its image or depth file."
        )

    started = time.perf_counter()
    sample = load_sample(image_path, depth_path, config)
    depth_load_seconds = time.perf_counter() - started

    selected = get_mask(
        sample["image"],
        sample["depth"],
        sample["confidence"],
        config=config,
        device="cpu",
    )
    return {
        "mask_step": selected["embedding_seconds"] + selected["mask_seconds"]
    }


def _run_other_stages(
    sample_id: int,
    config: dict,
    model_name: str,
    model_config: dict,
) -> dict[str, float]:
    image_path, depth_path = sample_paths(config, sample_id)
    if not image_path.is_file() or not depth_path.is_file():
        raise FileNotFoundError(
            f"Training sample {sample_id} is missing its image or depth file."
        )

    started = time.perf_counter()
    sample = load_sample(image_path, depth_path, config)
    depth_load_seconds = time.perf_counter() - started
    mask_path = resolve_path(config, "processed_dir") / "masks_v3" / f"{sample_id}.png"
    with Image.open(mask_path) as source:
        image_mask = np.asarray(source.convert("L")) > 0
    if image_mask.shape != sample["image"].shape[:2]:
        raise ValueError(f"Training mask has unexpected dimensions: {mask_path}")
    started = time.perf_counter()
    features = compute_features(
        image_mask,
        sample["depth"],
        sample["confidence"],
        config,
    )
    if features is None:
        raise ValueError(f"Training mask has unusable depth for sample {sample_id}.")
    feature_seconds = time.perf_counter() - started

    started = time.perf_counter()
    predict(model_name, features, model_config=model_config)
    model_seconds = time.perf_counter() - started
    return {
        "depth_load": depth_load_seconds,
        "feature_step": feature_seconds,
        "model_step": model_seconds,
    }


def _summarize(samples: list[dict[str, float]]) -> dict:
    stages = {}
    for name in samples[0]:
        values_ms = np.asarray(
            [sample[name] * 1000.0 for sample in samples],
            dtype=np.float64,
        )
        stages[name] = {
            "median_ms": float(np.median(values_ms)),
            "p95_ms": float(np.percentile(values_ms, 95)),
        }
    return stages


def run(
    mask_sample_count: int = 10,
    other_stage_sample_count: int = 50,
    warmup_runs: int = 1,
    torch_threads: int = 4,
) -> dict:
    if min(mask_sample_count, other_stage_sample_count, warmup_runs) < 0:
        raise ValueError("Sample counts and warm-up count cannot be negative.")
    if mask_sample_count == 0 or other_stage_sample_count == 0:
        raise ValueError("Mask and other-stage sample counts must be positive.")
    if torch_threads <= 0:
        raise ValueError("PyTorch thread count must be positive.")
    torch.set_num_threads(torch_threads)

    config = load_config()
    final_model = load_final_model_config()
    model_name = final_model.get("selected_model")
    if model_name != "Model A v3 ratio median":
        raise ValueError(
            "The current shared CPU benchmark supports only the finalized "
            "Model A v3 ratio median. Extend shared inference after model selection "
            "if a different candidate is frozen."
        )

    training_ids = _training_image_ids(config)
    total_ids = warmup_runs + mask_sample_count + other_stage_sample_count
    if len(training_ids) < total_ids:
        raise ValueError(
            f"Need {total_ids} distinct training images; found {len(training_ids)}."
        )
    rng = np.random.default_rng(config["split"]["seed"])
    chosen = rng.choice(training_ids, size=total_ids, replace=False).tolist()
    warmup_ids = chosen[:warmup_runs]
    mask_ids = chosen[warmup_runs : warmup_runs + mask_sample_count]
    other_ids = chosen[warmup_runs + mask_sample_count :]

    for sample_id in warmup_ids:
        _run_mask_stage(sample_id, config)

    mask_measurements = [
        _run_mask_stage(sample_id, config) for sample_id in mask_ids
    ]
    other_stage_measurements = [
        _run_other_stages(sample_id, config, model_name, final_model)
        for sample_id in other_ids
    ]
    processor = platform.processor() or platform.uname().processor
    if not processor:
        raise RuntimeError("Could not identify the CPU model on this system.")

    checkpoint = resolve_project_path(config["masks"]["checkpoint"])
    if (
        not checkpoint.is_file()
        or checkpoint.stat().st_size != config["masks"]["checkpoint_size_bytes"]
    ):
        raise FileNotFoundError(f"SAM checkpoint is missing or incomplete: {checkpoint}")
    ratio_constant = final_model.get("fitted_ratio_constant")
    if (
        isinstance(ratio_constant, bool)
        or not isinstance(ratio_constant, (int, float))
        or not np.isfinite(ratio_constant)
        or ratio_constant <= 0
    ):
        raise ValueError(
            "Final model configuration must define a positive finite "
            "fitted_ratio_constant."
        )
    sam_bytes = checkpoint.stat().st_size
    estimator_bytes = np.asarray(
        float(ratio_constant),
        dtype=np.float64,
    ).nbytes

    result = {
        "model": model_name,
        "device": "CPU",
        "cpu_model": processor,
        "torch_thread_count": torch.get_num_threads(),
        "warmup_training_images": len(warmup_ids),
        "measured_training_images": {
            "mask_step": len(mask_measurements),
            "depth_load": len(other_stage_measurements),
            "feature_step": len(other_stage_measurements),
            "model_step": len(other_stage_measurements),
        },
        "feature_and_model_masks": "precomputed training-only masks_v3",
        "model_size_mb": {
            "sam_checkpoint": sam_bytes / 1_000_000,
            "estimator_constant": estimator_bytes / 1_000_000,
            "total": (sam_bytes + estimator_bytes) / 1_000_000,
        },
        "stage_latency": {
            **_summarize(mask_measurements),
            **_summarize(other_stage_measurements),
        },
        "not_measured": [
            "phone hardware performance",
            "ARCore depth capture latency",
        ],
    }
    output_path = PROJECT_ROOT / "experiments" / "deployment" / "measurements.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved deployment measurements to {output_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-samples", type=int, default=10)
    parser.add_argument("--other-stage-samples", type=int, default=50)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    arguments = parser.parse_args()
    run(
        mask_sample_count=arguments.mask_samples,
        other_stage_sample_count=arguments.other_stage_samples,
        warmup_runs=arguments.warmup_runs,
        torch_threads=arguments.torch_threads,
    )
