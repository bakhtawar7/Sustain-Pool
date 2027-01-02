"""Shared, config-driven inference helpers used by evaluation and the demo."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from src.data.depth import load_depth_file
from src.data.greenlens import (
    load_config,
    resolve_project_path,
)
from src.data.mask_inference import (
    candidate_qc_features,
    select_sam_mask,
)
from src.data.mask_qc import load_mask_qc_config, mask_passes_qc
from src.models.model_a_v3 import extract_v3_features, predict_ratio_median


_SAM_LOCK = threading.RLock()
_SAM_MODEL = None
_SAM_DEVICE = None
_PREDICTORS: OrderedDict[str, object] = OrderedDict()
_PREDICTOR_CACHE_SIZE = 8


def load_sample(image, depth, config=None) -> dict:
    """Load an RGB image and its matching depth/confidence grid."""
    config = config or load_config()
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            rgb = np.asarray(source.convert("RGB"))
    elif isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)

    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("Expected a non-empty RGB image.")
    if rgb.dtype != np.uint8:
        if not np.isfinite(rgb).all():
            raise ValueError("The RGB image contains non-finite values.")
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    dataset_config = config["dataset"]
    expected_ratio = (
        dataset_config["expected_image_width"]
        / dataset_config["expected_image_height"]
    )
    actual_ratio = rgb.shape[1] / rgb.shape[0]
    if abs(actual_ratio - expected_ratio) / expected_ratio > 0.01:
        raise ValueError("RGB image aspect ratio must match the configured 4:3 depth grid.")

    if isinstance(depth, (str, Path)):
        depth_map, confidence_map = load_depth_file(
            depth,
            width=dataset_config["depth_width"],
            height=dataset_config["depth_height"],
        )
    elif isinstance(depth, (tuple, list)) and len(depth) == 2:
        depth_map = np.asarray(depth[0], dtype=np.float32)
        confidence_map = np.asarray(depth[1], dtype=np.float32)
    else:
        raise TypeError("Depth must be a path or a (depth, confidence) pair.")

    expected_shape = (
        dataset_config["depth_height"],
        dataset_config["depth_width"],
    )
    if depth_map.shape != expected_shape or confidence_map.shape != expected_shape:
        raise ValueError(
            f"Depth and confidence maps must both have shape {expected_shape}."
        )
    if not np.isfinite(depth_map).all() or not np.isfinite(confidence_map).all():
        raise ValueError("Depth and confidence maps must contain finite values.")
    return {
        "image": np.ascontiguousarray(rgb),
        "depth": depth_map,
        "confidence": confidence_map,
    }


def _predictor_for_image(image: np.ndarray, config: dict, device=None):
    global _SAM_MODEL, _SAM_DEVICE
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("ascii"))
    digest.update(image.tobytes())
    cache_key = digest.hexdigest()
    cached = _PREDICTORS.get(cache_key)
    if cached is not None:
        _PREDICTORS.move_to_end(cache_key)
        return cached, True

    from segment_anything import SamPredictor, sam_model_registry

    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = resolve_project_path(config["masks"]["checkpoint"])
    expected_size = config["masks"]["checkpoint_size_bytes"]
    if not checkpoint.is_file() or checkpoint.stat().st_size != expected_size:
        raise FileNotFoundError(
            f"SAM checkpoint is missing or incomplete: {checkpoint}"
        )
    if _SAM_MODEL is not None and _SAM_DEVICE != device:
        raise RuntimeError(
            f"SAM is already loaded on {_SAM_DEVICE}; cannot switch to {device}."
        )
    if _SAM_MODEL is None:
        import torch

        _SAM_MODEL = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        _SAM_MODEL.to(device=device)
        _SAM_MODEL.eval()
        _SAM_DEVICE = device
    predictor = SamPredictor(_SAM_MODEL)
    predictor.set_image(image)
    _PREDICTORS[cache_key] = predictor
    while len(_PREDICTORS) > _PREDICTOR_CACHE_SIZE:
        _PREDICTORS.popitem(last=False)
    return predictor, False


def clear_predictor_cache() -> None:
    """Clear per-image SAM embeddings, retaining the loaded model."""
    with _SAM_LOCK:
        _PREDICTORS.clear()


def get_mask(
    image,
    depth,
    confidence,
    *,
    click_xy=None,
    predictor=None,
    config=None,
    qc_thresholds=None,
    device=None,
) -> dict:
    """Return the shared v3 SAM mask selection and stage timing details."""
    config = config or load_config()
    if qc_thresholds is None:
        qc_thresholds = load_mask_qc_config()
    rgb = np.asarray(image)
    depth_map = np.asarray(depth, dtype=np.float32)
    confidence_map = np.asarray(confidence, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a non-empty RGB image.")
    expected_shape = (
        config["dataset"]["depth_height"],
        config["dataset"]["depth_width"],
    )
    if depth_map.shape != expected_shape or confidence_map.shape != expected_shape:
        raise ValueError(
            f"Depth and confidence maps must both have shape {expected_shape}."
        )

    encode_seconds = 0.0
    cache_hit = False
    with _SAM_LOCK:
        if predictor is None:
            started = time.perf_counter()
            predictor, cache_hit = _predictor_for_image(rgb, config, device)
            encode_seconds = time.perf_counter() - started
        mask_started = time.perf_counter()
        selected = select_sam_mask(
            predictor,
            rgb,
            depth_map,
            confidence_map,
            config["depth"]["low_confidence_below"],
            qc_thresholds,
            click_xy=click_xy,
        )
        selected["mask_seconds"] = time.perf_counter() - mask_started
    selected["embedding_seconds"] = encode_seconds
    selected["embedding_cached"] = cache_hit
    return selected


def compute_features(image_mask, depth, confidence, config=None) -> dict | None:
    """Extract Model A v3 features, returning None when depth is unusable."""
    config = config or load_config()
    features = extract_v3_features(
        image_mask,
        np.asarray(depth),
        np.asarray(confidence),
        config["depth"]["low_confidence_below"],
        reference_width=config["dataset"]["expected_image_width"],
    )
    return features


def qc_check(mask, depth, confidence, thresholds=None, config=None) -> dict:
    """Run the label-free v3 QC feature calculation and configured rules."""
    config = config or load_config()
    if thresholds is None:
        thresholds = load_mask_qc_config()
    features = candidate_qc_features(
        np.asarray(mask, dtype=bool),
        np.asarray(depth, dtype=np.float32),
        np.asarray(confidence, dtype=np.float32),
        config["depth"]["low_confidence_below"],
    )
    passed, failed = mask_passes_qc(features, thresholds)
    return {"passed": passed, "failed": failed, "features": features}


def load_final_model_config(path=None) -> dict:
    config_path = (
        Path(path)
        if path is not None
        else resolve_project_path("configs/final_model.yaml")
    )
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Final model configuration is missing: {config_path}. "
            "Part B must select and freeze a model before final inference."
        )
    with config_path.open(encoding="utf-8") as stream:
        model_config = yaml.safe_load(stream)
    if not isinstance(model_config, dict):
        raise ValueError(f"Invalid final model configuration: {config_path}")
    return model_config


def load_error_ranges(path=None) -> dict:
    """Load cross-validation error percentiles without fallback values."""
    config_path = (
        Path(path)
        if path is not None
        else resolve_project_path("configs/error_ranges.yaml")
    )
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Cross-validation error ranges are missing: {config_path}."
        )
    with config_path.open(encoding="utf-8") as stream:
        error_ranges = yaml.safe_load(stream)
    if not isinstance(error_ranges, dict):
        raise ValueError(f"Invalid error-range configuration: {config_path}")
    return error_ranges


def predict(
    model_name,
    features,
    *,
    allow_placeholder=False,
    final_model_path=None,
    model_config=None,
) -> dict:
    """Predict DBH using the frozen config, or explicit local placeholder mode."""
    if model_name == "Model A v3 placeholder" and allow_placeholder:
        placeholder_path = resolve_project_path(
            "experiments/day2_mask_v3/model_a_v3_inference.json"
        )
        if not placeholder_path.is_file():
            raise FileNotFoundError(
                "Placeholder model settings are unavailable. Run the training-site "
                "Model A v3 evaluation or wait for configs/final_model.yaml."
            )
        with placeholder_path.open(encoding="utf-8") as stream:
            settings = json.load(stream)
        baseline_config = load_config()
        expected_training_count = (
            baseline_config["dataset"]["expected_samples"]
            - baseline_config["split"]["expected_holdout_samples"]
        )
        if (
            settings.get("mask_version") != "masks_v3"
            or settings.get("training_samples") != expected_training_count
        ):
            raise ValueError("Placeholder settings are not verified v3 training results.")
        ratio = float(settings["ratio_median"])
        return {
            "prediction_cm": predict_ratio_median(features, ratio),
            "model_name": model_name,
            "placeholder": True,
            "fitted_constant": ratio,
        }

    if model_config is None:
        model_config = load_final_model_config(final_model_path)
    elif not isinstance(model_config, dict):
        raise TypeError("model_config must be a mapping loaded from final_model.yaml.")
    selected_model = model_config.get("selected_model")
    if selected_model != model_name:
        raise ValueError(
            f"Requested {model_name!r}, but configs/final_model.yaml selects "
            f"{selected_model!r}."
        )
    if model_name == "Model A v3 ratio median":
        model_settings = model_config.get("model", {})
        ratio = model_settings.get("ratio_median")
        if ratio is None:
            artifact = model_settings.get("fit_artifact")
            if not isinstance(artifact, dict):
                raise ValueError(
                    "The final Model A configuration must define model.ratio_median "
                    "or a model.fit_artifact reference."
                )
            artifact_name = artifact.get("path")
            expected_hash = artifact.get("sha256")
            if not isinstance(artifact_name, str) or not artifact_name:
                raise ValueError("The final model fit artifact must define a path.")
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise ValueError("The final model fit artifact must define a SHA-256 hash.")
            artifact_path = resolve_project_path(artifact_name)
            if not artifact_path.is_file():
                raise FileNotFoundError(
                    f"Final model fit artifact is missing: {artifact_path}"
                )
            actual_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            if actual_hash.lower() != expected_hash.lower():
                raise ValueError(
                    f"Final model fit artifact hash mismatch: {artifact_path}"
                )
            with artifact_path.open(encoding="utf-8") as stream:
                fitted_settings = json.load(stream)
            if not isinstance(fitted_settings, dict):
                raise ValueError(f"Invalid final model fit artifact: {artifact_path}")
            if fitted_settings.get("model") != selected_model:
                raise ValueError(
                    f"Final model fit artifact names {fitted_settings.get('model')!r}, "
                    f"not {selected_model!r}."
                )
            for key in (
                "mask_version",
                "training_samples",
                "reference_image_width_px",
            ):
                expected = model_settings.get(key)
                if expected is not None and fitted_settings.get(key) != expected:
                    raise ValueError(
                        f"Final model fit artifact has mismatched {key}: {artifact_path}"
                    )
            ratio = fitted_settings.get("ratio_median")
            if ratio is None:
                raise ValueError(
                    f"Final model fit artifact has no ratio_median: {artifact_path}"
                )
        if isinstance(ratio, bool):
            raise ValueError("The final Model A ratio must be a positive finite number.")
        ratio = float(ratio)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("The final Model A ratio must be a positive finite number.")
        return {
            "prediction_cm": predict_ratio_median(features, ratio),
            "model_name": model_name,
            "placeholder": False,
            "fitted_constant": ratio,
        }
    raise ValueError(
        f"No shared inference implementation is available for {model_name!r}."
    )
