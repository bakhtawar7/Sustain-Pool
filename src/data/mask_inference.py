"""Shared SAM mask cleanup and candidate selection for v3 inference."""

import cv2
import numpy as np
from PIL import Image

from src.data.mask_qc import mask_passes_qc


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (width, height), Image.Resampling.NEAREST
        )
    ) > 0


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    temp = cv2.copyMakeBorder(
        mask.astype(np.uint8),
        1, 1, 1, 1,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    cv2.floodFill(temp, None, (0, 0), 1)
    filled = np.where(temp[1:-1, 1:-1] == 0, 1, mask.astype(np.uint8))
    return filled.astype(bool)


def depth_cleanup(
    mask: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, dict]:
    """Apply the v3 depth-consistency cleanup to a SAM mask."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or depth.shape != confidence.shape:
        raise ValueError("Mask must be 2D and depth/confidence maps must align.")

    grid_mask = _resize_mask(mask, depth.shape[1], depth.shape[0])
    valid = grid_mask & (confidence >= cutoff) & (depth > 0)
    if not valid.any():
        return np.zeros_like(mask, dtype=bool), {"median_depth": None}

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
    return _resize_mask(kept, mask.shape[1], mask.shape[0]), {
        "median_depth": median_depth,
    }


def candidate_qc_features(
    mask: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    cutoff: float,
) -> dict:
    """Compute the same label-free features and thresholds used by v3."""
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    components = max(0, count - 1)
    if components:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        component_width = int(stats[largest, cv2.CC_STAT_WIDTH])
        component_height = int(stats[largest, cv2.CC_STAT_HEIGHT])
    else:
        component_width = 0
        component_height = 0

    small_mask = _resize_mask(mask, depth.shape[1], depth.shape[0])
    valid = small_mask & (confidence >= cutoff) & (depth > 0)
    values = depth[valid]
    depth_cv = (
        float(np.std(values) / np.mean(values))
        if values.size and float(np.mean(values)) != 0
        else float("inf")
    )
    return {
        "height_fraction": component_height / height,
        "area_fraction": float(mask.sum()) / mask.size,
        "width_fraction": component_width / width,
        "depth_cv": depth_cv,
        "components": components,
    }


def select_sam_mask(
    predictor,
    image: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    cutoff: float,
    thresholds: dict,
    *,
    click_xy: tuple[float, float] | None = None,
) -> dict:
    """Select the highest-scoring QC-passing automatic or assisted SAM mask."""
    height, width = image.shape[:2]
    if click_xy is None:
        point_coords = np.asarray(
            [
                [width * 0.50, height * 0.40],
                [width * 0.50, height * 0.50],
                [width * 0.50, height * 0.60],
            ],
            dtype=np.float32,
        )
        point_labels = np.asarray([1, 1, 1], dtype=np.int32)
        box = np.asarray(
            [width * 0.30, 0, width * 0.70, height],
            dtype=np.float32,
        )
    else:
        x, y = click_xy
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Click point is outside the uploaded image.")
        point_coords = np.asarray([[x, y]], dtype=np.float32)
        point_labels = np.asarray([1], dtype=np.int32)
        box = None

    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=box,
        multimask_output=True,
    )
    candidates = []
    for candidate_mask, score in zip(masks, scores):
        cleaned, _ = depth_cleanup(candidate_mask, depth, confidence, cutoff)
        features = candidate_qc_features(cleaned, depth, confidence, cutoff)
        passed, failed = mask_passes_qc(features, thresholds)
        candidates.append({
            "mask": cleaned,
            "score": float(score),
            "features": features,
            "passed": passed,
            "failed": failed,
        })
    if not candidates:
        raise RuntimeError("SAM returned no mask candidates.")

    passing = [candidate for candidate in candidates if candidate["passed"]]
    selected = max(passing or candidates, key=lambda candidate: candidate["score"])
    return {
        **selected,
        "unreliable": not bool(passing),
    }
