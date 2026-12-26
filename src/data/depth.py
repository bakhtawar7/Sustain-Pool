"""Utilities for reading GreenLens depth and confidence grids."""

from pathlib import Path

import numpy as np


def load_depth_file(
    path: str | Path,
    width: int = 160,
    height: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Load x,y,depth,confidence rows into aligned 2D maps."""
    points = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(
            f"Expected x,y,depth,confidence rows in {path}; got {points.shape}."
        )
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite depth values in {path}.")

    x_values = np.rint(points[:, 0]).astype(np.int64)
    y_values = np.rint(points[:, 1]).astype(np.int64)
    if (
        not np.allclose(points[:, 0], x_values)
        or not np.allclose(points[:, 1], y_values)
        or np.any(x_values < 0)
        or np.any(x_values >= width)
        or np.any(y_values < 0)
        or np.any(y_values >= height)
    ):
        raise ValueError(f"Invalid depth coordinates in {path}.")

    flat_indices = y_values * width + x_values
    expected_points = width * height
    if (
        points.shape[0] != expected_points
        or len(np.unique(flat_indices)) != expected_points
    ):
        raise ValueError(f"Depth grid is incomplete or has duplicate coordinates: {path}")

    depth_map = np.empty((height, width), dtype=np.float32)
    confidence_map = np.empty((height, width), dtype=np.float32)
    depth_map[y_values, x_values] = points[:, 2]
    confidence_map[y_values, x_values] = points[:, 3]
    return depth_map, confidence_map
