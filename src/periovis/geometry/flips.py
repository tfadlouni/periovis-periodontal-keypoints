from __future__ import annotations

import numpy as np

from periovis.constants import FLIP_INDEX_7


def horizontal_flip_keypoints(
    points: np.ndarray, visibility: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.asarray(points)
    visible = np.asarray(visibility)
    if coordinates.shape != (7, 2):
        raise ValueError("points must have shape (7, 2)")
    if visible.shape != (7,):
        raise ValueError("visibility must have shape (7,)")
    if width <= 0:
        raise ValueError("width must be positive")
    order = np.asarray(FLIP_INDEX_7, dtype=np.int64)
    reordered = coordinates[order].copy()
    reordered[:, 0] = width - 1 - reordered[:, 0]
    return reordered, visible[order].copy()
