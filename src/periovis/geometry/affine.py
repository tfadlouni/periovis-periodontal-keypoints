from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class AffineTransform:
    matrix: NDArray[np.float64]
    inverse: NDArray[np.float64]


def transform_points(points_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must have shape (N, 2)")
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (3, 3):
        raise ValueError("matrix must have shape (3, 3)")
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    output = homogeneous @ transform.T
    if np.any(np.isclose(output[:, 2], 0.0)):
        raise ValueError("affine transform produced invalid homogeneous coordinates")
    return output[:, :2] / output[:, 2:3]


def _translation(tx: float, ty: float) -> NDArray[np.float64]:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def _rotation(angle_deg: float) -> NDArray[np.float64]:
    theta = radians(angle_deg)
    c, s = cos(theta), sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _scale(value: float) -> NDArray[np.float64]:
    return np.array([[value, 0.0, 0.0], [0.0, value, 0.0], [0.0, 0.0, 1.0]])


def build_rotation_letterbox_transform(
    *,
    center_xy: tuple[float, float],
    angle_deg: float,
    source_box_xyxy: tuple[float, float, float, float],
    output_size: int,
) -> AffineTransform:
    if output_size <= 0:
        raise ValueError("output_size must be positive")
    x1, y1, x2, y2 = map(float, source_box_xyxy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("source_box_xyxy must have positive area")
    cx, cy = map(float, center_xy)

    rotate_about_center = _translation(cx, cy) @ _rotation(angle_deg) @ _translation(-cx, -cy)
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    rotated = transform_points(corners, rotate_about_center)
    min_xy = rotated.min(axis=0)
    max_xy = rotated.max(axis=0)
    extent = max_xy - min_xy
    if np.any(extent <= 0):
        raise ValueError("rotated source box has invalid extent")

    scale = min(output_size / extent[0], output_size / extent[1])
    scaled_extent = extent * scale
    letterbox_offset = (output_size - scaled_extent) / 2.0
    matrix = (
        _translation(float(letterbox_offset[0]), float(letterbox_offset[1]))
        @ _scale(float(scale))
        @ _translation(float(-min_xy[0]), float(-min_xy[1]))
        @ rotate_about_center
    )
    return AffineTransform(matrix=matrix, inverse=np.linalg.inv(matrix))
