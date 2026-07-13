from __future__ import annotations

from math import atan2, degrees

import cv2
import numpy as np


def wrap_axis_deg(angle: float) -> float:
    """Wrap an unoriented axis angle to [-90, 90)."""
    return float((angle + 90.0) % 180.0 - 90.0)


def wrapped_angle_error_deg(first: float, second: float) -> float:
    return abs(wrap_axis_deg(first - second))


def largest_component(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=np.uint8) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        raise ValueError("mask contains no foreground component")
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == component


def estimate_axis_deg(mask: np.ndarray) -> float:
    component = largest_component(mask)
    ys, xs = np.nonzero(component)
    if len(xs) < 3:
        raise ValueError("mask foreground has fewer than three pixels")
    points = np.column_stack((xs, ys)).astype(np.float64)
    centered = points - points.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, int(np.argmax(eigenvalues))]
    return wrap_axis_deg(degrees(atan2(float(major[1]), float(major[0]))))


def corrective_rotation_to_vertical_deg(axis_deg: float) -> float:
    """Return the image-plane rotation that places the axis vertically."""
    return wrap_axis_deg(90.0 - axis_deg)
