from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class PRCKResult:
    numerator: np.ndarray
    denominator: np.ndarray

    @property
    def per_keypoint(self) -> np.ndarray:
        return np.divide(
            self.numerator,
            self.denominator,
            out=np.zeros_like(self.numerator, dtype=float),
            where=self.denominator > 0,
        )

    @property
    def overall(self) -> float:
        total = int(self.denominator.sum())
        return float(self.numerator.sum() / total) if total else 0.0


def paper_prck(
    predictions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    image_boxes: Sequence[np.ndarray],
    visibility: Sequence[np.ndarray],
    *,
    threshold: float = 0.05,
    normalization_boxes: Sequence[np.ndarray] | None = None,
) -> PRCKResult:
    if not (len(predictions) == len(targets) == len(image_boxes) == len(visibility)):
        raise ValueError("all inputs must contain the same number of images")
    if normalization_boxes is not None and len(normalization_boxes) != len(predictions):
        raise ValueError("normalization_boxes must contain the same number of images")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    num_keypoints: int | None = None
    numerator: np.ndarray | None = None
    denominator: np.ndarray | None = None
    for image_index, (pred, target, boxes, visible) in enumerate(
        zip(predictions, targets, image_boxes, visibility, strict=True)
    ):
        pred_array = np.asarray(pred, dtype=float)
        target_array = np.asarray(target, dtype=float)
        visible_array = np.asarray(visible)
        boxes_array = np.asarray(boxes, dtype=float)
        normalization_array = (
            boxes_array
            if normalization_boxes is None
            else np.asarray(normalization_boxes[image_index], dtype=float)
        )
        if (
            pred_array.shape != target_array.shape
            or pred_array.ndim != 3
            or pred_array.shape[2] != 2
        ):
            raise ValueError(
                f"image {image_index}: predictions and targets must have shape (N,K,2)"
            )
        if visible_array.shape != pred_array.shape[:2]:
            raise ValueError(f"image {image_index}: visibility must have shape (N,K)")
        if boxes_array.ndim != 2 or boxes_array.shape != (pred_array.shape[0], 4):
            raise ValueError(f"image {image_index}: boxes must have shape (N,4)")
        if normalization_array.ndim != 2 or normalization_array.shape[1] != 4:
            raise ValueError(
                f"image {image_index}: normalization boxes must have shape (M,4)"
            )
        if num_keypoints is None:
            num_keypoints = pred_array.shape[1]
            numerator = np.zeros(num_keypoints, dtype=np.int64)
            denominator = np.zeros(num_keypoints, dtype=np.int64)
        elif pred_array.shape[1] != num_keypoints:
            raise ValueError("all images must use the same number of keypoints")
        if len(boxes_array) == 0:
            continue
        if len(normalization_array) == 0:
            raise ValueError(
                f"image {image_index}: normalization boxes cannot be empty"
            )
        mean_width = float(np.mean(normalization_array[:, 2]))
        mean_height = float(np.mean(normalization_array[:, 3]))
        diagonal = float(np.hypot(mean_width, mean_height))
        limit = threshold * diagonal
        distances = np.linalg.norm(pred_array - target_array, axis=2)
        valid = visible_array != 0
        assert numerator is not None and denominator is not None
        denominator += valid.sum(axis=0).astype(np.int64)
        numerator += (
            np.logical_and(valid, distances < limit).sum(axis=0).astype(np.int64)
        )
    if numerator is None or denominator is None:
        return PRCKResult(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    return PRCKResult(numerator=numerator, denominator=denominator)
