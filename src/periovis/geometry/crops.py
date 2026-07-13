from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from periovis.geometry.affine import (
    AffineTransform,
    build_rotation_letterbox_transform,
    transform_points,
)

CropStatus = Literal["ok", "preprocessing_failed"]


@dataclass(frozen=True, slots=True)
class CropRecord:
    image_path: str
    tooth_index: int
    status: CropStatus
    angle_deg: float
    matrix: np.ndarray
    inverse: np.ndarray
    transformed_keypoints: np.ndarray
    visibility: np.ndarray
    crop_path: str
    expanded_box_xyxy: tuple[float, float, float, float]
    offending_landmark_indices: tuple[int, ...] = ()
    polarity: Literal["primary", "rotated_180"] = "primary"


def expanded_periodontal_box(
    tooth_box_xyxy: tuple[float, float, float, float],
    *,
    horizontal_margin: float,
    coronal_margin: float,
    apical_margin: float,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = map(float, tooth_box_xyxy)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError("tooth box must have positive area")
    if min(horizontal_margin, coronal_margin, apical_margin) < 0:
        raise ValueError("crop margins must be non-negative")
    return (
        x1 - width * horizontal_margin,
        y1 - height * coronal_margin,
        x2 + width * horizontal_margin,
        y2 + height * apical_margin,
    )


def _border_median(image: np.ndarray, box: tuple[float, float, float, float]) -> float:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    clipped = image[
        max(0, int(np.floor(y1))) : min(height, int(np.ceil(y2))),
        max(0, int(np.floor(x1))) : min(width, int(np.ceil(x2))),
    ]
    return float(np.median(clipped)) if clipped.size else float(np.median(image))


def build_periodontal_crop(
    *,
    image: np.ndarray,
    mask: np.ndarray,
    tooth_box_xyxy: tuple[float, float, float, float],
    keypoints_xy: np.ndarray,
    visibility: np.ndarray,
    angle_deg: float,
    input_size: int,
    horizontal_margin: float,
    coronal_margin: float,
    apical_margin: float,
    output_dir: Path,
    image_stem: str,
    tooth_index: int,
    polarity: Literal["primary", "rotated_180"] = "primary",
) -> CropRecord:
    if image.ndim not in (2, 3):
        raise ValueError("image must be grayscale or color")
    if np.asarray(mask).shape != image.shape[:2]:
        raise ValueError("mask dimensions must match image")
    points = np.asarray(keypoints_xy, dtype=np.float64)
    visible = np.asarray(visibility, dtype=np.float32)
    if points.shape != (7, 2) or visible.shape != (7,):
        raise ValueError("expected seven keypoints and seven visibility values")

    expanded = expanded_periodontal_box(
        tooth_box_xyxy,
        horizontal_margin=horizontal_margin,
        coronal_margin=coronal_margin,
        apical_margin=apical_margin,
    )
    x1, y1, x2, y2 = map(float, tooth_box_xyxy)
    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    effective_angle = angle_deg + (180.0 if polarity == "rotated_180" else 0.0)
    affine = build_rotation_letterbox_transform(
        center_xy=center,
        angle_deg=effective_angle,
        source_box_xyxy=expanded,
        output_size=input_size,
    )
    transformed = transform_points(points, affine.matrix).astype(np.float32)
    visible_indices = np.flatnonzero(visible > 0)
    outside = visible_indices[
        np.any(
            (transformed[visible_indices] < 0)
            | (transformed[visible_indices] >= input_size),
            axis=1,
        )
    ]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_180" if polarity == "rotated_180" else ""
    crop_path = output_dir / f"{image_stem}_tooth{tooth_index:02d}{suffix}.png"
    status: CropStatus = "preprocessing_failed" if len(outside) else "ok"
    if status == "ok":
        border = _border_median(image, expanded)
        crop = cv2.warpPerspective(
            image,
            affine.matrix,
            (input_size, input_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border if image.ndim == 2 else (border, border, border),
        )
        if not cv2.imwrite(str(crop_path), crop):
            raise OSError(f"failed to write crop: {crop_path}")

    return CropRecord(
        image_path=image_stem,
        tooth_index=tooth_index,
        status=status,
        angle_deg=float(effective_angle),
        matrix=affine.matrix,
        inverse=affine.inverse,
        transformed_keypoints=transformed,
        visibility=visible.copy(),
        crop_path=str(crop_path),
        expanded_box_xyxy=expanded,
        offending_landmark_indices=tuple(int(index) for index in outside),
        polarity=polarity,
    )


def build_polarity_variants(**kwargs) -> tuple[CropRecord, CropRecord]:
    primary = build_periodontal_crop(**kwargs, polarity="primary")
    rotated = build_periodontal_crop(**kwargs, polarity="rotated_180")
    return primary, rotated


def select_roots_down(records: tuple[CropRecord, CropRecord]) -> CropRecord:
    """Select the polarity whose visible root references are apical to visible CEJs."""
    if len(records) != 2:
        raise ValueError("exactly two polarity records are required")
    cej_indices = np.asarray([0, 3], dtype=np.int64)
    root_indices = np.asarray([2, 5, 6], dtype=np.int64)

    def score(record: CropRecord) -> float:
        visible_cej = cej_indices[record.visibility[cej_indices] > 0]
        visible_roots = root_indices[record.visibility[root_indices] > 0]
        if len(visible_cej) == 0 or len(visible_roots) == 0:
            return float("-inf")
        return float(
            record.transformed_keypoints[visible_roots, 1].mean()
            - record.transformed_keypoints[visible_cej, 1].mean()
        )

    scores = [score(record) for record in records]
    return records[int(np.argmax(scores))]
