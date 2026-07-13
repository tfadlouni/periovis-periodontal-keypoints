from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from periovis.geometry.crops import CropRecord


def save_crop_qc(
    *,
    image: np.ndarray,
    mask: np.ndarray,
    tooth_box_xyxy: tuple[float, float, float, float],
    axis_deg: float,
    keypoints_xy: np.ndarray,
    record: CropRecord,
    output_path: Path,
) -> None:
    original = image.copy()
    if original.ndim == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    overlay = original.copy()
    overlay[np.asarray(mask, dtype=bool)] = (255, 0, 0)
    original = cv2.addWeighted(original, 0.7, overlay, 0.3, 0)
    x1, y1, x2, y2 = map(int, tooth_box_xyxy)
    cv2.rectangle(original, (x1, y1), (x2, y2), (0, 255, 255), 2)
    ex1, ey1, ex2, ey2 = map(int, record.expanded_box_xyxy)
    cv2.rectangle(original, (ex1, ey1), (ex2, ey2), (255, 255, 0), 2)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    theta = np.deg2rad(axis_deg)
    direction = (int(70 * np.cos(theta)), int(70 * np.sin(theta)))
    cv2.line(
        original,
        (center[0] - direction[0], center[1] - direction[1]),
        (center[0] + direction[0], center[1] + direction[1]),
        (0, 0, 255),
        2,
    )
    for index, point in enumerate(np.asarray(keypoints_xy)):
        cv2.circle(original, tuple(np.rint(point).astype(int)), 3, (0, 255, 0), -1)
        cv2.putText(original, str(index), tuple(np.rint(point).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    crop = cv2.imread(record.crop_path, cv2.IMREAD_COLOR) if record.status == "ok" else np.zeros((512, 512, 3), dtype=np.uint8)
    for index, point in enumerate(record.transformed_keypoints):
        if record.visibility[index] > 0:
            cv2.circle(crop, tuple(np.rint(point).astype(int)), 4, (0, 255, 0), -1)
            cv2.putText(crop, str(index), tuple(np.rint(point).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    target_height = max(original.shape[0], crop.shape[0])
    def pad_to(image_part: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(image_part, 0, target_height - image_part.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0)
    sheet = np.concatenate([pad_to(original), pad_to(crop)], axis=1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise OSError(f"failed to write QC sheet: {output_path}")
