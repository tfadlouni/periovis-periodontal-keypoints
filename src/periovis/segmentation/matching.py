from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from periovis.segmentation.predictor import MaskPrediction

MatchStatus = Literal[
    "mask_matched", "mask_ambiguous", "mask_missing", "segmentation_failed"
]


@dataclass(frozen=True, slots=True)
class MatchingConfig:
    minimum_score: float = 0.20
    ambiguity_margin: float = 0.03


@dataclass(frozen=True, slots=True)
class MaskMatch:
    box_index: int
    mask_index: int | None
    status: MatchStatus
    top_score: float
    second_score: float
    mask_box_iou: float
    overlap_fraction: float
    centroid_containment: float
    normalized_centroid_distance: float


def _box_mask(shape: tuple[int, int], box: np.ndarray) -> np.ndarray:
    height, width = shape
    x1, y1, x2, y2 = box.astype(float)
    x1i = max(0, min(width, int(np.floor(x1))))
    y1i = max(0, min(height, int(np.floor(y1))))
    x2i = max(0, min(width, int(np.ceil(x2))))
    y2i = max(0, min(height, int(np.ceil(y2))))
    result = np.zeros(shape, dtype=bool)
    if x2i > x1i and y2i > y1i:
        result[y1i:y2i, x1i:x2i] = True
    return result


def _metrics(mask: np.ndarray, box: np.ndarray) -> tuple[float, float, float, float, float]:
    box_region = _box_mask(mask.shape, box)
    intersection = np.logical_and(mask, box_region).sum()
    union = np.logical_or(mask, box_region).sum()
    iou = float(intersection / union) if union else 0.0
    mask_area = int(mask.sum())
    overlap_fraction = float(intersection / mask_area) if mask_area else 0.0

    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = map(float, box)
    if len(xs):
        cx, cy = float(xs.mean()), float(ys.mean())
        contained = float(x1 <= cx <= x2 and y1 <= cy <= y2)
        box_cx, box_cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        diag = float(np.hypot(x2 - x1, y2 - y1))
        centroid_distance = float(np.hypot(cx - box_cx, cy - box_cy) / diag) if diag > 0 else float("inf")
    else:
        contained = 0.0
        centroid_distance = float("inf")
    score = 0.60 * iou + 0.25 * overlap_fraction + 0.15 * contained
    return score, iou, overlap_fraction, contained, centroid_distance


def match_masks_to_boxes(
    masks: list[MaskPrediction],
    boxes: np.ndarray,
    config: MatchingConfig | None = None,
) -> list[MaskMatch]:
    cfg = config or MatchingConfig()
    box_array = np.asarray(boxes, dtype=float)
    if box_array.ndim != 2 or box_array.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4) in xyxy format")
    if not masks:
        return [
            MaskMatch(i, None, "mask_missing", 0.0, 0.0, 0.0, 0.0, 0.0, float("inf"))
            for i in range(len(box_array))
        ]

    metric_grid: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
    candidate_edges: list[tuple[float, int, int]] = []
    for box_index, box in enumerate(box_array):
        for mask_index, prediction in enumerate(masks):
            values = _metrics(np.asarray(prediction.mask, dtype=bool), box)
            metric_grid[(box_index, mask_index)] = values
            candidate_edges.append((values[0], box_index, mask_index))

    # Global score ordering enforces one-to-one use of boxes and masks.
    candidate_edges.sort(key=lambda item: (-item[0], item[1], item[2]))
    assignments: dict[int, int] = {}
    used_masks: set[int] = set()
    for score, box_index, mask_index in candidate_edges:
        if score < cfg.minimum_score:
            continue
        if box_index in assignments or mask_index in used_masks:
            continue
        assignments[box_index] = mask_index
        used_masks.add(mask_index)

    matches: list[MaskMatch] = []
    for box_index in range(len(box_array)):
        ranked = sorted(
            (
                (metric_grid[(box_index, mask_index)][0], mask_index)
                for mask_index in range(len(masks))
            ),
            reverse=True,
        )
        top_score = float(ranked[0][0]) if ranked else 0.0
        second_score = float(ranked[1][0]) if len(ranked) > 1 else 0.0
        assigned = assignments.get(box_index)
        if assigned is None:
            matches.append(
                MaskMatch(
                    box_index,
                    None,
                    "mask_missing",
                    top_score,
                    second_score,
                    0.0,
                    0.0,
                    0.0,
                    float("inf"),
                )
            )
            continue
        score, iou, overlap, contained, distance = metric_grid[(box_index, assigned)]
        status: MatchStatus = (
            "mask_ambiguous"
            if top_score - second_score < cfg.ambiguity_margin
            else "mask_matched"
        )
        matches.append(
            MaskMatch(
                box_index=box_index,
                mask_index=assigned,
                status=status,
                top_score=top_score,
                second_score=second_score,
                mask_box_iou=iou,
                overlap_fraction=overlap,
                centroid_containment=contained,
                normalized_centroid_distance=distance,
            )
        )
    return matches
