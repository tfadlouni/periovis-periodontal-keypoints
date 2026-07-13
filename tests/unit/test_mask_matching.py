import numpy as np

from periovis.segmentation.matching import MatchingConfig, match_masks_to_boxes
from periovis.segmentation.predictor import MaskPrediction


def rectangle_mask(height: int, width: int, xyxy: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    x1, y1, x2, y2 = xyxy
    mask[y1:y2, x1:x2] = True
    return mask


def test_one_to_one_matching_never_reuses_mask() -> None:
    masks = [
        MaskPrediction(rectangle_mask(100, 100, (10, 10, 45, 90)), 0.9),
        MaskPrediction(rectangle_mask(100, 100, (50, 10, 90, 90)), 0.8),
    ]
    boxes = np.array([[8, 8, 47, 92], [48, 8, 92, 92]], dtype=float)
    matches = match_masks_to_boxes(masks, boxes, MatchingConfig(minimum_score=0.1))
    assigned = [match.mask_index for match in matches if match.mask_index is not None]
    assert assigned == [0, 1]
    assert len(assigned) == len(set(assigned))
    assert all(match.status == "mask_matched" for match in matches)


def test_ambiguity_reported_when_top_scores_are_too_close() -> None:
    masks = [
        MaskPrediction(rectangle_mask(50, 50, (10, 10, 30, 40)), 0.9),
        MaskPrediction(rectangle_mask(50, 50, (11, 10, 31, 40)), 0.9),
    ]
    boxes = np.array([[10, 10, 31, 40]], dtype=float)
    matches = match_masks_to_boxes(
        masks,
        boxes,
        MatchingConfig(minimum_score=0.1, ambiguity_margin=0.1),
    )
    assert matches[0].status == "mask_ambiguous"
    assert matches[0].top_score - matches[0].second_score < 0.1


def test_missing_mask_is_explicit() -> None:
    matches = match_masks_to_boxes([], np.array([[0, 0, 10, 10]], dtype=float))
    assert matches[0].status == "mask_missing"
    assert matches[0].mask_index is None
