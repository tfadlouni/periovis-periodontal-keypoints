import json
from pathlib import Path

import numpy as np

from periovis.evaluation.metrics import paper_prck

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_paper_prck_uses_image_mean_box_diagonal_and_strict_boundary() -> None:
    boxes = [np.array([[0, 0, 60, 80], [0, 0, 120, 160]], dtype=float)]
    # Mean dimensions are 90 x 120, diagonal 150, threshold distance 7.5.
    targets = [np.zeros((2, 1, 2), dtype=float)]
    predictions = [np.array([[[7.49, 0]], [[7.5, 0]]], dtype=float)]
    visibility = [np.ones((2, 1), dtype=float)]
    result = paper_prck(predictions, targets, boxes, visibility, threshold=0.05)
    assert result.numerator.tolist() == [1]
    assert result.denominator.tolist() == [2]
    assert result.overall == 0.5


def test_repository_parity_fixture_for_seven_and_six_points() -> None:
    fixture = json.loads((FIXTURES / "prck_parity.json").read_text(encoding="utf-8"))
    predictions = [np.asarray(fixture["predictions"], dtype=float)]
    targets = [np.asarray(fixture["targets"], dtype=float)]
    visibility = [np.asarray(fixture["visibility"], dtype=float)]
    boxes = [np.asarray(fixture["boxes_xywh"], dtype=float)]
    seven = paper_prck(predictions, targets, boxes, visibility, threshold=0.05)
    assert seven.numerator.tolist() == fixture["expected_seven_numerator"]
    assert seven.denominator.tolist() == fixture["expected_seven_denominator"]
    six_indices = [0, 1, 6, 3, 4, 6]
    six = paper_prck(
        [predictions[0][:, six_indices]],
        [targets[0][:, six_indices]],
        boxes,
        [visibility[0][:, six_indices]],
        threshold=0.05,
    )
    assert six.numerator.tolist() == fixture["expected_six_numerator"]
    assert six.denominator.tolist() == fixture["expected_six_denominator"]


def test_matched_only_can_use_all_target_boxes_for_paper_normalization() -> None:
    target = [np.zeros((1, 1, 2), dtype=float)]
    prediction = [np.array([[[2.0, 0.0]]], dtype=float)]
    matched_box = [np.array([[0.0, 0.0, 10.0, 10.0]], dtype=float)]
    all_boxes = [
        np.array(
            [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 100.0, 100.0]],
            dtype=float,
        )
    ]
    visibility = [np.ones((1, 1), dtype=int)]

    matched_only_scale = paper_prck(
        prediction, target, matched_box, visibility, threshold=0.05
    )
    paper_image_scale = paper_prck(
        prediction,
        target,
        matched_box,
        visibility,
        threshold=0.05,
        normalization_boxes=all_boxes,
    )

    assert matched_only_scale.overall == 0.0
    assert paper_image_scale.overall == 1.0
