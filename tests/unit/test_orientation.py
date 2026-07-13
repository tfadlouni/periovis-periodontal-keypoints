import cv2
import numpy as np
import pytest

from periovis.geometry.orientation import estimate_axis_deg, wrapped_angle_error_deg


@pytest.mark.parametrize("angle", [-35.0, 0.0, 42.0])
def test_rotated_ellipse_orientation_is_within_one_degree(angle: float) -> None:
    mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.ellipse(mask, (128, 128), (70, 25), angle, 0, 360, 1, -1)
    # Add a distractor component; largest-component filtering should remove it.
    cv2.circle(mask, (20, 20), 4, 1, -1)
    predicted = estimate_axis_deg(mask)
    assert wrapped_angle_error_deg(predicted, angle) <= 1.0


def test_empty_mask_raises() -> None:
    with pytest.raises(ValueError, match="foreground"):
        estimate_axis_deg(np.zeros((20, 20), dtype=np.uint8))
