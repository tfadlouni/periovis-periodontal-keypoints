import numpy as np

from periovis.geometry.flips import horizontal_flip_keypoints


def test_horizontal_flip_reorders_seven_landmarks() -> None:
    points = np.array(
        [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6]],
        dtype=np.float32,
    )
    visibility = np.arange(7, dtype=np.float32)
    flipped, flipped_visibility = horizontal_flip_keypoints(points, visibility, width=10)
    expected_order = [3, 4, 5, 0, 1, 2, 6]
    np.testing.assert_allclose(flipped[:, 0], 9 - points[expected_order, 0])
    np.testing.assert_allclose(flipped[:, 1], points[expected_order, 1])
    np.testing.assert_array_equal(flipped_visibility, visibility[expected_order])


def test_horizontal_flip_does_not_mutate_inputs() -> None:
    points = np.ones((7, 2), dtype=np.float32)
    visibility = np.ones(7, dtype=np.float32)
    original_points = points.copy()
    original_visibility = visibility.copy()
    horizontal_flip_keypoints(points, visibility, width=10)
    np.testing.assert_array_equal(points, original_points)
    np.testing.assert_array_equal(visibility, original_visibility)
