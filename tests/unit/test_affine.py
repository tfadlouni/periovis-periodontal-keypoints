import numpy as np

from periovis.geometry.affine import build_rotation_letterbox_transform, transform_points


def test_affine_round_trip_is_subquarter_pixel() -> None:
    points = np.array([[10.5, 20.25], [200.0, 150.0]], dtype=np.float64)
    transform = build_rotation_letterbox_transform(
        center_xy=(120.0, 100.0),
        angle_deg=17.0,
        source_box_xyxy=(20.0, 10.0, 220.0, 210.0),
        output_size=512,
    )
    restored = transform_points(
        transform_points(points, transform.matrix), transform.inverse
    )
    assert np.max(np.linalg.norm(restored - points, axis=1)) <= 0.25


def test_source_box_is_contained_in_letterboxed_output() -> None:
    transform = build_rotation_letterbox_transform(
        center_xy=(50.0, 50.0),
        angle_deg=0.0,
        source_box_xyxy=(0.0, 25.0, 100.0, 75.0),
        output_size=200,
    )
    corners = np.array([[0, 25], [100, 25], [100, 75], [0, 75]], dtype=float)
    output = transform_points(corners, transform.matrix)
    assert np.all(output >= -1e-9)
    assert np.all(output <= 200 + 1e-9)
    assert output[:, 0].min() == 0
    assert output[:, 0].max() == 200
    assert output[:, 1].min() == 50
    assert output[:, 1].max() == 150
