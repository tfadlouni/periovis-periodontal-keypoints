from pathlib import Path

import numpy as np
import pytest

from periovis.data.labels import (
    derive_reported_keypoints,
    parse_rotation_label,
    parse_segmentation_label,
    parse_standard_label,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


def test_standard_label_has_eleven_keypoints() -> None:
    annotations = parse_standard_label(FIXTURES / "standard_label.txt")
    assert len(annotations) == 1
    assert annotations[0].keypoints.shape == (11, 3)
    assert annotations[0].keypoints.dtype == np.float32


def test_single_root_uses_rlc_for_both_reported_roots() -> None:
    ann = parse_standard_label(FIXTURES / "standard_label.txt")[0]
    six = derive_reported_keypoints(ann)
    np.testing.assert_allclose(six.xy[2], ann.keypoints[6, :2])
    np.testing.assert_allclose(six.xy[5], ann.keypoints[6, :2])
    assert six.source_indices.tolist() == [0, 1, 6, 3, 4, 6]


def test_rotation_and_segmentation_parsers() -> None:
    rotation = parse_rotation_label(FIXTURES / "rotation_label.txt")[0]
    polygon = parse_segmentation_label(FIXTURES / "segmentation_label.txt")[0]
    assert rotation.angle_degrees == pytest.approx(2.7865165013726907)
    assert polygon.points.shape[1] == 2
    assert polygon.points.shape[0] >= 3


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("\n", "empty row"),
        ("0 " + " ".join(["x"] * 37), "nonnumeric"),
        ("0 " + " ".join(["0"] * 36), "38 tokens"),
        ("0 1.2 0.5 0.2 0.2 " + " ".join(["0 0 0"] * 11), "normalized"),
    ],
)
def test_malformed_standard_rows_include_file_and_row(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "bad.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        parse_standard_label(path)
    text = str(error.value)
    assert "bad.txt:1" in text
    assert message in text


def test_invalid_tooth_class_is_rejected_for_reported_landmarks() -> None:
    from periovis.constants import reported_keypoint_indices

    with pytest.raises(ValueError, match="unsupported tooth class"):
        reported_keypoint_indices(4)
