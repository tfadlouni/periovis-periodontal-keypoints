from pathlib import Path

import numpy as np
import pytest

from periovis.data.schemas import RotationAnnotation, ToothAnnotation
from periovis.geometry.crops import CropRecord
from scripts.preprocess_crops import (
    _axis_from_vertical_tilt,
    _failure_record,
    _pair_tooth_annotations,
    _resolve_partition_paths,
    _select_variants,
)


def _annotation(class_id: int) -> ToothAnnotation:
    keypoints = np.zeros((11, 3), dtype=np.float32)
    keypoints[:7, :2] = np.array(
        [
            [0.2, 0.2],
            [0.1, 0.3],
            [0.2, 0.8],
            [0.8, 0.2],
            [0.9, 0.3],
            [0.8, 0.8],
            [0.5, 0.8],
        ],
        dtype=np.float32,
    )
    keypoints[:7, 2] = 2
    return ToothAnnotation(
        class_id=class_id,
        bbox_xywh=np.array([0.5, 0.5, 0.5, 0.8], dtype=np.float32),
        keypoints=keypoints,
        source_path=Path("standard.txt"),
        row_number=1,
    )


def _rotation(class_id: int) -> RotationAnnotation:
    return RotationAnnotation(
        class_id=class_id,
        bbox_xywh=np.array([0.5, 0.5, 0.5, 0.8], dtype=np.float32),
        angle_degrees=5.0,
        source_path=Path("rotation.txt"),
        row_number=1,
    )


def _record(polarity: str, root_y: float) -> CropRecord:
    points = np.zeros((7, 2), dtype=np.float32)
    points[[0, 3], 1] = 20
    points[[2, 5, 6], 1] = root_y
    return CropRecord(
        image_path="case",
        tooth_index=0,
        status="ok",
        angle_deg=0.0,
        matrix=np.eye(3),
        inverse=np.eye(3),
        transformed_keypoints=points,
        visibility=np.ones(7, dtype=np.float32),
        crop_path=f"{polarity}.png",
        expanded_box_xyxy=(0, 0, 100, 100),
        polarity=polarity,
    )


def test_fold_partition_paths_are_mode_specific() -> None:
    name, images, rotations, metadata, suffix = _resolve_partition_paths(
        Path("D:/data"), partition="fold", fold=3, split="val", mode="B"
    )
    assert name == Path("mode_B") / "f3"
    assert images.as_posix().endswith("1_Experiment/standard_box/f3/val/images")
    assert rotations.as_posix().endswith("1_Experiment/rotating_box/f3/val/labels")
    assert metadata == "metadata_val.jsonl"
    assert suffix == "val"


def test_holdout_and_external_paths_are_mode_specific() -> None:
    holdout = _resolve_partition_paths(
        Path("data"), partition="holdout", fold=None, split="train", mode="A"
    )
    external = _resolve_partition_paths(
        Path("data"), partition="external", fold=None, split="train", mode="B"
    )
    assert holdout[0] == Path("mode_A") / "holdout"
    assert external[0] == Path("mode_B") / "external"


def test_pair_tooth_annotations_filters_arr_and_pls() -> None:
    annotations = [_annotation(0), _annotation(4), _annotation(2), _annotation(3)]
    rotations = [_rotation(0), _rotation(4), _rotation(2), _rotation(3)]
    pairs = _pair_tooth_annotations(annotations, rotations)
    assert [annotation.class_id for annotation, _ in pairs] == [0, 2]


def test_pair_tooth_annotations_rejects_class_mismatch() -> None:
    with pytest.raises(ValueError, match="class mismatch"):
        _pair_tooth_annotations([_annotation(0)], [_rotation(1)])


def test_mode_b_training_uses_one_roots_down_variant_but_evaluation_uses_both() -> None:
    primary = _record("primary", 80)
    inverted = _record("rotated_180", 10)
    variants = (primary, inverted)
    assert _select_variants(variants, mode="A", partition="fold", split="train") == (
        primary,
    )
    assert _select_variants(variants, mode="B", partition="fold", split="train") == (
        primary,
    )
    assert (
        _select_variants(variants, mode="B", partition="fold", split="val") == variants
    )
    assert (
        _select_variants(variants, mode="B", partition="holdout", split="train")
        == variants
    )


def test_failure_record_preserves_visible_targets_for_full_coverage() -> None:
    annotation = _annotation(0)
    record = _failure_record(
        source_image=Path("case.png"),
        tooth_index=2,
        annotation=annotation,
        rotation=_rotation(0),
        box_xyxy=np.array([10, 20, 110, 180], dtype=float),
        image_width=200,
        image_height=200,
        status="mask_missing",
        reason="none",
    )
    assert record["class_id"] == 0
    assert record["status"] == "mask_missing"
    assert record["visibility"] == [2.0] * 7
    assert record["transformed_keypoints"][6] == pytest.approx([100.0, 160.0])
    assert record["image_box_xywh_original"] == [60.0, 100.0, 100.0, 160.0]
    assert record["crop_path"] == ""


def test_vertical_tilt_is_converted_to_image_axis_for_qc() -> None:
    assert _axis_from_vertical_tilt(0.0) == pytest.approx(-90.0)
    assert _axis_from_vertical_tilt(7.5) == pytest.approx(-82.5)
    assert _axis_from_vertical_tilt(-7.5) == pytest.approx(82.5)
