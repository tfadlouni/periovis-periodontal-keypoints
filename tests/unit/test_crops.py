from pathlib import Path

import numpy as np

from periovis.geometry.crops import build_periodontal_crop


def test_visible_bone_level_outside_mask_remains_in_expanded_crop(tmp_path: Path) -> None:
    image = np.full((200, 200), 120, dtype=np.uint8)
    mask = np.zeros_like(image, dtype=bool)
    mask[50:170, 75:125] = True
    keypoints = np.array(
        [
            [78, 55], [55, 90], [85, 165],
            [122, 55], [145, 90], [115, 165], [100, 165],
        ],
        dtype=np.float32,
    )
    visibility = np.ones(7, dtype=np.float32)
    record = build_periodontal_crop(
        image=image,
        mask=mask,
        tooth_box_xyxy=(70, 45, 130, 175),
        keypoints_xy=keypoints,
        visibility=visibility,
        angle_deg=0.0,
        input_size=512,
        horizontal_margin=0.5,
        coronal_margin=0.25,
        apical_margin=0.25,
        output_dir=tmp_path,
        image_stem="case",
        tooth_index=0,
    )
    assert record.status == "ok"
    visible = record.transformed_keypoints[record.visibility > 0]
    assert np.all(visible >= 0)
    assert np.all(visible < 512)
    assert Path(record.crop_path).exists()


def test_visible_landmark_outside_expansion_fails(tmp_path: Path) -> None:
    image = np.zeros((100, 100), dtype=np.uint8)
    mask = np.zeros_like(image, dtype=bool)
    mask[30:80, 40:60] = True
    keypoints = np.zeros((7, 2), dtype=np.float32)
    keypoints[0] = [0, 0]
    visibility = np.zeros(7, dtype=np.float32)
    visibility[0] = 2
    record = build_periodontal_crop(
        image=image,
        mask=mask,
        tooth_box_xyxy=(35, 25, 65, 85),
        keypoints_xy=keypoints,
        visibility=visibility,
        angle_deg=0.0,
        input_size=128,
        horizontal_margin=0.0,
        coronal_margin=0.0,
        apical_margin=0.0,
        output_dir=tmp_path,
        image_stem="bad",
        tooth_index=0,
    )
    assert record.status == "preprocessing_failed"
    assert record.offending_landmark_indices == (0,)


def test_roots_down_selector_uses_visible_cej_and_root_positions(tmp_path: Path) -> None:
    from periovis.geometry.crops import build_polarity_variants, select_roots_down

    image = np.zeros((100, 100), dtype=np.uint8)
    mask = np.zeros_like(image, dtype=bool)
    mask[20:90, 35:65] = True
    keypoints = np.array(
        [[40, 25], [35, 40], [42, 85], [60, 25], [65, 40], [58, 85], [50, 85]],
        dtype=np.float32,
    )
    visibility = np.ones(7, dtype=np.float32)
    variants = build_polarity_variants(
        image=image,
        mask=mask,
        tooth_box_xyxy=(30, 15, 70, 95),
        keypoints_xy=keypoints,
        visibility=visibility,
        angle_deg=0.0,
        input_size=128,
        horizontal_margin=0.2,
        coronal_margin=0.1,
        apical_margin=0.1,
        output_dir=tmp_path,
        image_stem="polarity",
        tooth_index=0,
    )
    chosen = select_roots_down(variants)
    assert chosen.polarity == "primary"
