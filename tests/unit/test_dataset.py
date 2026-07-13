from pathlib import Path

import cv2
import numpy as np
import torch

from periovis.data.dataset import DatasetConfig, PeriodontalCropDataset


def make_record(tmp_path: Path) -> dict[str, object]:
    image_path = tmp_path / "crop.png"
    image = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    cv2.imwrite(str(image_path), image)
    points = np.array(
        [[5, 10], [10, 15], [15, 20], [40, 10], [45, 15], [50, 20], [32, 50]],
        dtype=float,
    )
    return {
        "crop_path": str(image_path),
        "status": "ok",
        "transformed_keypoints": points.tolist(),
        "visibility": [2, 2, 2, 2, 2, 2, 2],
        "inverse": np.eye(3).tolist(),
        "tooth_index": 0,
        "class_id": 0,
    }


def test_dataset_is_deterministic_for_same_seed_and_index(tmp_path: Path) -> None:
    config = DatasetConfig(input_size=64, heatmap_size=16, seed=21, flip_probability=0.5)
    dataset = PeriodontalCropDataset([make_record(tmp_path)], config, training=True)
    first = dataset[0]
    second = dataset[0]
    torch.testing.assert_close(first["image"], second["image"])
    torch.testing.assert_close(first["heatmaps"], second["heatmaps"])
    torch.testing.assert_close(first["keypoints_crop"], second["keypoints_crop"])


def test_forced_horizontal_flip_remaps_seven_and_derives_six(tmp_path: Path) -> None:
    record = make_record(tmp_path)
    config = DatasetConfig(
        input_size=64,
        heatmap_size=16,
        seed=1,
        flip_probability=1.0,
        brightness=0.0,
        contrast=0.0,
        gamma=0.0,
        noise_std=0.0,
        residual_rotation_deg=0.0,
        translation_fraction=0.0,
        scale_fraction=0.0,
    )
    sample = PeriodontalCropDataset([record], config, training=True)[0]
    original = np.asarray(record["transformed_keypoints"], dtype=float)
    order = [3, 4, 5, 0, 1, 2, 6]
    expected = original[order].copy()
    expected[:, 0] = 63 - expected[:, 0]
    np.testing.assert_allclose(sample["keypoints_crop"].numpy(), expected, atol=1e-5)
    expected_six = expected[[0, 1, 6, 3, 4, 6]]
    np.testing.assert_allclose(sample["metadata"]["reported_keypoints_crop"], expected_six)
