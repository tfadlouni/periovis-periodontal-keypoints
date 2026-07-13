from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from periovis.data.dataset import DatasetConfig
from periovis.evaluation.evaluator import Evaluator
from periovis.evaluation.exports import export_evaluation


class KnownHeatmapModel(nn.Module):
    def __init__(self, points_heatmap: np.ndarray, size: int = 16) -> None:
        super().__init__()
        heatmaps = torch.zeros(7, size, size)
        for index, (x, y) in enumerate(points_heatmap):
            heatmaps[index, int(y), int(x)] = 1.0
        self.register_buffer("known", heatmaps)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.known.unsqueeze(0).repeat(images.shape[0], 1, 1, 1)


def test_end_to_end_decodes_inverse_maps_and_derives_single_root_six(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "crop.png"
    cv2.imwrite(str(image_path), np.zeros((64, 64), dtype=np.uint8))
    points_crop = np.array(
        [[8, 8], [12, 12], [20, 40], [48, 8], [44, 12], [40, 40], [32, 52]],
        dtype=float,
    )
    record = {
        "source_image": "Image1.png",
        "crop_path": str(image_path),
        "status": "ok",
        "polarity": "primary",
        "tooth_index": 0,
        "class_id": 0,
        "transformed_keypoints": points_crop.tolist(),
        "visibility": [2] * 7,
        "inverse": np.eye(3).tolist(),
        "image_box_xywh_original": [32, 32, 40, 56],
        "angle_deg": 0.0,
    }
    model = KnownHeatmapModel(points_crop / 4.0)
    evaluator = Evaluator(
        model=model,
        dataset_config=DatasetConfig(
            input_size=64,
            heatmap_size=16,
            mean=0.0,
            std=1.0,
            flip_probability=0.0,
        ),
        device=torch.device("cpu"),
    )
    report = evaluator.evaluate([record], mode="A")
    predicted = report.predictions.sort_values("landmark_index")
    expected_six = points_crop[[0, 1, 6, 3, 4, 6]]
    np.testing.assert_allclose(
        predicted[["pred_x", "pred_y"]].to_numpy(), expected_six, atol=1e-4
    )
    assert report.metrics["prck005_overall_full_coverage"] == 1.0
    assert report.metrics["prck005_numerator"] == [1, 1, 1, 1, 1, 1]
    assert report.metrics["prck005_denominator"] == [1, 1, 1, 1, 1, 1]


def test_full_coverage_counts_failed_preprocessing_landmarks(tmp_path: Path) -> None:
    image_path = tmp_path / "crop.png"
    cv2.imwrite(str(image_path), np.zeros((64, 64), dtype=np.uint8))
    points_crop = np.array(
        [[8, 8], [12, 12], [20, 40], [48, 8], [44, 12], [40, 40], [32, 52]],
        dtype=float,
    )
    successful = {
        "source_image": "Image1.png",
        "crop_path": str(image_path),
        "status": "ok",
        "polarity": "primary",
        "tooth_index": 0,
        "class_id": 0,
        "transformed_keypoints": points_crop.tolist(),
        "visibility": [2] * 7,
        "inverse": np.eye(3).tolist(),
        "image_box_xywh_original": [32, 32, 40, 56],
        "angle_deg": 0.0,
    }
    failed = {
        "source_image": "Image1.png",
        "crop_path": "",
        "status": "mask_missing",
        "polarity": "primary",
        "tooth_index": 1,
        "class_id": 0,
        "transformed_keypoints": (points_crop + np.array([64.0, 0.0])).tolist(),
        "visibility": [2] * 7,
        "inverse": np.eye(3).tolist(),
        "image_box_xywh_original": [96, 32, 40, 56],
        "angle_deg": 0.0,
    }
    evaluator = Evaluator(
        model=KnownHeatmapModel(points_crop / 4.0),
        dataset_config=DatasetConfig(
            input_size=64,
            heatmap_size=16,
            mean=0.0,
            std=1.0,
            flip_probability=0.0,
        ),
        device=torch.device("cpu"),
        include_failures=True,
    )

    report = evaluator.evaluate([successful, failed], mode="A")

    assert report.metrics["coverage"] == 0.5
    assert report.metrics["expected_visible_landmarks"] == 12
    assert report.metrics["predicted_visible_landmarks"] == 6
    assert report.metrics["prck005_numerator"] == [1, 1, 1, 1, 1, 1]
    assert report.metrics["prck005_denominator"] == [2, 2, 2, 2, 2, 2]
    assert report.metrics["prck005_overall_full_coverage"] == 0.5
    assert report.metrics["prck005_overall_matched_only"] == 1.0


def test_evaluation_export_writes_original_image_qc_overlay(tmp_path: Path) -> None:
    source_path = tmp_path / "source.png"
    crop_path = tmp_path / "crop.png"
    cv2.imwrite(str(source_path), np.zeros((64, 64), dtype=np.uint8))
    cv2.imwrite(str(crop_path), np.zeros((64, 64), dtype=np.uint8))
    points = np.array(
        [[8, 8], [12, 12], [20, 40], [48, 8], [44, 12], [40, 40], [32, 52]],
        dtype=float,
    )
    record = {
        "source_image": str(source_path),
        "crop_path": str(crop_path),
        "status": "ok",
        "polarity": "primary",
        "tooth_index": 0,
        "class_id": 0,
        "transformed_keypoints": points.tolist(),
        "visibility": [2] * 7,
        "inverse": np.eye(3).tolist(),
        "image_box_xywh_original": [32, 32, 40, 56],
    }
    report = Evaluator(
        model=KnownHeatmapModel(points / 4.0),
        dataset_config=DatasetConfig(
            input_size=64, heatmap_size=16, mean=0.0, std=1.0, flip_probability=0.0
        ),
        device=torch.device("cpu"),
    ).evaluate([record], mode="A")

    outputs = export_evaluation(report, tmp_path / "evaluation")

    assert outputs["metrics"].is_file()
    assert outputs["csv"].is_file()
    assert outputs["qc"].is_dir()
    overlays = list(outputs["qc"].glob("*.png"))
    assert len(overlays) == 1
    assert cv2.imread(str(overlays[0])) is not None
