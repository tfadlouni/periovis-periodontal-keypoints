from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from periovis.data.dataset import DatasetConfig
from periovis.evaluation.evaluator import Evaluator
from periovis.training.reproducibility import set_global_seed


class FixedModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = torch.zeros(images.shape[0], 7, 16, 16, device=images.device)
        output[:, :, 8, 8] = 1.0
        return output


def test_deterministic_evaluation_is_repeatable(tmp_path: Path) -> None:
    set_global_seed(21)
    crop = tmp_path / "crop.png"
    cv2.imwrite(str(crop), np.zeros((64, 64), dtype=np.uint8))
    record = {
        "source_image": "same.png",
        "crop_path": str(crop),
        "status": "ok",
        "polarity": "primary",
        "tooth_index": 0,
        "class_id": 0,
        "transformed_keypoints": [[32, 32]] * 7,
        "visibility": [2] * 7,
        "inverse": np.eye(3).tolist(),
        "image_box_xywh_original": [32, 32, 40, 40],
    }
    evaluator = Evaluator(
        model=FixedModel(),
        dataset_config=DatasetConfig(input_size=64, heatmap_size=16, mean=0.0, std=1.0),
        device=torch.device("cpu"),
    )
    first = evaluator.evaluate([record], mode="A")
    second = evaluator.evaluate([record], mode="A")
    np.testing.assert_allclose(
        first.predictions[["pred_x", "pred_y"]].to_numpy(),
        second.predictions[["pred_x", "pred_y"]].to_numpy(),
        atol=1e-7,
    )
    assert first.metrics == second.metrics
