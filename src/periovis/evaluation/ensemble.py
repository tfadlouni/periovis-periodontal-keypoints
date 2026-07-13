from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from periovis.models.hrnet import build_hrnet


class EnsembleHeatmapModel(nn.Module):
    def __init__(self, models: list[nn.Module]) -> None:
        super().__init__()
        if not models:
            raise ValueError("ensemble requires at least one model")
        self.models = nn.ModuleList(models)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.stack([model(images) for model in self.models], dim=0).mean(dim=0)


def load_landmark_model(
    checkpoint: Path, *, variant: str, keypoints: int, freeze_bn: bool
) -> nn.Module:
    model = build_hrnet(variant, keypoints, False, freeze_bn)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload.get("model", payload))
    return model
