from __future__ import annotations

from torch import nn


class HeatmapHead(nn.Sequential):
    def __init__(self, in_channels: int, num_keypoints: int) -> None:
        if in_channels <= 0 or num_keypoints <= 0:
            raise ValueError("in_channels and num_keypoints must be positive")
        super().__init__(nn.Conv2d(in_channels, num_keypoints, kernel_size=1, bias=True))
