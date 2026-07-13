from __future__ import annotations

import torch


def generate_gaussian_heatmaps(
    points: torch.Tensor,
    visibility: torch.Tensor,
    *,
    size: int,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (K, 2)")
    if visibility.shape != (points.shape[0],):
        raise ValueError("visibility must have shape (K,)")
    if size <= 0 or sigma <= 0:
        raise ValueError("size and sigma must be positive")
    device = points.device
    dtype = points.dtype
    y, x = torch.meshgrid(
        torch.arange(size, device=device, dtype=dtype),
        torch.arange(size, device=device, dtype=dtype),
        indexing="ij",
    )
    dx = x.unsqueeze(0) - points[:, 0].view(-1, 1, 1)
    dy = y.unsqueeze(0) - points[:, 1].view(-1, 1, 1)
    heatmaps = torch.exp(-(dx.square() + dy.square()) / (2.0 * sigma * sigma))
    weights = (visibility > 0).to(dtype=dtype)
    heatmaps = heatmaps * weights.view(-1, 1, 1)
    return heatmaps, weights
