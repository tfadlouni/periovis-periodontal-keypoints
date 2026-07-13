from __future__ import annotations

import torch


def _as_batched(heatmaps: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if heatmaps.ndim == 3:
        return heatmaps.unsqueeze(0), True
    if heatmaps.ndim == 4:
        return heatmaps, False
    raise ValueError("heatmaps must have shape (K,H,W) or (B,K,H,W)")


def decode_argmax(heatmaps: torch.Tensor) -> torch.Tensor:
    batched, squeezed = _as_batched(heatmaps)
    b, k, h, w = batched.shape
    flat = batched.reshape(b, k, -1)
    indices = flat.argmax(dim=-1)
    x = (indices % w).to(dtype=batched.dtype)
    y = torch.div(indices, w, rounding_mode="floor").to(dtype=batched.dtype)
    coords = torch.stack((x, y), dim=-1)
    return coords[0] if squeezed else coords


def decode_dark(heatmaps: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    batched, squeezed = _as_batched(heatmaps)
    coords = decode_argmax(batched).clone()
    log_maps = torch.log(torch.clamp(batched, min=eps))
    b, k, h, w = batched.shape
    for batch_index in range(b):
        for keypoint_index in range(k):
            x = int(coords[batch_index, keypoint_index, 0].item())
            y = int(coords[batch_index, keypoint_index, 1].item())
            if x <= 0 or x >= w - 1 or y <= 0 or y >= h - 1:
                continue
            patch = log_maps[batch_index, keypoint_index]
            dx = 0.5 * (patch[y, x + 1] - patch[y, x - 1])
            dy = 0.5 * (patch[y + 1, x] - patch[y - 1, x])
            dxx = patch[y, x + 1] - 2.0 * patch[y, x] + patch[y, x - 1]
            dyy = patch[y + 1, x] - 2.0 * patch[y, x] + patch[y - 1, x]
            dxy = 0.25 * (
                patch[y + 1, x + 1]
                - patch[y + 1, x - 1]
                - patch[y - 1, x + 1]
                + patch[y - 1, x - 1]
            )
            hessian = torch.stack(
                (torch.stack((dxx, dxy)), torch.stack((dxy, dyy)))
            )
            gradient = torch.stack((dx, dy))
            determinant = torch.det(hessian)
            if torch.isfinite(determinant) and torch.abs(determinant) > 1e-12:
                offset = -torch.linalg.solve(hessian, gradient)
                if torch.isfinite(offset).all() and torch.max(torch.abs(offset)) <= 1.5:
                    coords[batch_index, keypoint_index] += offset
    return coords[0] if squeezed else coords
