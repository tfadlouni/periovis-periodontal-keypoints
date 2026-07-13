import pytest
import torch

from periovis.models.hrnet import build_hrnet


def test_w32_amp_has_finite_loss_and_gradients() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda")
    model = build_hrnet("w32", 7, pretrained=False, freeze_batch_norm=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(torch.randn(1, 1, 128, 128, device=device))
        loss = output.square().mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
