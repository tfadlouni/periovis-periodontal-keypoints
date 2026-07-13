import pytest
import torch

from periovis.models.hrnet import build_hrnet


def test_w32_forward_backward_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda")
    model = build_hrnet("w32", 7, pretrained=False, freeze_batch_norm=True).to(device)
    image = torch.randn(1, 1, 128, 128, device=device)
    output = model(image)
    loss = output.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
