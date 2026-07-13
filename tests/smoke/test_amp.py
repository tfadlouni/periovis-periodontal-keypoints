import pytest
import torch

from periovis.models.hrnet import build_hrnet
from periovis.training.engine import weighted_heatmap_mse


def test_pretrained_w32_amp_training_step_is_finite() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    torch.manual_seed(21)
    torch.cuda.manual_seed_all(21)

    device = torch.device("cuda")
    model = build_hrnet(
        "w32",
        7,
        pretrained=True,
        freeze_batch_norm=True,
    ).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda")

    probe_parameter = next(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    parameter_before = probe_parameter.detach().clone()

    images = torch.randn(
        1,
        1,
        128,
        128,
        device=device,
        dtype=torch.float32,
    ).clamp(-2.0, 2.0)

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast("cuda", dtype=torch.float16):
        output = model(images)
        targets = torch.zeros_like(output, dtype=torch.float32)
        weights = torch.ones(
            output.shape[:2],
            device=device,
            dtype=torch.float32,
        )
        loss = weighted_heatmap_mse(output, targets, weights)

    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    scaler.step(optimizer)
    scaler.update()

    assert not torch.equal(parameter_before, probe_parameter.detach())