import torch
from torch import nn

from periovis.models.hrnet import build_hrnet, convert_rgb_conv_weight_to_grayscale


def test_hrnet_w32_output_shape() -> None:
    model = build_hrnet("w32", 7, pretrained=False, freeze_batch_norm=True)
    with torch.no_grad():
        output = model(torch.randn(1, 1, 512, 512))
    assert output.shape == (1, 7, 128, 128)


def test_hrnet_w48_output_shape() -> None:
    model = build_hrnet("w48", 7, pretrained=False, freeze_batch_norm=True)
    with torch.no_grad():
        output = model(torch.randn(1, 1, 256, 256))
    assert output.shape == (1, 7, 64, 64)


def test_rgb_conv_conversion_is_channel_mean() -> None:
    rgb = torch.arange(2 * 3 * 3 * 3, dtype=torch.float32).reshape(2, 3, 3, 3)
    grayscale = convert_rgb_conv_weight_to_grayscale(rgb)
    torch.testing.assert_close(grayscale, rgb.mean(dim=1, keepdim=True))


def test_frozen_batch_norm_remains_eval_after_train() -> None:
    model = build_hrnet("w32", 7, pretrained=False, freeze_batch_norm=True)
    model.train()
    batch_norms = [
        module for module in model.modules() if isinstance(module, nn.BatchNorm2d)
    ]
    assert batch_norms
    assert all(not module.training for module in batch_norms)
    assert all(
        not parameter.requires_grad
        for module in batch_norms
        for parameter in module.parameters()
    )


def test_model_uses_standard_hrnet_stage_depths() -> None:
    model = build_hrnet("w32", 7, pretrained=False, freeze_batch_norm=True)
    assert len(model.backbone.layer1) == 4
    assert len(model.backbone.stage2) == 1
    assert len(model.backbone.stage3) == 4
    assert len(model.backbone.stage4) == 3


def test_pretrained_rgb_stem_is_averaged_to_grayscale(monkeypatch) -> None:
    import timm

    original_create_model = timm.create_model

    def fake_create_model(name, *, pretrained, in_chans, num_classes, global_pool):
        assert pretrained is True
        assert in_chans == 3
        backbone = original_create_model(
            name,
            pretrained=False,
            in_chans=3,
            num_classes=num_classes,
            global_pool=global_pool,
        )
        with torch.no_grad():
            backbone.conv1.weight[:, 0].fill_(1.0)
            backbone.conv1.weight[:, 1].fill_(2.0)
            backbone.conv1.weight[:, 2].fill_(3.0)
        return backbone

    monkeypatch.delenv("PERIOVIS_HRNET_W32_WEIGHTS", raising=False)
    monkeypatch.setattr(timm, "create_model", fake_create_model)
    model = build_hrnet("w32", 7, pretrained=True, freeze_batch_norm=True)
    assert model.backbone.conv1.in_channels == 1
    torch.testing.assert_close(
        model.backbone.conv1.weight,
        torch.full_like(model.backbone.conv1.weight, 2.0),
    )
