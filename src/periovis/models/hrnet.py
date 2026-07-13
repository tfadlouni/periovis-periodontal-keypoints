from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from periovis.models.heads import HeatmapHead

LOGGER = logging.getLogger(__name__)
_MODEL_NAMES = {"w32": "hrnet_w32", "w48": "hrnet_w48"}
_VARIANT_WIDTHS = {"w32": 32, "w48": 48}


def convert_rgb_conv_weight_to_grayscale(weight: Tensor) -> Tensor:
    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError(
            "RGB convolution weight must have shape (out_channels, 3, kH, kW)"
        )
    return weight.mean(dim=1, keepdim=True)


def _checkpoint_state(payload: Any) -> Mapping[str, Tensor]:
    if not isinstance(payload, Mapping):
        raise ValueError("HRNet checkpoint payload must be a mapping")
    state = payload.get("state_dict", payload.get("model", payload))
    if not isinstance(state, Mapping):
        raise ValueError("HRNet checkpoint state must be a mapping")
    return {
        str(key).removeprefix("module.").removeprefix("model."): value
        for key, value in state.items()
        if isinstance(value, Tensor)
    }


def _load_local_backbone(backbone: nn.Module, checkpoint_path: Path) -> float:
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    state = _checkpoint_state(payload)
    expected = backbone.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in expected and expected[key].shape == value.shape
    }
    coverage = len(compatible) / max(1, len(expected))
    if coverage < 0.95:
        raise RuntimeError(
            f"timm HRNet checkpoint coverage {coverage:.1%} is below 95%: {checkpoint_path}"
        )
    result = backbone.load_state_dict(compatible, strict=False)
    LOGGER.info(
        "loaded local timm HRNet checkpoint %s; coverage=%.1f%% missing=%s unexpected=%s",
        checkpoint_path,
        coverage * 100.0,
        result.missing_keys,
        result.unexpected_keys,
    )
    return coverage


def _convert_backbone_stem_to_grayscale(backbone: nn.Module) -> None:
    conv = getattr(backbone, "conv1", None)
    if not isinstance(conv, nn.Conv2d) or conv.in_channels != 3:
        raise ValueError("expected a three-channel timm HRNet conv1 stem")
    grayscale = nn.Conv2d(
        1,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        grayscale.weight.copy_(convert_rgb_conv_weight_to_grayscale(conv.weight))
        if conv.bias is not None and grayscale.bias is not None:
            grayscale.bias.copy_(conv.bias)
    backbone.conv1 = grayscale


def _create_timm_backbone(variant: str, pretrained: bool) -> nn.Module:
    try:
        import timm
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "timm is required for the standard HRNet-W32/W48 implementation"
        ) from exc

    model_name = _MODEL_NAMES[variant]
    environment_key = f"PERIOVIS_HRNET_{variant.upper()}_WEIGHTS"
    local_checkpoint = os.getenv(environment_key) if pretrained else None
    if pretrained:
        try:
            backbone = timm.create_model(
                model_name,
                pretrained=local_checkpoint is None,
                in_chans=3,
                num_classes=0,
                global_pool="",
            )
        except Exception as exc:
            raise RuntimeError(
                f"unable to load pretrained {model_name}; set {environment_key} "
                "to a local timm-compatible ImageNet checkpoint"
            ) from exc
        if local_checkpoint is not None:
            _load_local_backbone(backbone, Path(local_checkpoint))
        _convert_backbone_stem_to_grayscale(backbone)
        return backbone

    return timm.create_model(
        model_name,
        pretrained=False,
        in_chans=1,
        num_classes=0,
        global_pool="",
    )


class HRNetLandmarkModel(nn.Module):
    def __init__(
        self,
        variant: str,
        num_keypoints: int,
        pretrained: bool,
        freeze_batch_norm: bool,
    ) -> None:
        super().__init__()
        if variant not in _MODEL_NAMES:
            raise ValueError(f"unsupported HRNet variant: {variant}")
        if num_keypoints <= 0:
            raise ValueError("num_keypoints must be positive")
        self.variant = variant
        self.freeze_batch_norm_enabled = freeze_batch_norm
        self.backbone = _create_timm_backbone(variant, pretrained)
        self.head = HeatmapHead(_VARIANT_WIDTHS[variant], num_keypoints)
        if freeze_batch_norm:
            self.freeze_batch_norm()

    @property
    def conv1(self) -> nn.Conv2d:
        return self.backbone.conv1

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("input must have shape (N,1,H,W)")
        x = self.backbone.act1(self.backbone.bn1(self.backbone.conv1(x)))
        x = self.backbone.act2(self.backbone.bn2(self.backbone.conv2(x)))
        branches = self.backbone.stages(x)
        if not isinstance(branches, (list, tuple)) or not branches:
            raise RuntimeError(
                "timm HRNet stages did not return multi-resolution branches"
            )
        return self.head(branches[0])

    def freeze_batch_norm(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad = False

    def train(self, mode: bool = True) -> "HRNetLandmarkModel":
        super().train(mode)
        if self.freeze_batch_norm_enabled:
            self.freeze_batch_norm()
        return self


def build_hrnet(
    variant: str,
    num_keypoints: int,
    pretrained: bool,
    freeze_batch_norm: bool,
) -> nn.Module:
    return HRNetLandmarkModel(
        variant=variant,
        num_keypoints=num_keypoints,
        pretrained=pretrained,
        freeze_batch_norm=freeze_batch_norm,
    )
