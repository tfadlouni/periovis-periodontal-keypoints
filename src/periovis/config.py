from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    folds: tuple[int, ...] = (0, 1, 2, 3, 4)
    preserve_supplied_folds: bool = True


class CropConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_size: int = 512
    heatmap_size: int = 128
    horizontal_margin: float = 0.35
    coronal_margin: float = 0.25
    apical_margin: float = 0.35
    heatmap_sigma: float = 2.0
    percentile_low: float = 1.0
    percentile_high: float = 99.0
    normalization_mean: float = 0.5
    normalization_std: float = 0.25


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    variant: Literal["w32", "w48"]
    num_keypoints: int = 7
    pretrained: bool = True
    freeze_batch_norm: bool = True


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    epochs: int = 150
    batch_size: int = 4
    gradient_accumulation: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 21
    amp: bool = True


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    prck_threshold: float = 0.05
    include_failures: bool = True


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_root: Path
    output_root: Path
    segmentation_weights: Path
    data: DataConfig = Field(default_factory=DataConfig)
    crop: CropConfig = Field(default_factory=CropConfig)
    model: ModelConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @model_validator(mode="after")
    def validate_sizes(self) -> "AppConfig":
        if self.crop.input_size <= 0 or self.crop.heatmap_size <= 0:
            raise ValueError("input_size and heatmap_size must be positive")
        if self.crop.input_size % self.crop.heatmap_size != 0:
            raise ValueError("input_size must be divisible by heatmap_size")
        if not 0 <= self.crop.percentile_low < self.crop.percentile_high <= 100:
            raise ValueError("crop percentiles must satisfy 0 <= low < high <= 100")
        if self.crop.normalization_std <= 0:
            raise ValueError("normalization_std must be positive")
        if self.crop.heatmap_sigma <= 0:
            raise ValueError("heatmap_sigma must be positive")
        return self


def _resolve_path(base: Path, value: object, key: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{key} must be a filesystem path")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def load_config(path: Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")

    for key in ("dataset_root", "output_root", "segmentation_weights"):
        if key not in raw:
            raise ValueError(f"missing required configuration key: {key}")
        raw[key] = _resolve_path(config_path.parent, raw[key], key)

    return AppConfig.model_validate(raw)
