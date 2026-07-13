from pathlib import Path

import pytest

from periovis.config import load_config


def test_load_config_resolves_paths_and_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "dataset_root: ./data\n"
        "output_root: ./outputs\n"
        "segmentation_weights: ./best.pt\n"
        "model:\n  variant: w32\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.dataset_root == (tmp_path / "data").resolve()
    assert cfg.crop.input_size == 512
    assert cfg.model.num_keypoints == 7
    assert cfg.crop.heatmap_sigma == 2.0
    assert cfg.crop.percentile_low == 1.0
    assert cfg.crop.percentile_high == 99.0
    assert cfg.crop.normalization_mean == 0.5
    assert cfg.crop.normalization_std == 0.25
    assert cfg.eval.prck_threshold == 0.05


def test_config_rejects_non_divisible_heatmap_size(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "dataset_root: ./data\n"
        "output_root: ./outputs\n"
        "segmentation_weights: ./best.pt\n"
        "crop:\n  input_size: 512\n  heatmap_size: 150\n"
        "model:\n  variant: w32\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="input_size must be divisible by heatmap_size"
    ):
        load_config(cfg_file)


def test_default_folds_are_immutable_and_preserved(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "dataset_root: ./data\n"
        "output_root: ./outputs\n"
        "segmentation_weights: ./best.pt\n"
        "model:\n  variant: w48\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.data.folds == (0, 1, 2, 3, 4)
    assert cfg.data.preserve_supplied_folds is True


def test_config_rejects_invalid_intensity_settings(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text(
        "dataset_root: ./data\n"
        "output_root: ./outputs\n"
        "segmentation_weights: ./best.pt\n"
        "model:\n  variant: w32\n"
        "crop:\n  percentile_low: 99\n  percentile_high: 1\n",
        encoding="utf-8",
    )
    import pytest

    with pytest.raises(ValueError, match="percentiles"):
        load_config(cfg_file)


def test_dataset_config_is_derived_from_locked_app_config(tmp_path: Path) -> None:
    from periovis.data.dataset import dataset_config_from_app

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "dataset_root: ./data\n"
        "output_root: ./outputs\n"
        "segmentation_weights: ./best.pt\n"
        "model:\n  variant: w32\n"
        "crop:\n  heatmap_sigma: 3.0\n  percentile_low: 2.0\n"
        "  percentile_high: 98.0\n  normalization_mean: 0.4\n"
        "  normalization_std: 0.2\n",
        encoding="utf-8",
    )
    app = load_config(cfg_file)
    dataset = dataset_config_from_app(app)
    assert dataset.heatmap_sigma == 3.0
    assert dataset.percentile_low == 2.0
    assert dataset.percentile_high == 98.0
    assert dataset.mean == 0.4
    assert dataset.std == 0.2
