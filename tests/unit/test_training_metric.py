import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from periovis.training.engine import evaluate_loader_prck
from scripts.train_fold import _write_run_metadata


class _OneSample(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        points = np.array(
            [[8, 8], [12, 12], [16, 40], [40, 8], [36, 12], [32, 40], [60, 60]],
            dtype=np.float32,
        )
        return {
            "image": torch.zeros((1, 64, 64), dtype=torch.float32),
            "keypoints_original": torch.from_numpy(points),
            "visibility": torch.ones(7, dtype=torch.float32),
            "inverse": torch.eye(3, dtype=torch.float64),
            "image_box_xywh_original": torch.tensor(
                [32, 32, 64, 64], dtype=torch.float32
            ),
            "source_image": "image.png",
            "class_id": torch.tensor(2, dtype=torch.int64),
        }


class _FixedHeatmaps(nn.Module):
    def forward(self, images):
        heatmaps = torch.zeros((images.shape[0], 7, 16, 16), device=images.device)
        points = [(2, 2), (3, 3), (4, 10), (10, 2), (9, 3), (8, 10), (0, 0)]
        for k, (x, y) in enumerate(points):
            heatmaps[:, k, y, x] = 1.0
        return heatmaps


def test_checkpoint_metric_uses_six_reported_landmarks_not_internal_rlc() -> None:
    loader = DataLoader(_OneSample(), batch_size=1)
    score = evaluate_loader_prck(_FixedHeatmaps(), loader, torch.device("cpu"))
    assert score == pytest.approx(1.0)


def test_run_metadata_returns_the_persisted_manifest_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "train.jsonl"
    second = tmp_path / "val.jsonl"
    first.write_bytes(b"train\n")
    second.write_bytes(b"val\n")

    def fake_check_output(command, **kwargs):
        if command[:3] == ["git", "rev-parse", "HEAD"]:
            return "deadbeef\n"
        return "package==1.0\n"

    monkeypatch.setattr("scripts.train_fold.subprocess.check_output", fake_check_output)
    output = tmp_path / "run"
    digest = _write_run_metadata(
        output,
        config_payload={"model": {"variant": "w32"}},
        metadata_paths=[first, second],
    )

    expected = hashlib.sha256(first.read_bytes() + second.read_bytes()).hexdigest()
    assert digest == expected
    assert (output / "manifest.sha256").read_text(encoding="utf-8").strip() == expected
