from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from periovis.data.manifest import build_manifest
from periovis.data.validation import validate_manifest


@pytest.fixture
def sample_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": "train",
                "fold": "f0",
                "image_path": "a.png",
                "standard_label_path": "a.txt",
                "rotation_label_path": "ra.txt",
                "sha256": "hash-a",
                "width": 100,
                "height": 200,
            },
            {
                "split": "holdout",
                "fold": "holdout",
                "image_path": "b.png",
                "standard_label_path": "b.txt",
                "rotation_label_path": "rb.txt",
                "sha256": "hash-b",
                "width": 100,
                "height": 200,
            },
        ]
    )


def test_duplicate_hash_across_train_and_holdout_is_error(sample_manifest: pd.DataFrame) -> None:
    sample_manifest.loc[1, "sha256"] = sample_manifest.loc[0, "sha256"]
    report = validate_manifest(sample_manifest)
    assert report.ok is False
    assert any("cross-split duplicate" in error for error in report.errors)


def test_missing_pair_is_actionable_error(sample_manifest: pd.DataFrame) -> None:
    sample_manifest.loc[0, "rotation_label_path"] = ""
    report = validate_manifest(sample_manifest)
    assert not report.ok
    assert any("rotation_label_path" in error for error in report.errors)


def test_build_manifest_pairs_standard_and_rotation_by_stem(tmp_path: Path) -> None:
    root = tmp_path / "perio"
    std = root / "1_Experiment" / "standard_box" / "f0" / "train"
    rot = root / "1_Experiment" / "rotating_box" / "f0" / "train"
    for base in (std, rot):
        (base / "images").mkdir(parents=True)
        (base / "labels").mkdir(parents=True)
    image = np.zeros((20, 30), dtype=np.uint8)
    cv2.imwrite(str(std / "images" / "Image1.png"), image)
    cv2.imwrite(str(rot / "images" / "Image1.png"), image)
    (std / "labels" / "Image1.txt").write_text("label", encoding="utf-8")
    (rot / "labels" / "Image1.txt").write_text("rotation", encoding="utf-8")

    manifest = build_manifest(root)
    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert row["split"] == "train"
    assert row["fold"] == "f0"
    assert Path(row["standard_label_path"]).name == "Image1.txt"
    assert Path(row["rotation_label_path"]).name == "Image1.txt"
    assert row["width"] == 30
    assert row["height"] == 20
