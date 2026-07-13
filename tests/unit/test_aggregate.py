from __future__ import annotations

import json
from pathlib import Path

import pytest

from periovis.evaluation.aggregate import (
    aggregate_fold_results,
    canonical_config_hash,
    validate_run_index,
)


def _fold(overall: float, numerator: list[int], denominator: list[int]) -> dict[str, object]:
    per_landmark = [n / d if d else 0.0 for n, d in zip(numerator, denominator, strict=True)]
    return {
        "prck005_overall_full_coverage": overall,
        "prck005_per_landmark_full_coverage": per_landmark,
        "prck005_numerator": numerator,
        "prck005_denominator": denominator,
    }


def test_aggregate_reports_macro_and_pooled_prck_separately() -> None:
    folds = [
        _fold(0.5, [1, 1, 1, 1, 1, 0], [2, 2, 2, 2, 2, 2]),
        _fold(0.75, [3, 3, 3, 3, 3, 3], [4, 4, 4, 4, 4, 4]),
        _fold(1.0, [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]),
        _fold(0.0, [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]),
        _fold(0.5, [2, 2, 2, 2, 2, 2], [4, 4, 4, 4, 4, 4]),
    ]

    result = aggregate_fold_results(folds)

    assert result["macro_fold_distribution"]["values"] == [0.5, 0.75, 1.0, 0.0, 0.5]
    assert result["macro_fold_distribution"]["mean"] == pytest.approx(0.55)
    assert result["pooled_counts"]["numerator"] == [7, 7, 7, 7, 7, 6]
    assert result["pooled_counts"]["denominator"] == [12, 12, 12, 12, 12, 12]
    assert result["pooled_prck005"]["overall"] == pytest.approx(41 / 72)
    assert result["pooled_prck005"]["per_landmark"][0] == pytest.approx(7 / 12)
    assert result["per_landmark_macro_fold_distribution"][0]["landmark_index"] == 0
    assert "macro" in result["definitions"]["macro_fold_distribution"].lower()
    assert "pooled" in result["definitions"]["pooled_prck005"].lower()


def test_aggregate_rejects_inconsistent_landmark_lengths() -> None:
    bad = _fold(0.5, [1] * 5, [2] * 5)
    with pytest.raises(ValueError, match="same number of landmarks"):
        aggregate_fold_results([_fold(0.5, [1] * 6, [2] * 6), bad])


def test_config_hash_is_canonical() -> None:
    assert canonical_config_hash({"b": 2, "a": {"x": 1}}) == canonical_config_hash(
        {"a": {"x": 1}, "b": 2}
    )


def test_validate_run_index_checks_hash_and_checkpoint_files(tmp_path: Path) -> None:
    checkpoint = tmp_path / "fold0.pt"
    checkpoint.write_bytes(b"weights")
    config_hash = canonical_config_hash({"model": {"variant": "w32"}})
    index_path = tmp_path / "run_index.json"
    index_path.write_text(
        json.dumps(
            {"config_hash": config_hash, "mode": "B", "checkpoints": [str(checkpoint)]}
        ),
        encoding="utf-8-sig",
    )

    paths = validate_run_index(
        index_path, expected_config_hash=config_hash, expected_mode="B"
    )
    assert paths == [checkpoint]

    with pytest.raises(ValueError, match="configuration hash mismatch"):
        validate_run_index(index_path, expected_config_hash="0" * 64, expected_mode="B")

    with pytest.raises(ValueError, match="run mode mismatch"):
        validate_run_index(index_path, expected_config_hash=config_hash, expected_mode="A")


def test_validate_run_index_rejects_checkpoint_resolved_config_mismatch(tmp_path: Path) -> None:
    import yaml
    from periovis.evaluation.aggregate import validate_checkpoint_config_hashes

    run_dir = tmp_path / "fold0"
    run_dir.mkdir()
    checkpoint = run_dir / "best_prck005.pt"
    checkpoint.write_bytes(b"weights")
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump({"model": {"variant": "w48"}}), encoding="utf-8"
    )
    expected_hash = canonical_config_hash({"model": {"variant": "w32"}})

    with pytest.raises(ValueError, match="checkpoint configuration hash mismatch"):
        validate_checkpoint_config_hashes([checkpoint], expected_config_hash=expected_hash)
