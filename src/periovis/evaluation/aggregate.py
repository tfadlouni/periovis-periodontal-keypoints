from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


def canonical_config_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _distribution(values: Sequence[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("at least one fold result is required")
    return {
        "values": array.tolist(),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def aggregate_fold_results(fold_metrics: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    if not fold_metrics:
        raise ValueError("at least one fold result is required")

    lengths = {
        len(metrics["prck005_numerator"])
        for metrics in fold_metrics
    } | {
        len(metrics["prck005_denominator"])
        for metrics in fold_metrics
    } | {
        len(metrics["prck005_per_landmark_full_coverage"])
        for metrics in fold_metrics
    }
    if len(lengths) != 1:
        raise ValueError("all folds must contain the same number of landmarks")
    landmark_count = lengths.pop()

    macro_values = [float(metrics["prck005_overall_full_coverage"]) for metrics in fold_metrics]
    numerators = np.asarray([metrics["prck005_numerator"] for metrics in fold_metrics], dtype=np.int64)
    denominators = np.asarray([metrics["prck005_denominator"] for metrics in fold_metrics], dtype=np.int64)
    per_landmark_values = np.asarray(
        [metrics["prck005_per_landmark_full_coverage"] for metrics in fold_metrics],
        dtype=float,
    )

    pooled_numerator = numerators.sum(axis=0)
    pooled_denominator = denominators.sum(axis=0)
    pooled_per_landmark = np.divide(
        pooled_numerator,
        pooled_denominator,
        out=np.zeros(landmark_count, dtype=float),
        where=pooled_denominator > 0,
    )
    total_denominator = int(pooled_denominator.sum())
    pooled_overall = (
        float(pooled_numerator.sum() / total_denominator) if total_denominator > 0 else 0.0
    )

    return {
        "fold_count": len(fold_metrics),
        "definitions": {
            "macro_fold_distribution": (
                "Macro distribution of each fold's overall PRCK@0.05; every fold contributes equally."
            ),
            "pooled_prck005": (
                "Pooled PRCK@0.05 computed from summed correct-landmark numerators and summed visible-landmark denominators; percentages are never averaged."
            ),
        },
        "macro_fold_distribution": _distribution(macro_values),
        "per_landmark_macro_fold_distribution": [
            {"landmark_index": index, **_distribution(per_landmark_values[:, index].tolist())}
            for index in range(landmark_count)
        ],
        "pooled_counts": {
            "numerator": pooled_numerator.tolist(),
            "denominator": pooled_denominator.tolist(),
            "total_numerator": int(pooled_numerator.sum()),
            "total_denominator": total_denominator,
        },
        "pooled_prck005": {
            "overall": pooled_overall,
            "per_landmark": pooled_per_landmark.tolist(),
        },
    }


def validate_run_index(
    index_path: Path, *, expected_config_hash: str, expected_mode: str | None = None
) -> list[Path]:
    path = Path(index_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    actual_hash = str(payload.get("config_hash", ""))
    if actual_hash != expected_config_hash:
        raise ValueError(
            "configuration hash mismatch: "
            f"run index has {actual_hash or '<missing>'}, expected {expected_config_hash}"
        )
    if expected_mode is not None:
        actual_mode = str(payload.get("mode", ""))
        if actual_mode != expected_mode:
            raise ValueError(
                "run mode mismatch: "
                f"run index has {actual_mode or '<missing>'}, expected {expected_mode}"
            )
    checkpoint_values = payload.get("checkpoints")
    if not isinstance(checkpoint_values, list) or not checkpoint_values:
        raise ValueError("run index must contain a non-empty checkpoints list")
    checkpoints = [Path(value).expanduser().resolve() for value in checkpoint_values]
    missing = [str(checkpoint) for checkpoint in checkpoints if not checkpoint.is_file()]
    if missing:
        raise FileNotFoundError(f"run index references missing checkpoints: {missing}")
    return checkpoints


def validate_checkpoint_config_hashes(
    checkpoints: Sequence[Path], *, expected_config_hash: str
) -> None:
    for checkpoint in checkpoints:
        resolved = Path(checkpoint).parent / "resolved_config.yaml"
        if not resolved.is_file():
            raise FileNotFoundError(
                f"checkpoint run is missing resolved_config.yaml: {resolved}"
            )
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"resolved checkpoint configuration is not a mapping: {resolved}")
        actual_hash = canonical_config_hash(payload)
        if actual_hash != expected_config_hash:
            raise ValueError(
                "checkpoint configuration hash mismatch: "
                f"{checkpoint} has {actual_hash}, expected {expected_config_hash}"
            )
