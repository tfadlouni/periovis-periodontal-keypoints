from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from periovis.config import load_config
from periovis.data.dataset import dataset_config_from_app
from periovis.evaluation.aggregate import (
    canonical_config_hash,
    validate_checkpoint_config_hashes,
    validate_run_index,
)
from periovis.evaluation.ensemble import EnsembleHeatmapModel, load_landmark_model
from periovis.evaluation.evaluator import Evaluator
from periovis.evaluation.exports import export_evaluation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+")
    parser.add_argument("--run-index", type=Path)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--mode", choices=("A", "B"), default="B")
    args = parser.parse_args()
    cfg = load_config(args.config)
    config_hash = canonical_config_hash(cfg.model_dump(mode="json"))
    checkpoints = args.checkpoints
    if args.run_index:
        checkpoints = validate_run_index(
            args.run_index, expected_config_hash=config_hash, expected_mode=args.mode
        )
    if not checkpoints:
        parser.error("provide --checkpoints or --run-index")
    checkpoints = [Path(path).expanduser().resolve() for path in checkpoints]
    validate_checkpoint_config_hashes(checkpoints, expected_config_hash=config_hash)
    metadata = (
        args.metadata
        or cfg.output_root
        / "preprocessed"
        / f"mode_{args.mode}"
        / "holdout"
        / "metadata.jsonl"
    )
    records = [
        json.loads(line)
        for line in metadata.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    models = [
        load_landmark_model(
            path,
            variant=cfg.model.variant,
            keypoints=cfg.model.num_keypoints,
            freeze_bn=cfg.model.freeze_batch_norm,
        )
        for path in checkpoints
    ]
    evaluator = Evaluator(
        model=EnsembleHeatmapModel(models),
        dataset_config=dataset_config_from_app(cfg),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        include_failures=cfg.eval.include_failures,
    )
    report = evaluator.evaluate(records, mode=args.mode)
    export_evaluation(report, cfg.output_root / "evaluations" / "holdout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
