from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from periovis.config import load_config
from periovis.data.dataset import dataset_config_from_app
from periovis.evaluation.evaluator import Evaluator
from periovis.evaluation.exports import export_evaluation
from periovis.models.hrnet import build_hrnet


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"metadata not found: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("A", "B"), default="A")
    parser.add_argument("--metadata", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    fold_name = f"f{args.fold}"
    metadata = (
        args.metadata
        or cfg.output_root
        / "preprocessed"
        / f"mode_{args.mode}"
        / fold_name
        / "metadata_val.jsonl"
    )
    records = read_jsonl(metadata)
    model = build_hrnet(
        cfg.model.variant, cfg.model.num_keypoints, False, cfg.model.freeze_batch_norm
    )
    evaluator = Evaluator(
        model=model,
        dataset_config=dataset_config_from_app(cfg),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        include_failures=cfg.eval.include_failures,
    )
    report = evaluator.evaluate(records, args.checkpoint, mode=args.mode)
    output = args.checkpoint.resolve().parent
    paths = export_evaluation(report, output)
    print({name: str(path) for name, path in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
