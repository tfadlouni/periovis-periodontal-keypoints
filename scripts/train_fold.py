from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import yaml

import torch
from torch.utils.data import DataLoader

from periovis.config import load_config
from periovis.data.dataset import (
    PeriodontalCropDataset,
    dataset_config_from_app,
)
from periovis.evaluation.evaluator import Evaluator
from periovis.models.hrnet import build_hrnet
from periovis.training.engine import (
    Trainer,
    TrainerConfig,
    tiny_overfit_gate,
)
from periovis.training.reproducibility import set_global_seed


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"preprocessed metadata does not exist: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _filter_mode(
    records: list[dict[str, object]], mode: str
) -> list[dict[str, object]]:
    valid = [record for record in records if record.get("status") == "ok"]
    if mode == "B":
        return valid
    selected: dict[tuple[str, int], dict[str, object]] = {}
    for record in valid:
        key = (str(record.get("source_image")), int(record.get("tooth_index", -1)))
        if key not in selected or record.get("polarity") == "primary":
            selected[key] = record
    return list(selected.values())


def _write_run_metadata(
    output_dir: Path, *, config_payload: dict[str, object], metadata_paths: list[Path]
) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config_payload, sort_keys=True), encoding="utf-8"
    )
    digest = hashlib.sha256()
    for path in sorted(metadata_paths):
        digest.update(path.read_bytes())
    manifest_hash = digest.hexdigest()
    (output_dir / "manifest.sha256").write_text(manifest_hash + "\n", encoding="utf-8")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        commit = "unknown"
    (output_dir / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")
    environment = subprocess.check_output(["python", "-m", "pip", "freeze"], text=True)
    header = (
        f"Python=={platform.python_version()}\n"
        f"PyTorch=={torch.__version__}\n"
        f"CUDA=={torch.version.cuda}\n"
    )
    (output_dir / "environment.txt").write_text(header + environment, encoding="utf-8")
    return manifest_hash


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--mode", choices=("A", "B"), required=True)
    parser.add_argument("--tiny-overfit", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_global_seed(cfg.train.seed)
    fold_name = f"f{args.fold}"
    metadata_root = cfg.output_root / "preprocessed" / f"mode_{args.mode}" / fold_name
    train_records = _filter_mode(
        _read_jsonl(metadata_root / "metadata_train.jsonl"), args.mode
    )
    val_records_all = _read_jsonl(metadata_root / "metadata_val.jsonl")
    val_records = _filter_mode(val_records_all, args.mode)
    if args.tiny_overfit:
        train_records = train_records[:32]
        val_records = train_records
        val_records_all = train_records
    dataset_cfg = dataset_config_from_app(
        cfg,
        flip_probability=0.0 if args.tiny_overfit else 0.5,
        brightness=0.0 if args.tiny_overfit else 0.08,
        contrast=0.0 if args.tiny_overfit else 0.10,
        gamma=0.0 if args.tiny_overfit else 0.10,
        noise_std=0.0 if args.tiny_overfit else 0.01,
        residual_rotation_deg=0.0 if args.tiny_overfit else 3.0,
        translation_fraction=0.0 if args.tiny_overfit else 0.02,
        scale_fraction=0.0 if args.tiny_overfit else 0.03,
    )
    train_dataset = PeriodontalCropDataset(
        train_records, dataset_cfg, training=not args.tiny_overfit
    )
    val_dataset = PeriodontalCropDataset(val_records, dataset_cfg, training=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    model = build_hrnet(
        cfg.model.variant,
        cfg.model.num_keypoints,
        cfg.model.pretrained,
        cfg.model.freeze_batch_norm,
    )
    output_dir = (
        cfg.output_root / "runs" / fold_name / f"mode_{args.mode}" / cfg.model.variant
    )
    manifest_hash = _write_run_metadata(
        output_dir,
        config_payload=cfg.model_dump(mode="json"),
        metadata_paths=[
            metadata_root / "metadata_train.jsonl",
            metadata_root / "metadata_val.jsonl",
        ],
    )

    def validation_fn(model, _loader, validation_device):
        report = Evaluator(
            model=model,
            dataset_config=dataset_config_from_app(cfg),
            device=validation_device,
            include_failures=cfg.eval.include_failures,
        ).evaluate(val_records_all, mode=args.mode)
        return float(report.metrics["prck005_overall_full_coverage"])

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=TrainerConfig(
            epochs=cfg.train.epochs,
            learning_rate=cfg.train.learning_rate,
            weight_decay=cfg.train.weight_decay,
            gradient_accumulation=cfg.train.gradient_accumulation,
            amp=cfg.train.amp,
            output_dir=output_dir,
            resolved_config=cfg.model_dump(mode="json"),
            manifest_hash=manifest_hash,
        ),
        device=device,
        validation_fn=validation_fn,
    )
    if args.tiny_overfit:
        if device.type != "cuda":
            print("ERROR: tiny-overfit gate requires CUDA")
            return 2
        passed, initial, final, prck = tiny_overfit_gate(trainer)
        print(
            f"tiny-overfit loss: {initial:.8f} -> {final:.8f}; "
            f"PRCK@0.05={prck:.4f}; passed={passed}"
        )
        return 0 if passed else 1
    summary = trainer.fit()
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
